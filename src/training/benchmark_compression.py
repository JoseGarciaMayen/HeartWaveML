from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.patient_features import build_patient_feature_matrix, build_patient_waveforms
from src.data.splitter import DS1_RECORDS
from src.models.engine import apply_saved_scaler, load_checkpoint
from src.models.factory import load_model
from src.preprocessing import preprocess_wave_record
from src.training.distill_wave_seq import count_parameters, train_full_ds1_student
from src.training.export_onnx import (
    OnnxWaveSeqRunner,
    build_strided_tile_plan,
    dir_onnx_size_bytes,
    export_wave_seq_to_onnx,
    quantize_onnx_dir,
)
from src.training.stress_ds1 import (
    build_majority_s_strips,
    build_s_ref_features_and_waveforms,
    load_ds1_raw_arrays,
    summarize_scenario,
)


def _load_ds1_record_beats(record_id: str = "101") -> list[dict]:
    if str(record_id) not in DS1_RECORDS:
        raise ValueError(f"Record '{record_id}' is not in DS1_RECORDS.")
    usecols = ["record", "beat_center"] + [f"sample_{i}" for i in range(187)]
    df = pd.read_csv("data/interim/mitbih_combined_records.csv", usecols=usecols)
    sub = df[df["record"].astype(str) == str(record_id)]
    sigs = sub[[f"sample_{i}" for i in range(187)]].to_numpy(dtype=np.float32)
    rpeaks = sub["beat_center"].to_numpy(dtype=int)
    return [{"signal": sigs[i].tolist(), "r_peak_sample": int(rpeaks[i])} for i in range(len(sub))]


def _prepare_ds1_stress_bundle(
    feature_mode: str = "patient_rel_q80_clean",
    wave_mode: str = "raw",
    min_s: int = 10,
) -> dict:
    x_base, waveforms, y, records, base_cols = load_ds1_raw_arrays()
    high_s_recs = sorted(
        rec for rec in set(records.tolist()) if int((y[records == rec] == 1).sum()) >= min_s
    )
    high_s_mask = np.isin(records, high_s_recs)
    xb_maj, w_maj, y_maj, recs_maj = build_majority_s_strips(
        x_base, waveforms, y, records, min_s=min_s
    )
    nw = build_patient_waveforms(waveforms, records, wave_mode=wave_mode)
    nt, nc = build_patient_feature_matrix(
        x_base, waveforms, records, base_cols, feature_mode=feature_mode
    )
    sw, st, _ = build_s_ref_features_and_waveforms(
        x_base,
        waveforms,
        y,
        records,
        base_cols,
        feature_mode=feature_mode,
        wave_mode=wave_mode,
        normal_wave=nw,
        normal_tab=nt,
        normal_cols=nc,
        target_records=set(high_s_recs),
    )
    mw = build_patient_waveforms(w_maj, recs_maj, wave_mode=wave_mode)
    mt, _ = build_patient_feature_matrix(
        xb_maj, w_maj, recs_maj, base_cols, feature_mode=feature_mode
    )
    return {
        "normal": (nw, nt, y, records),
        "s_ref": (sw[high_s_mask], st[high_s_mask], y[high_s_mask], records[high_s_mask]),
        "maj_s": (mw, mt, y_maj, recs_maj),
        "high_s_records": high_s_recs,
    }


def _compact_stress_metrics(
    norm_s: dict,
    sref_s: dict,
    maj_s: dict,
) -> dict:
    return {
        "norm_f1": float(norm_s["f1_macro"]),
        "norm_N": float(norm_s["f1_N"]),
        "norm_S": float(norm_s["f1_S"]),
        "norm_V": float(norm_s["f1_V"]),
        "sref_f1": float(sref_s["f1_macro"]),
        "sref_S_R": float(sref_s["S_recall"]),
        "maj_NS": float(maj_s["f1_NS"]),
        "maj_AP_S": float(maj_s["AP_S"]),
        "maj_V_FP": int(maj_s["V_FP"]),
    }


def _predict_pytorch_record_strided(
    model: torch.nn.Module,
    xw_t: torch.Tensor,
    xt_t: torch.Tensor,
    window: int,
    stride: int,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    n = len(xw_t)
    half = window // 2
    with torch.inference_mode():
        emb = model.encode_beats(xw_t, xt_t)
        win_idxs_np, starts, s_left = build_strided_tile_plan(n, window, stride)
        win_idxs_t = torch.from_numpy(win_idxs_np).to(emb.device)
        eff_stride = max(1, min(int(stride), window))
        outs = []
        for s in range(0, len(win_idxs_t), batch_size):
            outs.append(model.forward_temporal(emb[win_idxs_t[s : s + batch_size]]))
        seq_out = torch.cat(outs, dim=0)
        if eff_stride == 1:
            return seq_out[:, half, :].detach().float().cpu().numpy()
        out = torch.empty((n, 3), device=emb.device, dtype=seq_out.dtype)
        for ti, st in enumerate(starts):
            en = min(int(st) + eff_stride, n)
            tlen = en - int(st)
            out[int(st) : en] = seq_out[ti, half - s_left : half - s_left + tlen]
        return out.detach().float().cpu().numpy()


def check_teacher_strided_ds1(
    teacher_dir: str | Path,
    bundle: dict,
    strides: list[int],
    *,
    device: str = "cuda",
) -> dict[str, dict]:
    """Evaluate teacher 5-fold DS1 OOF + stress under strided Transformer decoding."""
    target_device = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt_paths = sorted((Path(teacher_dir) / "folds").glob("fold_*.pt"))
    results: dict[str, dict] = {}
    logits_store = {
        st: {
            sc: np.zeros((len(bundle[sc][2]), 3), dtype=np.float32)
            for sc in ("normal", "s_ref", "maj_s")
        }
        for st in strides
    }
    for path in ckpt_paths:
        model, payload = load_model(path, device=target_device)
        extra = payload["extra"]
        val_recs = set(str(r) for r in extra["val_records"])
        window = int(extra["window"])
        for sc in ("normal", "s_ref", "maj_s"):
            xw_all, xt_all, _, recs_all = bundle[sc]
            for rec in sorted(val_recs):
                pos = np.flatnonzero(recs_all == rec)
                if len(pos) == 0:
                    continue
                xw_t = torch.as_tensor(xw_all[pos], dtype=torch.float32, device=target_device)
                xt_t = torch.as_tensor(
                    apply_saved_scaler(xt_all[pos], extra),
                    dtype=torch.float32,
                    device=target_device,
                )
                for st in strides:
                    logits_store[st][sc][pos] = _predict_pytorch_record_strided(
                        model, xw_t, xt_t, window, st
                    )
        del model
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    for st in strides:
        norm_s = summarize_scenario(
            bundle["normal"][2], logits_store[st]["normal"], bundle["normal"][3]
        )
        sref_s = summarize_scenario(
            bundle["s_ref"][2], logits_store[st]["s_ref"], bundle["s_ref"][3]
        )
        maj_s = summarize_scenario(
            bundle["maj_s"][2], logits_store[st]["maj_s"], bundle["maj_s"][3], majority_s=True
        )
        results[f"stride_{st}"] = _compact_stress_metrics(norm_s, sref_s, maj_s)
    return results


def _build_calib_records_from_ds1(
    bundle: dict,
    allowed_records: set[str],
    *,
    max_beats: int = 2048,
) -> list[tuple[np.ndarray, np.ndarray]]:
    xw_all, xt_all, _, recs_all = bundle["normal"]
    recs_out: list[tuple[np.ndarray, np.ndarray]] = []
    seen = 0
    for rec in sorted(allowed_records):
        if seen >= max_beats:
            break
        pos = np.flatnonzero(recs_all == rec)
        if len(pos) == 0:
            continue
        take = min(len(pos), max_beats - seen)
        recs_out.append((xw_all[pos[:take]], xt_all[pos[:take]]))
        seen += take
    return recs_out


def eval_cv_onnx_quant_ds1(
    name: str,
    cv_dir: str | Path,
    bundle: dict,
    export_root: Path,
    *,
    modes: tuple[str, ...] = ("fp32", "int8_dyn", "int8_static"),
    strides: tuple[int, ...] = (1, 15, 25),
) -> dict:
    """Export and evaluate 5-fold CV checkpoints in FP32/INT8 ONNX strictly on DS1."""
    ckpt_paths = sorted((Path(cv_dir) / "folds").glob("fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No fold checkpoints in {Path(cv_dir) / 'folds'}.")

    first_pl = load_checkpoint(ckpt_paths[0], device="cpu")
    temporal_type = str(first_pl["config"]["temporal_type"])
    eff_strides = strides if temporal_type == "transformer" else (1,)

    logits_map: dict[tuple[str, int], dict[str, np.ndarray]] = {
        (mode, st): {
            sc: np.zeros((len(bundle[sc][2]), 3), dtype=np.float32)
            for sc in ("normal", "s_ref", "maj_s")
        }
        for mode in modes
        for st in eff_strides
    }
    max_fp32_diff = 0.0

    for fold_i, ckpt_path in enumerate(ckpt_paths):
        pl = load_checkpoint(ckpt_path, device="cpu")
        extra = pl["extra"]
        train_recs = {str(r) for r in extra["train_records"]}
        val_recs = {str(r) for r in extra["val_records"]}
        fp32_dir = export_root / name / f"fold_{fold_i}" / "fp32"
        meta = export_wave_seq_to_onnx(ckpt_path, fp32_dir)
        max_fp32_diff = max(max_fp32_diff, float(meta["max_abs_diff"]))

        calib_recs = _build_calib_records_from_ds1(bundle, train_recs, max_beats=2048)
        mode_dirs = {"fp32": fp32_dir}
        for mode in modes:
            if mode == "fp32":
                continue
            q_dir = export_root / name / f"fold_{fold_i}" / mode
            quantize_onnx_dir(
                fp32_dir, q_dir, mode=mode, calib_records=calib_recs, calib_max_beats=2048
            )
            mode_dirs[mode] = q_dir

        for mode, m_dir in mode_dirs.items():
            runner = OnnxWaveSeqRunner(m_dir, intra_op_threads=4)
            for sc in ("normal", "s_ref", "maj_s"):
                xw_all, xt_all, _, recs_all = bundle[sc]
                for rec in sorted(val_recs):
                    pos = np.flatnonzero(recs_all == rec)
                    if len(pos) == 0:
                        continue
                    for st in eff_strides:
                        lg, _ = runner.predict_arrays(xw_all[pos], xt_all[pos], stride=st)
                        logits_map[(mode, st)][sc][pos] = lg

    out: dict = {
        "temporal_type": temporal_type,
        "max_fp32_parity_diff": max_fp32_diff,
        "variants": {},
    }
    for (mode, st), sc_map in logits_map.items():
        norm_s = summarize_scenario(bundle["normal"][2], sc_map["normal"], bundle["normal"][3])
        sref_s = summarize_scenario(bundle["s_ref"][2], sc_map["s_ref"], bundle["s_ref"][3])
        maj_s = summarize_scenario(
            bundle["maj_s"][2], sc_map["maj_s"], bundle["maj_s"][3], majority_s=True
        )
        key = f"{mode}_s{st}" if temporal_type == "transformer" else mode
        out["variants"][key] = _compact_stress_metrics(norm_s, sref_s, maj_s)
    return out


def _bench_pytorch_ensemble(
    model_dir: str | Path,
    beats: list[dict],
    *,
    n_threads: int,
    stride: int = 1,
    runs: int = 5,
) -> dict:
    old_threads = torch.get_num_threads()
    if n_threads > 0:
        torch.set_num_threads(n_threads)
    try:
        root = Path(model_dir)
        ckpts = sorted((root / "folds").glob("fold_*.pt")) if (root / "folds").is_dir() else [root]
        loaded = []
        n_params = 0
        size_bytes = sum(p.stat().st_size for p in ckpts)
        for p in ckpts:
            m, pl = load_model(p, device="cpu")
            n_params += count_parameters(m)
            loaded.append((m, pl))
        extra0 = loaded[0][1]["extra"]
        fmode = str(extra0["feature_mode"])
        wmode = str(extra0.get("wave_mode", "raw"))
        window = int(extra0["window"])
        ttype = str(loaded[0][1]["config"]["temporal_type"])

        def _once():
            t0 = time.perf_counter()
            xw, xt, _ = preprocess_wave_record(beats, feature_mode=fmode, wave_mode=wmode)
            t1 = time.perf_counter()
            xw_t = torch.from_numpy(xw)
            for m, pl in loaded:
                xs = apply_saved_scaler(xt, pl["extra"])
                xt_t = torch.from_numpy(xs)
                if ttype == "tcn":
                    with torch.inference_mode():
                        emb = m.encode_beats(xw_t, xt_t).unsqueeze(0)
                        _ = m.forward_temporal_full(emb, pad=window // 2)
                else:
                    _ = _predict_pytorch_record_strided(m, xw_t, xt_t, window, stride)
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0

        _once()
        samples = [_once() for _ in range(runs)]
        prep_ms = float(np.median([s[0] for s in samples]))
        neural_ms = float(np.median([s[1] for s in samples]))
        total_ms = float(np.median([s[2] for s in samples]))
        return {
            "n_params": n_params,
            "size_kb": size_bytes / 1024.0,
            "preprocess_ms": prep_ms,
            "neural_ms": neural_ms,
            "total_ms": total_ms,
            "ms_per_beat": total_ms / len(beats),
        }
    finally:
        torch.set_num_threads(old_threads)


def _bench_onnx_runner(
    model_dir: Path,
    beats: list[dict],
    *,
    n_threads: int,
    stride: int,
    runs: int = 5,
) -> dict:
    runner = OnnxWaveSeqRunner(model_dir, intra_op_threads=n_threads)
    runner.predict_record(beats, stride=stride)
    samples = [runner.predict_record(beats, stride=stride)[1] for _ in range(runs)]
    prep_ms = float(np.median([s["preprocess_ms"] for s in samples]))
    neural_ms = float(np.median([s["neural_ms"] for s in samples]))
    total_ms = float(np.median([s["total_ms"] for s in samples]))
    return {
        "n_params": int(runner.meta["n_params"]),
        "size_kb": dir_onnx_size_bytes(model_dir) / 1024.0,
        "preprocess_ms": prep_ms,
        "neural_ms": neural_ms,
        "total_ms": total_ms,
        "ms_per_beat": total_ms / len(beats),
        "quantization": str(runner.meta["quantization"]),
    }


def _print_summary(report: dict) -> None:
    print("\n=== Teacher Strided Decoding (DS1 5-Fold OOF + Stress) ===")
    for k, m in report["teacher_strided_ds1"].items():
        print(
            f"  {k:12s} | norm={m['norm_f1']:.4f} ({m['norm_N']:.3f}/{m['norm_S']:.3f}/{m['norm_V']:.3f}) | "
            f"sref={m['sref_f1']:.4f} (S_R={m['sref_S_R']:.3f}) | maj_NS={m['maj_NS']:.4f} "
            f"(AP_S={m['maj_AP_S']:.3f}, V_FP={m['maj_V_FP']})"
        )

    for name, cdata in report["cv_onnx_quant_ds1"].items():
        print(
            f"\n=== 5-Fold CV ONNX Fidelity (DS1): {name} (max_fp32_diff={cdata['max_fp32_parity_diff']:.2e}) ==="
        )
        for vk, m in cdata["variants"].items():
            print(
                f"  {vk:18s} | norm={m['norm_f1']:.4f} ({m['norm_N']:.3f}/{m['norm_S']:.3f}/{m['norm_V']:.3f}) | "
                f"sref={m['sref_f1']:.4f} (S_R={m['sref_S_R']:.3f}) | maj_NS={m['maj_NS']:.4f} "
                f"(AP_S={m['maj_AP_S']:.3f}, V_FP={m['maj_V_FP']})"
            )

    print("\n=== CPU Benchmark (DS1 Record 101, 1872 beats) ===")
    b_def = report["benchmarks"]["teacher_pt_5fold"]["threads_default"]["total_ms"]
    b_1 = report["benchmarks"]["teacher_pt_5fold"]["threads_1"]["total_ms"]
    hdr = f"{'variant':<34} {'params':>9} {'sizeKB':>8} {'def_ms':>8} {'def_x':>6} {'1t_ms':>8} {'1t_x':>6} {'ms/beat(1t)':>11}"
    print(hdr)
    print("-" * len(hdr))
    for k, v in report["benchmarks"].items():
        td = v["threads_default"]
        t1 = v["threads_1"]
        print(
            f"{k:<34} {td['n_params']:>9,} {td['size_kb']:>8.1f} "
            f"{td['total_ms']:>8.1f} {b_def / td['total_ms']:>5.1f}x "
            f"{t1['total_ms']:>8.1f} {b_1 / t1['total_ms']:>5.1f}x {t1['ms_per_beat']:>11.3f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DS1-only ONNX export, INT8 fidelity check, full-DS1 student training, and CPU benchmark."
    )
    parser.add_argument("--teacher-dir", default="src/saved_models/wave_seq_transformer")
    parser.add_argument(
        "--select",
        action="append",
        required=True,
        help="Selected student CV dir: name=path_to_cv_dir",
    )
    parser.add_argument("--work-dir", default="src/saved_models/compression")
    parser.add_argument(
        "--report-path",
        default="src/saved_models/compression/reports/ds1_compression_benchmark.json",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-teacher-strided", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    selected: dict[str, Path] = {}
    for item in args.select:
        name, val = item.split("=", 1)
        selected[name.strip()] = Path(val.strip())

    work_dir = Path(args.work_dir)
    cv_onnx_root = work_dir / "cv_onnx"
    students_root = work_dir / "students"
    bundle = _prepare_ds1_stress_bundle()
    beats_101 = _load_ds1_record_beats("101")

    report: dict = {
        "teacher_dir": str(args.teacher_dir),
        "selected": {k: str(v) for k, v in selected.items()},
        "teacher_strided_ds1": {},
        "cv_onnx_quant_ds1": {},
        "full_students": {},
        "benchmarks": {},
    }

    if not args.skip_teacher_strided:
        report["teacher_strided_ds1"] = check_teacher_strided_ds1(
            args.teacher_dir, bundle, strides=[1, 15, 25], device=args.device
        )

    for name, cv_dir in selected.items():
        report["cv_onnx_quant_ds1"][name] = eval_cv_onnx_quant_ds1(
            name,
            cv_dir,
            bundle,
            cv_onnx_root,
            modes=("fp32", "int8_dyn", "int8_static"),
            strides=(1, 15, 25),
        )

    # Benchmark PyTorch 5-fold teacher baseline
    report["benchmarks"]["teacher_pt_5fold"] = {
        "threads_default": _bench_pytorch_ensemble(
            args.teacher_dir, beats_101, n_threads=0, stride=1, runs=args.runs
        ),
        "threads_1": _bench_pytorch_ensemble(
            args.teacher_dir, beats_101, n_threads=1, stride=1, runs=args.runs
        ),
    }
    report["benchmarks"]["teacher_pt_5fold_s15"] = {
        "threads_default": _bench_pytorch_ensemble(
            args.teacher_dir, beats_101, n_threads=0, stride=15, runs=args.runs
        ),
        "threads_1": _bench_pytorch_ensemble(
            args.teacher_dir, beats_101, n_threads=1, stride=15, runs=args.runs
        ),
    }

    calib_full_ds1 = _build_calib_records_from_ds1(bundle, set(DS1_RECORDS), max_beats=2048)

    for name, cv_dir in selected.items():
        cv_sum = json.loads((cv_dir / "cv_summary.json").read_text())
        best_epochs = [int(f["best_epoch"]) for f in cv_sum["folds"]]
        med_ep = int(np.clip(int(round(float(np.median(best_epochs)))), 12, 30))
        params = dict(cv_sum["params"])
        ttype = str(params["temporal_type"])
        s_dir = students_root / name
        summary = train_full_ds1_student(
            ttype,
            teacher_dir=args.teacher_dir,
            feature_mode=str(cv_sum["feature_mode"]),
            wave_mode=str(cv_sum["wave_mode"]),
            window=int(cv_sum["window"]),
            epochs=med_ep,
            params=params,
            seed=int(cv_sum.get("seed", 42)),
            device=args.device,
            save_dir=s_dir,
        )
        ckpt_path = s_dir / "student.pt"
        fp32_dir = s_dir / "onnx_fp32"
        dyn_dir = s_dir / "onnx_int8_dyn"
        stat_dir = s_dir / "onnx_int8_static"
        fp32_meta = export_wave_seq_to_onnx(ckpt_path, fp32_dir)
        dyn_meta = quantize_onnx_dir(fp32_dir, dyn_dir, mode="int8_dyn")
        stat_meta = quantize_onnx_dir(
            fp32_dir,
            stat_dir,
            mode="int8_static",
            calib_records=calib_full_ds1,
            calib_max_beats=2048,
        )
        report["full_students"][name] = {
            "median_best_epoch": med_ep,
            "best_epochs_cv": best_epochs,
            "n_params": summary["n_params"],
            "pt_size_kb": ckpt_path.stat().st_size / 1024.0,
            "onnx_fp32_kb": dir_onnx_size_bytes(fp32_dir) / 1024.0,
            "onnx_int8_dyn_kb": dir_onnx_size_bytes(dyn_dir) / 1024.0,
            "onnx_int8_static_kb": dir_onnx_size_bytes(stat_dir) / 1024.0,
            "fp32_parity_diff": fp32_meta["max_abs_diff"],
            "dyn_files": dyn_meta["files"],
            "stat_files": stat_meta["files"],
        }

        bench_strides = (1, 15, 25) if ttype == "transformer" else (1,)
        report["benchmarks"][f"{name}_pt_1fold"] = {
            "threads_default": _bench_pytorch_ensemble(
                ckpt_path, beats_101, n_threads=0, stride=1, runs=args.runs
            ),
            "threads_1": _bench_pytorch_ensemble(
                ckpt_path, beats_101, n_threads=1, stride=1, runs=args.runs
            ),
        }
        for qname, qdir in (("fp32", fp32_dir), ("int8_dyn", dyn_dir), ("int8_static", stat_dir)):
            for st in bench_strides:
                key = f"{name}_{qname}_s{st}" if ttype == "transformer" else f"{name}_{qname}"
                report["benchmarks"][key] = {
                    "threads_default": _bench_onnx_runner(
                        qdir, beats_101, n_threads=0, stride=st, runs=args.runs
                    ),
                    "threads_1": _bench_onnx_runner(
                        qdir, beats_101, n_threads=1, stride=st, runs=args.runs
                    ),
                }

    out_path = Path(args.report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    _print_summary(report)
    return report


if __name__ == "__main__":
    main()
