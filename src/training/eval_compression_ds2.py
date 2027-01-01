from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.cv import load_ds2_wave_dataset
from src.data.features import _RR_COLS, compute_rr_features_record
from src.data.patient_features import (
    compute_record_normalized_waveforms,
    compute_record_q80_rr_features,
)
from src.data.splitter import DS1_RECORDS, DS2_RECORDS
from src.models.engine import apply_saved_scaler
from src.models.factory import load_model
from src.preprocessing import preprocess_wave_arrays, preprocess_wave_record
from src.training.benchmark_compression import (
    _load_ds1_record_beats,
    _predict_pytorch_record_strided,
)
from src.training.distill_wave_seq import count_parameters
from src.training.eval_ds2 import summarize_predictions
from src.training.export_onnx import OnnxWaveSeqRunner, dir_onnx_size_bytes


def preprocess_wave_rr_only_arrays(
    waveforms: np.ndarray,
    r_peaks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-light preprocessing: normalized 2-ch waveform + 10 Q80 RR features only."""
    wf = np.asarray(waveforms, dtype=np.float32)
    rp = np.asarray(r_peaks, dtype=np.float64)
    x_wave = compute_record_normalized_waveforms(wf, wave_mode="raw")
    rr_raw = np.nan_to_num(compute_rr_features_record(rp), nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    x_rr_q80, _ = compute_record_q80_rr_features(
        rr_raw, list(_RR_COLS), soft_log=True, self_center_bg=True
    )
    return x_wave, x_rr_q80


def _predict_pt_ensemble_ds2(
    model_dir: str | Path,
    x_wave: np.ndarray,
    x_tab: np.ndarray,
    records: np.ndarray,
    *,
    stride: int,
    device: str = "cuda",
) -> np.ndarray:
    target_device = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt_paths = sorted((Path(model_dir) / "folds").glob("fold_*.pt"))
    fold_logits: list[np.ndarray] = []
    for path in ckpt_paths:
        model, payload = load_model(path, device=target_device)
        window = int(payload["extra"]["window"])
        x_scaled = apply_saved_scaler(x_tab, payload["extra"])
        preds = np.zeros((len(records), 3), dtype=np.float32)
        for rec in pd.unique(records):
            pos = np.flatnonzero(records == rec)
            xw_t = torch.as_tensor(x_wave[pos], dtype=torch.float32, device=target_device)
            xt_t = torch.as_tensor(x_scaled[pos], dtype=torch.float32, device=target_device)
            preds[pos] = _predict_pytorch_record_strided(model, xw_t, xt_t, window, stride)
        fold_logits.append(preds)
        del model
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
    return np.mean(fold_logits, axis=0).astype(np.float32)


def _predict_onnx_ds2(
    model_dir: Path,
    x_wave: np.ndarray,
    x_tab: np.ndarray,
    records: np.ndarray,
    *,
    stride: int,
    tab_indices: list[int] | None = None,
) -> np.ndarray:
    runner = OnnxWaveSeqRunner(model_dir, intra_op_threads=1)
    xt_in = x_tab if tab_indices is None else x_tab[:, tab_indices]
    preds = np.zeros((len(records), 3), dtype=np.float32)
    for rec in pd.unique(records):
        pos = np.flatnonzero(records == rec)
        lg, _ = runner.predict_arrays(x_wave[pos], xt_in[pos], stride=stride)
        preds[pos] = lg
    return preds


def _compact_ds2_entry(summary: dict) -> dict:
    return {
        "n_beats": int(summary["n_beats"]),
        "f1_macro": float(summary["f1_macro"]),
        "f1_N": float(summary["f1_N"]),
        "f1_S": float(summary["f1_S"]),
        "f1_V": float(summary["f1_V"]),
        "accuracy": float(summary["accuracy"]),
        "precision": summary["precision"],
        "recall": summary["recall"],
        "ap_S": float(summary["ap_S"]),
        "ap_V": float(summary["ap_V"]),
        "confusion_matrix": summary["confusion_matrix"],
    }


def _bench_1t_ds1_101(
    *,
    beats: list[dict],
    waveforms: np.ndarray,
    r_peaks: np.ndarray,
    kind: str,
    model_dir: Path,
    stride: int,
    rr_only: bool = False,
    runs: int = 5,
) -> dict:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        if kind == "pytorch_ensemble":
            ckpts = sorted((model_dir / "folds").glob("fold_*.pt"))
            loaded = [load_model(p, device="cpu") for p in ckpts]
            n_params = sum(count_parameters(m) for m, _ in loaded)
            size_kb = sum(p.stat().st_size for p in ckpts) / 1024.0
            window = int(loaded[0][1]["extra"]["window"])

            def _run_dict():
                t0 = time.perf_counter()
                xw, xt, _ = preprocess_wave_record(beats)
                t1 = time.perf_counter()
                xw_t = torch.from_numpy(xw)
                for m, pl in loaded:
                    xt_t = torch.from_numpy(apply_saved_scaler(xt, pl["extra"]))
                    _ = _predict_pytorch_record_strided(m, xw_t, xt_t, window, stride)
                t2 = time.perf_counter()
                return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0

            def _run_arr():
                t0 = time.perf_counter()
                xw, xt, _ = preprocess_wave_arrays(waveforms, r_peaks)
                t1 = time.perf_counter()
                xw_t = torch.from_numpy(xw)
                for m, pl in loaded:
                    xt_t = torch.from_numpy(apply_saved_scaler(xt, pl["extra"]))
                    _ = _predict_pytorch_record_strided(m, xw_t, xt_t, window, stride)
                t2 = time.perf_counter()
                return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0

        else:
            runner = OnnxWaveSeqRunner(model_dir, intra_op_threads=1)
            n_params = int(runner.meta["n_params"])
            size_kb = dir_onnx_size_bytes(model_dir) / 1024.0

            def _run_dict():
                t0 = time.perf_counter()
                if rr_only:
                    wf = np.asarray([b["signal"] for b in beats], dtype=np.float32)
                    rp = np.asarray([b["r_peak_sample"] for b in beats], dtype=np.float64)
                    xw, xt = preprocess_wave_rr_only_arrays(wf, rp)
                else:
                    xw, xt, _ = preprocess_wave_record(beats)
                t1 = time.perf_counter()
                _, nt = runner.predict_arrays(xw, xt, stride=stride)
                return (t1 - t0) * 1000.0, nt["neural_ms"], (t1 - t0) * 1000.0 + nt["neural_ms"]

            def _run_arr():
                t0 = time.perf_counter()
                if rr_only:
                    xw, xt = preprocess_wave_rr_only_arrays(waveforms, r_peaks)
                else:
                    xw, xt, _ = preprocess_wave_arrays(waveforms, r_peaks)
                t1 = time.perf_counter()
                _, nt = runner.predict_arrays(xw, xt, stride=stride)
                return (t1 - t0) * 1000.0, nt["neural_ms"], (t1 - t0) * 1000.0 + nt["neural_ms"]

        _run_dict()
        _run_arr()
        sd = [_run_dict() for _ in range(runs)]
        sa = [_run_arr() for _ in range(runs)]
        return {
            "n_params": n_params,
            "size_kb": float(size_kb),
            "dict_prep_ms": float(np.median([x[0] for x in sd])),
            "neural_ms": float(np.median([x[1] for x in sd])),
            "dict_total_ms": float(np.median([x[2] for x in sd])),
            "arr_prep_ms": float(np.median([x[0] for x in sa])),
            "arr_total_ms": float(np.median([x[2] for x in sa])),
            "arr_ms_per_beat": float(np.median([x[2] for x in sa])) / len(waveforms),
        }
    finally:
        torch.set_num_threads(old_threads)


def _lookup_ds1_oof(variant: str) -> float | None:
    bench_path = Path("src/saved_models/compression/reports/ds1_compression_benchmark.json")
    if not bench_path.exists():
        return None
    b = json.loads(bench_path.read_text())
    if variant == "teacher_pt_5fold_s1":
        return float(b["teacher_strided_ds1"]["stride_1"]["norm_f1"])
    if variant == "teacher_pt_5fold_s15":
        return float(b["teacher_strided_ds1"]["stride_15"]["norm_f1"])
    for prefix in ("trf_med_", "trf_tiny_"):
        if variant.startswith(prefix):
            name = prefix[:-1]
            sub = variant[len(prefix) :]
            if sub in b["cv_onnx_quant_ds1"].get(name, {}).get("variants", {}):
                return float(b["cv_onnx_quant_ds1"][name]["variants"][sub]["norm_f1"])
    if variant.startswith("trf_tiny_rr_"):
        rr_path = Path("src/saved_models/compression/reports/student_tiny_rr_ds1.json")
        if rr_path.exists():
            return float(json.loads(rr_path.read_text())["student_tiny_rr"]["norm_f1"])
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single locked DS2 Pareto evaluation for DS1-selected compression finalists."
    )
    parser.add_argument("--teacher-dir", default="src/saved_models/wave_seq_transformer")
    parser.add_argument("--students-root", default="src/saved_models/compression/students")
    parser.add_argument("--include-tiny-rr", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--report-path",
        default="src/saved_models/compression/reports/ds2_compression_pareto.json",
    )
    parser.add_argument(
        "--expected-teacher-f1",
        type=float,
        default=None,
        help="Optional DS2 F1-macro sanity check for teacher_pt_5fold_s1.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    students_root = Path(args.students_root)
    teacher_dir = Path(args.teacher_dir)

    x_wave, x_tab, y, records, feat_cols = load_ds2_wave_dataset(
        feature_mode="patient_rel_q80_clean", wave_mode="raw"
    )
    rec_set = set(np.asarray(records, dtype=str).tolist())
    if not rec_set.issubset(DS2_RECORDS):
        raise ValueError(f"Non-DS2 records found: {sorted(rec_set - DS2_RECORDS)}.")
    if rec_set & DS1_RECORDS:
        raise ValueError(f"DS1 leakage detected: {sorted(rec_set & DS1_RECORDS)}.")
    rr_indices = [i for i, c in enumerate(feat_cols) if c.endswith("_q80")]

    beats_101 = _load_ds1_record_beats("101")
    wf_101 = np.asarray([b["signal"] for b in beats_101], dtype=np.float32)
    rp_101 = np.asarray([b["r_peak_sample"] for b in beats_101], dtype=np.float64)

    specs: list[tuple[str, str, Path, int, list[int] | None]] = [
        ("teacher_pt_5fold_s1", "pytorch_ensemble", teacher_dir, 1, None),
        ("teacher_pt_5fold_s15", "pytorch_ensemble", teacher_dir, 15, None),
        ("trf_med_fp32_s1", "onnx", students_root / "trf_med" / "onnx_fp32", 1, None),
        ("trf_med_int8_dyn_s15", "onnx", students_root / "trf_med" / "onnx_int8_dyn", 15, None),
        (
            "trf_med_int8_static_s25",
            "onnx",
            students_root / "trf_med" / "onnx_int8_static",
            25,
            None,
        ),
        ("trf_tiny_fp32_s1", "onnx", students_root / "trf_tiny" / "onnx_fp32", 1, None),
        ("trf_tiny_int8_dyn_s15", "onnx", students_root / "trf_tiny" / "onnx_int8_dyn", 15, None),
        ("trf_tiny_fp32_s25", "onnx", students_root / "trf_tiny" / "onnx_fp32", 25, None),
    ]
    if args.include_tiny_rr:
        specs.extend(
            [
                (
                    "trf_tiny_rr_fp32_s1",
                    "onnx",
                    students_root / "trf_tiny_rr" / "onnx_fp32",
                    1,
                    rr_indices,
                ),
                (
                    "trf_tiny_rr_int8_dyn_s15",
                    "onnx",
                    students_root / "trf_tiny_rr" / "onnx_int8_dyn",
                    15,
                    rr_indices,
                ),
            ]
        )

    results: dict[str, dict] = {}
    for name, kind, m_dir, stride, tab_idx in specs:
        if kind == "pytorch_ensemble":
            logits = _predict_pt_ensemble_ds2(
                m_dir, x_wave, x_tab, records, stride=stride, device=args.device
            )
        else:
            logits = _predict_onnx_ds2(
                m_dir, x_wave, x_tab, records, stride=stride, tab_indices=tab_idx
            )
        ds2_sum = _compact_ds2_entry(summarize_predictions(y, logits, records))
        if (
            name == "teacher_pt_5fold_s1"
            and args.expected_teacher_f1 is not None
            and abs(ds2_sum["f1_macro"] - float(args.expected_teacher_f1)) > 0.001
        ):
            raise AssertionError(
                f"Teacher DS2 baseline sanity check failed: got {ds2_sum['f1_macro']:.4f}, "
                f"expected ~{float(args.expected_teacher_f1):.4f}."
            )
        bench = _bench_1t_ds1_101(
            beats=beats_101,
            waveforms=wf_101,
            r_peaks=rp_101,
            kind=kind,
            model_dir=m_dir,
            stride=stride,
            rr_only=tab_idx is not None,
            runs=args.runs,
        )
        results[name] = {
            "ds1_oof_f1": _lookup_ds1_oof(name),
            "ds2": ds2_sum,
            "bench_1t": bench,
        }

    report = {
        "n_ds2_beats": int(len(y)),
        "n_ds2_records": int(len(rec_set)),
        "class_counts": np.bincount(y, minlength=3).astype(int).tolist(),
        "results": results,
    }
    out_path = Path(args.report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    base_ms = results["teacher_pt_5fold_s1"]["bench_1t"]["arr_total_ms"]
    print(
        f"\n=== Locked DS2 Pareto Table (n={len(y)}, records={len(rec_set)}, 1-thread rec 101 arrays) ==="
    )
    hdr = (
        f"{'variant':<26} {'params':>9} {'sizeKB':>7} {'DS1':>6} {'DS2_F1':>6} "
        f"{'N/S/V':>17} {'AP_S/V':>11} {'arr_ms(p+n)':>18} {'speedup':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, entry in results.items():
        d = entry["ds2"]
        b = entry["bench_1t"]
        ds1_s = f"{entry['ds1_oof_f1']:.4f}" if entry["ds1_oof_f1"] is not None else "-"
        nsv = f"{d['f1_N']:.3f}/{d['f1_S']:.3f}/{d['f1_V']:.3f}"
        ap = f"{d['ap_S']:.3f}/{d['ap_V']:.3f}"
        pn = f"{b['arr_total_ms']:.1f}({b['arr_prep_ms']:.1f}+{b['neural_ms']:.1f})"
        print(
            f"{name:<26} {b['n_params']:>9,} {b['size_kb']:>7.1f} {ds1_s:>6} {d['f1_macro']:>6.4f} "
            f"{nsv:>17} {ap:>11} {pn:>18} {base_ms / b['arr_total_ms']:>6.1f}x"
        )
    return report


if __name__ == "__main__":
    main()
