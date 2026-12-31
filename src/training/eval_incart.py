from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
import wfdb
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.models.engine import apply_saved_scaler, load_checkpoint, resolve_device
from src.models.factory import build_model
from src.onnx_runner import OnnxWaveSeqRunner, build_strided_tile_plan
from src.preprocessing import preprocess_wave_arrays

INCART_DB = "incartdb"
INCART_VERSION = "1.0.0"
LEAD_PREFS: tuple[str, ...] = ("II", "MLII", "I", "V1")
CLASS_NAMES: tuple[str, str, str] = ("N", "S", "V")

# Strict AAMI EC57 beat symbols (non-beat annotations such as ~, |, x, + are ignored).
AAMI_MAP: dict[str, int] = {
    "N": 0,
    "·": 0,
    "L": 0,
    "R": 0,
    "e": 0,
    "j": 0,
    "A": 1,
    "a": 1,
    "J": 1,
    "S": 1,
    "V": 2,
    "E": 2,
    "F": 3,
    "/": 4,
    "f": 4,
    "Q": 4,
}
CLASS_NAMES_5: tuple[str, ...] = ("N", "S", "V", "F", "Q")

# Farag (2023) Table 6 and Section 6.4 cross-dataset reference (DS1 train, DS2 val, INCART test).
FARAG_INCART_REF: dict[str, float] = {
    "accuracy": 0.9723,
    "macro_precision": 0.8212,
    "macro_recall": 0.8107,
    "macro_f1": 0.8124,
    "sveb_f1": 0.5518,
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def download_file(url: str, dest: Path, retries: int = 3) -> str:
    """Download a single file atomically unless already cached on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60, stream=True)
            if r.status_code == 404:
                return "missing_404"
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            tmp.rename(dest)
            return "downloaded"
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == retries - 1:
                return f"error:{exc}"
            time.sleep(1.5 * (attempt + 1))
    return "error:exhausted"


def list_local_incart_records(data_dir: Path) -> list[Path]:
    """Return sorted record stems in data_dir that contain .hea, .dat, and .atr files."""
    if not data_dir.is_dir():
        return []
    stems: list[Path] = []
    for hea in sorted(data_dir.glob("*.hea")):
        stem = hea.with_suffix("")
        if stem.with_suffix(".dat").exists() and stem.with_suffix(".atr").exists():
            stems.append(stem)
    return stems


def download_incart(data_dir: Path, max_workers: int = 8) -> tuple[list[Path], dict[str, Any]]:
    """Download all incartdb records (.hea, .dat, .atr) from PhysioNet if missing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    recs = sorted(wfdb.get_record_list(INCART_DB))
    base = f"https://physionet.org/files/{INCART_DB}/{INCART_VERSION}"

    tasks: list[tuple[str, str, str, Path]] = []
    for rec in recs:
        for ext in ("hea", "dat", "atr"):
            tasks.append((rec, ext, f"{base}/{rec}.{ext}", data_dir / f"{rec}.{ext}"))

    stats: Counter[str] = Counter()
    errors: list[tuple[str, str, str]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {
            pool.submit(download_file, url, dest): (rec, ext) for rec, ext, url, dest in tasks
        }
        for fut in as_completed(fut_map):
            rec, ext = fut_map[fut]
            status = fut.result()
            stats[f"{ext}:{status.split(':')[0]}"] += 1
            if status.startswith("error:"):
                errors.append((rec, ext, status))

    valid_paths = [
        data_dir / rec
        for rec in recs
        if (data_dir / f"{rec}.hea").exists()
        and (data_dir / f"{rec}.dat").exists()
        and (data_dir / f"{rec}.atr").exists()
    ]
    missing_atr = [rec for rec in recs if not (data_dir / f"{rec}.atr").exists()]
    dt = time.perf_counter() - t0
    print(
        f"[DL {INCART_DB}] {len(valid_paths)}/{len(recs)} complete records in {dt:.1f}s | "
        f"missing_atr={len(missing_atr)} | errors={len(errors)} | stats={dict(stats)}"
    )
    meta: dict[str, Any] = {
        "total_listed": len(recs),
        "valid_with_atr": len(valid_paths),
        "missing_atr_records": missing_atr,
        "download_errors": errors[:20],
        "download_error_count": len(errors),
    }
    return valid_paths, meta


def pick_lead(sig_names: list[str], prefs: tuple[str, ...] = LEAD_PREFS) -> tuple[int, str]:
    """Select the preferred ECG lead index and name, falling back to channel 0."""
    upper = [name.strip().upper() for name in sig_names]
    for pref in prefs:
        pref_u = pref.upper()
        if pref_u in upper:
            idx = upper.index(pref_u)
            return idx, sig_names[idx]
    return 0, sig_names[0]


def extract_aami_beats_360(
    sig: np.ndarray,
    fs: float,
    sample_positions: np.ndarray,
    symbols: list[str],
    window_len: int = 187,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Filter AAMI EC57 beat annotations, resample signal to 360 Hz, and slice beat windows."""
    pos_list: list[int] = []
    lbl_list: list[int] = []
    paced_cnt = 0
    for sample, sym in zip(sample_positions, symbols, strict=True):
        if sym in AAMI_MAP:
            pos_list.append(int(sample))
            lbl_list.append(AAMI_MAP[sym])
            if sym in {"/", "f"}:
                paced_cnt += 1
    if not pos_list:
        return None

    sig_f64 = np.asarray(sig, dtype=np.float64)
    if not np.isfinite(sig_f64).all():
        good = np.isfinite(sig_f64)
        if not np.any(good):
            return None
        x_idx = np.arange(len(sig_f64))
        sig_f64 = np.interp(x_idx, x_idx[good], sig_f64[good])

    frac = Fraction(360, max(1, int(round(fs)))).limit_denominator(500)
    up, down = frac.numerator, frac.denominator
    if up != down:
        sig_360 = resample_poly(sig_f64, up, down).astype(np.float32)
    else:
        sig_360 = sig_f64.astype(np.float32)

    centers = np.rint(np.asarray(pos_list, dtype=np.float64) * (360.0 / fs)).astype(np.int64)
    y_all = np.asarray(lbl_list, dtype=np.int64)

    w2 = window_len // 2
    extra = window_len % 2
    sig_len = len(sig_360)
    keep = (centers - w2 >= 0) & (centers + w2 + extra <= sig_len)
    centers = centers[keep]
    y_all = y_all[keep]
    if len(centers) < 2:
        return None

    offsets = np.arange(-w2, w2 + extra, dtype=np.int64)[None, :]
    waveforms = sig_360[centers[:, None] + offsets]
    if not np.isfinite(waveforms).all():
        finite_row = np.isfinite(waveforms).all(axis=1)
        waveforms = waveforms[finite_row]
        centers = centers[finite_row]
        y_all = y_all[finite_row]
        if len(centers) < 2:
            return None

    info: dict[str, Any] = {
        "fs": float(fs),
        "up_down": f"{up}/{down}",
        "n_beats_aami5": int(len(y_all)),
        "paced_beats": int(paced_cnt),
        "is_paced_rec": bool(paced_cnt > 0.5 * len(y_all)),
    }
    return waveforms, centers, y_all, info


def load_incart_record_360(
    rec_path: Path,
    lead_prefs: tuple[str, ...] = LEAD_PREFS,
    window_len: int = 187,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Load one WFDB record, pick preferred lead, and extract 360 Hz AAMI beat windows."""
    rec_str = str(rec_path)
    header = wfdb.rdheader(rec_str)
    lead_idx, lead_name = pick_lead(list(header.sig_name), lead_prefs)
    ann = wfdb.rdann(rec_str, "atr")
    record = wfdb.rdrecord(rec_str, channels=[lead_idx])
    sig = record.p_signal[:, 0]
    extracted = extract_aami_beats_360(
        sig,
        float(header.fs),
        ann.sample,
        list(ann.symbol),
        window_len=window_len,
    )
    if extracted is None:
        return None
    waveforms, centers, y_all, info = extracted
    info["lead"] = lead_name
    return waveforms, centers, y_all, info


def load_pt_ensemble(
    model_dir: Path,
    device: torch.device,
) -> list[tuple[torch.nn.Module, dict[str, Any], int]]:
    """Load sorted fold_*.pt WaveSeq checkpoints from model_dir/folds."""
    out: list[tuple[torch.nn.Module, dict[str, Any], int]] = []
    for ckpt in sorted((model_dir / "folds").glob("fold_*.pt")):
        payload = load_checkpoint(ckpt, device="cpu")
        model = build_model("wave_seq", payload["config"]).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        out.append((model, payload["extra"], int(payload["extra"]["window"])))
    if not out:
        raise FileNotFoundError(f"No fold checkpoints found in {model_dir / 'folds'}.")
    return out


@torch.inference_mode()
def predict_pt_ensemble_record(
    ensemble: list[tuple[torch.nn.Module, dict[str, Any], int]],
    x_wave: np.ndarray,
    x_tab: np.ndarray,
    device: torch.device,
    *,
    stride: int = 1,
    batch_size: int = 1024,
    beat_chunk: int = 2048,
) -> np.ndarray:
    """Average 3-class logits across a PyTorch WaveSeq fold ensemble for one record."""
    n = len(x_wave)
    wt = torch.as_tensor(x_wave, dtype=torch.float32, device=device)
    sum_logits = np.zeros((n, 3), dtype=np.float64)
    amp_en = device.type == "cuda"

    for model, extra, window in ensemble:
        half = window // 2
        xt_scaled = apply_saved_scaler(x_tab, extra)
        tt = torch.as_tensor(xt_scaled, dtype=torch.float32, device=device)

        emb_chunks = []
        for s in range(0, n, beat_chunk):
            e = min(s + beat_chunk, n)
            with torch.amp.autocast(device_type=device.type, enabled=amp_en):
                emb_chunks.append(model.encode_beats(wt[s:e], tt[s:e]))
        h_all = torch.cat(emb_chunks, dim=0)

        win_idxs_np, starts, s_left = build_strided_tile_plan(n, window, stride)
        eff_stride = max(1, min(int(stride), window))
        win_idxs_t = torch.as_tensor(win_idxs_np, dtype=torch.long, device=device)

        if eff_stride == 1:
            out_chunks = []
            for s in range(0, len(win_idxs_t), batch_size):
                e = min(s + batch_size, len(win_idxs_t))
                with torch.amp.autocast(device_type=device.type, enabled=amp_en):
                    seq_out = model.forward_temporal(h_all[win_idxs_t[s:e]])
                    out_chunks.append(seq_out[:, half, :].float().cpu().numpy())
            sum_logits += np.concatenate(out_chunks, axis=0)
        else:
            logits = np.empty((n, 3), dtype=np.float32)
            for s in range(0, len(win_idxs_t), batch_size):
                e = min(s + batch_size, len(win_idxs_t))
                with torch.amp.autocast(device_type=device.type, enabled=amp_en):
                    seq_out = model.forward_temporal(h_all[win_idxs_t[s:e]]).float().cpu().numpy()
                for i_local in range(e - s):
                    st = int(starts[s + i_local])
                    tl = min(eff_stride, n - st)
                    logits[st : st + tl] = seq_out[i_local, half - s_left : half - s_left + tl]
            sum_logits += logits

    return (sum_logits / len(ensemble)).astype(np.float32)


def compute_3class_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute N/S/V classification metrics, per-class AP, confusion matrix, and N->V FPs."""
    labels = [0, 1, 2]
    y_pred = np.argmax(probs[:, :3], axis=1)

    p_per = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    r_per = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    sup = [int(np.sum(y_true == c)) for c in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class: dict[str, dict[str, Any]] = {}
    for c in labels:
        ap: float | None = None
        if 0 < sup[c] < len(y_true):
            ap = float(average_precision_score((y_true == c).astype(np.int64), probs[:, c]))
        per_class[CLASS_NAMES[c]] = {
            "precision": float(p_per[c]),
            "recall": float(r_per[c]),
            "f1": float(f_per[c]),
            "support": sup[c],
            "ap": ap,
        }

    return {
        "n_beats": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p_per)),
        "macro_recall": float(np.mean(r_per)),
        "macro_f1": float(np.mean(f_per)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_to_v_fp": int(cm[0, 2]),
    }


def evaluate_incart_records(
    record_paths: list[Path],
    models: dict[str, Any],
    device: torch.device,
    *,
    teacher_stride: int = 1,
    student_stride: int = 15,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run zero-shot evaluation across INCART records under F_dropped and F_to_V protocols."""
    t0 = time.perf_counter()
    lead_counts: Counter[str] = Counter()
    skipped: list[str] = []
    paced_recs: list[str] = []
    total_paced = 0
    counts_aami5 = np.zeros(5, dtype=np.int64)

    y4_parts: list[np.ndarray] = []
    logits_buf: dict[str, list[np.ndarray]] = {name: [] for name in models}

    for idx, rec_path in enumerate(record_paths):
        loaded = load_incart_record_360(rec_path)
        if loaded is None:
            skipped.append(rec_path.name)
            continue
        wf_all, rp_all, y5, info = loaded
        lead_counts[str(info["lead"])] += 1
        total_paced += int(info["paced_beats"])
        if info["is_paced_rec"]:
            paced_recs.append(rec_path.name)
            continue

        counts_aami5 += np.bincount(y5, minlength=5)
        m4 = y5 < 4
        if int(np.sum(m4)) < 2:
            skipped.append(rec_path.name)
            continue

        xw, xt, _ = preprocess_wave_arrays(
            wf_all[m4], rp_all[m4], feature_mode="patient_rel_q80_clean", wave_mode="raw"
        )
        y4_parts.append(y5[m4])
        for name, model_obj in models.items():
            if isinstance(model_obj, list):
                lg = predict_pt_ensemble_record(model_obj, xw, xt, device, stride=teacher_stride)
            else:
                lg, _ = model_obj.predict_arrays(xw, xt, stride=student_stride)
            logits_buf[name].append(lg)

        if verbose and ((idx + 1) % 25 == 0 or idx + 1 == len(record_paths)):
            print(
                f"  [{INCART_DB}] {idx + 1}/{len(record_paths)} recs ({time.perf_counter() - t0:.1f}s)"
            )

    if not y4_parts:
        raise ValueError("No eligible non-paced records found with >= 2 non-Q beats.")

    y4_all = np.concatenate(y4_parts, axis=0)
    y_fv = np.where(y4_all == 3, 2, y4_all)
    m3 = y4_all < 3
    y_no_f = y4_all[m3]

    metrics: dict[str, dict[str, Any]] = {}
    for name in models:
        probs = _softmax(np.concatenate(logits_buf[name], axis=0))
        metrics[name] = {
            "F_dropped": compute_3class_metrics(y_no_f, probs[m3]),
            "F_to_V": compute_3class_metrics(y_fv, probs),
        }

    return {
        "database": INCART_DB,
        "n_records_evaluated": int(len(y4_parts)),
        "teacher_stride": int(teacher_stride),
        "student_stride": int(student_stride),
        "skipped_no_beats": skipped,
        "paced_records_excluded": paced_recs,
        "total_paced_beats_seen": int(total_paced),
        "lead_counts": dict(lead_counts),
        "counts_aami5": {CLASS_NAMES_5[i]: int(counts_aami5[i]) for i in range(5)},
        "farag_2023_ref": FARAG_INCART_REF,
        "elapsed_s": float(time.perf_counter() - t0),
        "metrics": metrics,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"\n=== INCART Zero-Shot Evaluation ({report['n_records_evaluated']} recs, "
        f"leads={report['lead_counts']}, counts={report['counts_aami5']}, "
        f"{report['elapsed_s']:.1f}s) ==="
    )
    for protocol in ("F_dropped", "F_to_V"):
        print(f"\n[{protocol}]")
        hdr = f"{'Model':<22} {'Beats':>7} {'Acc':>6} {'F1-N':>6} {'F1-S':>6} {'F1-V':>6} {'V-Prec':>7} {'N->V':>6} {'MacroF1':>8}"
        print(hdr)
        print("-" * len(hdr))
        if protocol == "F_dropped":
            ref = report["farag_2023_ref"]
            print(
                f"{'Farag (2023) MF-6*':<22} {'175907':>7} {ref['accuracy']:>6.4f} {'-':>6} "
                f"{ref['sveb_f1']:>6.3f} {'-':>6} {'-':>7} {'-':>6} {ref['macro_f1']:>8.4f}"
            )
        for name, proto_map in report["metrics"].items():
            m = proto_map[protocol]
            pc = m["per_class"]
            print(
                f"{name:<22} {m['n_beats']:>7d} {m['accuracy']:>6.4f} "
                f"{pc['N']['f1']:>6.3f} {pc['S']['f1']:>6.3f} {pc['V']['f1']:>6.3f} "
                f"{pc['V']['precision']:>7.3f} {m['n_to_v_fp']:>6d} {m['macro_f1']:>8.4f}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot cross-database evaluation on St Petersburg INCART (incartdb)."
    )
    parser.add_argument("--data-dir", default="data/external/incartdb")
    parser.add_argument("--teacher-dir", default="src/saved_models/wave_seq_transformer")
    parser.add_argument("--med-dir", default="src/saved_models/wave_seq_trf_med_onnx")
    parser.add_argument("--tiny-dir", default="src/saved_models/wave_seq_trf_tiny_onnx")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--teacher-stride", type=int, default=1)
    parser.add_argument("--student-stride", type=int, default=15)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--report-path", default="src/saved_models/metrics/incart_cross_db.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    data_dir = Path(args.data_dir)

    if args.download_only:
        download_incart(data_dir, max_workers=args.max_workers)
        return {}

    if args.no_download:
        record_paths = list_local_incart_records(data_dir)
        dl_meta: dict[str, Any] = {"mode": "local", "valid_with_atr": len(record_paths)}
    else:
        record_paths, dl_meta = download_incart(data_dir, max_workers=args.max_workers)

    if not record_paths:
        raise FileNotFoundError(f"No complete INCART WFDB records found in '{data_dir}'.")

    device = resolve_device(
        args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    print(f"Loading models on device={device}...")
    models: dict[str, Any] = {
        "teacher": load_pt_ensemble(Path(args.teacher_dir), device),
        "trf_med": OnnxWaveSeqRunner(args.med_dir, intra_op_threads=1),
        "trf_tiny": OnnxWaveSeqRunner(args.tiny_dir, intra_op_threads=1),
    }

    report = evaluate_incart_records(
        record_paths,
        models,
        device,
        teacher_stride=args.teacher_stride,
        student_stride=args.student_stride,
    )
    report["download"] = dl_meta

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    _print_summary(report)
    print(f"\nSaved report to {report_path}")
    return report


if __name__ == "__main__":
    main()
