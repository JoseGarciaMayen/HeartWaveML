from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.cv import (
    build_record_window_indices,
    load_ds2_dataset,
    load_ds2_wave_dataset,
)
from src.data.splitter import DS1_RECORDS, DS2_RECORDS
from src.models.datasets import EcgWindowDataset, WaveSeqBatchLoader, make_dataloader
from src.models.engine import (
    apply_saved_scaler,
    load_checkpoint,
    predict_logits,
    resolve_device,
)
from src.models.factory import build_model

CLASS_NAMES: tuple[str, str, str] = ("N", "S", "V")


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _validate_fold_metadata(
    ckpt_paths: list[Path],
) -> tuple[str, str, str, int, list[str], list[dict | None]]:
    signature: tuple[str, str, str, int, tuple[str, ...]] | None = None
    payloads: list[dict | None] = []
    for path in ckpt_paths:
        payload = load_checkpoint(path, device="cpu")
        extra = payload.get("extra", {})
        train_recs = set(str(r) for r in extra.get("train_records", ()))
        val_recs = set(str(r) for r in extra.get("val_records", ()))
        leaked = (train_recs | val_recs) & DS2_RECORDS
        if leaked:
            raise ValueError(
                f"DS2 leakage detected in checkpoint {path}: records {sorted(leaked)}."
            )

        model_type = str(payload["model_type"])
        feature_mode = str(extra["feature_mode"])
        wave_mode = str(extra.get("wave_mode", "raw"))
        window = int(extra["window"])
        feature_cols = [str(c) for c in extra["feature_cols"]]
        cur_sig = (model_type, feature_mode, wave_mode, window, tuple(feature_cols))
        if signature is None:
            signature = cur_sig
        elif cur_sig != signature:
            raise ValueError(
                f"Inconsistent fold metadata in {path}: expected {signature[:4]}, "
                f"got {cur_sig[:4]}."
            )
        payloads.append(payload)

    assert signature is not None
    return signature[0], signature[1], signature[2], signature[3], list(signature[4]), payloads


def predict_fold_ensemble_ds2(
    model_dir: str | Path,
    *,
    interim_path: str | Path | None = None,
    batch_size: int = 256,
    device: str | None = None,
    use_amp: bool = True,
    cached_datasets: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Predict DS2 logits by averaging all fold checkpoints saved under model_dir/folds."""
    root = Path(model_dir)
    ckpt_paths = sorted((root / "folds").glob("fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No fold checkpoints found under {root / 'folds'}.")

    model_type, feature_mode, wave_mode, window, expected_cols, payloads = _validate_fold_metadata(
        ckpt_paths
    )
    is_wave = model_type == "wave_seq"
    interim_key = str(interim_path) if interim_path else ""
    tab_key = ("tab", feature_mode, interim_key)
    wave_key = ("wave", wave_mode, interim_key)

    if cached_datasets is not None and tab_key in cached_datasets:
        X_tab, y, records, feat_cols = cached_datasets[tab_key]
        if is_wave:
            if wave_key in cached_datasets:
                X_wave = cached_datasets[wave_key]
            else:
                X_wave, _, _, _, _ = load_ds2_wave_dataset(
                    interim_path, feature_mode=feature_mode, wave_mode=wave_mode
                )
                cached_datasets[wave_key] = X_wave
        else:
            X_wave = None
    else:
        if is_wave:
            X_wave, X_tab, y, records, feat_cols = load_ds2_wave_dataset(
                interim_path, feature_mode=feature_mode, wave_mode=wave_mode
            )
            if cached_datasets is not None:
                cached_datasets[wave_key] = X_wave
        else:
            X_tab, y, records, feat_cols = load_ds2_dataset(interim_path, feature_mode=feature_mode)
            X_wave = None
        if cached_datasets is not None:
            cached_datasets[tab_key] = (X_tab, y, records, feat_cols)

    if list(feat_cols) != expected_cols:
        raise ValueError(
            f"Feature column mismatch for {root}: expected {len(expected_cols)} cols "
            f"matching checkpoints, got {len(feat_cols)} cols."
        )
    rec_set = set(np.asarray(records, dtype=str).tolist())
    if not rec_set.issubset(DS2_RECORDS):
        raise ValueError(f"Unexpected non-DS2 records found: {sorted(rec_set - DS2_RECORDS)}.")
    if rec_set & DS1_RECORDS:
        raise ValueError(f"DS1 records leaked into DS2 loader: {sorted(rec_set & DS1_RECORDS)}.")

    target_device = resolve_device(device)
    win_idxs = build_record_window_indices(records, window)
    center_idx = window // 2
    wave_dev: torch.Tensor | None = None
    y_dev: torch.Tensor | None = None
    win_idxs_dev: torch.Tensor | None = None
    if is_wave:
        assert X_wave is not None
        wave_dev = torch.as_tensor(X_wave, dtype=torch.float32, device=target_device)
        y_dev = torch.as_tensor(y, dtype=torch.long, device=target_device)
        win_idxs_dev = torch.as_tensor(win_idxs, dtype=torch.long, device=target_device)

    fold_logits_list: list[np.ndarray] = []
    fold_f1s: list[float] = []
    for idx, (path, payload) in enumerate(zip(ckpt_paths, payloads, strict=True)):
        assert payload is not None
        model = build_model(payload["model_type"], payload["config"])
        model.load_state_dict(payload["model_state_dict"])
        model.to(target_device)
        model.eval()
        extra = payload["extra"]
        X_scaled = apply_saved_scaler(X_tab, extra)
        payloads[idx] = None

        if is_wave:
            assert wave_dev is not None and y_dev is not None and win_idxs_dev is not None
            loader = WaveSeqBatchLoader(
                wave_dev,
                X_scaled,
                y_dev,
                win_idxs_dev,
                batch_size=int(batch_size),
                device=target_device,
                shuffle=False,
                use_seq_targets=False,
                stride=1,
            )
            logits, y_eval = predict_logits(
                model,
                loader,
                target_device,
                center_idx=center_idx,
                dual_input=True,
                use_amp=use_amp,
            )
            ds = None
        else:
            ds = EcgWindowDataset(X_scaled[win_idxs], y)
            loader = make_dataloader(
                ds,
                batch_size=max(int(batch_size), 512),
                shuffle=False,
                pin_memory=target_device.type == "cuda",
            )
            logits, y_eval = predict_logits(
                model,
                loader,
                target_device,
                center_idx=center_idx,
                dual_input=False,
                use_amp=use_amp,
            )

        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite DS2 logits produced by {path}.")
        assert np.array_equal(y_eval, y)
        fold_f1 = float(
            f1_score(
                y, np.argmax(logits, axis=1), average="macro", labels=[0, 1, 2], zero_division=0
            )
        )
        fold_logits_list.append(logits.astype(np.float32, copy=False))
        fold_f1s.append(fold_f1)

        del model, loader, ds, X_scaled
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    del wave_dev, y_dev, win_idxs_dev

    mean_logits = np.mean(fold_logits_list, axis=0).astype(np.float32)
    if not np.isfinite(mean_logits).all():
        raise ValueError(f"Non-finite averaged DS2 logits for {root}.")

    meta: dict = {
        "model_dir": str(root),
        "model_type": model_type,
        "feature_mode": feature_mode,
        "wave_mode": wave_mode,
        "window": int(window),
        "n_folds": len(ckpt_paths),
        "fold_ds2_f1_macro": fold_f1s,
    }
    summary_path = root / "cv_summary.json"
    if summary_path.exists():
        cv_summary = json.loads(summary_path.read_text())
        meta["ds1_oof_f1_macro"] = float(cv_summary["oof_metrics"]["f1_macro"])
        meta["ds1_fold_mean_f1_macro"] = float(cv_summary["fold_mean"]["f1_macro"])
        meta["ds1_fold_std_f1_macro"] = float(cv_summary["fold_std"]["f1_macro"])

    return mean_logits, np.asarray(y, dtype=np.int64), np.asarray(records, dtype=str), meta


def summarize_predictions(
    y_true: np.ndarray,
    logits: np.ndarray,
    records: np.ndarray,
) -> dict:
    """Compute aggregate metrics, confusion matrix, AP, and per-record diagnostics."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    rec_arr = np.asarray(records, dtype=str)
    probs = _softmax(np.asarray(logits, dtype=np.float32))
    y_pred = np.argmax(logits, axis=1)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1, 2])
    f1_per = f1_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    prec_per = precision_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    rec_per = recall_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)

    total = int(cm.sum())
    spec_per: list[float] = []
    for c in range(3):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        tn = total - tp - fp - fn
        spec_per.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)

    y_s = (y_arr == 1).astype(np.int64)
    y_v = (y_arr == 2).astype(np.int64)
    ap_s = float(average_precision_score(y_s, probs[:, 1])) if y_s.sum() > 0 else 0.0
    ap_v = float(average_precision_score(y_v, probs[:, 2])) if y_v.sum() > 0 else 0.0

    per_record: dict[str, dict] = {}
    for rec in sorted(set(rec_arr.tolist())):
        mask = rec_arr == rec
        yt = y_arr[mask]
        yp = y_pred[mask]
        rec_cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        true_counts = [int(rec_cm[c, :].sum()) for c in range(3)]
        pred_counts = [int(rec_cm[:, c].sum()) for c in range(3)]
        tp_counts = [int(rec_cm[c, c]) for c in range(3)]
        fp_counts = [pred_counts[c] - tp_counts[c] for c in range(3)]
        fn_counts = [true_counts[c] - tp_counts[c] for c in range(3)]
        per_record[rec] = {
            "n_beats": int(mask.sum()),
            "true": true_counts,
            "pred": pred_counts,
            "tp": tp_counts,
            "fp": fp_counts,
            "fn": fn_counts,
        }

    return {
        "n_beats": int(len(y_arr)),
        "f1_macro": float(np.mean(f1_per)),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "precision": [float(x) for x in prec_per],
        "recall": [float(x) for x in rec_per],
        "specificity": spec_per,
        "ap_S": ap_s,
        "ap_V": ap_v,
        "confusion_matrix": cm.astype(int).tolist(),
        "per_record": per_record,
    }


def _print_ds2_report(report: dict) -> None:
    primary = report.get("primary")
    print(
        f"\n=== DS2 Locked Evaluation (n={report['n_beats']}, "
        f"records={report['n_records']}, N/S/V={report['class_counts']}) ==="
    )
    for section in ("models", "ensembles"):
        items = report[section]
        if not items:
            continue
        print(f"\n[{section}]")
        for name, entry in items.items():
            tag = " [PRIMARY]" if name == primary else ""
            ds1_val = entry.get("meta", {}).get("ds1_oof_f1_macro")
            ds1_str = f"DS1={ds1_val:.4f} | " if ds1_val is not None else ""
            print(
                f"  {name + tag:30s} | {ds1_str}"
                f"DS2={entry['f1_macro']:.4f} "
                f"({entry['f1_N']:.3f}/{entry['f1_S']:.3f}/{entry['f1_V']:.3f}) | "
                f"S P/R={entry['precision'][1]:.3f}/{entry['recall'][1]:.3f} | "
                f"V P/R={entry['precision'][2]:.3f}/{entry['recall'][2]:.3f} | "
                f"AP={entry['ap_S']:.3f}/{entry['ap_V']:.3f}"
            )

    focus_entry = None
    if primary:
        focus_entry = report["ensembles"].get(primary) or report["models"].get(primary)
    if focus_entry is not None:
        print(f"\n[per-record S/V breakdown for {primary}]")
        ordered = sorted(
            focus_entry["per_record"].items(),
            key=lambda item: (-(item[1]["true"][1] + item[1]["true"][2]), item[0]),
        )
        for rec, rd in ordered:
            print(
                f"  {rec}: S={rd['tp'][1]}/{rd['true'][1]}(FP={rd['fp'][1]}) | "
                f"V={rd['tp'][2]}/{rd['true'][2]}(FP={rd['fp'][2]})"
            )


def evaluate_milestones_ds2(
    model_dirs: dict[str, str | Path],
    ensembles: dict[str, list[str]],
    *,
    primary_name: str | None = None,
    interim_path: str | Path | None = None,
    save_dir: str | Path | None = None,
    device: str | None = None,
    batch_size: int = 256,
    use_amp: bool = True,
    verbose: bool = True,
) -> dict:
    """Evaluate pre-registered DS1 fold-ensemble models and logit ensembles on DS2."""
    if not model_dirs:
        raise ValueError("model_dirs must not be empty.")
    for ens_name, members in ensembles.items():
        if not members:
            raise ValueError(f"Ensemble '{ens_name}' must list at least one model.")
        missing = [m for m in members if m not in model_dirs]
        if missing:
            raise ValueError(f"Ensemble '{ens_name}' references unknown models: {missing}.")

    cached_datasets: dict = {}
    logits_by_name: dict[str, np.ndarray] = {}
    models_report: dict[str, dict] = {}
    ref_y: np.ndarray | None = None
    ref_records: np.ndarray | None = None

    for name, mdir in model_dirs.items():
        logits, y, records, meta = predict_fold_ensemble_ds2(
            mdir,
            interim_path=interim_path,
            batch_size=batch_size,
            device=device,
            use_amp=use_amp,
            cached_datasets=cached_datasets,
        )
        if ref_y is None:
            ref_y, ref_records = y, records
        else:
            assert np.array_equal(ref_y, y)
            assert np.array_equal(ref_records, records)
        logits_by_name[name] = logits
        summary = summarize_predictions(y, logits, records)
        summary["meta"] = meta
        models_report[name] = summary

    assert ref_y is not None and ref_records is not None
    ensembles_report: dict[str, dict] = {}
    for ens_name, members in ensembles.items():
        ens_logits = np.mean([logits_by_name[m] for m in members], axis=0).astype(np.float32)
        if not np.isfinite(ens_logits).all():
            raise ValueError(f"Non-finite ensemble logits for '{ens_name}'.")
        logits_by_name[ens_name] = ens_logits
        summary = summarize_predictions(ref_y, ens_logits, ref_records)
        summary["members"] = list(members)
        ensembles_report[ens_name] = summary

    class_counts = np.bincount(ref_y, minlength=3).astype(int).tolist()
    report = {
        "primary": primary_name,
        "n_beats": int(len(ref_y)),
        "n_records": int(len(set(ref_records.tolist()))),
        "class_counts": class_counts,
        "models": models_report,
        "ensembles": ensembles_report,
    }

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ds2_report.json").write_text(json.dumps(report, indent=2) + "\n")
        save_arrays: dict[str, np.ndarray] = {
            "y_true": ref_y,
            "records": ref_records,
        }
        save_arrays.update(logits_by_name)
        np.savez_compressed(out_dir / "ds2_logits.npz", **save_arrays)

    if verbose:
        _print_ds2_report(report)

    return report


def _parse_kv_pairs(raw_items: list[str], flag: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE for {flag}, got '{item}'.")
        key, val = item.split("=", 1)
        key, val = key.strip(), val.strip()
        if not key or not val:
            raise ValueError(f"Expected non-empty NAME=VALUE for {flag}, got '{item}'.")
        parsed[key] = val
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DS1 fold-ensemble checkpoints once on locked DS2."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model specification NAME=DIR containing folds/fold_*.pt.",
    )
    parser.add_argument(
        "--ensemble",
        action="append",
        default=[],
        help="Ensemble specification NAME=m1,m2,... (equal-weight logit mean).",
    )
    parser.add_argument("--primary", default=None)
    parser.add_argument("--interim-path", default=None)
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    model_dirs = _parse_kv_pairs(args.model, "--model")
    raw_ensembles = _parse_kv_pairs(args.ensemble, "--ensemble")
    ensembles = {
        name: [m.strip() for m in spec.split(",") if m.strip()]
        for name, spec in raw_ensembles.items()
    }
    return evaluate_milestones_ds2(
        model_dirs,
        ensembles,
        primary_name=args.primary,
        interim_path=args.interim_path,
        save_dir=args.save_dir,
        device=args.device,
        batch_size=args.batch_size,
        use_amp=not args.no_amp,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
