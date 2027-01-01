from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.cv import DEFAULT_FULL_INTERIM_PATH, build_record_window_indices
from src.data.patient_features import (
    RR_BASE_COLS,
    _record_channel_scale,
    build_patient_feature_matrix,
    build_patient_waveforms,
    compute_record_normalized_waveforms,
    compute_record_q80_rr_features,
    compute_record_relative_features,
    compute_record_template_features,
)
from src.data.splitter import DS1_RECORDS
from src.models.datasets import WaveSeqBatchLoader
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


def _assert_ds1_only(records: set[str] | list[str] | np.ndarray, context: str) -> None:
    rec_set = {str(r) for r in records}
    outside = rec_set - DS1_RECORDS
    if outside:
        raise ValueError(f"Non-DS1 records detected in {context}: {sorted(outside)}.")


def load_ds1_raw_arrays(
    interim_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load raw DS1 waveforms, base features, labels, and record IDs (strictly DS1 only)."""
    df = pd.read_csv(interim_path or DEFAULT_FULL_INTERIM_PATH)
    df = df[df["class"] != 4].reset_index(drop=True)
    df["class"] = df["class"].replace({3: 2})
    df["record"] = df["record"].astype(str)
    df = df[df["record"].isin(DS1_RECORDS)].reset_index(drop=True)

    sample_cols = sorted(
        [c for c in df.columns if c.startswith("sample_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if not sample_cols:
        raise ValueError("Expected sample_* waveform columns for DS1 stress evaluation.")

    meta_cols = set(sample_cols) | {"class", "record", "beat_center"}
    base_cols = [c for c in df.columns if c not in meta_cols]
    waveforms = df[sample_cols].to_numpy(dtype=np.float32)
    X_base = df[base_cols].to_numpy(dtype=np.float32)
    y = df["class"].to_numpy(dtype=np.int64)
    records = df["record"].to_numpy(dtype=str)
    _assert_ds1_only(records, "raw DS1 loader")
    return X_base, waveforms, y, records, base_cols


def build_s_ref_features_and_waveforms(
    X_base: np.ndarray,
    waveforms: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    base_cols: list[str],
    *,
    feature_mode: str,
    wave_mode: str,
    normal_wave: np.ndarray | None = None,
    normal_tab: np.ndarray | None = None,
    normal_cols: list[str] | None = None,
    target_records: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build features/waveforms with global record references replaced by the S-beat median."""
    if normal_wave is not None:
        X_wave = np.array(normal_wave, copy=True)
    else:
        X_wave = build_patient_waveforms(waveforms, records, wave_mode=wave_mode)
    if normal_tab is not None and normal_cols is not None:
        X_tab = np.array(normal_tab, copy=True)
        feat_cols = list(normal_cols)
    else:
        X_tab, feat_cols = build_patient_feature_matrix(
            X_base, waveforms, records, base_cols, feature_mode=feature_mode
        )

    x_arr = np.asarray(X_base, dtype=np.float32)
    w_arr = np.asarray(waveforms, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    rec_arr = np.asarray(records, dtype=str)
    rr_set = set(RR_BASE_COLS)
    morph_indices = [i for i, c in enumerate(base_cols) if c not in rr_set]

    for rec in pd.unique(rec_arr):
        if target_records is not None and str(rec) not in target_records:
            continue
        pos = np.flatnonzero(rec_arr == rec)
        s_local = np.flatnonzero(y_arr[pos] == 1)
        if len(s_local) == 0:
            continue

        x_rec = x_arr[pos]
        w_rec = w_arr[pos]
        w_zm = w_rec - w_rec.mean(axis=1, keepdims=True)
        s_tmpl_raw = np.median(w_zm[s_local], axis=0)

        rec_scale = _record_channel_scale(w_zm)
        w_norm = np.clip(w_zm / rec_scale, -10.0, 10.0).astype(np.float32)
        s_tmpl_norm = np.median(w_norm[s_local], axis=0)
        X_wave[pos] = compute_record_normalized_waveforms(
            w_rec, wave_mode=wave_mode, template=s_tmpl_norm
        )

        if feature_mode in {"patient_rel", "hybrid"}:
            s_center = np.median(x_rec[s_local], axis=0)
            x_rel = compute_record_relative_features(x_rec, center=s_center)
            x_tmpl = compute_record_template_features(w_rec, template=s_tmpl_raw)
            if feature_mode == "patient_rel":
                X_tab[pos] = np.concatenate([x_rel, x_tmpl], axis=1)
            else:
                X_tab[pos] = np.concatenate([x_rec, x_rel, x_tmpl], axis=1)
        elif feature_mode in {"patient_rel_q80", "patient_rel_q80_clean"}:
            use_clean = feature_mode == "patient_rel_q80_clean"
            x_morph_rec = x_rec[:, morph_indices]
            s_center = np.median(x_morph_rec[s_local], axis=0)
            x_morph_rel = compute_record_relative_features(x_morph_rec, center=s_center)
            x_tmpl = compute_record_template_features(w_rec, template=s_tmpl_raw)
            if normal_tab is not None and normal_cols is not None:
                rr_start = x_morph_rel.shape[1] + x_tmpl.shape[1]
                X_tab[pos, :rr_start] = np.concatenate([x_morph_rel, x_tmpl], axis=1)
            else:
                x_rhythm, _ = compute_record_q80_rr_features(
                    x_rec, base_cols, soft_log=use_clean, self_center_bg=use_clean
                )
                X_tab[pos] = np.concatenate([x_morph_rel, x_tmpl, x_rhythm], axis=1)

    return X_wave, X_tab, feat_cols


def build_majority_s_strips(
    X_base: np.ndarray,
    waveforms: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    *,
    min_s: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct deterministic ~70% S / ~30% N chronological strips per high-S DS1 record."""
    rec_arr = np.asarray(records, dtype=str)
    y_arr = np.asarray(y, dtype=np.int64)
    _assert_ds1_only(rec_arr, "majority-S strip builder")

    keep_parts: list[np.ndarray] = []
    for rec in sorted(set(rec_arr.tolist())):
        pos = np.flatnonzero(rec_arr == rec)
        y_rec = y_arr[pos]
        s_local = np.flatnonzero(y_rec == 1)
        if len(s_local) < min_s:
            continue
        n_local = np.flatnonzero(y_rec == 0)
        n_keep_n = max(1, int(round(len(s_local) * 3 / 7))) if len(n_local) > 0 else 0
        if n_keep_n > 0:
            dists = np.min(np.abs(n_local[:, None] - s_local[None, :]), axis=1)
            order = np.lexsort((n_local, dists))
            chosen_n = n_local[order[: min(n_keep_n, len(n_local))]]
            sel_local = np.sort(np.concatenate([s_local, chosen_n]))
        else:
            sel_local = s_local
        keep_parts.append(pos[sel_local])

    if not keep_parts:
        raise ValueError(f"No DS1 records found with at least {min_s} S beats.")
    keep_idx = np.concatenate(keep_parts, axis=0)
    return X_base[keep_idx], waveforms[keep_idx], y_arr[keep_idx], rec_arr[keep_idx]


def _validate_ds1_fold_dir(
    model_dir: Path,
) -> tuple[list[Path], str, str, str, int, list[str], list[dict | None]]:
    ckpt_paths = sorted((model_dir / "folds").glob("fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No fold checkpoints found under {model_dir / 'folds'}.")

    signature: tuple[str, str, str, int, tuple[str, ...]] | None = None
    seen_val: set[str] = set()
    payloads: list[dict | None] = []
    for path in ckpt_paths:
        payload = load_checkpoint(path, device="cpu")
        extra = payload.get("extra", {})
        train_recs = [str(r) for r in extra.get("train_records", ())]
        val_recs = [str(r) for r in extra.get("val_records", ())]
        _assert_ds1_only(train_recs, f"{path} train_records")
        _assert_ds1_only(val_recs, f"{path} val_records")

        overlap_tr_va = set(train_recs) & set(val_recs)
        if overlap_tr_va:
            raise ValueError(
                f"Train/val overlap detected in {path}: records {sorted(overlap_tr_va)}."
            )
        overlap_val = seen_val & set(val_recs)
        if overlap_val:
            raise ValueError(
                f"Duplicate val_records across folds in {model_dir}: {sorted(overlap_val)}."
            )
        seen_val.update(val_recs)

        model_type = str(payload["model_type"])
        if model_type != "wave_seq":
            raise ValueError(
                f"stress_ds1 currently supports wave_seq checkpoints, got {model_type}."
            )
        feature_mode = str(extra["feature_mode"])
        wave_mode = str(extra.get("wave_mode", "raw"))
        window = int(extra["window"])
        feature_cols = [str(c) for c in extra["feature_cols"]]
        cur_sig = (model_type, feature_mode, wave_mode, window, tuple(feature_cols))
        if signature is None:
            signature = cur_sig
        elif cur_sig != signature:
            raise ValueError(
                f"Inconsistent fold metadata in {path}: expected {signature[:4]}, got {cur_sig[:4]}."
            )
        payloads.append(payload)

    assert signature is not None
    return (
        ckpt_paths,
        signature[0],
        signature[1],
        signature[2],
        signature[3],
        list(signature[4]),
        payloads,
    )


def _predict_oof_scenarios(
    ckpt_paths: list[Path],
    payloads: list[dict | None],
    expected_cols: list[str],
    window: int,
    scenarios: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]],
    *,
    batch_size: int = 256,
    device: str | None = None,
    use_amp: bool = True,
) -> list[np.ndarray]:
    """Run strictly out-of-fold predictions across scenarios, loading each fold once."""
    rec_arrs: list[np.ndarray] = []
    for _, _, _, recs_s, feat_cols_s in scenarios:
        if list(feat_cols_s) != expected_cols:
            raise ValueError(
                f"Feature column mismatch: expected {len(expected_cols)} cols, "
                f"got {len(feat_cols_s)}."
            )
        rec_arr = np.asarray(recs_s, dtype=str)
        _assert_ds1_only(rec_arr, "OOF prediction input")
        rec_arrs.append(rec_arr)

    target_device = resolve_device(device)
    logits_list = [np.zeros((len(sc[2]), 3), dtype=np.float32) for sc in scenarios]
    covered_list = [np.zeros(len(sc[2]), dtype=bool) for sc in scenarios]
    center_idx = window // 2

    for idx, (path, payload) in enumerate(zip(ckpt_paths, payloads, strict=True)):
        assert payload is not None
        extra = payload["extra"]
        val_recs = list({str(r) for r in extra["val_records"]})
        masks = [np.isin(rec_arr, val_recs) for rec_arr in rec_arrs]
        if not any(bool(m.any()) for m in masks):
            payloads[idx] = None
            continue

        model = build_model(payload["model_type"], payload["config"])
        model.load_state_dict(payload["model_state_dict"])
        model.to(target_device)
        model.eval()
        payloads[idx] = None

        for sc_i, ((xw_s, xt_s, y_s, _, _), rec_arr, mask) in enumerate(
            zip(scenarios, rec_arrs, masks, strict=True)
        ):
            if not mask.any():
                continue
            pos = np.flatnonzero(mask)
            x_scaled = apply_saved_scaler(xt_s[pos], extra)
            sub_recs = rec_arr[pos]
            sub_y = y_s[pos]
            win_idxs = build_record_window_indices(sub_recs, window)

            loader = WaveSeqBatchLoader(
                xw_s[pos],
                x_scaled,
                sub_y,
                win_idxs,
                batch_size=int(batch_size),
                device=target_device,
                shuffle=False,
                use_seq_targets=False,
                stride=1,
            )
            fold_logits, fold_y = predict_logits(
                model,
                loader,
                target_device,
                center_idx=center_idx,
                dual_input=True,
                use_amp=use_amp,
            )
            if not np.isfinite(fold_logits).all():
                raise ValueError(f"Non-finite logits produced by {path}.")
            assert np.array_equal(fold_y, sub_y)
            logits_list[sc_i][pos] = fold_logits.astype(np.float32, copy=False)
            covered_list[sc_i][pos] = True
            del loader

        del model
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

    for rec_arr, covered in zip(rec_arrs, covered_list, strict=True):
        if not covered.all():
            missing = sorted(set(rec_arr[~covered].tolist()))
            raise ValueError(f"Records missing from fold validation sets: {missing}.")
    return logits_list


def _predict_oof_from_arrays(
    ckpt_paths: list[Path],
    expected_cols: list[str],
    window: int,
    X_wave: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    feat_cols: list[str],
    *,
    batch_size: int = 256,
    device: str | None = None,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly out-of-fold predictions aligned to input rows. Returns (logits, covered_mask)."""
    payloads: list[dict | None] = [load_checkpoint(p, device="cpu") for p in ckpt_paths]
    [logits_out] = _predict_oof_scenarios(
        ckpt_paths,
        payloads,
        expected_cols,
        window,
        [(X_wave, X_tab, y, records, feat_cols)],
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
    )
    return logits_out, np.ones(len(y), dtype=bool)


def summarize_scenario(
    y_true: np.ndarray,
    logits: np.ndarray,
    records: np.ndarray,
    *,
    majority_s: bool = False,
) -> dict:
    y_arr = np.asarray(y_true, dtype=np.int64)
    rec_arr = np.asarray(records, dtype=str)
    probs = _softmax(np.asarray(logits, dtype=np.float32))
    y_pred = np.argmax(logits, axis=1)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1, 2])
    f1_per = f1_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    prec_per = precision_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    rec_per = recall_score(y_arr, y_pred, average=None, labels=[0, 1, 2], zero_division=0)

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
        s_true = int((yt == 1).sum())
        s_tp = int(rec_cm[1, 1])
        s_fp = int(rec_cm[:, 1].sum() - s_tp)
        v_true = int((yt == 2).sum())
        v_tp = int(rec_cm[2, 2])
        v_fp = int(rec_cm[:, 2].sum() - v_tp)
        per_record[rec] = {
            "n_beats": int(mask.sum()),
            "S_tp": s_tp,
            "S_true": s_true,
            "S_fp": s_fp,
            "S_recall": float(s_tp / s_true) if s_true > 0 else None,
            "V_tp": v_tp,
            "V_true": v_true,
            "V_fp": v_fp,
        }

    out = {
        "n_beats": int(len(y_arr)),
        "class_counts": [int((y_arr == c).sum()) for c in range(3)],
        "f1_macro": float(
            f1_score(y_arr, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
        ),
        "f1_N": float(f1_per[0]),
        "f1_S": float(f1_per[1]),
        "f1_V": float(f1_per[2]),
        "S_precision": float(prec_per[1]),
        "S_recall": float(rec_per[1]),
        "V_precision": float(prec_per[2]),
        "V_recall": float(rec_per[2]),
        "AP_S": ap_s,
        "AP_V": ap_v,
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "confusion_matrix": cm.tolist(),
        "per_record": per_record,
    }
    if majority_s:
        out["f1_NS"] = float((f1_per[0] + f1_per[1]) / 2.0)
        out["V_FP"] = int(cm[:, 2].sum() - cm[2, 2])
    return out


# 50% full 3-class DS1 OOF (51k beats), 30% realistic 3-class s_ref stress (17k beats),
# 20% synthetic majority-S collapse guardrail (1.3k N/S-only beats, zero V beats).
DS1_COMBO_WEIGHTS: tuple[float, float, float] = (0.50, 0.30, 0.20)


def compute_ds1_combo(norm_f1: float, sref_f1: float, maj_ns: float) -> float:
    w_norm, w_sref, w_maj = DS1_COMBO_WEIGHTS
    return float(w_norm * norm_f1 + w_sref * sref_f1 + w_maj * maj_ns)


def _parse_kv_specs(items: list[str], label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected {label} format 'name=value', got '{item}'.")
        name, val = item.split("=", 1)
        name = name.strip()
        val = val.strip()
        if not name or not val:
            raise ValueError(f"Invalid {label} specification '{item}'.")
        if name in parsed:
            raise ValueError(f"Duplicate {label} name '{name}'.")
        parsed[name] = val
    return parsed


def evaluate_stress_ds1(
    model_specs: dict[str, str | Path],
    ensembles: dict[str, list[str]] | None = None,
    *,
    groups: dict[str, list[str]] | None = None,
    interim_path: str | Path | None = None,
    min_s: int = 10,
    batch_size: int = 256,
    device: str | None = None,
    use_amp: bool = True,
    save_path: str | Path | None = None,
) -> dict:
    """Evaluate saved DS1 fold directories across normal OOF and S-stress scenarios."""
    if not model_specs:
        raise ValueError("At least one model must be provided.")

    X_base, waveforms, y, records, base_cols = load_ds1_raw_arrays(interim_path)
    high_s_recs = sorted(
        rec for rec in set(records.tolist()) if int((y[records == rec] == 1).sum()) >= min_s
    )
    if not high_s_recs:
        raise ValueError(f"No DS1 records found with >= {min_s} S beats.")
    high_s_mask = np.isin(records, high_s_recs)

    X_b_maj, w_maj, y_maj, recs_maj = build_majority_s_strips(
        X_base, waveforms, y, records, min_s=min_s
    )

    cache_normal: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}
    cache_s_ref: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}
    cache_maj: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}

    logits_normal: dict[str, np.ndarray] = {}
    logits_s_ref: dict[str, np.ndarray] = {}
    logits_maj: dict[str, np.ndarray] = {}
    model_meta: dict[str, dict] = {}
    results: dict[str, dict] = {}

    for name, raw_dir in model_specs.items():
        model_dir = Path(raw_dir)
        ckpt_paths, model_type, feature_mode, wave_mode, window, expected_cols, payloads = (
            _validate_ds1_fold_dir(model_dir)
        )
        key = (feature_mode, wave_mode)
        if key not in cache_normal:
            nw = build_patient_waveforms(waveforms, records, wave_mode=wave_mode)
            nt, nc = build_patient_feature_matrix(
                X_base, waveforms, records, base_cols, feature_mode=feature_mode
            )
            cache_normal[key] = (nw, nt, nc)
            cache_s_ref[key] = build_s_ref_features_and_waveforms(
                X_base,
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
            cache_maj[key] = (
                build_patient_waveforms(w_maj, recs_maj, wave_mode=wave_mode),
                *build_patient_feature_matrix(
                    X_b_maj, w_maj, recs_maj, base_cols, feature_mode=feature_mode
                ),
            )

        Xw_n, Xt_n, cols_n = cache_normal[key]
        Xw_s, Xt_s, cols_s = cache_s_ref[key]
        Xw_m, Xt_m, cols_m = cache_maj[key]

        ln, ls_full, lm = _predict_oof_scenarios(
            ckpt_paths,
            payloads,
            expected_cols,
            window,
            [
                (Xw_n, Xt_n, y, records, cols_n),
                (
                    Xw_s[high_s_mask],
                    Xt_s[high_s_mask],
                    y[high_s_mask],
                    records[high_s_mask],
                    cols_s,
                ),
                (Xw_m, Xt_m, y_maj, recs_maj, cols_m),
            ],
            batch_size=batch_size,
            device=device,
            use_amp=use_amp,
        )

        logits_normal[name] = ln
        logits_s_ref[name] = ls_full
        logits_maj[name] = lm

        norm_sum = summarize_scenario(y, ln, records, majority_s=False)
        s_ref_sum = summarize_scenario(
            y[high_s_mask], ls_full, records[high_s_mask], majority_s=False
        )
        maj_sum = summarize_scenario(y_maj, lm, recs_maj, majority_s=True)

        meta: dict = {
            "model_dir": str(model_dir),
            "model_type": model_type,
            "feature_mode": feature_mode,
            "wave_mode": wave_mode,
            "window": int(window),
            "n_folds": len(ckpt_paths),
        }
        cv_summary_path = model_dir / "cv_summary.json"
        if cv_summary_path.exists():
            cv_sum = json.loads(cv_summary_path.read_text())
            ref_oof = float(cv_sum["oof_metrics"]["f1_macro"])
            meta["cv_summary_oof_f1_macro"] = ref_oof
            meta["normal_oof_delta"] = float(norm_sum["f1_macro"] - ref_oof)
        model_meta[name] = meta
        results[name] = {
            "normal_oof": norm_sum,
            "stress_s_ref": s_ref_sum,
            "stress_majority_s": maj_sum,
            "DS1_combo": compute_ds1_combo(
                norm_sum["f1_macro"], s_ref_sum["f1_macro"], maj_sum["f1_NS"]
            ),
            "norm_V_FP": int(norm_sum["confusion_matrix"][0][2]),
        }

    if ensembles:
        for ens_name, members in ensembles.items():
            if not members:
                raise ValueError(f"Ensemble '{ens_name}' must list at least one member.")
            missing = [m for m in members if m not in logits_normal]
            if missing:
                raise ValueError(f"Ensemble '{ens_name}' references unknown models: {missing}.")
            ln_e = np.mean([logits_normal[m] for m in members], axis=0).astype(np.float32)
            ls_e = np.mean([logits_s_ref[m] for m in members], axis=0).astype(np.float32)
            lm_e = np.mean([logits_maj[m] for m in members], axis=0).astype(np.float32)
            model_meta[ens_name] = {"ensemble_members": list(members)}
            norm_e = summarize_scenario(y, ln_e, records, majority_s=False)
            sref_e = summarize_scenario(
                y[high_s_mask], ls_e, records[high_s_mask], majority_s=False
            )
            maj_e = summarize_scenario(y_maj, lm_e, recs_maj, majority_s=True)
            results[ens_name] = {
                "normal_oof": norm_e,
                "stress_s_ref": sref_e,
                "stress_majority_s": maj_e,
                "DS1_combo": compute_ds1_combo(
                    norm_e["f1_macro"], sref_e["f1_macro"], maj_e["f1_NS"]
                ),
                "norm_V_FP": int(norm_e["confusion_matrix"][0][2]),
            }

    group_summaries: dict[str, dict] = {}
    if groups:
        for gname, members in groups.items():
            if not members:
                raise ValueError(f"Group '{gname}' must list at least one member.")
            missing = [m for m in members if m not in results]
            if missing:
                raise ValueError(f"Group '{gname}' references unknown models: {missing}.")
            g_rows = [results[m] for m in members]
            metric_series = {
                "norm_f1": [float(r["normal_oof"]["f1_macro"]) for r in g_rows],
                "sref_f1": [float(r["stress_s_ref"]["f1_macro"]) for r in g_rows],
                "maj_NS": [float(r["stress_majority_s"]["f1_NS"]) for r in g_rows],
                "DS1_combo": [float(r["DS1_combo"]) for r in g_rows],
                "norm_V_FP": [float(r["norm_V_FP"]) for r in g_rows],
                "maj_V_FP": [float(r["stress_majority_s"]["V_FP"]) for r in g_rows],
            }
            group_summaries[gname] = {
                "members": list(members),
                "metrics": {
                    k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=0))}
                    for k, v in metric_series.items()
                },
            }

    report = {
        "min_s": int(min_s),
        "high_s_records": high_s_recs,
        "models": model_meta,
        "results": results,
    }
    if group_summaries:
        report["groups"] = group_summaries
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _print_report(report: dict) -> None:
    print(
        f"\nDS1 OOF Stress Report (high-S records >= {report['min_s']}: {report['high_s_records']})"
    )
    header = (
        f"{'name':<16} {'norm_F1':>7} {'norm_N/S/V':>17} {'sref_F1':>7} {'sref_S_R':>8} "
        f"{'maj_NS':>7} {'maj_S_PR':>11} {'maj_AP_S':>8} {'combo':>7} {'nVFP':>5} {'V_FP':>5} {'dOOF':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, scen in report["results"].items():
        n = scen["normal_oof"]
        sr = scen["stress_s_ref"]
        m = scen["stress_majority_s"]
        meta = report["models"].get(name, {})
        d_oof = meta.get("normal_oof_delta")
        d_str = f"{d_oof:+.4f}" if d_oof is not None else "-"
        nsv = f"{n['f1_N']:.3f}/{n['f1_S']:.3f}/{n['f1_V']:.3f}"
        spr = f"{m['S_precision']:.3f}/{m['S_recall']:.3f}"
        combo = float(
            scen.get(
                "DS1_combo",
                compute_ds1_combo(n["f1_macro"], sr["f1_macro"], m["f1_NS"]),
            )
        )
        nvfp = int(scen.get("norm_V_FP", n["confusion_matrix"][0][2]))
        print(
            f"{name:<16} {n['f1_macro']:>7.4f} {nsv:>17} {sr['f1_macro']:>7.4f} "
            f"{sr['S_recall']:>8.3f} {m['f1_NS']:>7.4f} {spr:>11} {m['AP_S']:>8.3f} "
            f"{combo:>7.4f} {nvfp:>5d} {m['V_FP']:>5d} {d_str:>8}"
        )

    if report.get("groups"):
        print("\nMulti-Seed Group Summary (mean +/- std)")
        ghdr = (
            f"{'group':<16} {'n':>2} {'norm_F1':>15} {'sref_F1':>15} "
            f"{'maj_NS':>15} {'combo':>15} {'nVFP':>11} {'maj_VFP':>11}"
        )
        print(ghdr)
        print("-" * len(ghdr))
        for gname, gdata in report["groups"].items():
            gm = gdata["metrics"]
            print(
                f"{gname:<16} {len(gdata['members']):>2d} "
                f"{gm['norm_f1']['mean']:.4f}+/-{gm['norm_f1']['std']:.4f} "
                f"{gm['sref_f1']['mean']:.4f}+/-{gm['sref_f1']['std']:.4f} "
                f"{gm['maj_NS']['mean']:.4f}+/-{gm['maj_NS']['std']:.4f} "
                f"{gm['DS1_combo']['mean']:.4f}+/-{gm['DS1_combo']['std']:.4f} "
                f"{gm['norm_V_FP']['mean']:5.1f}+/-{gm['norm_V_FP']['std']:4.1f} "
                f"{gm['maj_V_FP']['mean']:5.1f}+/-{gm['maj_V_FP']['std']:4.1f}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DS1 out-of-fold checkpoints under normal and high-S stress scenarios."
    )
    parser.add_argument("--model", action="append", default=[], help="name=path_to_fold_dir")
    parser.add_argument("--ensemble", action="append", default=[], help="name=m1,m2,...")
    parser.add_argument("--group", action="append", default=[], help="name=m1,m2,...")
    parser.add_argument("--interim-path", default=None)
    parser.add_argument("--min-s", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--save-path", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    model_specs = _parse_kv_specs(args.model, "model")
    raw_ens = _parse_kv_specs(args.ensemble, "ensemble")
    ensembles = {
        name: [m.strip() for m in spec.split(",") if m.strip()] for name, spec in raw_ens.items()
    }
    raw_groups = _parse_kv_specs(args.group, "group")
    groups = {
        name: [m.strip() for m in spec.split(",") if m.strip()] for name, spec in raw_groups.items()
    }
    report = evaluate_stress_ds1(
        model_specs,
        ensembles=ensembles,
        groups=groups or None,
        interim_path=args.interim_path,
        min_s=args.min_s,
        batch_size=args.batch_size,
        device=args.device,
        use_amp=not args.no_amp,
        save_path=args.save_path,
    )
    _print_report(report)
    return report


if __name__ == "__main__":
    main()
