import functools
import json
import os
import threading
from pathlib import Path

import numpy as np

from src.config import SEQUENCES, SERVING, WAVE_SEQ
from src.onnx_runner import OnnxWaveSeqRunner
from src.preprocessing import preprocess_record, preprocess_wave_record

DEFAULT_MODEL_PATH = str(
    os.getenv("HEARTWAVEML_MODEL_PATH")
    or SERVING.get("model_path", "src/saved_models/wave_seq_trf_med_onnx")
)
DEFAULT_ONNX_STRIDE = int(SERVING.get("onnx_stride", 15))
DEFAULT_ONNX_THREADS = int(SERVING.get("onnx_threads", 1))
CENTER_IDX = SEQUENCES.get("window", 45) // 2
SUPPORTED_MODEL_TYPES = frozenset(
    {"wave_seq_onnx", "wave_seq_ensemble", "wave_seq", "transformer", "seq2seq", "tcn"}
)
_MODEL_CACHE_LOCK = threading.Lock()


def _load_model(model_path: str):
    from src.evaluate import _load_model as _evaluate_load_model

    return _evaluate_load_model(model_path)


def predict_array(model, X, *, model_type: str, batch_size: int = 512, device=None):
    from src.models.factory import predict_array as _factory_predict_array

    return _factory_predict_array(
        model, X, model_type=model_type, batch_size=batch_size, device=device
    )


def _is_onnx_model_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "metadata.json").is_file():
        return False
    has_two_stage = (path / "encoder.onnx").is_file() and (path / "temporal.onnx").is_file()
    has_single_stage = (path / "model.onnx").is_file()
    return has_two_stage or has_single_stage


def _load_onnx_model(model_dir: Path) -> tuple[OnnxWaveSeqRunner, dict]:
    runner = OnnxWaveSeqRunner(model_dir, intra_op_threads=DEFAULT_ONNX_THREADS)
    return runner, {**runner.meta, "model_type": "wave_seq_onnx"}


def _load_fold_ensemble(model_dir: Path) -> tuple[list[tuple[object, dict]], dict]:
    folds_dir = model_dir / "folds"
    ckpt_paths = sorted(folds_dir.glob("fold_*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No fold checkpoints found under {folds_dir}.")

    loaded_folds: list[tuple[object, dict]] = []
    signature: tuple[str, str, int, tuple[str, ...]] | None = None
    for path in ckpt_paths:
        loaded_model, payload = _load_model(str(path))
        if payload.get("model_type") != "wave_seq":
            raise ValueError(
                f"Expected wave_seq checkpoint in {path}, got '{payload.get('model_type')}'."
            )
        extra = payload.get("extra", {})
        cur_sig = (
            str(extra["feature_mode"]),
            str(extra.get("wave_mode", "raw")),
            int(extra["window"]),
            tuple(str(c) for c in extra["feature_cols"]),
        )
        if signature is None:
            signature = cur_sig
        elif cur_sig != signature:
            raise ValueError(
                f"Inconsistent fold metadata in {path}: expected {signature[:3]}, "
                f"got {cur_sig[:3]}."
            )
        loaded_folds.append((loaded_model, payload))

    assert signature is not None
    meta = {
        "model_type": "wave_seq_ensemble",
        "feature_mode": signature[0],
        "wave_mode": signature[1],
        "window": signature[2],
        "feature_cols": list(signature[3]),
    }
    return loaded_folds, meta


@functools.lru_cache(maxsize=4)
def _cached_model(model_path: str):
    path = Path(model_path)
    if _is_onnx_model_dir(path):
        return _load_onnx_model(path)
    if path.is_dir() or (not path.suffix and not path.exists()):
        return _load_fold_ensemble(path)
    return _load_model(model_path)


def _get_cached_model(model_path: str):
    norm_path = os.path.normpath(str(model_path))
    with _MODEL_CACHE_LOCK:
        return _cached_model(norm_path)


def model_artifacts_available(model_path: str = DEFAULT_MODEL_PATH) -> bool:
    path = Path(model_path)
    if path.is_dir():
        return _is_onnx_model_dir(path) or any((path / "folds").glob("fold_*.pt"))
    return path.is_file()


def _read_ensemble_meta(model_dir: Path) -> dict:
    summary_path = model_dir / "cv_summary.json"
    if not summary_path.is_file():
        return {}
    try:
        data = json.loads(summary_path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def describe_model(model_path: str = DEFAULT_MODEL_PATH) -> dict:
    path = Path(model_path)
    default_window = int(WAVE_SEQ.get("window", 45))
    if _is_onnx_model_dir(path):
        meta = json.loads((path / "metadata.json").read_text())
        quant = meta.get("quantization", "fp32")
        uses_mf = bool(meta.get("use_matched_filter", False))
        base_name = "WaveSeq-MF-Transformer" if uses_mf else "WaveSeq-Transformer"
        return {
            "model_type": meta.get("model_name") or f"{base_name} (ONNX {quant})",
            "runtime": "onnxruntime",
            "quantization": quant,
            "n_params": meta.get("n_params"),
            "window": int(meta.get("window", default_window)),
            "stride": int(meta.get("default_stride", DEFAULT_ONNX_STRIDE)),
        }
    if path.is_dir() and any((path / "folds").glob("fold_*.pt")):
        summary = _read_ensemble_meta(path)
        uses_mf = bool(summary.get("params", {}).get("use_matched_filter", False))
        model_type = (
            "WaveSeq-MF-Transformer (5-fold ensemble)"
            if uses_mf
            else "WaveSeq-Transformer (5-fold ensemble)"
        )
        return {
            "model_type": model_type,
            "runtime": "pytorch",
            "window": int(summary.get("window", default_window)),
        }
    if "onnx" in path.name.lower():
        return {
            "model_type": "WaveSeq-MF-Transformer-Med (distilled ONNX INT8)",
            "runtime": "onnxruntime",
            "window": default_window,
            "stride": DEFAULT_ONNX_STRIDE,
        }
    uses_mf = bool(WAVE_SEQ.get("use_matched_filter", False))
    return {
        "model_type": (
            "WaveSeq-MF-Transformer (5-fold ensemble)"
            if uses_mf
            else "WaveSeq-Transformer (5-fold ensemble)"
        ),
        "runtime": "pytorch",
        "window": default_window,
    }


def warmup_model(model_path: str = DEFAULT_MODEL_PATH) -> bool:
    if not model_artifacts_available(model_path):
        return False
    _get_cached_model(model_path)
    return True


def _predict_wave_onnx(
    beats: list[dict],
    runner: OnnxWaveSeqRunner,
    meta: dict,
) -> list[int]:
    expected_cols = [str(c) for c in meta.get("feature_cols", ())]
    x_wave, x_tab, feat_cols = preprocess_wave_record(
        beats, feature_mode=runner.feature_mode, wave_mode=runner.wave_mode
    )
    if expected_cols and list(feat_cols) != expected_cols:
        raise ValueError(
            f"Feature column mismatch: expected {len(expected_cols)} cols, got {len(feat_cols)}."
        )
    stride = int(meta.get("default_stride", DEFAULT_ONNX_STRIDE))
    logits, _ = runner.predict_arrays(x_wave, x_tab, stride=stride)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite prediction logits.")
    return np.argmax(logits, axis=1).astype(int).tolist()


def _predict_wave_folds(
    beats: list[dict],
    loaded_folds: list[tuple[object, dict]],
    meta: dict,
    *,
    batch_size: int = 256,
) -> list[int]:
    import torch

    from src.data.cv import build_record_window_indices
    from src.models.engine import apply_saved_scaler

    feature_mode = str(meta["feature_mode"])
    wave_mode = str(meta.get("wave_mode", "raw"))
    window = int(meta["window"])
    expected_cols = [str(c) for c in meta.get("feature_cols", ())]

    x_wave, x_tab, feat_cols = preprocess_wave_record(
        beats, feature_mode=feature_mode, wave_mode=wave_mode
    )
    if expected_cols and list(feat_cols) != expected_cols:
        raise ValueError(
            f"Feature column mismatch: expected {len(expected_cols)} cols, got {len(feat_cols)}."
        )

    n_beats = len(beats)
    records = np.full(n_beats, "record", dtype=str)
    win_idxs = build_record_window_indices(records, window)
    center_idx = window // 2
    wave_t = torch.from_numpy(x_wave)
    win_idx_t = torch.from_numpy(win_idxs)

    fold_logits_list: list[np.ndarray] = []
    beat_chunk = 2048
    for model_obj, payload in loaded_folds:
        x_scaled = apply_saved_scaler(x_tab, payload["extra"])
        tab_t = torch.from_numpy(x_scaled)
        target_device = next(model_obj.parameters()).device
        model_obj.eval()

        with torch.inference_mode():
            emb_chunks: list[torch.Tensor] = []
            for start in range(0, n_beats, beat_chunk):
                end = min(start + beat_chunk, n_beats)
                xw = wave_t[start:end].to(target_device, non_blocking=True)
                xt = tab_t[start:end].to(target_device, non_blocking=True)
                emb_chunks.append(model_obj.encode_beats(xw, xt))
            beat_embs = torch.cat(emb_chunks, dim=0)

            logits_chunks: list[np.ndarray] = []
            for start in range(0, n_beats, batch_size):
                end = min(start + batch_size, n_beats)
                w_idx = win_idx_t[start:end].to(target_device, non_blocking=True)
                seq_logits = model_obj.forward_temporal(beat_embs[w_idx])
                logits_chunks.append(seq_logits[:, center_idx, :].detach().float().cpu().numpy())
        fold_logits_list.append(np.concatenate(logits_chunks, axis=0))

    mean_logits = np.mean(fold_logits_list, axis=0)
    if not np.isfinite(mean_logits).all():
        raise ValueError("Non-finite prediction logits.")
    return np.argmax(mean_logits, axis=1).astype(int).tolist()


def predict_record(beats: list[dict], model: str = DEFAULT_MODEL_PATH) -> list[int]:
    """Classifies every beat of an ordered ECG recording."""
    if len(beats) == 0:
        raise ValueError("beats must not be empty")

    loaded_entry = _get_cached_model(model)
    if not (isinstance(loaded_entry, tuple) and len(loaded_entry) == 2):
        raise ValueError(f"Unsupported model artifact for prediction: {model}")
    loaded, payload = loaded_entry
    model_type = payload.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type '{model_type}' for predict_record. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_MODEL_TYPES))}."
        )
    if model_type == "wave_seq_onnx":
        return _predict_wave_onnx(beats, loaded, payload)
    if model_type == "wave_seq_ensemble":
        return _predict_wave_folds(beats, loaded, payload)
    if model_type == "wave_seq":
        return _predict_wave_folds(beats, [(loaded, payload)], payload.get("extra", {}))

    X = preprocess_record(beats)
    logits = predict_array(loaded, X, model_type=model_type, batch_size=512)
    y_pred = np.argmax(logits[:, CENTER_IDX, :], axis=1)
    return y_pred.astype(int).tolist()
