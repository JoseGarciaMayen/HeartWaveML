import os

import numpy as np
import pytest

from src.config import SEQUENCES

MODEL = "src/saved_models/modelTransformer.pt"
SCALER = "src/saved_models/scaler_seq.joblib"
WAVE_SEQ_DIR = "src/saved_models/wave_seq_transformer"
ONNX_MED_DIR = "src/saved_models/wave_seq_trf_med_onnx"
ONNX_TINY_DIR = "src/saved_models/wave_seq_trf_tiny_onnx"
WINDOW = SEQUENCES.get("window", 45)

pytestmark = pytest.mark.integration

models_present = all(os.path.exists(p) for p in (MODEL, SCALER))
needs_models = pytest.mark.skipif(
    not models_present, reason="model files not pulled (run `dvc pull`)"
)
wave_seq_present = os.path.exists(os.path.join(WAVE_SEQ_DIR, "folds", "fold_0.pt"))
needs_wave_seq = pytest.mark.skipif(
    not wave_seq_present, reason="wave_seq_transformer folds not pulled (run `dvc pull`)"
)
onnx_med_present = all(
    os.path.exists(os.path.join(ONNX_MED_DIR, f))
    for f in ("metadata.json", "encoder.onnx", "temporal.onnx")
)
needs_onnx_med = pytest.mark.skipif(
    not onnx_med_present, reason="wave_seq_trf_med_onnx not pulled (run `dvc pull`)"
)
onnx_tiny_present = all(
    os.path.exists(os.path.join(ONNX_TINY_DIR, f))
    for f in ("metadata.json", "encoder.onnx", "temporal.onnx")
)
needs_onnx_tiny = pytest.mark.skipif(
    not onnx_tiny_present, reason="wave_seq_trf_tiny_onnx not pulled (run `dvc pull`)"
)


def _synthetic_recording(n=3 * WINDOW, seed=0):
    rng = np.random.default_rng(seed)
    return [
        {"signal": rng.uniform(-0.6, 0.6, 187).tolist(), "r_peak_sample": i * 300} for i in range(n)
    ]


@needs_models
def test_predict_record_returns_valid_labels():
    from src.predict import predict_record

    labels = predict_record(_synthetic_recording(), model=MODEL)
    assert len(labels) == 3 * WINDOW
    assert all(isinstance(label, int) for label in labels)
    assert all(label in {0, 1, 2} for label in labels)


@needs_wave_seq
def test_predict_record_wave_seq_ensemble_returns_valid_labels():
    from src.predict import predict_record

    labels = predict_record(_synthetic_recording(), model=WAVE_SEQ_DIR)
    assert len(labels) == 3 * WINDOW
    assert all(isinstance(label, int) for label in labels)
    assert all(label in {0, 1, 2} for label in labels)


@needs_onnx_med
def test_predict_record_default_onnx_returns_valid_labels():
    from src.predict import predict_record

    labels = predict_record(_synthetic_recording())
    assert len(labels) == 3 * WINDOW
    assert all(isinstance(label, int) for label in labels)
    assert all(label in {0, 1, 2} for label in labels)


@needs_onnx_tiny
def test_predict_record_tiny_onnx_returns_valid_labels():
    from src.predict import predict_record

    labels = predict_record(_synthetic_recording(), model=ONNX_TINY_DIR)
    assert len(labels) == 3 * WINDOW
    assert all(isinstance(label, int) for label in labels)
    assert all(label in {0, 1, 2} for label in labels)
