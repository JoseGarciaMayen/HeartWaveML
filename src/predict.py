import functools

import numpy as np

from src.config import SEQUENCES
from src.evaluate import _load_model
from src.models.factory import predict_array
from src.preprocessing import preprocess_record

CENTER_IDX = SEQUENCES.get("window", 45) // 2


@functools.lru_cache(maxsize=4)
def _cached_model(model_path: str):
    return _load_model(model_path)


def predict_record(
    beats: list[dict], model: str = "src/saved_models/modelTransformer.pt"
) -> list[int]:
    """Classifies every beat of an ordered ECG recording."""
    X = preprocess_record(beats)
    loaded_model, payload = _cached_model(model)
    logits = predict_array(loaded_model, X, model_type=payload["model_type"], batch_size=512)
    y_pred = np.argmax(logits[:, CENTER_IDX, :], axis=1)
    return y_pred.astype(int).tolist()
