from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.cnn_mlp import CNNMLP
from src.models.engine import load_checkpoint, resolve_device
from src.models.seq2seq import Seq2SeqBiLSTM
from src.models.tcn import TCN
from src.models.transformer import ECGTransformer
from src.models.wave_seq import WaveSeqNet

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "tcn": TCN,
    "transformer": ECGTransformer,
    "seq2seq": Seq2SeqBiLSTM,
    "cnn_mlp": CNNMLP,
    "wave_seq": WaveSeqNet,
}


def build_model(model_type: str, config: dict) -> nn.Module:
    if model_type not in MODEL_REGISTRY:
        expected = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model_type '{model_type}'. Expected one of: {expected}.")
    cls = MODEL_REGISTRY[model_type]
    return cls(**dict(config))


def load_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict]:
    target_device = resolve_device(device)
    payload = load_checkpoint(checkpoint_path, device="cpu")
    model = build_model(payload["model_type"], payload["config"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, payload


def predict_array(
    model: nn.Module,
    X,
    *,
    model_type: str,
    batch_size: int = 512,
    device: str | torch.device | None = None,
) -> np.ndarray:
    if device is not None:
        target_device = resolve_device(device)
        if next(model.parameters()).device != target_device:
            model.to(target_device)
    else:
        target_device = next(model.parameters()).device
    model.eval()
    chunks: list[np.ndarray] = []

    with torch.inference_mode():
        if model_type == "cnn_mlp":
            if isinstance(X, (list, tuple)) and len(X) == 2:
                x_sig, x_tab = X
            else:
                arr = np.asarray(X, dtype=np.float32)
                x_sig, x_tab = arr[:, :187], arr[:, 187:]

            sig_arr = np.asarray(x_sig, dtype=np.float32)
            if sig_arr.ndim == 3 and sig_arr.shape[2] == 1 and sig_arr.shape[1] != 1:
                sig_arr = np.transpose(sig_arr, (0, 2, 1))
            elif sig_arr.ndim == 2:
                sig_arr = sig_arr[:, None, :]
            tab_arr = np.asarray(x_tab, dtype=np.float32)

            for start in range(0, len(sig_arr), batch_size):
                sig_t = torch.from_numpy(sig_arr[start : start + batch_size]).to(target_device)
                tab_t = torch.from_numpy(tab_arr[start : start + batch_size]).to(target_device)
                chunks.append(model(sig_t, tab_t).detach().cpu().numpy())
        elif model_type == "wave_seq":
            if not (isinstance(X, (list, tuple)) and len(X) == 2):
                raise ValueError("wave_seq expects X as a (x_wave, x_tab) tuple.")
            wave_arr = np.asarray(X[0], dtype=np.float32)
            tab_arr = np.asarray(X[1], dtype=np.float32)
            for start in range(0, len(wave_arr), batch_size):
                wave_t = torch.from_numpy(wave_arr[start : start + batch_size]).to(target_device)
                tab_t = torch.from_numpy(tab_arr[start : start + batch_size]).to(target_device)
                chunks.append(model(wave_t, tab_t).detach().cpu().numpy())
        else:
            seq_arr = np.asarray(X, dtype=np.float32)
            for start in range(0, len(seq_arr), batch_size):
                seq_t = torch.from_numpy(seq_arr[start : start + batch_size]).to(target_device)
                chunks.append(model(seq_t).detach().cpu().numpy())

    return np.concatenate(chunks, axis=0)
