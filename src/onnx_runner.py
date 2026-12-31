from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.preprocessing import preprocess_wave_record

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


def build_strided_tile_plan(
    n_beats: int,
    window: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute edge-clamped window indices covering [0, n_beats) with non-overlapping tiles.

    Returns (win_idxs, starts, s_left) where win_idxs has shape (n_tiles, window).
    For tile i covering [starts[i], min(starts[i] + stride, n_beats)), its logits sit at
    positions [half - s_left : half - s_left + tile_len] inside seq_out[i].
    """
    if n_beats < 1:
        raise ValueError(f"n_beats must be >= 1, got {n_beats}.")
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}.")
    eff_stride = max(1, min(int(stride), int(window)))
    half = window // 2
    s_left = eff_stride // 2
    starts = np.arange(0, n_beats, eff_stride, dtype=np.int64)
    offsets = np.arange(-half, half + 1, dtype=np.int64)[None, :]
    centers = (starts + s_left)[:, None]
    win_idxs = np.clip(centers + offsets, 0, n_beats - 1)
    return win_idxs, starts, s_left


class OnnxWaveSeqRunner:
    """CPU ONNX Runtime runner for exported transformer (2-stage) or TCN (1-pass) models."""

    def __init__(self, model_dir: str | Path, *, intra_op_threads: int = 0) -> None:
        if ort is None:
            raise ImportError("onnxruntime is required to run OnnxWaveSeqRunner.")
        self.model_dir = Path(model_dir)
        self.meta = json.loads((self.model_dir / "metadata.json").read_text())
        self.temporal_type = str(self.meta["temporal_type"])
        self.window = int(self.meta["window"])
        self.feature_mode = str(self.meta["feature_mode"])
        self.wave_mode = str(self.meta["wave_mode"])

        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = int(intra_op_threads)
            opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.temporal_type == "transformer":
            self.enc_sess = ort.InferenceSession(
                str(self.model_dir / "encoder.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            self.temp_sess = ort.InferenceSession(
                str(self.model_dir / "temporal.onnx"), opts, providers=["CPUExecutionProvider"]
            )
            self.model_sess = None
        elif self.temporal_type == "tcn":
            self.enc_sess = None
            self.temp_sess = None
            self.model_sess = ort.InferenceSession(
                str(self.model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"Unsupported temporal_type '{self.temporal_type}'.")

    def predict_arrays(
        self,
        x_wave: np.ndarray,
        x_tab: np.ndarray,
        *,
        stride: int = 1,
        batch_size: int = 256,
        beat_chunk: int = 2048,
    ) -> tuple[np.ndarray, dict[str, float]]:
        xw = np.asarray(x_wave, dtype=np.float32)
        xt = np.asarray(x_tab, dtype=np.float32)
        n = len(xw)
        if n == 0:
            raise ValueError("Input arrays must not be empty.")

        if self.temporal_type == "tcn":
            assert self.model_sess is not None
            t0 = time.perf_counter()
            logits = self.model_sess.run(None, {"x_wave": xw, "x_tab": xt})[0]
            t1 = time.perf_counter()
            return logits.astype(np.float32, copy=False), {
                "encode_ms": 0.0,
                "temporal_ms": 0.0,
                "neural_ms": (t1 - t0) * 1000.0,
            }

        assert self.enc_sess is not None and self.temp_sess is not None
        t0 = time.perf_counter()
        emb_chunks: list[np.ndarray] = []
        for s in range(0, n, beat_chunk):
            e = min(s + beat_chunk, n)
            emb_chunks.append(self.enc_sess.run(None, {"x_wave": xw[s:e], "x_tab": xt[s:e]})[0])
        emb = np.concatenate(emb_chunks, axis=0)
        t1 = time.perf_counter()

        win_idxs, starts, s_left = build_strided_tile_plan(n, self.window, stride)
        eff_stride = max(1, min(int(stride), self.window))
        half = self.window // 2
        logits = np.empty((n, 3), dtype=np.float32)
        for s in range(0, len(win_idxs), batch_size):
            e = min(s + batch_size, len(win_idxs))
            seq_out = self.temp_sess.run(None, {"h": emb[win_idxs[s:e]]})[0]
            if eff_stride == 1:
                logits[s:e] = seq_out[:, half, :]
            else:
                for local_i in range(e - s):
                    st = int(starts[s + local_i])
                    en = min(st + eff_stride, n)
                    tlen = en - st
                    logits[st:en] = seq_out[local_i, half - s_left : half - s_left + tlen]
        t2 = time.perf_counter()
        return logits, {
            "encode_ms": (t1 - t0) * 1000.0,
            "temporal_ms": (t2 - t1) * 1000.0,
            "neural_ms": (t2 - t0) * 1000.0,
        }

    def predict_record(
        self,
        beats: list[dict],
        *,
        stride: int = 1,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, dict[str, float]]:
        t0 = time.perf_counter()
        xw, xt, _ = preprocess_wave_record(
            beats, feature_mode=self.feature_mode, wave_mode=self.wave_mode
        )
        t1 = time.perf_counter()
        logits, neural_t = self.predict_arrays(xw, xt, stride=stride, batch_size=batch_size)
        prep_ms = (t1 - t0) * 1000.0
        timings = {
            "preprocess_ms": prep_ms,
            **neural_t,
            "total_ms": prep_ms + neural_t["neural_ms"],
        }
        return logits, timings
