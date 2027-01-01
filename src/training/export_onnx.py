from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.factory import load_model
from src.onnx_runner import OnnxWaveSeqRunner as OnnxWaveSeqRunner
from src.onnx_runner import build_strided_tile_plan

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


class _ScaledEncoderWrapper(nn.Module):
    def __init__(self, model: nn.Module, mean: np.ndarray, scale: np.ndarray) -> None:
        super().__init__()
        self.model = model
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).unsqueeze(0))
        self.register_buffer(
            "inv_scale", torch.tensor(1.0 / safe_scale, dtype=torch.float32).unsqueeze(0)
        )

    def forward(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        x_scaled = (x_tab - self.mean) * self.inv_scale
        return self.model.encode_beats(x_wave, x_scaled)


class _TemporalWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.forward_temporal(h)


class _ScaledEndToEndTCNWrapper(nn.Module):
    def __init__(self, model: nn.Module, mean: np.ndarray, scale: np.ndarray, pad: int) -> None:
        super().__init__()
        self.model = model
        self.pad = int(pad)
        safe_scale = np.where(scale > 0.0, scale, 1.0)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).unsqueeze(0))
        self.register_buffer(
            "inv_scale", torch.tensor(1.0 / safe_scale, dtype=torch.float32).unsqueeze(0)
        )

    def forward(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        x_scaled = (x_tab - self.mean) * self.inv_scale
        emb = self.model.encode_beats(x_wave, x_scaled).unsqueeze(0)
        return self.model.forward_temporal_full(emb, pad=self.pad).squeeze(0)


def _export_module(
    wrapper: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int = 18,
    dynamo: bool = False,
) -> None:
    kwargs: dict = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "dynamo": dynamo,
    }
    if not dynamo:
        kwargs["dynamic_axes"] = dynamic_axes
    else:
        dim_map = {
            name: {ax: torch.export.Dim(f"{sym}") for ax, sym in ax_map.items()}
            for name, ax_map in dynamic_axes.items()
        }
        kwargs["dynamic_shapes"] = tuple(dim_map.get(name, {}) for name in input_names)
    torch.onnx.export(wrapper, dummy_inputs, str(out_path), **kwargs)


def _check_parity_transformer(
    enc_path: Path,
    temp_path: Path,
    enc_wrap: nn.Module,
    temp_wrap: nn.Module,
    n_tab: int,
    in_channels: int,
    d_model: int,
    window: int,
) -> float:
    assert ort is not None
    rng = np.random.default_rng(123)
    xw = rng.standard_normal((17, in_channels, 187), dtype=np.float32)
    xt = rng.standard_normal((17, n_tab), dtype=np.float32)
    h = rng.standard_normal((5, window, d_model), dtype=np.float32)

    with torch.inference_mode():
        pt_emb = enc_wrap(torch.from_numpy(xw), torch.from_numpy(xt)).numpy()
        pt_out = temp_wrap(torch.from_numpy(h)).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    enc_sess = ort.InferenceSession(str(enc_path), opts, providers=["CPUExecutionProvider"])
    temp_sess = ort.InferenceSession(str(temp_path), opts, providers=["CPUExecutionProvider"])
    ort_emb = enc_sess.run(None, {"x_wave": xw, "x_tab": xt})[0]
    ort_out = temp_sess.run(None, {"h": h})[0]
    diff = max(
        float(np.max(np.abs(pt_emb - ort_emb))),
        float(np.max(np.abs(pt_out - ort_out))),
    )
    return diff


def _check_parity_tcn(
    model_path: Path,
    wrap: nn.Module,
    n_tab: int,
    in_channels: int,
    window: int,
) -> float:
    assert ort is not None
    rng = np.random.default_rng(123)
    n_beats = max(window + 13, 64)
    xw = rng.standard_normal((n_beats, in_channels, 187), dtype=np.float32)
    xt = rng.standard_normal((n_beats, n_tab), dtype=np.float32)

    with torch.inference_mode():
        pt_out = wrap(torch.from_numpy(xw), torch.from_numpy(xt)).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"x_wave": xw, "x_tab": xt})[0]
    return float(np.max(np.abs(pt_out - ort_out)))


def export_wave_seq_to_onnx(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    opset_version: int = 18,
    verify_atol: float = 1e-4,
) -> dict:
    """Export a wave_seq PyTorch checkpoint with embedded StandardScaler to FP32 ONNX."""
    if ort is None:
        raise ImportError("onnxruntime is required for ONNX export verification.")

    ckpt = Path(ckpt_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    model, payload = load_model(ckpt, device="cpu")
    model.eval()
    if payload.get("model_type") != "wave_seq":
        raise ValueError(f"Expected wave_seq checkpoint, got '{payload.get('model_type')}'.")

    cfg = payload["config"]
    extra = payload["extra"]
    temporal_type = str(cfg["temporal_type"])
    n_tab = int(cfg["n_tab"])
    in_channels = int(cfg["in_channels"])
    wave_dim = int(cfg["wave_dim"])
    tab_dim = int(cfg["tab_dim"])
    d_model = wave_dim + tab_dim
    window = int(extra["window"])
    mean = np.asarray(extra["scaler_mean"], dtype=np.float32)
    scale = np.asarray(extra["scaler_scale"], dtype=np.float32)
    n_params = _count_params(model)

    last_err: Exception | None = None
    max_abs_diff = float("inf")
    used_dynamo = False
    for dynamo_flag in (False, True):
        try:
            if temporal_type == "transformer":
                enc_wrap = _ScaledEncoderWrapper(model, mean, scale).eval()
                temp_wrap = _TemporalWrapper(model).eval()
                enc_path = target_dir / "encoder.onnx"
                temp_path = target_dir / "temporal.onnx"
                _export_module(
                    enc_wrap,
                    (
                        torch.zeros(4, in_channels, 187, dtype=torch.float32),
                        torch.zeros(4, n_tab, dtype=torch.float32),
                    ),
                    enc_path,
                    input_names=["x_wave", "x_tab"],
                    output_names=["emb"],
                    dynamic_axes={
                        "x_wave": {0: "n_beats"},
                        "x_tab": {0: "n_beats"},
                        "emb": {0: "n_beats"},
                    },
                    opset_version=opset_version,
                    dynamo=dynamo_flag,
                )
                _export_module(
                    temp_wrap,
                    (torch.zeros(2, window, d_model, dtype=torch.float32),),
                    temp_path,
                    input_names=["h"],
                    output_names=["logits"],
                    dynamic_axes={
                        "h": {0: "batch"},
                        "logits": {0: "batch"},
                    },
                    opset_version=opset_version,
                    dynamo=dynamo_flag,
                )
                max_abs_diff = _check_parity_transformer(
                    enc_path, temp_path, enc_wrap, temp_wrap, n_tab, in_channels, d_model, window
                )
            elif temporal_type == "tcn":
                wrap = _ScaledEndToEndTCNWrapper(model, mean, scale, pad=window // 2).eval()
                model_path = target_dir / "model.onnx"
                _export_module(
                    wrap,
                    (
                        torch.zeros(max(window, 16), in_channels, 187, dtype=torch.float32),
                        torch.zeros(max(window, 16), n_tab, dtype=torch.float32),
                    ),
                    model_path,
                    input_names=["x_wave", "x_tab"],
                    output_names=["logits"],
                    dynamic_axes={
                        "x_wave": {0: "n_beats"},
                        "x_tab": {0: "n_beats"},
                        "logits": {0: "n_beats"},
                    },
                    opset_version=opset_version,
                    dynamo=dynamo_flag,
                )
                max_abs_diff = _check_parity_tcn(model_path, wrap, n_tab, in_channels, window)
            else:
                raise ValueError(
                    f"ONNX export supports 'transformer' and 'tcn', got '{temporal_type}'."
                )
            used_dynamo = dynamo_flag
            if max_abs_diff <= verify_atol:
                break
        except Exception as exc:  # pragma: no cover
            last_err = exc
            if dynamo_flag:
                raise

    if max_abs_diff > verify_atol:
        raise RuntimeError(
            f"ONNX FP32 parity failed for {ckpt}: max_abs_diff={max_abs_diff:.3e} > {verify_atol:.1e} "
            f"(last_err={last_err})."
        )

    files = sorted(p.name for p in target_dir.glob("*.onnx*"))
    meta = {
        "temporal_type": temporal_type,
        "window": window,
        "n_tab": n_tab,
        "in_channels": in_channels,
        "wave_dim": wave_dim,
        "tab_dim": tab_dim,
        "d_model": d_model,
        "feature_mode": str(extra["feature_mode"]),
        "wave_mode": str(extra.get("wave_mode", "raw")),
        "feature_cols": [str(c) for c in extra["feature_cols"]],
        "n_params": n_params,
        "use_matched_filter": bool(cfg.get("use_matched_filter", False)),
        "quantization": "fp32",
        "opset_version": int(opset_version),
        "dynamo": used_dynamo,
        "max_abs_diff": float(max_abs_diff),
        "ckpt_path": str(ckpt),
        "files": files,
    }
    (target_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _preprocess_for_quant(src_path: Path, tmp_path: Path) -> Path:
    from onnxruntime.quantization.shape_inference import quant_pre_process

    try:
        quant_pre_process(str(src_path), str(tmp_path), skip_symbolic_shape=False)
        return tmp_path
    except Exception:
        try:
            quant_pre_process(str(src_path), str(tmp_path), skip_symbolic_shape=True)
            return tmp_path
        except Exception:
            return src_path


class _ListCalibrationDataReader:
    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._samples = samples
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._samples):
            return None
        item = self._samples[self._idx]
        self._idx += 1
        return item

    def rewind(self) -> None:
        self._idx = 0


def _build_record_calib_samples(
    calib_records: list[tuple[np.ndarray, np.ndarray]],
    max_beats: int,
    chunk_size: int = 256,
) -> list[dict[str, np.ndarray]]:
    samples: list[dict[str, np.ndarray]] = []
    seen = 0
    for xw, xt in calib_records:
        if seen >= max_beats:
            break
        n = min(len(xw), max_beats - seen)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            samples.append(
                {
                    "x_wave": np.asarray(xw[s:e], dtype=np.float32),
                    "x_tab": np.asarray(xt[s:e], dtype=np.float32),
                }
            )
        seen += n
    return samples


def quantize_onnx_dir(
    fp32_dir: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "int8_dyn",
    calib_records: list[tuple[np.ndarray, np.ndarray]] | None = None,
    calib_max_beats: int = 2048,
) -> dict:
    """Quantize an exported FP32 ONNX directory using dynamic or static QDQ INT8."""
    if mode not in {"int8_dyn", "int8_static"}:
        raise ValueError(f"Unknown quantization mode '{mode}'.")
    if ort is None:
        raise ImportError("onnxruntime is required for ONNX quantization.")
    from onnxruntime.quantization import (
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    src_dir = Path(fp32_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_dir / "metadata.json").read_text())
    temporal_type = str(meta["temporal_type"])
    window = int(meta["window"])

    def _quant_one(
        src_onnx: Path,
        dst_onnx: Path,
        reader: _ListCalibrationDataReader | None = None,
    ) -> None:
        tmp_pre = dst_dir / f".pre_{src_onnx.name}"
        try:
            prep_path = _preprocess_for_quant(src_onnx, tmp_pre)
            if mode == "int8_dyn":
                quantize_dynamic(
                    str(prep_path),
                    str(dst_onnx),
                    op_types_to_quantize=["MatMul", "Gemm"],
                    weight_type=QuantType.QInt8,
                )
            else:
                assert reader is not None
                quantize_static(
                    str(prep_path),
                    str(dst_onnx),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                )
        finally:
            if tmp_pre.exists():
                tmp_pre.unlink()

    if temporal_type == "transformer":
        enc_src = src_dir / "encoder.onnx"
        temp_src = src_dir / "temporal.onnx"
        enc_dst = dst_dir / "encoder.onnx"
        temp_dst = dst_dir / "temporal.onnx"
        if mode == "int8_dyn":
            _quant_one(enc_src, enc_dst)
            _quant_one(temp_src, temp_dst)
        else:
            if not calib_records:
                raise ValueError("int8_static requires DS1 calib_records.")
            enc_samples = _build_record_calib_samples(calib_records, max_beats=calib_max_beats)
            _quant_one(enc_src, enc_dst, _ListCalibrationDataReader(enc_samples))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            enc_fp32 = ort.InferenceSession(str(enc_src), opts, providers=["CPUExecutionProvider"])
            temp_samples: list[dict[str, np.ndarray]] = []
            seen = 0
            for xw, xt in calib_records:
                if seen >= calib_max_beats:
                    break
                take = min(len(xw), calib_max_beats - seen)
                emb = enc_fp32.run(
                    None,
                    {
                        "x_wave": np.asarray(xw[:take], dtype=np.float32),
                        "x_tab": np.asarray(xt[:take], dtype=np.float32),
                    },
                )[0]
                win_idxs, _, _ = build_strided_tile_plan(len(emb), window, stride=15)
                h_wins = emb[win_idxs]
                for s in range(0, len(h_wins), 16):
                    temp_samples.append({"h": h_wins[s : s + 16].astype(np.float32, copy=False)})
                seen += take
            _quant_one(temp_src, temp_dst, _ListCalibrationDataReader(temp_samples))
    elif temporal_type == "tcn":
        src_m = src_dir / "model.onnx"
        dst_m = dst_dir / "model.onnx"
        if mode == "int8_dyn":
            _quant_one(src_m, dst_m)
        else:
            if not calib_records:
                raise ValueError("int8_static requires DS1 calib_records.")
            samples = _build_record_calib_samples(
                calib_records, max_beats=calib_max_beats, chunk_size=512
            )
            _quant_one(src_m, dst_m, _ListCalibrationDataReader(samples))
    else:
        raise ValueError(f"Unsupported temporal_type '{temporal_type}'.")

    out_meta = {
        **meta,
        "quantization": mode,
        "source_fp32_dir": str(src_dir),
        "files": sorted(p.name for p in dst_dir.glob("*.onnx*")),
    }
    (dst_dir / "metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    return out_meta


def dir_onnx_size_bytes(model_dir: str | Path) -> int:
    root = Path(model_dir)
    return int(sum(p.stat().st_size for p in root.glob("*.onnx*")))
