from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.tcn import TCNBlock
from src.models.transformer import PositionalEncoding

MF_SUBCLASSES_11: tuple[str, ...] = ("N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E")
MF_SUBCLASS_PARENT: dict[str, int] = {
    "N": 0,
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
}


def extract_inmodel_deriv64(x_wave_ch0: torch.Tensor) -> torch.Tensor:
    """Slice centered 500 ms (3:183 at 360 Hz), resample to 64, compute 1st derivative."""
    seg = x_wave_ch0[:, :, 3:183] if x_wave_ch0.shape[-1] >= 183 else x_wave_ch0
    x64 = F.interpolate(seg.float(), size=64, mode="linear", align_corners=False).to(seg.dtype)
    return torch.cat([torch.zeros_like(x64[:, :, :1]), x64[:, :, 1:] - x64[:, :, :-1]], dim=-1)


def compute_inmodel_mf_templates(
    x_wave_tr: np.ndarray,
    y_tr: np.ndarray,
    subclasses_tr: np.ndarray | None = None,
    *,
    kernel_size: int = 32,
) -> np.ndarray:
    """Compute 11 subclass matched-filter templates from training-fold ch0 waveforms."""
    k = int(kernel_size)
    if k < 1 or k > 64:
        raise ValueError(f"kernel_size must be in [1, 64], got {kernel_size}.")
    x_arr = np.asarray(x_wave_tr[:, 0:1, :], dtype=np.float32)
    y_arr = np.asarray(y_tr, dtype=np.int64)
    if len(x_arr) != len(y_arr):
        raise ValueError(f"Length mismatch: x_wave_tr={len(x_arr)}, y_tr={len(y_arr)}.")
    with torch.no_grad():
        d64 = extract_inmodel_deriv64(torch.from_numpy(x_arr)).squeeze(1).numpy()

    s0 = (64 - k) // 2
    s1 = s0 + k
    templates = np.zeros((len(MF_SUBCLASSES_11), k), dtype=np.float32)

    if subclasses_tr is not None:
        raw_subs = np.asarray(subclasses_tr, dtype=str)
        if len(raw_subs) != len(y_arr):
            raise ValueError(f"Length mismatch: subclasses_tr={len(raw_subs)}, y_tr={len(y_arr)}.")
        subs = np.where(raw_subs == "·", "N", raw_subs)
        valid_m = np.isin(subs, list(MF_SUBCLASS_PARENT))
        for i, sc in enumerate(MF_SUBCLASSES_11):
            m = subs == sc
            if np.any(m):
                templates[i] = d64[m, s0:s1].mean(axis=0)
            else:
                pm = valid_m & (y_arr == MF_SUBCLASS_PARENT[sc])
                templates[i] = d64[pm, s0:s1].mean(axis=0) if np.any(pm) else 0.0
    else:
        for i, sc in enumerate(MF_SUBCLASSES_11):
            pm = y_arr == MF_SUBCLASS_PARENT[sc]
            templates[i] = d64[pm, s0:s1].mean(axis=0) if np.any(pm) else 0.0

    return templates


class WaveEncoder1D(nn.Module):
    """Compact 1D-CNN encoder with 3-zone (P/QRS/T) avg+max pooling per beat."""

    def __init__(
        self,
        in_channels: int = 2,
        wave_dim: int = 48,
        dropout: float = 0.2,
        channels: tuple[int, int, int, int] | list[int] = (24, 48, 64, 64),
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        if len(channels) != 4 or any(not isinstance(c, int) or c <= 0 for c in channels):
            raise ValueError(f"channels must be 4 positive ints, got {channels}.")
        c0, c1, c2, c3 = (int(c) for c in channels)
        if depthwise:
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels, c0, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(c0),
                nn.GELU(),
                nn.Conv1d(c0, c0, kernel_size=5, stride=2, padding=2, groups=c0),
                nn.Conv1d(c0, c1, kernel_size=1),
                nn.BatchNorm1d(c1),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(c1, c1, kernel_size=5, stride=2, padding=2, groups=c1),
                nn.Conv1d(c1, c2, kernel_size=1),
                nn.BatchNorm1d(c2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(c2, c2, kernel_size=3, stride=2, padding=1, groups=c2),
                nn.Conv1d(c2, c3, kernel_size=1),
                nn.BatchNorm1d(c3),
                nn.GELU(),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv1d(in_channels, c0, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(c0),
                nn.GELU(),
                nn.Conv1d(c0, c1, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(c1),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(c2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Conv1d(c2, c3, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(c3),
                nn.GELU(),
            )
        self.proj = nn.Sequential(
            nn.Linear(c3 * 6, wave_dim),
            nn.LayerNorm(wave_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        seq_len = int(h.shape[-1])
        if seq_len % 3 == 0:
            k = seq_len // 3
            avg3 = F.avg_pool1d(h, kernel_size=k, stride=k).flatten(1)
            max3 = F.max_pool1d(h, kernel_size=k, stride=k).flatten(1)
        else:
            avg3 = F.adaptive_avg_pool1d(h, 3).flatten(1)
            max3 = F.adaptive_max_pool1d(h, 3).flatten(1)
        return self.proj(torch.cat([avg3, max3], dim=1))


class WaveSeqNet(nn.Module):
    """Hybrid raw-waveform + patient-relative tabular sequence classifier."""

    def __init__(
        self,
        n_tab: int = 61,
        in_channels: int = 2,
        wave_dim: int = 48,
        tab_dim: int = 48,
        temporal_type: str = "tcn",
        temporal_blocks: int = 4,
        kernel_size: int = 3,
        num_heads: int = 4,
        ff_dim: int = 192,
        dropout: float = 0.2,
        num_classes: int = 3,
        head_units: int = 48,
        max_len: int = 512,
        wave_channels: tuple[int, int, int, int] | list[int] = (24, 48, 64, 64),
        wave_depthwise: bool = False,
        tcn_depthwise: bool = False,
        use_matched_filter: bool = False,
        mf_channels: int = 11,
        mf_kernel_size: int = 32,
    ) -> None:
        super().__init__()
        if temporal_type not in {"tcn", "transformer", "bilstm"}:
            raise ValueError(
                f"Unknown temporal_type '{temporal_type}'. "
                "Expected one of: tcn, transformer, bilstm."
            )
        self.use_matched_filter = bool(use_matched_filter)
        self.mf_channels = int(mf_channels)
        self.mf_kernel_size = int(mf_kernel_size)
        if self.use_matched_filter:
            if self.mf_channels <= 0:
                raise ValueError(f"mf_channels must be positive, got {mf_channels}.")
            if self.mf_kernel_size < 1 or self.mf_kernel_size > 64:
                raise ValueError(f"mf_kernel_size must be in [1, 64], got {mf_kernel_size}.")

        self.wave_encoder = WaveEncoder1D(
            in_channels=in_channels,
            wave_dim=wave_dim,
            dropout=dropout,
            channels=wave_channels,
            depthwise=wave_depthwise,
        )
        if self.use_matched_filter:
            self.mf_conv = nn.Conv1d(
                1, self.mf_channels, kernel_size=self.mf_kernel_size, padding=0, bias=True
            )
            self.mf_bn = nn.BatchNorm1d(self.mf_channels)
        tab_in_dim = n_tab + (self.mf_channels if self.use_matched_filter else 0)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_in_dim, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        d_model = wave_dim + tab_dim
        self.temporal_type = temporal_type
        if temporal_type == "tcn":
            blocks = [
                TCNBlock(
                    d_model,
                    d_model,
                    kernel_size=kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                    depthwise=tcn_depthwise,
                )
                for i in range(temporal_blocks)
            ]
            self.temporal: nn.Module = nn.Sequential(*blocks)
        elif temporal_type == "transformer":
            if d_model % num_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
                )
            self.pos = PositionalEncoding(d_model, max_len=max_len)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(
                enc_layer,
                num_layers=temporal_blocks,
                enable_nested_tensor=False,
            )
        else:
            if d_model % 2 != 0:
                raise ValueError(f"d_model ({d_model}) must be even for bilstm temporal_type.")
            self.temporal = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model // 2,
                num_layers=temporal_blocks,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if temporal_blocks > 1 else 0.0,
            )
            self.temporal_drop = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, head_units),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_units, num_classes),
        )

    def init_mf_templates(self, templates: np.ndarray) -> None:
        """Initialize matched-filter conv weights with class/subclass derivative templates."""
        if not self.use_matched_filter:
            raise ValueError("init_mf_templates requires use_matched_filter=True.")
        arr = np.asarray(templates, dtype=np.float32)
        expected = (self.mf_channels, self.mf_kernel_size)
        if arr.shape != expected:
            raise ValueError(f"Expected MF templates shape {expected}, got {arr.shape}.")
        with torch.no_grad():
            self.mf_conv.weight.copy_(torch.from_numpy(arr).unsqueeze(1))
            assert self.mf_conv.bias is not None
            self.mf_conv.bias.zero_()

    def encode_beats(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        """Encode individual beats (N, C, L) + (N, F) -> (N, d_model)."""
        wave_emb = self.wave_encoder(x_wave)
        if self.use_matched_filter:
            d64 = extract_inmodel_deriv64(x_wave[:, 0:1, :])
            pad_left = (self.mf_kernel_size - 1) // 2
            pad_right = self.mf_kernel_size // 2
            mf = (
                torch.tanh(self.mf_bn(self.mf_conv(F.pad(d64, (pad_left, pad_right)))))
                .max(dim=-1)
                .values
            )
            tab_emb = self.tab_proj(torch.cat([x_tab, mf], dim=-1))
        else:
            tab_emb = self.tab_proj(x_tab)
        return torch.cat([wave_emb, tab_emb], dim=-1)

    def forward_temporal(self, h: torch.Tensor) -> torch.Tensor:
        """Run temporal backbone + norm + classification head on (B, W, d_model) -> (B, W, C)."""
        if self.temporal_type == "tcn":
            h = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        elif self.temporal_type == "transformer":
            h = self.temporal(self.pos(h))
        else:
            lstm_out, _ = self.temporal(h)
            h = h + self.temporal_drop(lstm_out)
        return self.head(self.norm(h))

    def forward_temporal_full(self, h: torch.Tensor, *, pad: int = 0) -> torch.Tensor:
        """Run TCN temporal backbone in a single pass over (B, N, d_model) -> (B, N, C)."""
        if self.temporal_type != "tcn":
            raise ValueError(
                f"forward_temporal_full is only supported for temporal_type='tcn', "
                f"got '{self.temporal_type}'."
            )
        if pad < 0:
            raise ValueError(f"pad must be >= 0, got {pad}.")
        seq_len = h.shape[1]
        x = h.transpose(1, 2)
        if pad > 0:
            x = F.pad(x, (pad, pad), mode="replicate")
        x = self.temporal(x)
        if pad > 0:
            x = x[..., pad : pad + seq_len]
        return self.head(self.norm(x.transpose(1, 2)))

    def forward(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        b, w, c, length = x_wave.shape
        h = self.encode_beats(
            x_wave.reshape(b * w, c, length),
            x_tab.reshape(b * w, -1),
        ).reshape(b, w, -1)
        return self.forward_temporal(h)
