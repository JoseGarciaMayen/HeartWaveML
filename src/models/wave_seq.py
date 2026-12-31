from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.tcn import TCNBlock
from src.models.transformer import PositionalEncoding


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
    ) -> None:
        super().__init__()
        if temporal_type not in {"tcn", "transformer", "bilstm"}:
            raise ValueError(
                f"Unknown temporal_type '{temporal_type}'. "
                "Expected one of: tcn, transformer, bilstm."
            )

        self.wave_encoder = WaveEncoder1D(
            in_channels=in_channels,
            wave_dim=wave_dim,
            dropout=dropout,
            channels=wave_channels,
            depthwise=wave_depthwise,
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(n_tab, tab_dim),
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

    def encode_beats(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        """Encode individual beats (N, C, L) + (N, F) -> (N, d_model)."""
        wave_emb = self.wave_encoder(x_wave)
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
