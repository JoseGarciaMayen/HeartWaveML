from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}.")
        return x + self.pe[:, : x.size(1)]


class ECGTransformer(nn.Module):
    def __init__(
        self,
        n_features: int = 46,
        d_model: int = 32,
        num_heads: int = 2,
        ff_dim: int = 128,
        num_blocks: int = 1,
        dropout: float = 0.2,
        num_classes: int = 3,
        head_units: int = 32,
        max_len: int = 512,
        layer_norm_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.inp = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            layer_norm_eps=layer_norm_eps,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_blocks,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, head_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos(self.inp(x))
        x = self.encoder(x)
        return self.head(x)
