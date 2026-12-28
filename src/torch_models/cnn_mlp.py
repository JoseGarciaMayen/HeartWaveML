from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class CNNMLP(nn.Module):
    def __init__(
        self,
        signal_len: int = 187,
        n_tab: int = 46,
        num_classes: int = 3,
        filters: int = 64,
        filter_multiplier: int = 2,
        mlp_units: Sequence[int] = (512, 256, 128),
        dropout: float = 0.1136,
        bn_eps: float = 1e-3,
        bn_momentum: float = 0.01,
    ) -> None:
        super().__init__()
        if signal_len < 16:
            raise ValueError(f"signal_len must be >= 16, got {signal_len}.")

        conv_filters = [
            filters,
            filters * filter_multiplier,
            filters * (filter_multiplier**2),
            filters * (filter_multiplier**2),
        ]
        cnn_layers: list[nn.Module] = []
        c_in = 1
        for c_out in conv_filters:
            cnn_layers.extend(
                [
                    nn.Conv1d(c_in, c_out, kernel_size=5, padding=2),
                    nn.BatchNorm1d(c_out, eps=bn_eps, momentum=bn_momentum),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Dropout(dropout),
                ]
            )
            c_in = c_out
        self.cnn = nn.Sequential(*cnn_layers)

        mlp_layers: list[nn.Module] = []
        prev = n_tab
        for u in (*mlp_units, 64, 32):
            units = int(u)
            mlp_layers.extend([nn.Linear(prev, units), nn.ReLU()])
            prev = units
        self.mlp = nn.Sequential(*mlp_layers)

        pooled_len = signal_len
        for _ in range(4):
            pooled_len //= 2
        flat_dim = conv_filters[-1] * pooled_len

        self.head = nn.Sequential(
            nn.Linear(flat_dim + prev, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x_signal: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        if x_signal.ndim == 2:
            x_signal = x_signal.unsqueeze(1)
        a = self.cnn(x_signal).flatten(1)
        b = self.mlp(x_tab)
        return self.head(torch.cat([a, b], dim=1))
