from __future__ import annotations

import torch
import torch.nn as nn


class Seq2SeqBiLSTM(nn.Module):
    def __init__(
        self,
        n_features: int = 46,
        units1: int = 216,
        units2: int = 69,
        dense_units: int = 26,
        dropout: float = 0.25,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, units1, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(2 * units1, units2, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * units2, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        x = self.drop2(x)
        return self.head(x)
