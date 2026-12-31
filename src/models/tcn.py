from __future__ import annotations

import torch
import torch.nn as nn


class TCNBlock(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        pad: int | str = (kernel_size - 1) * dilation // 2 if kernel_size % 2 == 1 else "same"
        if depthwise:
            self.conv1: nn.Module = nn.Sequential(
                nn.Conv1d(c_in, c_in, kernel_size, padding=pad, dilation=dilation, groups=c_in),
                nn.Conv1d(c_in, c_out, kernel_size=1),
            )
            self.conv2: nn.Module = nn.Sequential(
                nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation, groups=c_out),
                nn.Conv1d(c_out, c_out, kernel_size=1),
            )
        else:
            self.conv1 = nn.Conv1d(c_in, c_out, kernel_size, padding=pad, dilation=dilation)
            self.conv2 = nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop(self.act(self.conv1(x)))
        y = self.drop(self.act(self.conv2(y)))
        return y + self.proj(x)


class TCN(nn.Module):
    def __init__(
        self,
        n_features: int = 46,
        filters: int = 64,
        kernel_size: int = 3,
        num_blocks: int = 4,
        dropout: float = 0.2,
        num_classes: int = 3,
        head_units: int = 32,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c_in = n_features
        for i in range(num_blocks):
            blocks.append(TCNBlock(c_in, filters, kernel_size, 2**i, dropout))
            c_in = filters
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(filters, head_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        return self.head(y)
