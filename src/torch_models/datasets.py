from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils import get_class_weights


class EcgWindowDataset(Dataset):
    """Dataset of ECG beat context windows with shape (N, W, F)."""

    def __init__(
        self,
        X,
        y_center,
        y_seq=None,
        sample_weights=None,
    ) -> None:
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y_center = torch.as_tensor(y_center, dtype=torch.long)

        if self.X.ndim != 3:
            raise ValueError(f"Expected X to be 3D (N, W, F), got shape {tuple(self.X.shape)}")
        if self.y_center.ndim != 1 or len(self.y_center) != len(self.X):
            raise ValueError(
                f"Expected y_center to have shape ({len(self.X)},), got {tuple(self.y_center.shape)}"
            )

        expected_seq_shape = (self.X.shape[0], self.X.shape[1])

        if y_seq is not None:
            self.y_seq: torch.Tensor | None = torch.as_tensor(y_seq, dtype=torch.long)
            if tuple(self.y_seq.shape) != expected_seq_shape:
                raise ValueError(
                    f"Expected y_seq to have shape {expected_seq_shape}, "
                    f"got {tuple(self.y_seq.shape)}"
                )
        else:
            self.y_seq = None

        if sample_weights is not None:
            self.sample_weights: torch.Tensor | None = torch.as_tensor(
                sample_weights, dtype=torch.float32
            )
            if tuple(self.sample_weights.shape) != expected_seq_shape:
                raise ValueError(
                    f"Expected sample_weights to have shape {expected_seq_shape}, "
                    f"got {tuple(self.sample_weights.shape)}"
                )
        else:
            self.sample_weights = None

    @classmethod
    def from_npy(
        cls,
        seq_dir: str | Path,
        split: str,
        *,
        with_sample_weights: bool = False,
        class_weights: dict[int, float] | None = None,
    ) -> EcgWindowDataset:
        root = Path(seq_dir)
        X = np.load(root / f"{split}_X.npy")
        y_center = np.load(root / f"{split}_y.npy")

        y_seq_path = root / f"{split}_y_seq.npy"
        y_seq = np.load(y_seq_path) if y_seq_path.exists() else None

        sample_weights = None
        if with_sample_weights:
            if y_seq is None:
                raise FileNotFoundError(f"with_sample_weights=True requires {y_seq_path} to exist.")
            cw = class_weights if class_weights is not None else get_class_weights(y_center)
            w_flat = np.array([cw[int(c)] for c in y_center], dtype=np.float32)
            sample_weights = np.tile(w_flat[:, None], (1, y_seq.shape[1]))

        return cls(X, y_center, y_seq=y_seq, sample_weights=sample_weights)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y_seq is None:
            return self.X[idx], self.y_center[idx]
        if self.sample_weights is None:
            return self.X[idx], self.y_center[idx], self.y_seq[idx]
        return self.X[idx], self.y_center[idx], self.y_seq[idx], self.sample_weights[idx]


class BeatDataset(Dataset):
    """Dataset of single ECG beats with raw signal (N, 1, L) and tabular features (N, F_tab)."""

    def __init__(self, x_signal, x_tab, y) -> None:
        sig = torch.as_tensor(x_signal, dtype=torch.float32)
        if sig.ndim == 2:
            sig = sig.unsqueeze(1)
        elif sig.ndim != 3 or sig.shape[1] != 1:
            raise ValueError(
                f"Expected x_signal to have shape (N, L) or (N, 1, L), got {tuple(sig.shape)}"
            )

        tab = torch.as_tensor(x_tab, dtype=torch.float32)
        if tab.ndim != 2:
            raise ValueError(f"Expected x_tab to be 2D (N, F_tab), got shape {tuple(tab.shape)}")

        target = torch.as_tensor(y, dtype=torch.long)
        if target.ndim != 1:
            raise ValueError(f"Expected y to be 1D (N,), got shape {tuple(target.shape)}")

        if not (len(sig) == len(tab) == len(target)):
            raise ValueError(
                f"Mismatched lengths: x_signal={len(sig)}, x_tab={len(tab)}, y={len(target)}"
            )

        self.x_signal = sig
        self.x_tab = tab
        self.y = target

    @classmethod
    def from_csv(cls, csv_path: str | Path, signal_len: int = 187) -> BeatDataset:
        df = pd.read_csv(csv_path)
        y = df.pop("class").to_numpy(dtype=np.int64)
        x = df.to_numpy(dtype=np.float32)
        return cls(x[:, :signal_len], x[:, signal_len:], y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_signal[idx], self.x_tab[idx], self.y[idx]


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 42,
    drop_last: bool = False,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> DataLoader:
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
