from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class EcgWindowDataset(Dataset):
    """Dataset of ECG beat context windows with shape (N, W, F)."""

    def __init__(
        self,
        X,
        y_center,
        y_seq=None,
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

    @classmethod
    def from_npy(cls, seq_dir: str | Path, split: str) -> EcgWindowDataset:
        root = Path(seq_dir)
        X = np.load(root / f"{split}_X.npy")
        y_center = np.load(root / f"{split}_y.npy")

        y_seq_path = root / f"{split}_y_seq.npy"
        y_seq = np.load(y_seq_path) if y_seq_path.exists() else None
        return cls(X, y_center, y_seq=y_seq)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y_seq is None:
            return self.X[idx], self.y_center[idx]
        return self.X[idx], self.y_center[idx], self.y_seq[idx]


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


class WaveSeqWindowDataset(Dataset):
    """Memory-efficient lazy window dataset returning waveform + tabular beat sequences."""

    def __init__(
        self,
        waveforms,
        features,
        y_center,
        window_idxs,
        *,
        use_seq_targets: bool = True,
    ) -> None:
        self.waveforms = torch.as_tensor(waveforms, dtype=torch.float32)
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.y_center = torch.as_tensor(y_center, dtype=torch.long)
        self.window_idxs = torch.as_tensor(window_idxs, dtype=torch.long)
        self.use_seq_targets = bool(use_seq_targets)

        if self.waveforms.ndim != 3:
            raise ValueError(
                f"Expected waveforms to be 3D (N, C, L), got shape {tuple(self.waveforms.shape)}"
            )
        if self.features.ndim != 2:
            raise ValueError(
                f"Expected features to be 2D (N, F), got shape {tuple(self.features.shape)}"
            )
        if self.y_center.ndim != 1:
            raise ValueError(
                f"Expected y_center to be 1D (N,), got shape {tuple(self.y_center.shape)}"
            )
        if self.window_idxs.ndim != 2:
            raise ValueError(
                f"Expected window_idxs to be 2D (N, W), got shape {tuple(self.window_idxs.shape)}"
            )
        n = len(self.y_center)
        if not (len(self.waveforms) == len(self.features) == len(self.window_idxs) == n):
            raise ValueError(
                f"Mismatched lengths: waveforms={len(self.waveforms)}, "
                f"features={len(self.features)}, y_center={n}, window_idxs={len(self.window_idxs)}"
            )

    def __len__(self) -> int:
        return len(self.y_center)

    def __getitem__(self, idx: int):
        w_idx = self.window_idxs[idx]
        xw = self.waveforms[w_idx]
        xt = self.features[w_idx]
        yc = self.y_center[idx]
        if self.use_seq_targets:
            return xw, xt, yc, self.y_center[w_idx]
        return xw, xt, yc


class WaveSeqBatchLoader:
    """Device-resident batch loader gathering WaveSeqNet windows directly on target device."""

    def __init__(
        self,
        waveforms,
        features,
        y_center,
        window_idxs,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        shuffle: bool = False,
        seed: int = 42,
        use_seq_targets: bool = True,
        stride: int = 1,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        dev = torch.device(device)
        self.waveforms = torch.as_tensor(waveforms, dtype=torch.float32, device=dev)
        self.features = torch.as_tensor(features, dtype=torch.float32, device=dev)
        self.y_center = torch.as_tensor(y_center, dtype=torch.long, device=dev)
        self.window_idxs = torch.as_tensor(window_idxs, dtype=torch.long, device=dev)
        self.batch_size = int(batch_size)
        self.device = dev
        self.shuffle = bool(shuffle)
        self.use_seq_targets = bool(use_seq_targets)
        self.stride = int(stride)
        self._generator = torch.Generator().manual_seed(int(seed))

    def __len__(self) -> int:
        n = len(self.y_center)
        eff_stride = min(self.stride, max(n, 1))
        n_selected = (n + eff_stride - 1) // eff_stride
        return (n_selected + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y_center)
        eff_stride = min(self.stride, max(n, 1))
        if eff_stride > 1:
            offset = (
                int(torch.randint(0, eff_stride, (1,), generator=self._generator).item())
                if self.shuffle
                else 0
            )
            base_idx = torch.arange(offset, n, eff_stride, dtype=torch.long)
        else:
            base_idx = torch.arange(n, dtype=torch.long)

        if self.shuffle:
            perm = torch.randperm(len(base_idx), generator=self._generator)
            order = base_idx[perm].to(self.device)
        else:
            order = base_idx.to(self.device)

        for start in range(0, len(order), self.batch_size):
            b_idx = order[start : start + self.batch_size]
            w_idx = self.window_idxs[b_idx]
            xw = self.waveforms[w_idx]
            xt = self.features[w_idx]
            yc = self.y_center[b_idx]
            if self.use_seq_targets:
                yield xw, xt, yc, self.y_center[w_idx]
            else:
                yield xw, xt, yc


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
