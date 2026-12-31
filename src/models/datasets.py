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


def _safe_pearson_corr_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a0 = a - a.mean(dim=-1, keepdim=True)
    b0 = b - b.mean(dim=-1, keepdim=True)
    a_norm = torch.linalg.vector_norm(a0, dim=-1)
    b_norm = torch.linalg.vector_norm(b0, dim=-1, keepdim=True)
    denom = a_norm * b_norm
    both_zero = (a_norm < 1e-8) & (b_norm < 1e-8)
    valid = (a_norm >= 1e-8) & (b_norm >= 1e-8)
    dot = (a0 * b0.unsqueeze(1)).sum(dim=-1)
    corr = torch.where(
        valid,
        dot / denom.clamp_min(1e-8),
        torch.where(both_zero, torch.ones_like(dot), torch.zeros_like(dot)),
    )
    return corr.clamp(-1.0, 1.0)


def compute_template_features_torch(w_norm: torch.Tensor, tmpl: torch.Tensor) -> torch.Tensor:
    """Compute 15 matched-filter template features for (B, W, L) against (B, L) reference."""
    if w_norm.ndim != 3:
        raise ValueError(f"Expected w_norm to be 3D (B, W, L), got shape {tuple(w_norm.shape)}.")
    if tmpl.ndim != 2 or tmpl.shape != (w_norm.shape[0], w_norm.shape[2]):
        raise ValueError(
            f"Expected tmpl shape {(w_norm.shape[0], w_norm.shape[2])}, got {tuple(tmpl.shape)}."
        )
    length = w_norm.shape[2]
    if length < 10:
        raise ValueError(f"Expected waveform length L >= 10, got {length}.")

    orig_dtype = w_norm.dtype
    w_zm = w_norm.float()
    w_zm = w_zm - w_zm.mean(dim=-1, keepdim=True)
    t_zm = tmpl.float()
    t_zm = t_zm - t_zm.mean(dim=-1, keepdim=True)

    p_end = max(2, int(round(length * 65 / 187)))
    qrs_end = max(p_end + 2, min(length - 2, int(round(length * 122 / 187))))
    regions = [(0, length), (0, p_end), (p_end, qrs_end), (qrs_end, length)]

    cols: list[torch.Tensor] = []
    corr_full: torch.Tensor | None = None
    corr_p: torch.Tensor | None = None
    corr_qrs: torch.Tensor | None = None

    for idx, (start, end) in enumerate(regions):
        seg = w_zm[..., start:end]
        t_seg = t_zm[:, start:end]
        corr = _safe_pearson_corr_torch(seg, t_seg)
        t_l2 = torch.linalg.vector_norm(t_seg, dim=-1, keepdim=True) + 1e-6
        l2 = torch.log1p(torch.linalg.vector_norm(seg - t_seg.unsqueeze(1), dim=-1) / t_l2).clamp(
            0.0, 10.0
        )
        t_std = torch.std(t_seg, dim=-1, correction=0, keepdim=True) + 1e-6
        amp_ratio = torch.log((torch.std(seg, dim=-1, correction=0) + 1e-6) / t_std).clamp(
            -5.0, 5.0
        )
        cols.extend([corr, l2, amp_ratio])
        if idx == 0:
            corr_full = corr
        elif idx == 1:
            corr_p = corr
        elif idx == 2:
            corr_qrs = corr

    assert corr_full is not None and corr_p is not None and corr_qrs is not None
    qrs_minus_p_corr = corr_qrs - corr_p

    max_xcorr = corr_full.clone()
    for shift in (-4, -2, 2, 4):
        if abs(shift) < length // 4:
            if shift > 0:
                c = _safe_pearson_corr_torch(w_zm[..., shift:], t_zm[:, :-shift])
            else:
                s = -shift
                c = _safe_pearson_corr_torch(w_zm[..., :-s], t_zm[:, s:])
            max_xcorr = torch.maximum(max_xcorr, c)

    center = length // 2
    t_full_std = torch.std(t_zm, dim=-1, correction=0, keepdim=True) + 1e-6
    peak_diff = ((w_zm[..., center] - t_zm[:, center : center + 1]) / t_full_std).clamp(-10.0, 10.0)

    cols.extend([qrs_minus_p_corr, max_xcorr, peak_diff])
    return torch.stack(cols, dim=-1).to(orig_dtype)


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
        ref_drop_prob: float = 0.0,
        ref_shift_prob: float = 0.0,
        morph_rel_indices: list[int] | None = None,
        tmpl_indices: list[int] | None = None,
        scaler_mean: np.ndarray | None = None,
        scaler_scale: np.ndarray | None = None,
        s_burst_prob: float = 0.0,
        beat_records: np.ndarray | None = None,
        s_burst_invert_prob: float = 0.75,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if not (0.0 <= ref_drop_prob <= 1.0) or not (0.0 <= ref_shift_prob <= 1.0):
            raise ValueError("ref_drop_prob and ref_shift_prob must be in [0.0, 1.0].")
        if ref_drop_prob + ref_shift_prob > 1.0:
            raise ValueError("ref_drop_prob + ref_shift_prob must be <= 1.0.")
        if not (0.0 <= s_burst_prob <= 1.0) or not (0.0 <= s_burst_invert_prob <= 1.0):
            raise ValueError("s_burst_prob and s_burst_invert_prob must be in [0.0, 1.0].")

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
        self.ref_drop_prob = float(ref_drop_prob)
        self.ref_shift_prob = float(ref_shift_prob)
        self.s_burst_prob = float(s_burst_prob)
        self.s_burst_invert_prob = float(s_burst_invert_prob)
        self._generator = torch.Generator().manual_seed(int(seed))

        m_idx = list(morph_rel_indices) if morph_rel_indices else []
        t_idx = list(tmpl_indices) if tmpl_indices else []
        needs_invert = self.ref_shift_prob > 0.0 or (
            self.s_burst_prob > 0.0 and self.s_burst_invert_prob > 0.0
        )
        if (self.ref_drop_prob > 0.0 or needs_invert) and self.waveforms.shape[1] < 2:
            raise ValueError("Reference augmentation requires waveforms with at least 2 channels.")
        if needs_invert and t_idx and len(t_idx) != 15:
            raise ValueError(f"Expected 15 tmpl_indices for reference inversion, got {len(t_idx)}.")
        if needs_invert and (m_idx or t_idx):
            if scaler_mean is None or scaler_scale is None:
                raise ValueError(
                    "Reference inversion with morph_rel_indices or tmpl_indices requires "
                    "scaler_mean and scaler_scale."
                )

        self._s_pools: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.s_burst_prob > 0.0:
            if beat_records is None or len(beat_records) != len(self.y_center):
                raise ValueError(
                    "s_burst_prob > 0 requires beat_records matching the length of y_center."
                )
            rec_arr = np.asarray(beat_records, dtype=str)
            y_np = np.asarray(y_center, dtype=np.int64)
            for rec in sorted(set(rec_arr.tolist())):
                s_idx = np.flatnonzero((rec_arr == rec) & (y_np == 1))
                n_idx = np.flatnonzero((rec_arr == rec) & (y_np == 0))
                if len(s_idx) >= 5 and len(n_idx) >= 5:
                    self._s_pools.append(
                        (
                            torch.tensor(s_idx, dtype=torch.long, device=dev),
                            torch.tensor(n_idx, dtype=torch.long, device=dev),
                        )
                    )

        self._morph_idx = torch.tensor(m_idx, dtype=torch.long, device=dev) if m_idx else None
        self._tmpl_idx = torch.tensor(t_idx, dtype=torch.long, device=dev) if t_idx else None
        drop_cols = m_idx + t_idx
        self._drop_idx = (
            torch.tensor(drop_cols, dtype=torch.long, device=dev) if drop_cols else None
        )

        if scaler_mean is not None and scaler_scale is not None:
            mean_arr = np.asarray(scaler_mean, dtype=np.float32)
            scale_arr = np.asarray(scaler_scale, dtype=np.float32)
            safe_scale = np.where(scale_arr > 0.0, scale_arr, 1.0).astype(np.float32)
            mean_t = torch.as_tensor(mean_arr, dtype=torch.float32, device=dev)
            scale_t = torch.as_tensor(safe_scale, dtype=torch.float32, device=dev)
            self._m_mean = mean_t[self._morph_idx] if self._morph_idx is not None else None
            self._m_scale = scale_t[self._morph_idx] if self._morph_idx is not None else None
            self._t_mean = mean_t[self._tmpl_idx] if self._tmpl_idx is not None else None
            self._t_scale = scale_t[self._tmpl_idx] if self._tmpl_idx is not None else None
        else:
            self._m_mean = None
            self._m_scale = None
            self._t_mean = None
            self._t_scale = None

    def _apply_s_burst_augmentation(
        self,
        xw: torch.Tensor,
        xt: torch.Tensor,
        yc: torch.Tensor,
        ys: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, win = xw.shape[0], xw.shape[1]
        burst_mask = torch.rand(bsz, generator=self._generator) < self.s_burst_prob
        if not bool(burst_mask.any()) or not self._s_pools:
            return torch.zeros(bsz, dtype=torch.bool)

        for b in burst_mask.nonzero(as_tuple=True)[0].tolist():
            pool_i = int(
                torch.randint(0, len(self._s_pools), (1,), generator=self._generator).item()
            )
            s_pool, n_pool = self._s_pools[pool_i]
            frac_s = 0.55 + 0.30 * float(torch.rand(1, generator=self._generator).item())
            n_s = max(1, min(win - 1, int(round(win * frac_s))))
            n_n = win - n_s

            s_pick = s_pool[
                torch.randint(0, len(s_pool), (n_s,), generator=self._generator).to(self.device)
            ]
            n_pick = n_pool[
                torch.randint(0, len(n_pool), (n_n,), generator=self._generator).to(self.device)
            ]
            if float(torch.rand(1, generator=self._generator).item()) < 0.5:
                cat = torch.cat([s_pick, n_pick], dim=0)
                perm = torch.randperm(win, generator=self._generator).to(self.device)
                chosen = cat[perm]
            else:
                chosen = torch.empty(win, dtype=torch.long, device=self.device)
                is_n = torch.zeros(win, dtype=torch.bool, device=self.device)
                n_pos = (torch.arange(n_n, device=self.device) * win) // n_n
                is_n[n_pos] = True
                chosen[is_n] = n_pick
                chosen[~is_n] = s_pick

            w_chosen = self.waveforms[chosen]
            t_chosen = self.features[chosen]
            y_chosen = self.y_center[chosen]

            if (
                self.s_burst_invert_prob > 0.0
                and float(torch.rand(1, generator=self._generator).item())
                < self.s_burst_invert_prob
            ):
                s_mask = y_chosen == 1
                ref_wave = torch.quantile(w_chosen[s_mask, 0, :], 0.5, dim=0)
                w_chosen[:, 1, :] = torch.clamp(
                    w_chosen[:, 0, :] - ref_wave.unsqueeze(0), -10.0, 10.0
                )
                if self._morph_idx is not None:
                    assert self._m_mean is not None and self._m_scale is not None
                    xt_m_raw = t_chosen[:, self._morph_idx] * self._m_scale + self._m_mean
                    ref_m = torch.quantile(xt_m_raw[s_mask], 0.5, dim=0)
                    new_m_raw = torch.clamp(xt_m_raw - ref_m.unsqueeze(0), -10.0, 10.0)
                    t_chosen[:, self._morph_idx] = (new_m_raw - self._m_mean) / self._m_scale
                if self._tmpl_idx is not None:
                    assert self._t_mean is not None and self._t_scale is not None
                    new_t_raw = compute_template_features_torch(
                        w_chosen[:, 0, :].unsqueeze(0), ref_wave.unsqueeze(0)
                    ).squeeze(0)
                    t_chosen[:, self._tmpl_idx] = (new_t_raw - self._t_mean) / self._t_scale

            xw[b] = w_chosen
            xt[b] = t_chosen
            yc[b] = y_chosen[win // 2]
            if ys is not None:
                ys[b] = y_chosen

        return burst_mask

    def _apply_ref_augmentation(
        self,
        xw: torch.Tensor,
        xt: torch.Tensor,
        *,
        skip_mask: torch.Tensor | None = None,
    ) -> None:
        bsz, win = xw.shape[0], xw.shape[1]
        u = torch.rand(bsz, generator=self._generator)

        if self.ref_drop_prob > 0.0:
            drop_mask = u < self.ref_drop_prob
            if skip_mask is not None:
                drop_mask = drop_mask & ~skip_mask
            if bool(drop_mask.any()):
                drop_idx = drop_mask.nonzero(as_tuple=True)[0].to(self.device)
                xw[drop_idx, :, 1, :] = 0.0
                if self._drop_idx is not None:
                    xt[drop_idx[:, None], :, self._drop_idx[None, :]] = 0.0

        if self.ref_shift_prob > 0.0:
            shift_mask = (u >= self.ref_drop_prob) & (u < self.ref_drop_prob + self.ref_shift_prob)
            if skip_mask is not None:
                shift_mask = shift_mask & ~skip_mask
            if bool(shift_mask.any()):
                shift_idx = shift_mask.nonzero(as_tuple=True)[0].to(self.device)
                k_count = int(shift_idx.numel())
                diff_energy = xw[shift_idx, :, 1, :].pow(2).mean(dim=-1)
                k_top = min(3, win)
                top_idx = torch.topk(diff_energy, k=k_top, dim=1).indices
                choice = torch.randint(0, k_top, (k_count,), generator=self._generator).to(
                    self.device
                )
                arange_k = torch.arange(k_count, device=self.device)
                r_pos = top_idx[arange_k, choice]

                ref_wave = xw[shift_idx, r_pos, 0, :]
                w_norm_sub = xw[shift_idx, :, 0, :]
                xw[shift_idx, :, 1, :] = torch.clamp(
                    w_norm_sub - ref_wave.unsqueeze(1), -10.0, 10.0
                )

                if self._morph_idx is not None or self._tmpl_idx is not None:
                    xt_sub = xt[shift_idx]
                    if self._morph_idx is not None:
                        assert self._m_mean is not None and self._m_scale is not None
                        xt_m_std = xt_sub[:, :, self._morph_idx]
                        xt_m_raw = xt_m_std * self._m_scale + self._m_mean
                        ref_m = xt_m_raw[arange_k, r_pos, :]
                        new_m_raw = torch.clamp(xt_m_raw - ref_m.unsqueeze(1), -10.0, 10.0)
                        xt_sub[:, :, self._morph_idx] = (new_m_raw - self._m_mean) / self._m_scale
                    if self._tmpl_idx is not None:
                        assert self._t_mean is not None and self._t_scale is not None
                        new_t_raw = compute_template_features_torch(w_norm_sub, ref_wave)
                        xt_sub[:, :, self._tmpl_idx] = (new_t_raw - self._t_mean) / self._t_scale
                    xt[shift_idx] = xt_sub

    def __len__(self) -> int:
        n = len(self.y_center)
        eff_stride = min(self.stride, max(n, 1))
        if self.shuffle and eff_stride > 1:
            n_selected = n // eff_stride
        else:
            n_selected = (n + eff_stride - 1) // eff_stride
        return (n_selected + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.y_center)
        eff_stride = min(self.stride, max(n, 1))
        if eff_stride > 1:
            if self.shuffle:
                offset = int(torch.randint(0, eff_stride, (1,), generator=self._generator).item())
                n_selected = n // eff_stride
                base_idx = torch.arange(
                    offset, offset + n_selected * eff_stride, eff_stride, dtype=torch.long
                )
            else:
                base_idx = torch.arange(0, n, eff_stride, dtype=torch.long)
        else:
            base_idx = torch.arange(n, dtype=torch.long)

        if self.shuffle:
            perm = torch.randperm(len(base_idx), generator=self._generator)
            order = base_idx[perm].to(self.device)
        else:
            order = base_idx.to(self.device)

        use_burst_aug = self.shuffle and self.s_burst_prob > 0.0 and len(self._s_pools) > 0
        use_ref_aug = self.shuffle and (self.ref_drop_prob > 0.0 or self.ref_shift_prob > 0.0)
        for start in range(0, len(order), self.batch_size):
            b_idx = order[start : start + self.batch_size]
            w_idx = self.window_idxs[b_idx]
            xw = self.waveforms[w_idx]
            xt = self.features[w_idx]
            yc = self.y_center[b_idx]
            ys = self.y_center[w_idx] if self.use_seq_targets else None
            burst_mask = self._apply_s_burst_augmentation(xw, xt, yc, ys) if use_burst_aug else None
            if use_ref_aug:
                self._apply_ref_augmentation(xw, xt, skip_mask=burst_mask)
            if ys is not None:
                yield xw, xt, yc, ys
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
