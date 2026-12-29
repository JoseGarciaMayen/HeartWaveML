from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.datasets import (
    BeatDataset,
    EcgWindowDataset,
    WaveSeqBatchLoader,
    WaveSeqWindowDataset,
    make_dataloader,
)
from src.models.engine import (
    compute_metrics,
    evaluate_loader,
    fit,
    load_checkpoint,
    predict_logits,
    seed_everything,
)
from src.models.losses import (
    FocalLoss,
    SequenceCrossEntropyLoss,
)
from src.models.wave_seq import WaveSeqNet


class _TinySeqModel(nn.Module):
    def __init__(self, n_features: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _TinyDualModel(nn.Module):
    def __init__(self, sig_len: int = 8, n_tab: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.sig_fc = nn.Linear(sig_len, 4)
        self.tab_fc = nn.Linear(n_tab, 4)
        self.head = nn.Linear(8, num_classes)

    def forward(self, x_sig: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        a = torch.relu(self.sig_fc(x_sig.flatten(1)))
        b = torch.relu(self.tab_fc(x_tab))
        return self.head(torch.cat([a, b], dim=1))


def test_fit_sequence_checkpoint_roundtrip(tmp_path):
    seed_everything(7)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((24, 5, 4)).astype(np.float32)
    y_center = np.tile(np.array([0, 1, 2], dtype=np.int64), 8)
    y_seq = np.repeat(y_center[:, None], 5, axis=1)
    # Encode class signal into the first feature so the model learns quickly.
    X[y_center == 0, :, 0] += 3.0
    X[y_center == 1, :, 1] += 3.0
    X[y_center == 2, :, 2] += 3.0

    ds = EcgWindowDataset(X, y_center, y_seq=y_seq)
    train_dl = make_dataloader(ds, batch_size=8, shuffle=True, seed=7, pin_memory=False)
    val_dl = make_dataloader(ds, batch_size=8, shuffle=False, pin_memory=False)

    cfg = {"n_features": 4, "num_classes": 3}
    model = _TinySeqModel(**cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    ckpt_path = tmp_path / "seq.pt"

    result = fit(
        model,
        train_dl,
        val_dl,
        optimizer,
        SequenceCrossEntropyLoss(),
        epochs=6,
        device="cpu",
        center_idx=2,
        patience=5,
        checkpoint_path=ckpt_path,
        model_type="tiny_seq",
        model_config=cfg,
        verbose=False,
    )

    assert ckpt_path.exists()
    assert result.checkpoint_path == str(ckpt_path)
    assert result.best_epoch >= 1
    assert result.best_f1_macro > 0.7

    ckpt = load_checkpoint(ckpt_path, device="cpu")
    assert ckpt["model_type"] == "tiny_seq"
    assert ckpt["config"] == cfg
    assert ckpt["epoch"] == result.best_epoch
    assert pytest.approx(ckpt["best_f1_macro"]) == result.best_f1_macro

    reloaded = _TinySeqModel(**ckpt["config"])
    reloaded.load_state_dict(ckpt["model_state_dict"])

    logits_orig, y_orig = predict_logits(model, val_dl, "cpu", center_idx=2)
    logits_reloaded, y_reloaded = predict_logits(reloaded, val_dl, "cpu", center_idx=2)
    assert np.array_equal(y_orig, y_reloaded)
    assert np.allclose(logits_orig, logits_reloaded, atol=1e-6)


def test_fit_and_evaluate_dual_input():
    seed_everything(11)
    rng = np.random.default_rng(11)
    x_sig = rng.standard_normal((18, 8)).astype(np.float32)
    x_tab = rng.standard_normal((18, 4)).astype(np.float32)
    y = np.tile(np.array([0, 1, 2], dtype=np.int64), 6)

    ds = BeatDataset(x_sig, x_tab, y)
    dl = make_dataloader(ds, batch_size=6, shuffle=False, pin_memory=False)

    model = _TinyDualModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = FocalLoss(gamma=2.0)

    result = fit(
        model,
        dl,
        dl,
        optimizer,
        criterion,
        epochs=3,
        device="cpu",
        dual_input=True,
        patience=3,
        verbose=False,
    )
    assert len(result.history) == 3
    assert "val_loss" in result.history[0]

    metrics = evaluate_loader(model, dl, "cpu", dual_input=True, loss_fn=criterion)
    assert set(metrics.keys()) == {"f1_macro", "f1_N", "f1_S", "f1_V", "accuracy", "val_loss"}


def test_early_stopping_stops_after_patience():
    seed_everything(3)
    X = torch.randn(12, 5, 4)
    y_center = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
    y_seq = y_center.unsqueeze(1).repeat(1, 5)
    ds = EcgWindowDataset(X, y_center, y_seq=y_seq)
    dl = make_dataloader(ds, batch_size=6, shuffle=False, pin_memory=False)

    model = _TinySeqModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    result = fit(
        model,
        dl,
        dl,
        optimizer,
        SequenceCrossEntropyLoss(),
        epochs=10,
        device="cpu",
        center_idx=2,
        patience=2,
        verbose=False,
    )
    assert result.best_epoch == 1
    assert len(result.history) == 3


def test_seed_everything_reproducibility():
    seed_everything(99)
    a_t = torch.randn(4)
    a_np = np.random.rand(4)
    a_m = _TinySeqModel()

    seed_everything(99)
    b_t = torch.randn(4)
    b_np = np.random.rand(4)
    b_m = _TinySeqModel()

    assert torch.equal(a_t, b_t)
    assert np.array_equal(a_np, b_np)
    for pa, pb in zip(a_m.parameters(), b_m.parameters(), strict=True):
        assert torch.equal(pa, pb)


def test_compute_metrics():
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 0, 2, 2], dtype=np.int64)
    metrics = compute_metrics(y_true, y_pred)
    assert set(metrics.keys()) == {"f1_macro", "f1_N", "f1_S", "f1_V", "accuracy"}
    assert metrics["f1_N"] == pytest.approx(4 / 5)
    assert metrics["f1_S"] == pytest.approx(2 / 3)
    assert metrics["f1_V"] == pytest.approx(1.0)
    assert metrics["f1_macro"] == pytest.approx((4 / 5 + 2 / 3 + 1.0) / 3)
    assert metrics["accuracy"] == pytest.approx(5 / 6)


def test_fit_and_evaluate_center_only_sequence():
    seed_everything(5)
    rng = np.random.default_rng(5)
    X = rng.standard_normal((18, 5, 4)).astype(np.float32)
    y_center = np.tile(np.array([0, 1, 2], dtype=np.int64), 6)
    X[y_center == 0, 2, 0] += 3.0
    X[y_center == 1, 2, 1] += 3.0
    X[y_center == 2, 2, 2] += 3.0

    ds = EcgWindowDataset(X, y_center, y_seq=None)
    dl = make_dataloader(ds, batch_size=6, shuffle=False, pin_memory=False)

    for criterion in (SequenceCrossEntropyLoss(), FocalLoss(gamma=2.0)):
        model = _TinySeqModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        result = fit(
            model,
            dl,
            dl,
            optimizer,
            criterion,
            epochs=3,
            device="cpu",
            center_idx=2,
            patience=3,
            verbose=False,
        )
        assert len(result.history) == 3
        assert "val_loss" in result.history[0]
        metrics = evaluate_loader(model, dl, "cpu", center_idx=2, loss_fn=criterion)
        assert np.isfinite(metrics["val_loss"])


def test_fit_steps_cosine_and_plateau_schedulers():
    seed_everything(13)
    X = torch.randn(12, 5, 4)
    y_center = torch.tensor([0, 1, 2] * 4, dtype=torch.long)
    ds = EcgWindowDataset(X, y_center, y_seq=None)
    dl = make_dataloader(ds, batch_size=6, shuffle=False, pin_memory=False)

    model_cos = _TinySeqModel()
    opt_cos = torch.optim.SGD(model_cos.parameters(), lr=0.1)
    sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cos, T_max=4, eta_min=0.001)
    fit(
        model_cos,
        dl,
        dl,
        opt_cos,
        SequenceCrossEntropyLoss(),
        epochs=3,
        device="cpu",
        center_idx=2,
        patience=5,
        scheduler=sched_cos,
        verbose=False,
    )
    assert opt_cos.param_groups[0]["lr"] < 0.1

    model_plat = _TinySeqModel()
    opt_plat = torch.optim.SGD(model_plat.parameters(), lr=0.0)
    sched_plat = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_plat, mode="max", factor=0.5, patience=1
    )
    fit(
        model_plat,
        dl,
        dl,
        opt_plat,
        SequenceCrossEntropyLoss(),
        epochs=4,
        device="cpu",
        center_idx=2,
        patience=5,
        scheduler=sched_plat,
        verbose=False,
    )
    assert sched_plat.last_epoch == 4


class _TinyDualSeqModel(nn.Module):
    def __init__(self, c_in: int = 2, n_tab: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.wave_proj = nn.Linear(c_in, 4)
        self.tab_proj = nn.Linear(n_tab, 4)
        self.head = nn.Linear(8, num_classes)

    def forward(self, x_wave: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        w_feat = self.wave_proj(x_wave.mean(dim=-1))
        t_feat = self.tab_proj(x_tab)
        return self.head(torch.cat([w_feat, t_feat], dim=-1))


def test_fit_evaluate_predict_dual_input_sequence():
    seed_everything(21)
    rng = np.random.default_rng(21)
    n, c, length, n_tab = 18, 2, 16, 4
    waves = rng.standard_normal((n, c, length)).astype(np.float32)
    tabs = rng.standard_normal((n, n_tab)).astype(np.float32)
    y = np.tile(np.array([0, 1, 2], dtype=np.int64), 6)
    win_idxs = np.clip(np.arange(n)[:, None] + np.arange(-2, 3)[None, :], 0, n - 1)

    for use_seq in (True, False):
        ds = WaveSeqWindowDataset(waves, tabs, y, win_idxs, use_seq_targets=use_seq)
        dl = make_dataloader(ds, batch_size=6, shuffle=False, pin_memory=False)
        model = _TinyDualSeqModel(c_in=c, n_tab=n_tab)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        criterion = SequenceCrossEntropyLoss()

        res = fit(
            model,
            dl,
            dl,
            opt,
            criterion,
            epochs=2,
            device="cpu",
            center_idx=2,
            dual_input=True,
            use_amp=True,
            patience=2,
            verbose=False,
        )
        assert len(res.history) == 2
        assert "val_loss" in res.history[0]
        metrics = evaluate_loader(
            model, dl, "cpu", center_idx=2, dual_input=True, loss_fn=criterion
        )
        assert np.isfinite(metrics["val_loss"])
        logits, y_true = predict_logits(model, dl, "cpu", center_idx=2, dual_input=True)
        assert logits.shape == (n, 3)
        assert logits.dtype == np.float32
        assert np.array_equal(y_true, y)


@pytest.mark.parametrize("temporal_type", ["tcn", "transformer", "bilstm"])
@pytest.mark.parametrize("use_seq", [True, False])
def test_cached_wave_seq_eval_matches_standard_loader(temporal_type, use_seq):
    seed_everything(31)
    rng = np.random.default_rng(31)
    n, c, length, n_tab = 24, 2, 32, 8
    waves = rng.standard_normal((n, c, length)).astype(np.float32)
    tabs = rng.standard_normal((n, n_tab)).astype(np.float32)
    y = np.tile(np.array([0, 1, 2], dtype=np.int64), 8)
    win_idxs = np.clip(np.arange(n)[:, None] + np.arange(-2, 3)[None, :], 0, n - 1)

    model = WaveSeqNet(
        n_tab=n_tab,
        in_channels=c,
        wave_dim=16,
        tab_dim=16,
        temporal_type=temporal_type,
        temporal_blocks=2,
        num_heads=4,
        ff_dim=64,
        dropout=0.1,
        num_classes=3,
        head_units=16,
    )
    criterion = SequenceCrossEntropyLoss()

    fast_loader = WaveSeqBatchLoader(
        waves,
        tabs,
        y,
        win_idxs,
        batch_size=8,
        device="cpu",
        shuffle=False,
        use_seq_targets=use_seq,
        stride=1,
    )
    std_ds = WaveSeqWindowDataset(waves, tabs, y, win_idxs, use_seq_targets=use_seq)
    std_loader = make_dataloader(std_ds, batch_size=8, shuffle=False, pin_memory=False)

    logits_fast, y_fast = predict_logits(model, fast_loader, "cpu", center_idx=2, dual_input=True)
    logits_std, y_std = predict_logits(model, std_loader, "cpu", center_idx=2, dual_input=True)
    assert np.array_equal(y_fast, y_std)
    assert np.allclose(logits_fast, logits_std, atol=1e-5)

    metrics_fast = evaluate_loader(
        model, fast_loader, "cpu", center_idx=2, dual_input=True, loss_fn=criterion
    )
    metrics_std = evaluate_loader(
        model, std_loader, "cpu", center_idx=2, dual_input=True, loss_fn=criterion
    )
    assert metrics_fast["val_loss"] == pytest.approx(metrics_std["val_loss"], abs=1e-5)
    assert metrics_fast["f1_macro"] == pytest.approx(metrics_std["f1_macro"])
