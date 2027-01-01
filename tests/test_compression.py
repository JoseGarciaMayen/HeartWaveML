from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.engine import save_checkpoint
from src.models.losses import SequenceCrossEntropyLoss
from src.models.tcn import TCNBlock
from src.models.wave_seq import WaveEncoder1D, WaveSeqNet
from src.preprocessing import preprocess_wave_arrays, preprocess_wave_record
from src.training.distill_wave_seq import (
    SequenceDistillationLoss,
    count_parameters,
    select_student_tab_indices,
    train_one_epoch_distill,
)
from src.training.export_onnx import (
    OnnxWaveSeqRunner,
    build_strided_tile_plan,
    export_wave_seq_to_onnx,
    quantize_onnx_dir,
)


def test_default_models_preserve_state_dict_keys_and_compact_variants_shrink():
    base_trf = WaveSeqNet(
        n_tab=61,
        in_channels=2,
        wave_dim=48,
        tab_dim=48,
        temporal_type="transformer",
        temporal_blocks=2,
        num_heads=4,
        ff_dim=192,
        head_units=48,
        max_len=45,
    )
    keys = set(base_trf.state_dict().keys())
    assert "wave_encoder.conv.0.weight" in keys
    assert "wave_encoder.conv.3.weight" in keys
    assert "wave_encoder.conv.7.weight" in keys
    assert "wave_encoder.conv.11.weight" in keys

    compact_trf = WaveSeqNet(
        n_tab=61,
        in_channels=2,
        wave_channels=(12, 16, 24, 24),
        wave_depthwise=True,
        wave_dim=16,
        tab_dim=16,
        temporal_type="transformer",
        temporal_blocks=1,
        num_heads=4,
        ff_dim=64,
        head_units=24,
        max_len=45,
    )
    assert count_parameters(compact_trf) < count_parameters(base_trf)

    blk_std = TCNBlock(16, 16, kernel_size=3, dilation=2, depthwise=False)
    blk_dw = TCNBlock(16, 16, kernel_size=3, dilation=2, depthwise=True)
    x = torch.randn(2, 16, 25)
    assert blk_std(x).shape == (2, 16, 25)
    assert blk_dw(x).shape == (2, 16, 25)
    assert count_parameters(blk_dw) < count_parameters(blk_std)


def test_wave_encoder_pooling_parity_for_length_187():
    torch.manual_seed(0)
    enc = WaveEncoder1D(in_channels=2, wave_dim=24, channels=(12, 16, 24, 24), depthwise=True)
    enc.eval()
    x = torch.randn(5, 2, 187)
    with torch.inference_mode():
        y_fast = enc(x)
        h = enc.conv(x)
        assert h.shape[-1] == 12
        avg3 = F.adaptive_avg_pool1d(h, 3).flatten(1)
        max3 = F.adaptive_max_pool1d(h, 3).flatten(1)
        y_ref = enc.proj(torch.cat([avg3, max3], dim=1))
    assert torch.allclose(y_fast, y_ref, atol=1e-6)


def test_tcn_forward_temporal_full_matches_windowed_interior():
    torch.manual_seed(1)
    model = WaveSeqNet(
        n_tab=8,
        in_channels=2,
        wave_channels=(8, 8, 8, 8),
        wave_dim=8,
        tab_dim=8,
        temporal_type="tcn",
        temporal_blocks=3,
        kernel_size=3,
        tcn_depthwise=True,
        head_units=8,
        dropout=0.0,
    ).eval()
    # Receptive field for 3 blocks of k=3, d=1,2,4: half-RF = 2*(1+2+4) = 14 beats each side
    n_beats = 40
    window = 31
    half = window // 2
    h = torch.randn(n_beats, 16)
    with torch.inference_mode():
        full_out = model.forward_temporal_full(h.unsqueeze(0), pad=half).squeeze(0)
        offsets = torch.arange(-half, half + 1)
        for i in range(half, n_beats - half):
            win_out = model.forward_temporal(h[i + offsets].unsqueeze(0))[0, half]
            assert torch.allclose(full_out[i], win_out, atol=1e-5)

    trf = WaveSeqNet(n_tab=8, wave_dim=8, tab_dim=8, temporal_type="transformer", num_heads=4)
    with pytest.raises(ValueError, match="temporal_type='tcn'"):
        trf.forward_temporal_full(torch.randn(1, 10, 16))


def test_sequence_distillation_loss_matches_ce_and_backprops():
    torch.manual_seed(2)
    s_logits = torch.randn(4, 15, 3, requires_grad=True)
    t_logits = torch.randn(4, 15, 3)
    target = torch.randint(0, 3, (4, 15))
    weights = torch.tensor([0.5, 2.0, 1.0])

    kd_zero = SequenceDistillationLoss(weight=weights, kd_alpha=0.0, temperature=2.0)
    ce = SequenceCrossEntropyLoss(weight=weights)
    assert torch.allclose(kd_zero(s_logits, target, t_logits), ce(s_logits, target), atol=1e-6)

    kd_half = SequenceDistillationLoss(weight=weights, kd_alpha=0.5, temperature=2.0)
    loss = kd_half(s_logits, target, t_logits)
    assert torch.isfinite(loss)
    loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()


@pytest.mark.parametrize("n_beats", [1, 7, 15, 16, 23, 50])
@pytest.mark.parametrize("stride", [1, 5, 15])
def test_strided_tile_plan_covers_all_beats_exactly(n_beats: int, stride: int):
    window = 15
    half = window // 2
    win_idxs, starts, s_left = build_strided_tile_plan(n_beats, window, stride)
    covered = np.full(n_beats, -1, dtype=np.int64)
    eff_stride = max(1, min(stride, window))
    for i, st in enumerate(starts):
        en = min(int(st) + eff_stride, n_beats)
        tlen = en - int(st)
        slice_idxs = win_idxs[i, half - s_left : half - s_left + tlen]
        assert np.array_equal(slice_idxs, np.arange(int(st), en))
        covered[int(st) : en] = slice_idxs
    assert np.array_equal(covered, np.arange(n_beats))


@pytest.mark.parametrize("temporal_type", ["transformer", "tcn"])
def test_onnx_export_and_runner_parity(tmp_path, temporal_type: str):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(3)
    window = 15
    cfg = {
        "n_tab": 10,
        "in_channels": 2,
        "wave_channels": [8, 8, 12, 12],
        "wave_depthwise": True,
        "tcn_depthwise": True,
        "wave_dim": 8,
        "tab_dim": 8,
        "temporal_type": temporal_type,
        "temporal_blocks": 1 if temporal_type == "transformer" else 2,
        "kernel_size": 3,
        "num_heads": 4,
        "ff_dim": 32,
        "head_units": 8,
        "dropout": 0.0,
        "num_classes": 3,
        "max_len": window,
    }
    model = WaveSeqNet(**cfg).eval()
    mean = np.linspace(-0.5, 0.5, 10, dtype=np.float32)
    scale = np.linspace(0.5, 2.0, 10, dtype=np.float32)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(
        ckpt,
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.5,
        epoch=1,
        extra={
            "feature_mode": "patient_rel_q80_clean",
            "wave_mode": "raw",
            "feature_cols": [f"f{i}" for i in range(10)],
            "window": window,
            "scaler_mean": mean.tolist(),
            "scaler_scale": scale.tolist(),
        },
    )
    out_dir = tmp_path / "onnx_fp32"
    meta = export_wave_seq_to_onnx(ckpt, out_dir, verify_atol=1e-4)
    assert meta["max_abs_diff"] < 1e-4

    runner = OnnxWaveSeqRunner(out_dir, intra_op_threads=1)
    rng = np.random.default_rng(9)
    n_beats = 23
    xw = rng.standard_normal((n_beats, 2, 187), dtype=np.float32)
    xt = rng.standard_normal((n_beats, 10), dtype=np.float32)
    ort_logits, _ = runner.predict_arrays(xw, xt, stride=1)

    xt_scaled = ((xt - mean) / scale).astype(np.float32)
    with torch.inference_mode():
        emb = model.encode_beats(torch.from_numpy(xw), torch.from_numpy(xt_scaled))
        if temporal_type == "tcn":
            pt_logits = (
                model.forward_temporal_full(emb.unsqueeze(0), pad=window // 2).squeeze(0).numpy()
            )
        else:
            win_idxs, _, _ = build_strided_tile_plan(n_beats, window, 1)
            pt_logits = model.forward_temporal(emb[torch.from_numpy(win_idxs)])[
                :, window // 2, :
            ].numpy()
    assert np.allclose(ort_logits, pt_logits, atol=1e-4)


def test_preprocess_wave_arrays_matches_dict_record():
    rng = np.random.default_rng(17)
    wf = rng.normal(0.0, 0.4, size=(20, 187)).astype(np.float32)
    rp = np.cumsum(rng.integers(200, 350, size=20)).astype(np.float64)
    beats = [{"signal": wf[i].tolist(), "r_peak_sample": int(rp[i])} for i in range(20)]
    xw_a, xt_a, fc_a = preprocess_wave_arrays(wf, rp)
    xw_d, xt_d, fc_d = preprocess_wave_record(beats)
    assert fc_a == fc_d
    assert np.allclose(xw_a, xw_d, atol=1e-6)
    assert np.allclose(xt_a, xt_d, atol=1e-5)


def test_student_tab_mode_rr_only_slicing_and_distill_step():
    feat_cols = (
        [f"m{i}_rel" for i in range(36)]
        + [f"t{i}" for i in range(15)]
        + [f"rr_{i}_q80" for i in range(10)]
    )
    assert select_student_tab_indices(feat_cols, "all") is None
    rr_idx = select_student_tab_indices(feat_cols, "rr_only")
    assert rr_idx == list(range(51, 61))
    with pytest.raises(ValueError, match="Unknown student_tab_mode"):
        select_student_tab_indices(feat_cols, "invalid")

    teacher = WaveSeqNet(
        n_tab=61,
        wave_channels=(8, 8, 8, 8),
        wave_dim=8,
        tab_dim=8,
        temporal_type="transformer",
        temporal_blocks=1,
        num_heads=4,
        ff_dim=32,
        max_len=15,
    ).eval()
    student = WaveSeqNet(
        n_tab=10,
        wave_channels=(8, 8, 8, 8),
        wave_dim=8,
        tab_dim=8,
        temporal_type="transformer",
        temporal_blocks=1,
        num_heads=4,
        ff_dim=32,
        max_len=15,
    )
    batch = [
        (
            torch.randn(2, 15, 2, 187),
            torch.randn(2, 15, 61),
            torch.randint(0, 3, (2,)),
            torch.randint(0, 3, (2, 15)),
        )
    ]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    loss_fn = SequenceDistillationLoss(kd_alpha=0.5, temperature=2.0)
    loss = train_one_epoch_distill(
        student,
        batch,
        opt,
        loss_fn,
        "cpu",
        teachers=[(teacher, None, None)],
        student_tab_indices=torch.tensor(rr_idx, dtype=torch.long),
        center_idx=7,
    )
    assert np.isfinite(loss)


def test_onnx_export_and_int8_dyn_parity_for_matched_filter(tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(13)
    window = 15
    cfg = {
        "n_tab": 10,
        "in_channels": 2,
        "wave_channels": [8, 8, 12, 12],
        "wave_depthwise": False,
        "tcn_depthwise": False,
        "wave_dim": 8,
        "tab_dim": 8,
        "temporal_type": "transformer",
        "temporal_blocks": 1,
        "kernel_size": 3,
        "num_heads": 4,
        "ff_dim": 32,
        "head_units": 8,
        "dropout": 0.0,
        "num_classes": 3,
        "max_len": window,
        "use_matched_filter": True,
        "mf_channels": 11,
        "mf_kernel_size": 32,
    }
    model = WaveSeqNet(**cfg).eval()
    mean = np.linspace(-0.5, 0.5, 10, dtype=np.float32)
    scale = np.linspace(0.5, 2.0, 10, dtype=np.float32)
    ckpt = tmp_path / "mf_model.pt"
    save_checkpoint(
        ckpt,
        model,
        model_type="wave_seq",
        config=cfg,
        best_f1_macro=0.6,
        epoch=1,
        extra={
            "feature_mode": "patient_rel_q80_clean",
            "wave_mode": "raw",
            "feature_cols": [f"f{i}" for i in range(10)],
            "window": window,
            "scaler_mean": mean.tolist(),
            "scaler_scale": scale.tolist(),
        },
    )
    fp32_dir = tmp_path / "onnx_fp32"
    meta = export_wave_seq_to_onnx(ckpt, fp32_dir, verify_atol=1e-4)
    assert meta["max_abs_diff"] < 1e-4
    assert meta["use_matched_filter"] is True

    int8_dir = tmp_path / "onnx_int8_dyn"
    qmeta = quantize_onnx_dir(fp32_dir, int8_dir, mode="int8_dyn")
    assert qmeta["quantization"] == "int8_dyn"
    assert qmeta["use_matched_filter"] is True

    runner_fp32 = OnnxWaveSeqRunner(fp32_dir, intra_op_threads=1)
    runner_int8 = OnnxWaveSeqRunner(int8_dir, intra_op_threads=1)
    rng = np.random.default_rng(21)
    xw = rng.standard_normal((23, 2, 187), dtype=np.float32)
    xt = rng.standard_normal((23, 10), dtype=np.float32)
    ort_fp32, _ = runner_fp32.predict_arrays(xw, xt, stride=1)
    ort_int8, _ = runner_int8.predict_arrays(xw, xt, stride=15)
    assert ort_int8.shape == (23, 3) and np.isfinite(ort_int8).all()

    xt_scaled = ((xt - mean) / scale).astype(np.float32)
    with torch.inference_mode():
        emb = model.encode_beats(torch.from_numpy(xw), torch.from_numpy(xt_scaled))
        win_idxs, _, _ = build_strided_tile_plan(23, window, 1)
        pt_logits = model.forward_temporal(emb[torch.from_numpy(win_idxs)])[
            :, window // 2, :
        ].numpy()
    assert np.allclose(ort_fp32, pt_logits, atol=1e-4)


def test_eval_compression_ds2_expected_teacher_f1_arg():
    from src.training import eval_compression_ds2

    assert eval_compression_ds2.parse_args([]).expected_teacher_f1 is None
    assert eval_compression_ds2.parse_args(
        ["--expected-teacher-f1", "0.9186"]
    ).expected_teacher_f1 == pytest.approx(0.9186)
