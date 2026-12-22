"""Tests for clinical 6-head training resume, partial checkpoints, and plateau rollback."""

from __future__ import annotations

import numpy as np
import pytest
import torch


def test_clinical_resume_checkpoint_roundtrip_restores_optimizer_and_rng(tmp_path) -> None:
    from asyncwatchnet.app.training.clinical import (
        _build_clinical_optimizer,
        _load_member_resume_state,
        _save_member_partial_checkpoint,
    )
    from asyncwatchnet.core.models.clinical import AsyncWatchNetClinical

    torch.manual_seed(11)
    base_lrs = [1.0e-3, 1.15e-3]
    raw_src = AsyncWatchNetClinical(n_heads=6)
    ema_src = AsyncWatchNetClinical(n_heads=6)
    opt_src = _build_clinical_optimizer(raw_src, base_lrs)
    for p in raw_src.parameters():
        p.grad = torch.ones_like(p) * 0.01
    opt_src.step()
    rng_src = np.random.default_rng(4242)
    _ = rng_src.integers(0, 1000, size=5)
    expected_next_draw = rng_src.integers(0, 1000, size=5).tolist()

    # Re-create RNG at exact pre-draw state to save
    rng_save = np.random.default_rng(4242)
    _ = rng_save.integers(0, 1000, size=5)
    ckpt_file = str(tmp_path / "member1_partial.pt")
    best_sd = {k: v.detach().cpu().clone() for k, v in ema_src.state_dict().items()}

    _save_member_partial_checkpoint(
        ckpt_file,
        completed_epoch=4,
        finished=False,
        best_score=0.8842,
        best_epoch=3,
        best_sd=best_sd,
        raw_model=raw_src,
        ema_model=ema_src,
        optimizer=opt_src,
        ep_rng=rng_save,
        lr_scale=0.5,
        epochs_since_improve=1,
        epochs_since_lr_drop=2,
    )

    torch.manual_seed(99)
    raw_dst = AsyncWatchNetClinical(n_heads=6)
    ema_dst = AsyncWatchNetClinical(n_heads=6)
    opt_dst = _build_clinical_optimizer(raw_dst, base_lrs)
    rng_dst = np.random.default_rng(9999)

    rstate = _load_member_resume_state(ckpt_file, raw_dst, ema_dst, opt_dst, rng_dst, base_lrs=base_lrs)

    assert rstate["already_finished"] is False
    assert rstate["start_ep"] == 5
    assert rstate["best_epoch"] == 3
    assert rstate["best_score"] == pytest.approx(0.8842)
    assert rstate["lr_scale"] == pytest.approx(0.5)
    assert rstate["epochs_since_improve"] == 1
    assert rstate["epochs_since_lr_drop"] == 2
    assert len(opt_dst.state_dict()["state"]) == len(opt_src.state_dict()["state"])
    assert rng_dst.integers(0, 1000, size=5).tolist() == expected_next_draw
    for k, v in raw_src.state_dict().items():
        assert torch.equal(raw_dst.state_dict()[k], v)



def test_clinical_resume_checkpoint_is_all_or_nothing_on_corruption(tmp_path) -> None:
    from asyncwatchnet.app.training.clinical import _build_clinical_optimizer, _load_member_resume_state
    from asyncwatchnet.core.models.clinical import AsyncWatchNetClinical

    torch.manual_seed(17)
    base_lrs = [1.0e-3, 1.15e-3]
    valid_model = AsyncWatchNetClinical(n_heads=6)
    ckpt_file = str(tmp_path / "corrupt_ema.pt")
    torch.save(
        {
            "completed_epoch": 5,
            "finished": False,
            "model_sd": valid_model.state_dict(),
            "ema_sd": {"broken_key": torch.zeros(1)},
            "best_score": 0.91,
            "best_epoch": 4,
        },
        ckpt_file,
    )

    torch.manual_seed(29)
    live_raw = AsyncWatchNetClinical(n_heads=6)
    live_ema = AsyncWatchNetClinical(n_heads=6)
    live_opt = _build_clinical_optimizer(live_raw, base_lrs)
    live_rng = np.random.default_rng(777)
    orig_raw_sd = {k: v.clone() for k, v in live_raw.state_dict().items()}
    orig_ema_sd = {k: v.clone() for k, v in live_ema.state_dict().items()}
    orig_rng_state = live_rng.bit_generator.state

    rstate = _load_member_resume_state(ckpt_file, live_raw, live_ema, live_opt, live_rng, base_lrs=base_lrs)

    assert rstate["already_finished"] is False
    assert rstate["start_ep"] == 1
    assert rstate["best_score"] == -1.0
    assert live_rng.bit_generator.state == orig_rng_state
    for k, v in orig_raw_sd.items():
        assert torch.equal(live_raw.state_dict()[k], v)
    for k, v in orig_ema_sd.items():
        assert torch.equal(live_ema.state_dict()[k], v)



def test_clinical_resume_already_finished_uses_completed_epoch_for_stopped_epoch(tmp_path) -> None:
    from asyncwatchnet.app.training.clinical import _build_clinical_optimizer, _load_member_resume_state
    from asyncwatchnet.core.models.clinical import AsyncWatchNetClinical

    base_lrs = [1.0e-3, 1.15e-3]
    m = AsyncWatchNetClinical(n_heads=6)
    ckpt_file = str(tmp_path / "finished_member.pt")
    torch.save(
        {
            "completed_epoch": 19,
            "finished": True,
            "best_epoch": 13,
            "best_score": 0.9315,
            "best_sd": m.state_dict(),
        },
        ckpt_file,
    )

    rstate = _load_member_resume_state(
        ckpt_file,
        AsyncWatchNetClinical(n_heads=6),
        AsyncWatchNetClinical(n_heads=6),
        _build_clinical_optimizer(m, base_lrs),
        np.random.default_rng(1),
        base_lrs=base_lrs,
    )

    assert rstate["already_finished"] is True
    assert rstate["best_epoch"] == 13
    assert rstate["stopped_epoch"] == 19



def test_clinical_member_invokes_on_checkpoint_saved_every_epoch(tmp_path, monkeypatch) -> None:
    import asyncwatchnet.app.training.clinical as ct_mod
    from asyncwatchnet.app.training.clinical import _train_single_clinical_member

    class _TinyClinicalNet(torch.nn.Module):
        def __init__(self, n_heads: int = 6, slab_ab_drop_prob: float = 0.15) -> None:
            super().__init__()
            del slab_ab_drop_prob
            self.t0 = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, n_heads)

        def forward(self, xb, hlb, b10, lsqi, phi, all_lead4_mode=False):
            del hlb, b10, lsqi, phi, all_lead4_mode
            return self.head(self.t0(xb.mean(dim=-1)))

    monkeypatch.setattr(ct_mod, "AsyncWatchNetClinical", _TinyClinicalNet)
    monkeypatch.setattr(ct_mod, "maybe_compile_model", lambda m, _d, _b, _r: m)
    monkeypatch.setattr(
        ct_mod,
        "augment_clinical_batch_on_device",
        lambda x_pool, idx, *_a, seg_len=624, lead4_prob=1.0, **_kw: (
            torch.zeros((len(idx), 4, seg_len), dtype=torch.float32),
            torch.full((len(idx),), float(lead4_prob), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(ct_mod, "apply_linear_phase_fir_gpu", lambda xb, _k: xb)
    monkeypatch.setattr(
        ct_mod,
        "extract_beats_and_features_gpu",
        lambda xb, has_lead4=None: (
            torch.zeros((xb.shape[0], 10, 200)),
            torch.ones((xb.shape[0], 4)),
            torch.zeros((xb.shape[0], 150)),
        ),
    )
    monkeypatch.setattr(ct_mod, "infer_ensemble", lambda _ms, x, **_kw: np.full((len(x), 6), 0.25, dtype=np.float32))
    monkeypatch.setattr(
        ct_mod,
        "compute_dev_select_metrics",
        lambda _y, _p, _m=None: {"composite": 0.80, "acute_ste": 0.80, "active_isch": 0.80, "ste_vs_ber": 0.80, "acute_pericarditis": 0.80},
    )

    saved_calls: list[int] = []
    resume_file = str(tmp_path / "member_cb.pt")
    n_tr = 8
    _, _, hist = _train_single_clinical_member(
        member_num=1,
        n_members=1,
        seed=42,
        resume_file=resume_file,
        resume=False,
        output_tag="unit",
        device=torch.device("cpu"),
        runtime_cfg={"torch_compile_active": False},
        eff_bsz=4,
        infer_bsz=4,
        lr_batch_scale=1.0,
        eff_ema_decay=0.99,
        use_bf16=False,
        min_epochs=2,
        max_epochs=2,
        lr_patience=3,
        stop_patience=6,
        min_delta=0.0004,
        slab_ab_drop_prob=0.15,
        x_pool_t=torch.zeros((n_tr, 8, 2500), dtype=torch.float16),
        pool_on_gpu=False,
        best_starts_t=None,
        Y_tr_t=torch.zeros((n_tr, 6), dtype=torch.float32),
        M_tr_t=torch.ones((n_tr, 6), dtype=torch.float32),
        sw_tr_t=torch.ones((n_tr,), dtype=torch.float32),
        ptb_pool_idx=np.arange(n_tr, dtype=np.int64),
        mimic_pos_idx=np.zeros(0, dtype=np.int64),
        mimic_h45_idx=np.zeros(0, dtype=np.int64),
        mimic_other_neg_idx=np.zeros(0, dtype=np.int64),
        epoch_sample_budget=0,
        pos_weights_t=torch.ones(6, dtype=torch.float32),
        head_weights_t=torch.ones(6, dtype=torch.float32),
        nst_em_t=torch.zeros((2, 1000)),
        nst_ma_t=torch.zeros((2, 1000)),
        nst_bw_t=torch.zeros((2, 1000)),
        hpf_bank_3l=None,
        hpf_bank_4l=None,
        lpf_bank=None,
        frontend_lpf_kern=torch.ones(1),
        x_sel_4l=np.zeros((4, 4, 624), dtype=np.float32),
        x_sel_3l=np.zeros((4, 3, 624), dtype=np.float32),
        Y_sel=np.zeros((4, 6), dtype=np.float32),
        hpf_prob=0.0,
        best_sqi_train_prob=0.0,
        lead_gain_range=(1.0, 1.0),
        dry_wander_prob=0.0,
        loss_kwargs={},
        on_checkpoint_saved=lambda: saved_calls.append(1),
    )

    assert len(saved_calls) == 2
    assert hist["stopped_epoch"] == 2



def test_clinical_resume_finalizes_partial_checkpoint_at_or_above_max_epochs(tmp_path, monkeypatch) -> None:
    import asyncwatchnet.app.training.clinical as ct_mod
    from asyncwatchnet.app.training.clinical import (
        CheckpointStatus,
        _build_clinical_optimizer,
        _save_member_partial_checkpoint,
        _train_single_clinical_member,
    )

    class _TinyClinicalNet(torch.nn.Module):
        def __init__(self, n_heads: int = 6, slab_ab_drop_prob: float = 0.15) -> None:
            super().__init__()
            del slab_ab_drop_prob
            self.t0 = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, n_heads)

        def forward(self, xb, hlb, b10, lsqi, phi, all_lead4_mode=False):
            del hlb, b10, lsqi, phi, all_lead4_mode
            return self.head(self.t0(xb.mean(dim=-1)))

    monkeypatch.setattr(ct_mod, "AsyncWatchNetClinical", _TinyClinicalNet)
    monkeypatch.setattr(ct_mod, "maybe_compile_model", lambda m, _d, _b, _r: m)

    resume_file = str(tmp_path / "member_done_partial.pt")
    base_lrs = [1.0e-3, 1.15e-3]
    src_m = _TinyClinicalNet(n_heads=6)
    src_ema = _TinyClinicalNet(n_heads=6)
    src_opt = _build_clinical_optimizer(src_m, base_lrs)
    _save_member_partial_checkpoint(
        resume_file,
        completed_epoch=7,
        finished=False,
        best_score=0.9125,
        best_epoch=5,
        best_sd={k: v.detach().cpu().clone() for k, v in src_ema.state_dict().items()},
        raw_model=src_m,
        ema_model=src_ema,
        optimizer=src_opt,
        ep_rng=np.random.default_rng(123),
        lr_scale=0.5,
        epochs_since_improve=2,
        epochs_since_lr_drop=1,
    )

    saved_calls: list[int] = []
    _, _, hist = _train_single_clinical_member(
        member_num=1,
        n_members=1,
        seed=42,
        resume_file=resume_file,
        resume=True,
        output_tag="unit",
        device=torch.device("cpu"),
        runtime_cfg={"torch_compile_active": False},
        eff_bsz=4,
        infer_bsz=4,
        lr_batch_scale=1.0,
        eff_ema_decay=0.99,
        use_bf16=False,
        min_epochs=2,
        max_epochs=5,
        lr_patience=3,
        stop_patience=6,
        min_delta=0.0004,
        slab_ab_drop_prob=0.15,
        x_pool_t=torch.zeros((8, 8, 2500), dtype=torch.float16),
        pool_on_gpu=False,
        best_starts_t=None,
        Y_tr_t=torch.zeros((8, 6), dtype=torch.float32),
        M_tr_t=torch.ones((8, 6), dtype=torch.float32),
        sw_tr_t=torch.ones((8,), dtype=torch.float32),
        ptb_pool_idx=np.arange(8, dtype=np.int64),
        mimic_pos_idx=np.zeros(0, dtype=np.int64),
        mimic_h45_idx=np.zeros(0, dtype=np.int64),
        mimic_other_neg_idx=np.zeros(0, dtype=np.int64),
        epoch_sample_budget=0,
        pos_weights_t=torch.ones(6, dtype=torch.float32),
        head_weights_t=torch.ones(6, dtype=torch.float32),
        nst_em_t=torch.zeros((2, 1000)),
        nst_ma_t=torch.zeros((2, 1000)),
        nst_bw_t=torch.zeros((2, 1000)),
        hpf_bank_3l=None,
        hpf_bank_4l=None,
        lpf_bank=None,
        frontend_lpf_kern=torch.ones(1),
        x_sel_4l=np.zeros((4, 4, 624), dtype=np.float32),
        x_sel_3l=np.zeros((4, 3, 624), dtype=np.float32),
        Y_sel=np.zeros((4, 6), dtype=np.float32),
        hpf_prob=0.0,
        best_sqi_train_prob=0.0,
        lead_gain_range=(1.0, 1.0),
        dry_wander_prob=0.0,
        loss_kwargs={},
        on_checkpoint_saved=lambda: saved_calls.append(1),
    )

    saved = torch.load(resume_file, map_location="cpu", weights_only=False)
    assert hist["stopped_epoch"] == 7
    assert hist["best_epoch"] == 5
    assert saved["finished"] is True
    assert saved["status"] == CheckpointStatus.COMPLETED.value
    assert saved["completed_epoch"] == 7
    assert len(saved_calls) == 1



def test_clinical_plateau_rollback_skips_untrained_epoch0_when_sel_score_is_nan(
    tmp_path, monkeypatch, capsys
) -> None:
    import asyncwatchnet.app.training.clinical as ct_mod
    from asyncwatchnet.app.training.clinical import _train_single_clinical_member

    class _TinyClinicalNet(torch.nn.Module):
        def __init__(self, n_heads: int = 6, slab_ab_drop_prob: float = 0.15) -> None:
            super().__init__()
            del slab_ab_drop_prob
            self.t0 = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, n_heads)

        def forward(self, xb, hlb, b10, lsqi, phi, all_lead4_mode=False):
            del hlb, b10, lsqi, phi, all_lead4_mode
            return self.head(self.t0(xb.mean(dim=-1)))

    monkeypatch.setattr(ct_mod, "AsyncWatchNetClinical", _TinyClinicalNet)
    monkeypatch.setattr(ct_mod, "maybe_compile_model", lambda m, _d, _b, _r: m)
    monkeypatch.setattr(
        ct_mod,
        "augment_clinical_batch_on_device",
        lambda x_pool, idx, *_a, seg_len=624, lead4_prob=1.0, **_kw: (
            torch.ones((len(idx), 4, seg_len), dtype=torch.float32),
            torch.full((len(idx),), float(lead4_prob), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(ct_mod, "apply_linear_phase_fir_gpu", lambda xb, _k: xb)
    monkeypatch.setattr(
        ct_mod,
        "extract_beats_and_features_gpu",
        lambda xb, has_lead4=None: (
            torch.zeros((xb.shape[0], 10, 200)),
            torch.ones((xb.shape[0], 4)),
            torch.zeros((xb.shape[0], 150)),
        ),
    )
    monkeypatch.setattr(ct_mod, "infer_ensemble", lambda _ms, x, **_kw: np.full((len(x), 6), 0.25, dtype=np.float32))
    monkeypatch.setattr(
        ct_mod,
        "compute_dev_select_metrics",
        lambda _y, _p, _m=None: {
            "composite": float("nan"),
            "acute_ste": float("nan"),
            "active_isch": float("nan"),
            "ste_vs_ber": float("nan"),
            "acute_pericarditis": float("nan"),
        },
    )

    resume_file = str(tmp_path / "member_nan.pt")
    n_tr = 8
    _train_single_clinical_member(
        member_num=1,
        n_members=1,
        seed=42,
        resume_file=resume_file,
        resume=False,
        output_tag="unit",
        device=torch.device("cpu"),
        runtime_cfg={"torch_compile_active": False},
        eff_bsz=4,
        infer_bsz=4,
        lr_batch_scale=1.0,
        eff_ema_decay=0.99,
        use_bf16=False,
        min_epochs=6,
        max_epochs=5,
        lr_patience=2,
        stop_patience=10,
        min_delta=0.0004,
        slab_ab_drop_prob=0.15,
        x_pool_t=torch.zeros((n_tr, 8, 2500), dtype=torch.float16),
        pool_on_gpu=False,
        best_starts_t=None,
        Y_tr_t=torch.ones((n_tr, 6), dtype=torch.float32),
        M_tr_t=torch.ones((n_tr, 6), dtype=torch.float32),
        sw_tr_t=torch.ones((n_tr,), dtype=torch.float32),
        ptb_pool_idx=np.arange(n_tr, dtype=np.int64),
        mimic_pos_idx=np.zeros(0, dtype=np.int64),
        mimic_h45_idx=np.zeros(0, dtype=np.int64),
        mimic_other_neg_idx=np.zeros(0, dtype=np.int64),
        epoch_sample_budget=0,
        pos_weights_t=torch.ones(6, dtype=torch.float32),
        head_weights_t=torch.ones(6, dtype=torch.float32),
        nst_em_t=torch.zeros((2, 1000)),
        nst_ma_t=torch.zeros((2, 1000)),
        nst_bw_t=torch.zeros((2, 1000)),
        hpf_bank_3l=None,
        hpf_bank_4l=None,
        lpf_bank=None,
        frontend_lpf_kern=torch.ones(1),
        x_sel_4l=np.zeros((4, 4, 624), dtype=np.float32),
        x_sel_3l=np.zeros((4, 3, 624), dtype=np.float32),
        Y_sel=np.zeros((4, 6), dtype=np.float32),
        hpf_prob=0.0,
        best_sqi_train_prob=0.0,
        lead_gain_range=(1.0, 1.0),
        dry_wander_prob=0.0,
        loss_kwargs={},
    )

    out_txt = capsys.readouterr().out
    saved = torch.load(resume_file, map_location="cpu", weights_only=False)
    assert "skip rollback: no finite best" in out_txt
    assert saved["best_epoch"] == 0
    assert not torch.equal(saved["model_sd"]["head.bias"], saved["best_sd"]["head.bias"])



def test_clinical_resume_logs_warning_on_corrupt_checkpoint_and_resuming_message(
    tmp_path, monkeypatch, caplog, capsys
) -> None:
    import logging

    import asyncwatchnet.app.training.clinical as ct_mod
    from asyncwatchnet.app.training.clinical import (
        _build_clinical_optimizer,
        _load_member_resume_state,
        _save_member_partial_checkpoint,
        _train_single_clinical_member,
    )
    from asyncwatchnet.core.models.clinical import AsyncWatchNetClinical

    corrupt_file = tmp_path / "corrupt.pt"
    corrupt_file.write_bytes(b"corrupt-bytes")
    base_lrs = [1.0e-3, 1.15e-3]
    m_live = AsyncWatchNetClinical(n_heads=6)
    with caplog.at_level(logging.WARNING, logger="asyncwatchnet.app.training.clinical"):
        rstate = _load_member_resume_state(
            str(corrupt_file),
            m_live,
            AsyncWatchNetClinical(n_heads=6),
            _build_clinical_optimizer(m_live, base_lrs),
            np.random.default_rng(1),
            base_lrs=base_lrs,
        )
    assert rstate["start_ep"] == 1
    assert any("Corrupt or unreadable clinical resume checkpoint" in rec.message for rec in caplog.records)

    class _TinyClinicalNet(torch.nn.Module):
        def __init__(self, n_heads: int = 6, slab_ab_drop_prob: float = 0.15) -> None:
            super().__init__()
            del slab_ab_drop_prob
            self.t0 = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, n_heads)

        def forward(self, xb, hlb, b10, lsqi, phi, all_lead4_mode=False):
            del hlb, b10, lsqi, phi, all_lead4_mode
            return self.head(self.t0(xb.mean(dim=-1)))

    monkeypatch.setattr(ct_mod, "AsyncWatchNetClinical", _TinyClinicalNet)
    monkeypatch.setattr(ct_mod, "maybe_compile_model", lambda m, _d, _b, _r: m)
    monkeypatch.setattr(
        ct_mod,
        "augment_clinical_batch_on_device",
        lambda x_pool, idx, *_a, seg_len=624, lead4_prob=1.0, **_kw: (
            torch.zeros((len(idx), 4, seg_len), dtype=torch.float32),
            torch.full((len(idx),), float(lead4_prob), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(ct_mod, "apply_linear_phase_fir_gpu", lambda xb, _k: xb)
    monkeypatch.setattr(
        ct_mod,
        "extract_beats_and_features_gpu",
        lambda xb, has_lead4=None: (
            torch.zeros((xb.shape[0], 10, 200)),
            torch.ones((xb.shape[0], 4)),
            torch.zeros((xb.shape[0], 150)),
        ),
    )
    monkeypatch.setattr(ct_mod, "infer_ensemble", lambda _ms, x, **_kw: np.full((len(x), 6), 0.25, dtype=np.float32))
    monkeypatch.setattr(
        ct_mod,
        "compute_dev_select_metrics",
        lambda _y, _p, _m=None: {"composite": 0.80, "acute_ste": 0.80, "active_isch": 0.80, "ste_vs_ber": 0.80, "acute_pericarditis": 0.80},
    )

    partial_file = str(tmp_path / "member_ep1.pt")
    tm = _TinyClinicalNet(n_heads=6)
    te = _TinyClinicalNet(n_heads=6)
    _save_member_partial_checkpoint(
        partial_file,
        completed_epoch=1,
        finished=False,
        best_score=0.75,
        best_epoch=1,
        best_sd={k: v.detach().cpu().clone() for k, v in te.state_dict().items()},
        raw_model=tm,
        ema_model=te,
        optimizer=_build_clinical_optimizer(tm, base_lrs),
        ep_rng=np.random.default_rng(7),
        lr_scale=1.0,
        epochs_since_improve=0,
        epochs_since_lr_drop=0,
    )

    _train_single_clinical_member(
        member_num=1,
        n_members=1,
        seed=42,
        resume_file=partial_file,
        resume=True,
        output_tag="unit",
        device=torch.device("cpu"),
        runtime_cfg={"torch_compile_active": False},
        eff_bsz=4,
        infer_bsz=4,
        lr_batch_scale=1.0,
        eff_ema_decay=0.99,
        use_bf16=False,
        min_epochs=2,
        max_epochs=2,
        lr_patience=3,
        stop_patience=6,
        min_delta=0.0004,
        slab_ab_drop_prob=0.15,
        x_pool_t=torch.zeros((8, 8, 2500), dtype=torch.float16),
        pool_on_gpu=False,
        best_starts_t=None,
        Y_tr_t=torch.zeros((8, 6), dtype=torch.float32),
        M_tr_t=torch.ones((8, 6), dtype=torch.float32),
        sw_tr_t=torch.ones((8,), dtype=torch.float32),
        ptb_pool_idx=np.arange(8, dtype=np.int64),
        mimic_pos_idx=np.zeros(0, dtype=np.int64),
        mimic_h45_idx=np.zeros(0, dtype=np.int64),
        mimic_other_neg_idx=np.zeros(0, dtype=np.int64),
        epoch_sample_budget=0,
        pos_weights_t=torch.ones(6, dtype=torch.float32),
        head_weights_t=torch.ones(6, dtype=torch.float32),
        nst_em_t=torch.zeros((2, 1000)),
        nst_ma_t=torch.zeros((2, 1000)),
        nst_bw_t=torch.zeros((2, 1000)),
        hpf_bank_3l=None,
        hpf_bank_4l=None,
        lpf_bank=None,
        frontend_lpf_kern=torch.ones(1),
        x_sel_4l=np.zeros((4, 4, 624), dtype=np.float32),
        x_sel_3l=np.zeros((4, 3, 624), dtype=np.float32),
        Y_sel=np.zeros((4, 6), dtype=np.float32),
        hpf_prob=0.0,
        best_sqi_train_prob=0.0,
        lead_gain_range=(1.0, 1.0),
        dry_wander_prob=0.0,
        loss_kwargs={},
    )

    out_txt = capsys.readouterr().out
    assert "Resuming from epoch 2" in out_txt
    assert "Starting from scratch" not in out_txt


def test_close_memmap_releases_underlying_mmap_handle(tmp_path) -> None:
    from . import clinical as ct_mod

    arr_path = tmp_path / "fold_test.npy"
    np.save(arr_path, np.zeros((4, 3), dtype=np.float32))
    mm = np.load(arr_path, mmap_mode="r")
    assert getattr(mm, "_mmap", None) is not None
    assert not mm._mmap.closed

    ct_mod._close_memmap(mm)
    assert mm._mmap.closed
    # Idempotent on already-closed memmap and non-memmap arrays
    ct_mod._close_memmap(mm)
    ct_mod._close_memmap(np.zeros((2, 2), dtype=np.float32))


def test_stem_stopband_penalty_separates_lowpass_from_nyquist_and_is_scale_invariant() -> None:
    """Stopband >42 Hz penalty must penalize Nyquist kernels near 1.0, spare DC low-pass near 0.0, and stay scale-invariant."""
    from asyncwatchnet.app.training.clinical import _build_stopband_energy_matrix, _stem_stopband_penalty
    from asyncwatchnet.core.models.clinical import AsyncWatchNetClinical

    model = AsyncWatchNetClinical(n_heads=6)
    s_by_k = {5: _build_stopband_energy_matrix(5), 11: _build_stopband_energy_matrix(11)}

    # Pure DC low-pass kernels -> very small >42 Hz stopband fraction
    with torch.no_grad():
        for name in ("t0", "t1", "t2", "t3"):
            stem = getattr(model, name)[0]
            stem.b1.weight.fill_(1.0)
            stem.b2.weight.fill_(1.0)
    pen_dc = float(_stem_stopband_penalty(model, s_by_k).item())
    assert pen_dc < 0.08, f"Expected DC low-pass stopband fraction < 0.08, got {pen_dc:.4f}"

    # Pure Nyquist alternating [+1, -1, ...] kernels -> stopband fraction near 1.0
    with torch.no_grad():
        for name in ("t0", "t1", "t2", "t3"):
            stem = getattr(model, name)[0]
            for conv in (stem.b1, stem.b2):
                k = conv.weight.shape[-1]
                alt = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(k)], dtype=torch.float32)
                conv.weight.copy_(alt.view(1, 1, k).expand_as(conv.weight))
    pen_nyq = _stem_stopband_penalty(model, s_by_k)
    assert float(pen_nyq.item()) > 0.90, f"Expected Nyquist stopband fraction > 0.90, got {float(pen_nyq.item()):.4f}"

    # Scale invariance under BatchNorm weight scaling (25x weights -> identical penalty)
    with torch.no_grad():
        for name in ("t0", "t1", "t2", "t3"):
            stem = getattr(model, name)[0]
            stem.b1.weight.mul_(25.0)
            stem.b2.weight.mul_(25.0)
    pen_scaled = float(_stem_stopband_penalty(model, s_by_k).item())
    assert abs(pen_scaled - float(pen_nyq.item())) < 1e-5

    # Differentiable with finite gradients on stem kernels
    model.zero_grad(set_to_none=True)
    # Perturb slightly off pure eigenvector so gradient is non-zero
    with torch.no_grad():
        model.t0[0].b1.weight.add_(0.15)
    loss = _stem_stopband_penalty(model, s_by_k)
    loss.backward()
    assert model.t0[0].b1.weight.grad is not None and torch.isfinite(model.t0[0].b1.weight.grad).all()
    assert float(model.t0[0].b1.weight.grad.abs().max().item()) > 0.0


def test_refresh_ema_bn_stats_updates_buffers_and_rolls_back_atomically_on_error(monkeypatch) -> None:
    """_refresh_ema_bn_stats must refresh BN running stats with Dropout OFF and roll back cleanly if forward raises."""
    import asyncwatchnet.app.training.clinical as ct_mod

    class _BnDropNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(4, momentum=0.1)
            self.drop = torch.nn.Dropout(p=0.5)
            self.drop_was_training: list[bool] = []
            self.fail_on_call: int = -1
            self.calls: int = 0

        def forward(self, xb, hlb, b10, lsqi, phi, all_lead4_mode=False):
            del hlb, b10, lsqi, phi, all_lead4_mode
            self.calls += 1
            self.drop_was_training.append(self.drop.training)
            if self.fail_on_call > 0 and self.calls >= self.fail_on_call:
                raise RuntimeError("simulated bn refresh crash")
            return self.drop(self.bn(xb))

    monkeypatch.setattr(
        ct_mod,
        "augment_clinical_batch_on_device",
        lambda _xp, idx, *_a, seg_len=624, lead4_prob=1.0, **_kw: (
            torch.full((len(idx), 4, seg_len), 3.0, dtype=torch.float32),
            torch.full((len(idx),), float(lead4_prob), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(ct_mod, "apply_linear_phase_fir_gpu", lambda xb, _k: xb)
    monkeypatch.setattr(
        ct_mod,
        "extract_beats_and_features_gpu",
        lambda xb, has_lead4=None: (
            torch.zeros((xb.shape[0], 10, 200)),
            torch.ones((xb.shape[0], 4)),
            torch.zeros((xb.shape[0], 150)),
        ),
    )

    net = _BnDropNet().eval()
    common_kw = dict(
        ep_idx_t=torch.arange(16, dtype=torch.long),
        eff_bsz=4,
        x_pool_t=torch.zeros((16, 8, 2500), dtype=torch.float16),
        nst_em_t=torch.zeros((2, 1000)),
        nst_ma_t=torch.zeros((2, 1000)),
        nst_bw_t=torch.zeros((2, 1000)),
        hpf_bank_3l=None,
        hpf_bank_4l=None,
        lpf_bank=None,
        frontend_lpf_kern=torch.ones(1),
        device=torch.device("cpu"),
        dev_gen=torch.Generator().manual_seed(7),
        best_starts_t=None,
        best_sqi_train_prob=0.0,
        hpf_prob=0.0,
        lead_gain_range=(1.0, 1.0),
        dry_wander_prob=0.0,
        use_bf16=False,
        n_batches=4,
    )

    ct_mod._refresh_ema_bn_stats(net, **common_kw)
    assert net.calls == 4
    assert all(not t for t in net.drop_was_training), "Dropout must remain OFF during EMA BN refresh!"
    assert net.training is False and net.bn.training is False
    assert net.bn.momentum == pytest.approx(0.1)
    assert net.bn.running_mean is not None and torch.allclose(net.bn.running_mean, torch.full((4,), 3.0), atol=1e-5)

    # Atomic rollback on exception mid-refresh
    assert net.bn.running_mean is not None and net.bn.running_var is not None
    saved_mean = net.bn.running_mean.clone()
    saved_var = net.bn.running_var.clone()
    net.calls = 0
    net.fail_on_call = 2
    with pytest.raises(RuntimeError, match="simulated bn refresh crash"):
        ct_mod._refresh_ema_bn_stats(net, **common_kw)
    assert net.training is False and net.bn.training is False
    assert net.bn.momentum == pytest.approx(0.1)
    assert torch.equal(net.bn.running_mean, saved_mean)
    assert torch.equal(net.bn.running_var, saved_var)



