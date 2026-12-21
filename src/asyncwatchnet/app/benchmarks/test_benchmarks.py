"""Tests for Pareto/comparator/ablation benchmarks, experiment resume, and window/brady helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from asyncwatchnet.app.benchmarks.comparators import (
    _infer_generic_4ch_best_sqi,
    _train_single_6head_variant,
)
from asyncwatchnet.core.models.baselines import (
    PARETO_LEAD_CONFIGS,
    AblatedAsyncWatchNet,
    Han2021AsyncCrossLeadBaseline,
    KLeadSequentialNet,
    LightX3ECGSequentialBaseline,
    SEResNet18PerLeadBaseline,
    Simultaneous12LeadHospitalCeiling,
    SyncWatchNetControl,
)
from asyncwatchnet.core.signal.dsp import (
    reconstruct_simultaneous_12lead_from_bip8,
    slice_disjoint_klead_windows_np,
)


@pytest.mark.parametrize("cfg_name,ch_idx", list(PARETO_LEAD_CONFIGS.items()))
def test_pareto_klead_forward_output_shape(cfg_name: str, ch_idx: tuple[int, ...]) -> None:
    rng = np.random.default_rng(101)
    b8_np = rng.standard_normal((3, 8, 2500)).astype(np.float32)
    xk = slice_disjoint_klead_windows_np(b8_np[:, list(ch_idx), :], seg_len=624)
    model = KLeadSequentialNet(n_leads=len(ch_idx), n_heads=6).eval()

    with torch.no_grad():
        out = model(torch.from_numpy(xk))

    assert xk.shape == (3, len(ch_idx), 624), cfg_name
    assert out.shape == (3, 6), cfg_name



def test_simultaneous_12lead_ceiling_forward_shape() -> None:
    rng = np.random.default_rng(102)
    b8_np = rng.standard_normal((3, 8, 2500)).astype(np.float32)
    model = Simultaneous12LeadHospitalCeiling(n_heads=6).eval()

    with torch.no_grad():
        x12 = reconstruct_simultaneous_12lead_from_bip8(torch.from_numpy(b8_np))
        out12 = model(x12)

    assert out12.shape == (3, 6) and torch.isfinite(out12).all()



@pytest.mark.parametrize(
    "baseline_cls",
    [
        Han2021AsyncCrossLeadBaseline,
        LightX3ECGSequentialBaseline,
        SEResNet18PerLeadBaseline,
        SyncWatchNetControl,
    ],
)
def test_external_comparator_baseline_forward(baseline_cls) -> None:
    gen = torch.Generator().manual_seed(103)
    x4 = torch.randn((4, 4, 624), generator=gen)
    hl4 = torch.tensor([1.0, 0.0, 1.0, 0.0])
    model = baseline_cls().eval()

    with torch.no_grad():
        y = model(x4, hl4)

    assert y.shape == (4, 6) and torch.isfinite(y).all()



@pytest.mark.parametrize(
    "ablation_kwargs",
    [
        dict(active_slabs=("A",)),
        dict(active_slabs=("A", "B", "C")),
        dict(active_slabs=("A", "B", "D")),
        dict(right_handed_vcg_z=True),
        dict(beat_channel_mode="virtual_wct_8ch_only"),
        dict(beat_channel_mode="virtual_wct_8ch_rr_warped"),
        dict(beat_channel_mode="raw_bipolar_4ch_only"),
        dict(apply_frontend_fir=False),
    ],
)
def test_single_factor_ablation_variant_forward(ablation_kwargs: dict) -> None:
    gen = torch.Generator().manual_seed(104)
    x4 = torch.randn((4, 4, 624), generator=gen)
    hl4 = torch.tensor([1.0, 0.0, 1.0, 0.0])
    model = AblatedAsyncWatchNet(**ablation_kwargs).eval()

    with torch.no_grad():
        y = model(x4, hl4)

    assert y.shape == (4, 6) and torch.isfinite(y).all()



@pytest.fixture
def synthetic_6head_bundle(tmp_path):
    rng = np.random.default_rng(7)
    n_tr, n_f9, n_f10 = 24, 30, 24
    y_tr = np.zeros((n_tr, 6), dtype=np.float32)
    y_tr[:6, 0] = 1.0
    y_tr[6:10, 4] = 1.0
    y_f9 = np.zeros((n_f9, 6), dtype=np.float32)
    y_f9[:6, 0] = 1.0
    y_f9[10:16, 0] = 1.0
    y_f9[20:26, 0] = 1.0
    sub_f9 = np.array(["dev_select"] * 10 + ["conformal_cal"] * 10 + ["dev_eval"] * 10)
    y_f10 = np.zeros((n_f10, 6), dtype=np.float32)
    y_f10[:5, 0] = 1.0
    df_f10 = pd.DataFrame(
        {
            "patient_id": np.arange(n_f10),
            "is_acute": (y_f10[:, 0] == 1.0).astype(int),
            "is_mi": (y_f10[:, 0] == 1.0).astype(int),
        }
    )
    return {
        "cache_dir": str(tmp_path),
        "mimic_dir": str(tmp_path),
        "nstdb": {
            "em": rng.normal(0.0, 0.05, size=(2, 4000)).astype(np.float32),
            "ma": rng.normal(0.0, 0.05, size=(2, 4000)).astype(np.float32),
            "bw": rng.normal(0.0, 0.05, size=(2, 4000)).astype(np.float32),
        },
        "has_mimic": False,
        "x_pool_t": torch.from_numpy(rng.normal(0.0, 0.3, size=(n_tr, 8, 2500)).astype(np.float16)),
        "pool_on_gpu": False,
        "best_starts_t": torch.zeros((n_tr, 8), dtype=torch.int16),
        "Y_tr": y_tr,
        "M_tr": np.ones_like(y_tr),
        "sw_tr": np.ones(n_tr, dtype=np.float32),
        "n_ptb_tr": n_tr,
        "bip8_f9": rng.normal(0.0, 0.3, size=(n_f9, 8, 2500)).astype(np.float32),
        "Y_f9": y_f9,
        "M_f9": np.ones_like(y_f9),
        "sub_f9": sub_f9,
        "f8_splits": {},
        "df_f10": df_f10,
        "bip8_f10": rng.normal(0.0, 0.3, size=(n_f10, 8, 2500)).astype(np.float32),
        "Y_f10": y_f10,
        "M_f10": np.ones_like(y_f10),
    }



def test_pareto_4lead_trainer_runs_without_4ch_argument_collision(synthetic_6head_bundle, tmp_path) -> None:
    """1-arg 4-lead Pareto model must train cleanly with uniform K-lead augmentation."""
    def _infer_4k(m, b8, d):
        xk = slice_disjoint_klead_windows_np(b8[:, [0, 1, 3, 5], :], 624)
        sq = np.full((len(xk), 4), 0.90, dtype=np.float32)
        with torch.no_grad():
            lg = m(torch.from_numpy(xk).to(d)).numpy()
        return lg, sq

    _, summary = _train_single_6head_variant(
        "unit_pareto_4L",
        lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], None),
        _infer_4k,
        synthetic_6head_bundle,
        str(tmp_path),
        torch.device("cpu"),
        epochs=1,
        batch_size=12,
        use_4ch_v4_augment=False,
        klead_augment_channels=(0, 1, 3, 5),
        resume=False,
    )

    assert "ptbxl_f10" in summary["cohorts"]



def test_dual_mode_baseline_trains_4lead_and_reuses_weights_for_3lead(synthetic_6head_bundle, tmp_path) -> None:
    """Dual-mode baseline must train once in 4L mode and reuse weights cleanly for 3L calibration/evaluation."""
    dev = torch.device("cpu")
    model_4l, summary_4l = _train_single_6head_variant(
        "unit_han_4l",
        lambda: Han2021AsyncCrossLeadBaseline(max_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], torch.ones(r8.shape[0])),
        lambda m, b8, d: _infer_generic_4ch_best_sqi(m, b8, d, has_l4=True),
        synthetic_6head_bundle,
        str(tmp_path),
        dev,
        epochs=1,
        batch_size=12,
        eval_has_lead4=True,
        resume=False,
    )

    _, summary_3l = _train_single_6head_variant(
        "unit_han_3l",
        lambda: Han2021AsyncCrossLeadBaseline(max_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], torch.zeros(r8.shape[0])),
        lambda m, b8, d: _infer_generic_4ch_best_sqi(m, b8, d, has_l4=False),
        synthetic_6head_bundle,
        str(tmp_path),
        dev,
        epochs=1,
        batch_size=12,
        eval_has_lead4=False,
        reuse_trained_model=model_4l,
        resume=False,
    )

    assert summary_3l["conformal"]["mode"] == "exp_unit_han_3l"
    assert summary_4l["conformal"]["mode"] == "exp_unit_han_4l"
    assert "ptbxl_f10" in summary_3l["cohorts"] and "ptbxl_f10" in summary_4l["cohorts"]



def test_merge_triage_dicts_preserves_all_triage_keys() -> None:
    from asyncwatchnet.app.benchmarks.window_brady import _merge_triage_dicts

    primary = {
        "gate_pass": np.array([True, False]),
        "pred_safe": np.array([True, False]),
        "pred_alert": np.array([False, False]),
        "pred_indet": np.array([False, True]),
        "urgent_pericarditis": np.array([False, False]),
        "possible_ber_mimic_indet": np.array([False, False]),
        "safe_ste": np.array([True, False]),
        "safe_isch": np.array([True, False]),
    }
    backup = {
        "gate_pass": np.array([False, True]),
        "pred_safe": np.array([False, True]),
        "pred_alert": np.array([False, False]),
        "pred_indet": np.array([True, False]),
        "urgent_pericarditis": np.array([False, True]),
        "possible_ber_mimic_indet": np.array([False, True]),
        "safe_ste": np.array([False, True]),
        "safe_isch": np.array([False, True]),
    }

    merged = _merge_triage_dicts(~primary["gate_pass"], primary, backup)

    assert set(merged.keys()) == set(primary.keys())
    assert merged["gate_pass"].tolist() == [True, True]
    assert merged["pred_indet"].tolist() == [False, False]
    assert merged["urgent_pericarditis"].tolist() == [False, True]
    assert merged["possible_ber_mimic_indet"].tolist() == [False, True]
    assert merged["safe_ste"].tolist() == [True, True]
    assert merged["safe_isch"].tolist() == [True, True]



def test_experiment_variant_resumes_from_per_epoch_partial_checkpoint(
    synthetic_6head_bundle, tmp_path, monkeypatch
) -> None:
    import asyncwatchnet.app.benchmarks.comparators as exp_mod
    from asyncwatchnet.app.benchmarks.comparators import _save_experiment_partial_checkpoint

    def _infer_4k(m, b8, d):
        xk = slice_disjoint_klead_windows_np(b8[:, [0, 1, 3, 5], :], 624)
        sq = np.full((len(xk), 4), 0.90, dtype=np.float32)
        with torch.no_grad():
            lg = m(torch.from_numpy(xk).to(d)).numpy()
        return lg, sq

    variant_name = "unit_resume_4L"
    ckpt_path = tmp_path / f"v43_exp_{variant_name}.pt"
    init_m = KLeadSequentialNet(n_leads=4, n_heads=6)
    init_ema = KLeadSequentialNet(n_leads=4, n_heads=6)
    init_opt = torch.optim.AdamW(init_m.parameters(), lr=1e-3, weight_decay=3e-4)
    _save_experiment_partial_checkpoint(
        str(ckpt_path),
        completed_epoch=1,
        model=init_m,
        ema_model=init_ema,
        opt=init_opt,
        best_score=0.9123,
        best_sd={k: v.detach().cpu().clone() for k, v in init_ema.state_dict().items()},
    )

    ran_epochs: list[int] = []
    real_run_epoch = exp_mod._run_experiment_train_epoch

    def _spy_run_epoch(**kwargs):
        ran_epochs.append(int(kwargs["ep"]))
        return real_run_epoch(**kwargs)

    monkeypatch.setattr(exp_mod, "_run_experiment_train_epoch", _spy_run_epoch)

    _, summary = _train_single_6head_variant(
        variant_name,
        lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], None),
        _infer_4k,
        synthetic_6head_bundle,
        str(tmp_path),
        torch.device("cpu"),
        epochs=2,
        batch_size=12,
        use_4ch_v4_augment=False,
        klead_augment_channels=(0, 1, 3, 5),
        resume=True,
    )

    saved_final = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ran_epochs == [2]
    assert saved_final["finished"] is True
    assert saved_final["completed_epoch"] == 2
    assert summary["best_dev_select_composite"] >= 0.9123



def test_experiment_variant_recovers_cleanly_from_corrupt_partial_checkpoint(
    synthetic_6head_bundle, tmp_path
) -> None:
    def _infer_4k(m, b8, d):
        xk = slice_disjoint_klead_windows_np(b8[:, [0, 1, 3, 5], :], 624)
        sq = np.full((len(xk), 4), 0.90, dtype=np.float32)
        with torch.no_grad():
            lg = m(torch.from_numpy(xk).to(d)).numpy()
        return lg, sq

    variant_name = "unit_corrupt_4L"
    ckpt_path = tmp_path / f"v43_exp_{variant_name}.pt"
    ckpt_path.write_bytes(b"not-a-valid-torch-checkpoint")

    _, summary = _train_single_6head_variant(
        variant_name,
        lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], None),
        _infer_4k,
        synthetic_6head_bundle,
        str(tmp_path),
        torch.device("cpu"),
        epochs=1,
        batch_size=12,
        use_4ch_v4_augment=False,
        klead_augment_channels=(0, 1, 3, 5),
        resume=True,
    )

    saved_final = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert saved_final["finished"] is True
    assert "ptbxl_f10" in summary["cohorts"]



def test_sqi_fallback_mask_adopts_backup_only_when_backup_passes_gate() -> None:
    from asyncwatchnet.app.benchmarks.window_brady import _select_sqi_fallback_mask

    primary_tri = {"gate_pass": np.array([True, False, False, True])}
    backup_tri = {"gate_pass": np.array([True, True, False, False])}

    use_bk = _select_sqi_fallback_mask(primary_tri, backup_tri)

    assert use_bk.tolist() == [False, True, False, False]



def test_experiment_checkpoint_unified_schema_rng_roundtrip_and_corrupt_warning(tmp_path, caplog) -> None:
    import logging

    from asyncwatchnet.app.benchmarks.comparators import (
        CheckpointStatus,
        _load_experiment_partial_resume,
        _save_experiment_partial_checkpoint,
    )

    ckpt_path = str(tmp_path / "exp_partial.pt")
    m_src = KLeadSequentialNet(n_leads=4, n_heads=6)
    ema_src = KLeadSequentialNet(n_leads=4, n_heads=6)
    opt_src = torch.optim.AdamW(m_src.parameters(), lr=1e-3, weight_decay=3e-4)
    rng_ref = np.random.default_rng(555)
    _ = rng_ref.integers(0, 1000, size=4)
    expected_draw = rng_ref.integers(0, 1000, size=4).tolist()

    rng_save = np.random.default_rng(555)
    _ = rng_save.integers(0, 1000, size=4)
    _save_experiment_partial_checkpoint(
        ckpt_path,
        completed_epoch=3,
        model=m_src,
        ema_model=ema_src,
        opt=opt_src,
        best_score=0.8765,
        best_sd={k: v.detach().cpu().clone() for k, v in ema_src.state_dict().items()},
        ep_rng=rng_save,
    )

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("status", "completed_epoch", "finished", "ema_state_dict", "best_sd", "best_score", "ep_rng_state"):
        assert key in saved
    assert saved["status"] == CheckpointStatus.RUNNING.value
    assert saved["finished"] is False

    m_dst = KLeadSequentialNet(n_leads=4, n_heads=6)
    ema_dst = KLeadSequentialNet(n_leads=4, n_heads=6)
    opt_dst = torch.optim.AdamW(m_dst.parameters(), lr=1e-3, weight_decay=3e-4)
    rng_dst = np.random.default_rng(999)
    start_ep, best_score, _ = _load_experiment_partial_resume(
        ckpt_path,
        lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
        m_dst,
        ema_dst,
        opt_dst,
        lr=1e-3,
        ep_rng=rng_dst,
    )

    assert start_ep == 4
    assert best_score == pytest.approx(0.8765)
    assert rng_dst.integers(0, 1000, size=4).tolist() == expected_draw

    bad_path = tmp_path / "exp_corrupt.pt"
    bad_path.write_bytes(b"invalid-checkpoint")
    with caplog.at_level(logging.WARNING, logger="asyncwatchnet.app.benchmarks.comparators"):
        s_ep, b_sc, _ = _load_experiment_partial_resume(
            str(bad_path),
            lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
            m_dst,
            ema_dst,
            opt_dst,
            lr=1e-3,
            ep_rng=rng_dst,
        )
    assert s_ep == 1 and b_sc == -1.0
    assert any("Corrupt or unreadable partial experiment checkpoint" in rec.message for rec in caplog.records)



def test_experiment_reuse_trained_model_ignores_stale_finished_checkpoint_on_disk(
    synthetic_6head_bundle, tmp_path
) -> None:
    from asyncwatchnet.app.benchmarks.comparators import CheckpointStatus

    def _infer_4k(m, b8, d):
        xk = slice_disjoint_klead_windows_np(b8[:, [0, 1, 3, 5], :], 624)
        sq = np.full((len(xk), 4), 0.90, dtype=np.float32)
        with torch.no_grad():
            lg = m(torch.from_numpy(xk).to(d)).numpy()
        return lg, sq

    variant_name = "unit_reuse_no_stale"
    ckpt_path = tmp_path / f"v43_exp_{variant_name}.pt"
    stale_model = KLeadSequentialNet(n_leads=4, n_heads=6)
    torch.save(
        {
            "status": CheckpointStatus.COMPLETED.value,
            "completed_epoch": 1,
            "finished": True,
            "ema_state_dict": stale_model.state_dict(),
            "best_score": 0.1234,
            "best_sd": stale_model.state_dict(),
            "summary": {"variant": variant_name, "stale_marker": True, "cohorts": {}},
        },
        ckpt_path,
    )

    fresh_model = KLeadSequentialNet(n_leads=4, n_heads=6)
    _, summary = _train_single_6head_variant(
        variant_name,
        lambda: KLeadSequentialNet(n_leads=4, n_heads=6),
        lambda r8, _i: (r8[:, [0, 1, 3, 5], :624], None),
        _infer_4k,
        synthetic_6head_bundle,
        str(tmp_path),
        torch.device("cpu"),
        epochs=1,
        batch_size=12,
        use_4ch_v4_augment=False,
        klead_augment_channels=(0, 1, 3, 5),
        reuse_trained_model=fresh_model,
        resume=True,
    )

    saved_final = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "stale_marker" not in summary
    assert "ptbxl_f10" in summary["cohorts"]
    assert saved_final["status"] == CheckpointStatus.COMPLETED.value
    assert saved_final["finished"] is True
    for key in ("status", "completed_epoch", "finished", "ema_state_dict", "best_sd", "best_score"):
        assert key in saved_final

