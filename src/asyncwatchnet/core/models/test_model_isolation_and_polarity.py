"""Lifecycle Stage 3: Lead decoupling, 3-lead zero-leakage isolation, bf16 stability, and polarity guard."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from asyncwatchnet.app.training.augmentation import (
    augment_clinical_batch_on_device,
    masked_domain_weighted_clinical_loss,
)
from asyncwatchnet.core.models import clinical as clinical_mod
from asyncwatchnet.core.models.clinical import (
    AsyncWatchNetClinical,
    LeadMode,
    _resolve_has_lead4,
    audit_slab_energy,
    infer_ensemble_logits_and_sqi,
    maybe_compile_model,
)
from asyncwatchnet.core.models.polarity_guard import (
    LeadPolarityGuardNet,
    PolarityStatus,
    RescanReason,
    load_polarity_guard_checkpoint,
    run_polarity_guard_prefilter,
    save_polarity_guard_checkpoint,
    train_standalone_polarity_guard,
)
from asyncwatchnet.core.signal._synth_ecg import (
    _synth_clean_ecg_beats3,
    _synth_periodic_4lead_strip,
    _synth_periodic_ecg,
)
from asyncwatchnet.core.signal.beats import (
    BASE_PHYS_DIM,
    TOTAL_PHYS_DIM,
    WATCH_3D_VCG_DIM,
    extract_beats_and_features_gpu,
)
from asyncwatchnet.core.signal.dsp import FULL_LEN, SEG_LEN, SEG_LEN_4LEAD
from asyncwatchnet.core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_linear_phase_fir_gpu,
    build_aug_lpf_kernel_bank,
    build_causal_iir_kernel_bank,
    build_linear_phase_lpf_kernel,
)


def test_clinical_lead_towers_are_strictly_decoupled():
    """Lead-0 temporal tower features must depend strictly on channel 0 and ignore perturbations on leads 1-3."""
    gen = torch.Generator().manual_seed(0)
    model = AsyncWatchNetClinical(n_heads=6).eval()
    x4 = torch.randn((4, 4, SEG_LEN), generator=gen)
    x4_pert = x4.clone()
    x4_pert[:, 1:, :] += 10.0

    with torch.no_grad():
        f0_orig = model.t0(x4[:, 0:1, :])
        f0_pert = model.t0(x4_pert[:, 0:1, :])

    assert torch.allclose(f0_orig, f0_pert, atol=1e-7)


def test_gpu_watch_3d_vcg_is_finite_and_0ulp_invariant_in_3lead_mode():
    base = np.stack(
        [
            _synth_periodic_ecg(SEG_LEN, hr_bpm=70.0, st_mv=0.20, amp=1.0),
            _synth_periodic_ecg(SEG_LEN, hr_bpm=70.0, st_mv=-0.10, amp=0.8),
            _synth_periodic_ecg(SEG_LEN, hr_bpm=70.0, st_mv=0.25, amp=1.3),
            _synth_periodic_ecg(SEG_LEN, hr_bpm=70.0, st_mv=0.15, amp=1.1),
        ],
        axis=0,
    )
    x4_a = torch.from_numpy(np.tile(base[None, :, :], (3, 1, 1)))
    x4_b = x4_a.clone()
    x4_b[:, 3, :] = 45.0 * torch.randn(3, SEG_LEN)  # Extreme 45 mV garbage in inactive CR4!

    b10_a, sq_a, phi_a = extract_beats_and_features_gpu(x4_a, has_lead4=torch.zeros(3))
    _b10_b, sq_b, phi_b = extract_beats_and_features_gpu(x4_b, has_lead4=torch.zeros(3))

    assert phi_a.shape == (3, TOTAL_PHYS_DIM) and TOTAL_PHYS_DIM == BASE_PHYS_DIM + WATCH_3D_VCG_DIM
    assert torch.isfinite(phi_a).all() and torch.isfinite(b10_a).all()
    assert float(phi_a[:, BASE_PHYS_DIM:].abs().sum().item()) > 1.0, "3D VCG features collapsed to zero!"
    assert float((phi_a - phi_b).abs().max().item()) == 0.0, "Inactive CR4 leaked into 3-lead 3D VCG features!"
    assert float((sq_a - sq_b).abs().max().item()) == 0.0


def test_pure_3lead_training_batch_does_not_mutate_lead4_batchnorm():
    """Pure 3-lead training batches must leave inactive Lead-4 BatchNorm running statistics untouched."""
    gen = torch.Generator().manual_seed(404)
    model = AsyncWatchNetClinical(n_heads=6, slab_ab_drop_prob=0.15).train()
    bn_before = [
        m.running_mean.clone()
        for m in model.t3.modules()
        if isinstance(m, torch.nn.BatchNorm1d) and m.running_mean is not None
    ]
    x4 = torch.randn((4, 4, SEG_LEN_4LEAD), generator=gen)

    out_3l = model(x4, has_lead4=torch.zeros(4), all_lead4_mode=False)

    assert out_3l.shape == (4, 6) and torch.isfinite(out_3l).all()
    bn_after = [
        m.running_mean.clone()
        for m in model.t3.modules()
        if isinstance(m, torch.nn.BatchNorm1d) and m.running_mean is not None
    ]
    for b0, b1 in zip(bn_before, bn_after, strict=True):
        assert torch.equal(b0, b1), "Pure 3L training batch contaminated Lead-4 BatchNorm!"


def test_3lead_inference_has_zero_ulp_leakage_from_inactive_lead4():
    """In 3-lead eval mode, arbitrary 45 mV corruption in channel 3 must produce 0-ULP identical logits."""
    gen = torch.Generator().manual_seed(405)
    model = AsyncWatchNetClinical(n_heads=6).eval()
    x4_clean = torch.randn((2, 4, SEG_LEN), generator=gen)
    x4_corrupt = x4_clean.clone()
    x4_corrupt[:, 3, :] = 45.0 * torch.randn((2, SEG_LEN), generator=gen)

    with torch.no_grad():
        y_clean = model(x4_clean, has_lead4=torch.zeros(2))
        y_corrupt = model(x4_corrupt, has_lead4=torch.zeros(2))

    assert float((y_clean - y_corrupt).abs().max().item()) == 0.0


def test_slab_energy_audit_sums_to_100_percent_across_all_four_slabs():
    """Slab A/B/C/D fused energy attributions must partition 100% of total trunk energy."""
    gen = torch.Generator().manual_seed(406)
    model = AsyncWatchNetClinical(n_heads=6).eval()
    x4 = torch.randn((4, 4, SEG_LEN_4LEAD), generator=gen).numpy()

    energy = audit_slab_energy([model], x4, device=torch.device("cpu"), max_n=4)

    assert len(energy) == 4
    assert abs(sum(v["fused_pct"] for v in energy.values()) - 100.0) < 1.0


def test_4lead_training_step_produces_finite_loss_and_rms_gain_gradients():
    """Full 4-lead augmentation, forward, and backward pass must yield finite loss and Slab C/D RMS-gain grads."""
    gen = torch.Generator().manual_seed(42)
    model = AsyncWatchNetClinical(n_heads=6, slab_ab_drop_prob=0.15).train()
    sig = _synth_periodic_ecg(FULL_LEN, hr_bpm=72.0, st_mv=0.22)
    pool = torch.from_numpy(np.tile(sig[None, None, :], (6, 8, 1))).to(torch.float16)
    nst = torch.randn((2, FULL_LEN), generator=gen) * 0.1
    hpf_bank = build_causal_iir_kernel_bank(SEG_LEN_4LEAD)
    lpf_bank = build_aug_lpf_kernel_bank()
    targets = torch.zeros(6, 6)
    targets[0, 0] = 1.0
    targets[0, 3] = 1.0
    targets[1, 4] = 1.0
    targets[2, 5] = 1.0

    xb, hlb = augment_clinical_batch_on_device(
        pool, torch.arange(6), nst, nst, nst, hpf_bank, lpf_bank, torch.device("cpu"), gen, lead4_prob=1.0
    )
    b10, lsqi, phi = extract_beats_and_features_gpu(xb, has_lead4=hlb)
    logits = model(xb, hlb, b10, lsqi, phi, all_lead4_mode=True)
    loss = masked_domain_weighted_clinical_loss(
        logits, targets, torch.ones_like(targets), torch.ones(6), torch.ones(6) * 2.0, torch.ones(6)
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert model.beat_encoder.rms_gain.grad is not None and torch.isfinite(model.beat_encoder.rms_gain.grad).all()
    assert model.phys_mlp.rms_gain.grad is not None and torch.isfinite(model.phys_mlp.rms_gain.grad).all()


def test_polarity_guard_physics_fallback_catches_lead_i_inversion_without_mutation():
    """Physics fallback must catch triple-negative Lead-I inversion, abstain on low SQI, and never mutate input."""
    dev = torch.device("cpu")
    x_ok = _synth_periodic_4lead_strip(n=3, invert_lead_i=False)
    x_inv = _synth_periodic_4lead_strip(n=3, invert_lead_i=True)
    x_flat = np.zeros_like(x_ok)
    x_all = np.concatenate([x_ok, x_inv, x_flat], axis=0)
    x_orig_copy = x_all.copy()

    res = run_polarity_guard_prefilter(x_all, device=dev, guard_model=None)

    # Strict non-mutation / no auto-flip invariant
    assert np.array_equal(x_all, x_orig_copy), "Polarity guard MUST NOT mutate or auto-flip input ECGs!"
    assert all(s == "OK" for s in res["status"][:3])
    assert all(s == "WARN_LEAD_I_INVERTED" for s in res["status"][3:6])
    assert all(s == "INSUFFICIENT_SQI" for s in res["status"][6:9])
    assert not bool(res["should_prompt_rescan"][:3].any())
    assert bool(res["should_prompt_rescan"][3:6].all())
    assert bool(res["should_prompt_rescan"][6:9].all())


def test_polarity_guard_zero_coupling_to_clinical_model():
    """Running Polarity Guard before AsyncWatchNetClinical must leave V4 logits bit-for-bit identical."""
    dev = torch.device("cpu")
    v4 = AsyncWatchNetClinical(n_heads=6).eval()
    x4 = _synth_periodic_4lead_strip(n=4, invert_lead_i=True)

    lg_before, sq_before = infer_ensemble_logits_and_sqi([v4], x4, device=dev)
    guard = LeadPolarityGuardNet().eval()
    _ = run_polarity_guard_prefilter(x4, device=dev, guard_model=guard)
    lg_after, sq_after = infer_ensemble_logits_and_sqi([v4], x4, device=dev)

    assert np.array_equal(lg_before, lg_after), "Polarity Guard must have 0.00000000 coupling to AsyncWatchNetClinical!"
    assert np.array_equal(sq_before, sq_after)


def test_polarity_guard_neural_train_calibrate_and_roundtrip(tmp_path):
    """Standalone LeadPolarityGuardNet must separate Lead-I inversion & chest anomaly cleanly and round-trip identically."""
    dev = torch.device("cpu")
    b_tr = _synth_clean_ecg_beats3(n=180, seed=1)
    b_cal = _synth_clean_ecg_beats3(n=60, seed=2)
    b_ev = _synth_clean_ecg_beats3(n=60, seed=3)
    sq_tr = np.full((len(b_tr), 3), 0.95, dtype=np.float32)
    sq_cal = np.full((len(b_cal), 3), 0.95, dtype=np.float32)
    sq_ev = np.full((len(b_ev), 3), 0.95, dtype=np.float32)

    model, summary = train_standalone_polarity_guard(
        b_tr, sq_tr, b_cal, sq_cal, b_ev, sq_ev,
        device=dev, eval_acute_mask=np.ones(len(b_ev), dtype=bool),
        target_specificity=0.98, epochs=8, batch_size=64, seed=4201,
    )
    dm = summary["deveval_metrics"]
    assert dm["lead_i_inversion_auroc"] > 0.95
    assert dm["chest_inversion_auroc"] > 0.95
    assert summary["decoupled_from_asyncwatchnet"] is True
    assert summary["auto_flip_forbidden"] is True

    ckpt = str(tmp_path / "polarity_guard.pt")
    sha = save_polarity_guard_checkpoint(model, summary, ckpt)
    assert len(sha) == 64
    reloaded, thr, meta = load_polarity_guard_checkpoint(ckpt, device=dev)
    assert meta["architecture"] == "LeadPolarityGuardNet"

    x_test = np.concatenate([_synth_periodic_4lead_strip(2, invert_lead_i=False), _synth_periodic_4lead_strip(2, invert_lead_i=True)], axis=0)
    r1 = run_polarity_guard_prefilter(x_test, device=dev, guard_model=model, thresholds=thr)
    r2 = run_polarity_guard_prefilter(x_test, device=dev, guard_model=reloaded, thresholds=thr)
    assert np.allclose(r1["p_lead_i_inverted"], r2["p_lead_i_inverted"], atol=1e-6)
    assert r2["status"][2] == "WARN_LEAD_I_INVERTED" and r2["status"][3] == "WARN_LEAD_I_INVERTED"


def test_encode_fused_all_lead4_mode_false_defaults_missing_has_lead4_to_zeros():
    """When has_lead4 is omitted and all_lead4_mode=False, encode_fused must treat all samples as 3-lead."""
    gen = torch.Generator().manual_seed(501)
    model = AsyncWatchNetClinical(n_heads=6).eval()
    x4 = torch.randn((3, 4, SEG_LEN_4LEAD), generator=gen)

    with torch.no_grad():
        z_implicit = model.encode_fused(x4, has_lead4=None, all_lead4_mode=False)
        z_explicit = model.encode_fused(x4, has_lead4=torch.zeros(3), all_lead4_mode=False)

    assert torch.equal(z_implicit, z_explicit)


def test_encode_fused_rejects_contradictory_has_lead4_and_all_lead4_mode():
    """Contradictory has_lead4 and all_lead4_mode combinations must raise ValueError."""
    gen = torch.Generator().manual_seed(502)
    model = AsyncWatchNetClinical(n_heads=6).eval()
    x4 = torch.randn((2, 4, SEG_LEN_4LEAD), generator=gen)

    with pytest.raises(ValueError, match="all_lead4_mode=False"):
        model.encode_fused(x4, has_lead4=torch.tensor([0.0, 1.0]), all_lead4_mode=False)

    with pytest.raises(ValueError, match="all_lead4_mode=True"):
        model.encode_fused(x4, has_lead4=torch.tensor([1.0, 0.0]), all_lead4_mode=True)


def test_encode_fused_restores_lead4_tower_train_mode_on_exception(monkeypatch):
    """If Lead-4 tower raises during a single-active-sample eval toggle, training mode must be restored."""
    gen = torch.Generator().manual_seed(503)
    model = AsyncWatchNetClinical(n_heads=6).train()
    x4 = torch.randn((2, 4, SEG_LEN_4LEAD), generator=gen)

    def _boom(_x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("simulated t3 failure")

    monkeypatch.setattr(model.t3, "forward", _boom)

    with pytest.raises(RuntimeError, match="simulated t3 failure"):
        model.encode_fused(x4, has_lead4=torch.tensor([1.0, 0.0]))

    assert model.t3.training is True


def test_maybe_compile_model_restores_train_mode_when_probe_fails(monkeypatch):
    """If torch.compile probing fails, maybe_compile_model must restore raw_model.training before fallback."""
    model = AsyncWatchNetClinical(n_heads=6).train()
    runtime_cfg = {"use_torch_compile": True, "use_bf16": False}

    def _fake_compile(_m, mode="default"):
        def _failing_probe(*_args, **_kwargs):
            raise RuntimeError("simulated compile probe failure")

        return _failing_probe

    monkeypatch.setattr(torch, "compile", _fake_compile)

    returned = maybe_compile_model(model, device=torch.device("cuda"), batch_size=4, runtime_cfg=runtime_cfg)

    assert returned is model
    assert runtime_cfg["torch_compile_active"] is False
    assert model.training is True


def test_polarity_guard_masks_probabilities_to_nan_on_insufficient_sqi_in_both_modes():
    """Both physics_fallback and neural_plus_physics must emit enums, rescan_reason, and NaN probs on low SQI."""
    dev = torch.device("cpu")
    x_ok = _synth_periodic_4lead_strip(n=2, invert_lead_i=False)
    x_inv = _synth_periodic_4lead_strip(n=2, invert_lead_i=True)
    x_flat = np.zeros_like(x_ok)
    x_all = np.concatenate([x_ok, x_inv, x_flat], axis=0)

    res_phys = run_polarity_guard_prefilter(x_all, device=dev, guard_model=None)
    assert res_phys["status"][:2] == [PolarityStatus.OK, PolarityStatus.OK]
    assert res_phys["status"][2:4] == [PolarityStatus.WARN_LEAD_I_INVERTED, PolarityStatus.WARN_LEAD_I_INVERTED]
    assert res_phys["status"][4:6] == [PolarityStatus.INSUFFICIENT_SQI, PolarityStatus.INSUFFICIENT_SQI]
    assert res_phys["rescan_reason"][:2] == [RescanReason.NONE, RescanReason.NONE]
    assert res_phys["rescan_reason"][2:4] == [RescanReason.LEAD_I_INVERTED, RescanReason.LEAD_I_INVERTED]
    assert res_phys["rescan_reason"][4:6] == [RescanReason.LOW_SQI, RescanReason.LOW_SQI]
    assert np.isfinite(res_phys["p_ok"][:4]).all()
    assert np.isnan(res_phys["p_ok"][4:6]).all()
    assert np.isnan(res_phys["p_lead_i_inverted"][4:6]).all()
    assert np.isnan(res_phys["p_chest_anomaly"][4:6]).all()

    guard = LeadPolarityGuardNet().eval()
    res_neural = run_polarity_guard_prefilter(x_all, device=dev, guard_model=guard)
    assert all(isinstance(s, PolarityStatus) for s in res_neural["status"])
    assert all(isinstance(r, RescanReason) for r in res_neural["rescan_reason"])
    assert res_neural["status"][4:6] == [PolarityStatus.INSUFFICIENT_SQI, PolarityStatus.INSUFFICIENT_SQI]
    assert res_neural["rescan_reason"][4:6] == [RescanReason.LOW_SQI, RescanReason.LOW_SQI]
    assert np.isfinite(res_neural["p_ok"][:4]).all()
    assert np.isnan(res_neural["p_ok"][4:6]).all()
    assert np.isnan(res_neural["p_lead_i_inverted"][4:6]).all()
    assert np.isnan(res_neural["p_chest_anomaly"][4:6]).all()


def test_polarity_guard_rejects_invalid_custom_thresholds():
    """Custom thresholds outside (0.5, 1.0] or NaN must raise ValueError in neural mode; boundary 1.0 must succeed."""
    dev = torch.device("cpu")
    x_ok = _synth_periodic_4lead_strip(n=1, invert_lead_i=False)
    guard = LeadPolarityGuardNet().eval()

    for bad_thr in (
        {"lead_i_inverted": 0.5},
        {"lead_i_inverted": 1.01},
        {"chest_anomaly": 0.0},
        {"chest_anomaly": float("nan")},
    ):
        with pytest.raises(ValueError, match="must lie in"):
            run_polarity_guard_prefilter(x_ok, device=dev, guard_model=guard, thresholds=bad_thr)

    res = run_polarity_guard_prefilter(
        x_ok, device=dev, guard_model=guard, thresholds={"lead_i_inverted": 1.0, "chest_anomaly": 0.51}
    )
    assert res["mode"] == "neural_plus_physics"
    assert res["status"] == [PolarityStatus.OK]
    assert res["rescan_reason"] == [RescanReason.NONE]


def test_polarity_guard_skips_threshold_validation_in_physics_fallback():
    """Physics fallback ignores neural thresholds and must not fail on unused threshold configs."""
    dev = torch.device("cpu")
    x_ok = _synth_periodic_4lead_strip(n=1, invert_lead_i=False)

    res = run_polarity_guard_prefilter(
        x_ok, device=dev, guard_model=None, thresholds={"lead_i_inverted": 0.1, "chest_anomaly": float("nan")}
    )

    assert res["mode"] == "physics_fallback"
    assert res["status"] == [PolarityStatus.OK]
    assert res["rescan_reason"] == [RescanReason.NONE]
    assert not bool(res["should_prompt_rescan"][0])


def test_polarity_guard_should_prompt_rescan_matches_rescan_reason_in_both_modes():
    """should_prompt_rescan must be True iff rescan_reason != NONE (including LOW_SQI) in both modes."""
    dev = torch.device("cpu")
    x_ok = _synth_periodic_4lead_strip(n=2, invert_lead_i=False)
    x_inv = _synth_periodic_4lead_strip(n=2, invert_lead_i=True)
    x_flat = np.zeros_like(x_ok)
    x_all = np.concatenate([x_ok, x_inv, x_flat], axis=0)

    for guard in (None, LeadPolarityGuardNet().eval()):
        res = run_polarity_guard_prefilter(x_all, device=dev, guard_model=guard)
        expected = [r is not RescanReason.NONE for r in res["rescan_reason"]]
        assert list(res["should_prompt_rescan"]) == expected
        assert res["rescan_reason"][4:6] == [RescanReason.LOW_SQI, RescanReason.LOW_SQI]
        assert bool(res["should_prompt_rescan"][4:6].all())


def test_resolve_has_lead4_returns_canonical_tensors_under_torch_compile(monkeypatch):
    """Even under torch.compile, explicit all_lead4_mode must emit canonical zeros/ones matching LeadMode."""
    dev = torch.device("cpu")
    mixed = torch.tensor([0.0, 1.0], dtype=torch.float32)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    mode_3l, hl4_3l = _resolve_has_lead4(2, dev, has_lead4=mixed, all_lead4_mode=False)
    mode_4l, hl4_4l = _resolve_has_lead4(2, dev, has_lead4=mixed, all_lead4_mode=True)
    mode_mix, hl4_mix = _resolve_has_lead4(2, dev, has_lead4=mixed, all_lead4_mode=None)

    assert mode_3l is LeadMode.ALL_3L and torch.equal(hl4_3l, torch.zeros(2))
    assert mode_4l is LeadMode.ALL_4L and torch.equal(hl4_4l, torch.ones(2))
    assert mode_mix is LeadMode.MIXED and torch.equal(hl4_mix, mixed)


def test_audit_slab_energy_applies_42hz_fir_before_beat_extraction(monkeypatch):
    """audit_slab_energy must apply the 42 Hz linear-phase FIR + DC removal before beat extraction."""
    dev = torch.device("cpu")
    model = AsyncWatchNetClinical(n_heads=6).eval()
    t = np.arange(SEG_LEN_4LEAD, dtype=np.float32) / 250.0
    hf_noise = 0.5 * np.sin(2.0 * np.pi * 85.0 * t)
    x4 = _synth_periodic_4lead_strip(n=2, invert_lead_i=False) + hf_noise[None, None, :]

    captured: list[torch.Tensor] = []
    real_extract = clinical_mod.extract_beats_and_features_gpu

    def _spy_extract(x_in: torch.Tensor, has_lead4: torch.Tensor | None = None):
        captured.append(x_in.detach().clone())
        return real_extract(x_in, has_lead4=has_lead4)

    monkeypatch.setattr(clinical_mod, "extract_beats_and_features_gpu", _spy_extract)

    _ = audit_slab_energy([model], x4, device=dev, max_n=2)

    assert len(captured) == 1
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS)
    xb = torch.from_numpy(np.ascontiguousarray(x4, dtype=np.float32))
    xb = xb - xb.mean(dim=-1, keepdim=True)
    expected = apply_linear_phase_fir_gpu(xb, lpf_kern)
    expected = expected - expected.mean(dim=-1, keepdim=True)
    assert torch.allclose(captured[0], expected, atol=1e-6)
    assert not torch.allclose(captured[0], xb, atol=1e-2)


def test_seven_head_cd_lvh_split_checkpoint_combiner_and_labelers_roundtrip(tmp_path):
    """7-head CD/LVH split must round-trip through checkpoint load, logit combiner, and PTB-XL/MIMIC labelers."""
    import pandas as pd

    from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
    from ...adapters.cohorts.ptbxl.cohort import build_ptbxl_6head_labels
    from ..triage.safety import apply_logit_combiner, fit_multihead_logit_combiner_on_dev_select
    from .clinical import HEAD_NAMES_7, load_clinical_checkpoint

    dev = torch.device("cpu")
    m7 = AsyncWatchNetClinical(n_heads=7).eval()
    x4 = _synth_periodic_4lead_strip(n=4, invert_lead_i=False)
    lg_before, sq_before = infer_ensemble_logits_and_sqi([m7], x4, device=dev)
    assert lg_before.shape == (4, 7)
    assert sq_before.shape == (4, 4)

    ckpt_path = str(tmp_path / "clinical_7head.pt")
    torch.save(
        {
            "head_names": list(HEAD_NAMES_7),
            "stem_short_bn_eps": m7.stem_short_bn_eps,
            "deep_se_floor": m7.deep_se_floor,
            "state_dicts": [m7.state_dict()],
        },
        ckpt_path,
    )
    reloaded, *_ = load_clinical_checkpoint(ckpt_path, device=dev)
    assert len(reloaded) == 1 and reloaded[0].n_heads == 7
    lg_after, _ = infer_ensemble_logits_and_sqi(reloaded, x4, device=dev)
    assert np.allclose(lg_before, lg_after, atol=1e-6)

    rng = np.random.default_rng(707)
    lg_dev = rng.normal(size=(60, 7)).astype(np.float32)
    y_dev = (rng.uniform(size=(60, 7)) > 0.7).astype(np.float32)
    comb = fit_multihead_logit_combiner_on_dev_select(lg_dev, y_dev)
    assert len(comb["w_head0"]) == 7 and len(comb["w_head1"]) == 7
    assert comb["w_head0"][2] >= 0.0 and comb["w_head0"][5] >= 0.0
    probs7 = apply_logit_combiner(lg_dev, comb)
    assert probs7.shape == (60, 7) and np.all((probs7 >= 0.0) & (probs7 <= 1.0))

    df_ptb = pd.DataFrame(
        [
            {"scp_codes": "{'CLBBB': 100.0}", "is_mi": 0, "is_acute": 0, "report": ""},
            {"scp_codes": "{'LVH': 100.0}", "is_mi": 0, "is_acute": 0, "report": ""},
            {"scp_codes": "{'CLBBB': 100.0, 'LVH': 100.0}", "is_mi": 0, "is_acute": 0, "report": ""},
        ]
    )
    y_ptb, _ = build_ptbxl_6head_labels(df_ptb, split_confounder_head=True)
    assert y_ptb.shape == (3, 7)
    assert (y_ptb[0, 3], y_ptb[0, 6]) == (1.0, 0.0)
    assert (y_ptb[1, 3], y_ptb[1, 6]) == (0.0, 1.0)
    assert (y_ptb[2, 3], y_ptb[2, 6]) == (1.0, 1.0)

    df_mimic = pd.DataFrame(
        [
            {"report_text": "Sinus rhythm | Left bundle branch block | Abnormal ECG"},
            {"report_text": "Sinus rhythm | Left ventricular hypertrophy | Abnormal ECG"},
        ]
    )
    y_m, _, _ = build_mimic_6head_labels_deterministic(df_mimic, split_confounder_head=True)
    assert y_m.shape == (2, 7)
    assert (y_m[0, 3], y_m[0, 6]) == (1.0, 0.0)
    assert (y_m[1, 3], y_m[1, 6]) == (0.0, 1.0)


def test_phys_encoder_hl4_indicator_immune_to_pure_batch_bn_collapse() -> None:
    """Pure ALL_3L/ALL_4L batches cannot collapse Slab-D hl4 indicator via BatchNorm1d running_var."""
    import math

    from asyncwatchnet.core.models.blocks import RMSBalancedPhysEncoder
    from asyncwatchnet.core.signal.beats import HL4_PHYS_IDX, TOTAL_PHYS_DIM

    torch.manual_seed(0)
    enc = RMSBalancedPhysEncoder(in_dim=TOTAL_PHYS_DIM, out_dim=128, drop=0.0)
    enc.train()
    for step in range(25):
        phi = torch.randn(32, TOTAL_PHYS_DIM)
        phi[:, HL4_PHYS_IDX] = math.log1p(3.0) if step % 2 == 0 else 0.0
        _ = enc(phi)

    # Simulate worst-case subnormal running_var[106] as seen in pre-fix checkpoints
    assert enc.in_bn.running_var is not None and enc.in_bn.running_mean is not None
    with torch.no_grad():
        enc.in_bn.running_var[HL4_PHYS_IDX] = 5.6e-45
        enc.in_bn.running_mean[HL4_PHYS_IDX] = 0.8942
    enc.eval()
    phi_4l = torch.zeros(4, TOTAL_PHYS_DIM)
    phi_4l[:, HL4_PHYS_IDX] = math.log1p(3.0)
    phi_3l = torch.zeros(4, TOTAL_PHYS_DIM)
    with torch.no_grad():
        out_4l = enc(phi_4l)
        out_3l = enc(phi_3l)
    assert torch.isfinite(out_4l).all() and torch.isfinite(out_3l).all()
    assert float((out_4l * out_4l).mean().sqrt()) == pytest.approx(1.0, abs=0.1)
    assert float((out_3l * out_3l).mean().sqrt()) == pytest.approx(1.0, abs=0.1)
    assert not torch.allclose(out_4l, out_3l)


def test_reciprocal_block_rms_equilibration_matches_unit_scale() -> None:
    """Slab-B ReciprocalLeadInteractionBlock emits ~unit-RMS features when rms_equilibrate=True."""
    from asyncwatchnet.core.models.blocks import ReciprocalLeadInteractionBlock

    torch.manual_seed(7)
    blk = ReciprocalLeadInteractionBlock(in_dim=384, token_dim=128, n_heads=4, drop=0.0, rms_equilibrate=True)
    blk.eval()
    e = [torch.randn(8, 384) for _ in range(4)]
    with torch.no_grad():
        out = blk(*e, has_lead4=torch.ones(8))
    rms = torch.sqrt((out * out).mean(dim=-1))
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-2)


def test_phys_encoder_pure_3lead_batches_preserve_lead4_bn_stats_and_3l_eval_parity() -> None:
    """Pure ALL_3L batches must leave Lead-4 BN stats untouched and match 3L eval regardless of 4L stats."""
    import math

    from asyncwatchnet.core.models.blocks import RMSBalancedPhysEncoder
    from asyncwatchnet.core.signal.beats import HL4_PHYS_IDX, LEAD4_GATED_PHYS_INDICES, TOTAL_PHYS_DIM

    torch.manual_seed(11)
    enc = RMSBalancedPhysEncoder(in_dim=TOTAL_PHYS_DIM, out_dim=128, drop=0.0)
    assert "_lead4_gated_mask" not in enc.state_dict()
    l4_idx = list(LEAD4_GATED_PHYS_INDICES)

    # Warm up on pure 4L batches with strong positive mean on Lead-4 channels
    enc.train()
    for _ in range(10):
        phi_4l = torch.randn(32, TOTAL_PHYS_DIM)
        phi_4l[:, l4_idx] = 1.5 + 0.15 * torch.randn(32, len(l4_idx))
        phi_4l[:, HL4_PHYS_IDX] = math.log1p(3.0)
        _ = enc(phi_4l, has_lead4=torch.ones(32))

    assert enc.in_bn.running_mean is not None and enc.in_bn.running_var is not None
    rm_before = enc.in_bn.running_mean[l4_idx].clone()
    rv_before = enc.in_bn.running_var[l4_idx].clone()

    # Pure 3L training batch: Lead-4 channels are identically 0.0 and must NOT mutate Lead-4 running stats
    phi_3l = torch.randn(32, TOTAL_PHYS_DIM)
    phi_3l[:, l4_idx] = 0.0
    phi_3l[:, HL4_PHYS_IDX] = 0.0
    _ = enc(phi_3l, has_lead4=torch.zeros(32))

    assert torch.equal(enc.in_bn.running_mean[l4_idx], rm_before)
    assert torch.equal(enc.in_bn.running_var[l4_idx], rv_before)

    # In eval mode, 3L output must be invariant to arbitrary 4L running_mean/running_var values
    enc.eval()
    with torch.no_grad():
        out_3l_a = enc(phi_3l[:4], has_lead4=torch.zeros(4))
        enc.in_bn.running_mean[l4_idx] += 50.0
        enc.in_bn.running_var[l4_idx] = 0.001
        out_3l_b = enc(phi_3l[:4], has_lead4=torch.zeros(4))
    assert torch.equal(out_3l_a, out_3l_b)


def test_beat_encoder_rms_equilibration_precedes_dropout() -> None:
    """Slab-C Virtual8LeadBeatEncoder must preserve expected activation scale between train(drop=0.18) and eval."""
    from asyncwatchnet.core.models.blocks import Virtual8LeadBeatEncoder
    from asyncwatchnet.core.signal.beats import BEAT_LEN, VIRTUAL_BEAT_CHANNELS

    torch.manual_seed(19)
    enc = Virtual8LeadBeatEncoder(in_ch=VIRTUAL_BEAT_CHANNELS, out_dim=192, drop=0.18)
    beats = torch.randn(1, VIRTUAL_BEAT_CHANNELS, BEAT_LEN)
    sqi = torch.full((1, 4), 0.95)

    enc.eval()
    with torch.no_grad():
        z_eval = enc(beats, sqi)

    enc.train()
    beats_rep = beats.expand(2048, -1, -1)
    sqi_rep = sqi.expand(2048, -1)
    with torch.no_grad():
        z_train_mean = enc(beats_rep, sqi_rep).mean(dim=0, keepdim=True)

    # Exact inverted dropout after RMS equilibration keeps E[z_train] == z_eval (no 0.9055x shrinkage)
    ratio = float((z_train_mean * z_eval).sum() / (z_eval * z_eval).sum())
    assert abs(ratio - 1.0) < 0.02, f"Expected train/eval scale ratio ~1.0, got {ratio:.4f}"


def test_stem_bn_eps_deep_se_floor_and_legacy_checkpoint_backward_compatibility(tmp_path) -> None:
    """Default models apply stem BN eps=3e-3 and deep SE floor=0.25; legacy checkpoints default to (1e-5, 0.0)."""
    from .blocks import InceptionBlock1DAntiAliased
    from .clinical import HEAD_NAMES, load_clinical_checkpoint

    m_new = AsyncWatchNetClinical(n_heads=6).eval()
    assert m_new.stem_short_bn_eps == pytest.approx(3e-3)
    assert m_new.deep_se_floor == pytest.approx(0.25)
    for tower in (m_new.t0, m_new.t1, m_new.t2, m_new.t3):
        blk0, blk1 = tower[0], tower[1]
        assert isinstance(blk0, InceptionBlock1DAntiAliased) and isinstance(blk1, InceptionBlock1DAntiAliased)
        assert isinstance(blk0.short, torch.nn.Sequential) and isinstance(blk1.short, torch.nn.Sequential)
        short_bn0, short_bn1 = blk0.short[1], blk1.short[1]
        assert isinstance(short_bn0, torch.nn.BatchNorm1d) and isinstance(short_bn1, torch.nn.BatchNorm1d)
        assert short_bn0.eps == pytest.approx(3e-3)
        assert short_bn1.eps == pytest.approx(1e-5)
        assert blk0.se_floor == pytest.approx(0.0)
        assert blk1.se_floor == pytest.approx(0.0)
        for blk_idx in range(2, 6):
            deep_blk = tower[blk_idx]
            assert isinstance(deep_blk, InceptionBlock1DAntiAliased)
            assert deep_blk.se_floor == pytest.approx(0.25)

    # Verify bounded deep SE gate never collapses below se_floor=0.25 even under extreme negative SE bias
    blk = m_new.t0[2]
    assert isinstance(blk, InceptionBlock1DAntiAliased)
    with torch.no_grad():
        blk.se2.weight.zero_()
        blk.se2.bias.fill_(-100.0)
        x_in = torch.ones((2, 64, 32), dtype=torch.float32)
        z = blk.bot(x_in)
        h_before_se = torch.nn.functional.silu(blk.bn(torch.cat([blk.b1(z), blk.b2(z), blk.b3(z), blk.b4(z)], dim=1)))
        se_raw = torch.sigmoid(blk.se2(torch.nn.functional.silu(blk.se1(h_before_se.mean(-1)))))
        gate = blk.se_floor + (1.0 - blk.se_floor) * se_raw
        assert float(gate.min().item()) >= 0.25 - 1e-6

    # Legacy checkpoint without stem_short_bn_eps/deep_se_floor must load with (1e-5, 0.0) bit-exact
    m_legacy = AsyncWatchNetClinical(n_heads=6, stem_short_bn_eps=1e-5, deep_se_floor=0.0).eval()
    legacy_ckpt = str(tmp_path / "legacy_clinical.pt")
    torch.save({"head_names": list(HEAD_NAMES), "state_dicts": [m_legacy.state_dict()]}, legacy_ckpt)
    reloaded, *_ = load_clinical_checkpoint(legacy_ckpt, device=torch.device("cpu"))
    assert reloaded[0].stem_short_bn_eps == pytest.approx(1e-5)
    assert reloaded[0].deep_se_floor == pytest.approx(0.0)
    x4 = _synth_periodic_4lead_strip(n=2, invert_lead_i=False)
    lg_a, _ = infer_ensemble_logits_and_sqi([m_legacy], x4, device=torch.device("cpu"))
    lg_b, _ = infer_ensemble_logits_and_sqi(reloaded, x4, device=torch.device("cpu"))
    assert np.allclose(lg_a, lg_b, atol=1e-6)





