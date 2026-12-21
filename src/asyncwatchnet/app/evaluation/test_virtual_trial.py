"""Behavioral unit tests for the Salinas-matched case-control virtual trial & CLI wiring."""

from __future__ import annotations

import numpy as np

from ...adapters.cli import _build_job_spec_for_cli, build_parser
from .virtual_trial import (
    VIRTUAL_TRIAL_ARTIFACT,
    _triage_all_arms,
    _VirtualTrialRuntime,
    evaluate_virtual_trial_draws,
    exact_binary_operating_points,
    inject_apple_watch_wander,
)


def test_inject_apple_watch_wander_preserves_shape_and_adds_expected_low_freq_power() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.25, size=(8, 3, 2500)).astype(np.float32)

    xw = inject_apple_watch_wander(x, wander_power_frac=0.086, rng=rng)

    assert xw.shape == x.shape
    assert xw.dtype == np.float32
    diff = xw - x
    ratio = float(np.mean(diff**2) / np.mean(x**2))
    assert 0.07 < ratio < 0.12


def test_exact_binary_operating_points_perfect_separation() -> None:
    sp = np.linspace(0.7, 0.99, 240)
    sn = np.linspace(0.01, 0.4, 69)

    op = exact_binary_operating_points(sp, sn)

    assert op["auroc"] == 1.0
    assert op["sens_at_95_9_spec_pct"] == 100.0
    assert op["sens_at_94_1_spec_pct"] == 100.0
    assert op["spec_at_93_2_sens_pct"] == 100.0
    assert op["spec_at_86_6_sens_pct"] == 100.0


def test_evaluate_virtual_trial_draws_enforces_ratio_and_three_zone_sum() -> None:
    rng = np.random.default_rng(42)
    n_s, n_n, n_p = 150, 150, 100
    n_tot = n_s + n_n + n_p
    p_arm = np.zeros((n_tot, 6), dtype=np.float32)
    p_arm[:n_s, 0] = rng.uniform(0.6, 0.98, size=n_s)
    p_arm[n_s : n_s + n_n, 1] = rng.uniform(0.55, 0.95, size=n_n)
    p_arm[n_s + n_n :, 0] = rng.uniform(0.01, 0.15, size=n_p)
    p_arm[n_s + n_n :, 1] = rng.uniform(0.01, 0.15, size=n_p)

    score = 1.0 - (1.0 - p_arm[:, 0]) * (1.0 - p_arm[:, 1])
    tri = {
        "pred_alert": score >= 0.70,
        "pred_safe": score <= 0.12,
        "pred_indet": (score > 0.12) & (score < 0.70),
    }

    res = evaluate_virtual_trial_draws(
        np.arange(0, n_s),
        np.arange(n_s, n_s + n_n),
        np.arange(n_s + n_n, n_tot),
        n_stemi=120,
        n_nste=120,
        n_norm=69,
        p_arm=p_arm,
        tri_arm=tri,
        patient_ids=np.arange(n_tot),
        n_draws=25,
        seed=123,
    )

    assert res["n_per_draw"] == {"total": 309, "stemi": 120, "nste_ischemia": 120, "pure_normals": 69}
    z = res["three_zone"]
    tot_pct = z["overall_t_plus_pct"]["mean"] + z["overall_t_q_pct"]["mean"] + z["overall_t_minus_pct"]["mean"]
    assert abs(tot_pct - 100.0) < 0.1
    assert res["binary_exact"]["auroc"]["mean"] > 0.99


def test_cli_virtual_trial_jobspec_modal_wiring() -> None:
    raw = ["virtual-trial", "--provider", "modal", "--gpu", "L4", "--out-dir", "artifacts"]

    args = build_parser().parse_args(raw)
    job = _build_job_spec_for_cli(args, raw)

    assert args.command == "virtual-trial"
    assert job.command == "virtual-trial"
    assert job.gpu == "L4"
    assert any(VIRTUAL_TRIAL_ARTIFACT in dst for _, dst in job.download_paths)


def test_triage_all_arms_3l_does_not_fail_sqi_on_zero_padded_4th_column() -> None:
    """3-lead inference returns 4-column SQI with column 3 zeroed; always_3l must gate on active 3 leads only."""
    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.10, 1: 0.15},
            "p_safe_isch_2d": {0: 0.10, 1: 0.15},
            "p_alert_ste_2d": {0: 0.70, 1: 0.65},
            "p_alert_isch_2d": {0: 0.70, 1: 0.65},
        }
    }
    rt = _VirtualTrialRuntime(
        models=[],
        c4_always=conf,
        c4_routed=conf,
        c3=conf,
        comb3=None,
        comb4=None,
        s2_3=None,
        s2_4=None,
        fb_cfg=None,  # type: ignore[arg-type]
        nstdb={},
        f_aw=np.array([]),
        h_aw_min=np.array([]),
        device=None,  # type: ignore[arg-type]
    )
    # Row 0: clear negative (safe), Row 1: strong acute STE (alert)
    lg3 = np.array([[-4.0, -4.0, -4.0, -4.0, -4.0, -4.0], [3.0, -2.0, -4.0, -4.0, -4.0, -4.0]], dtype=np.float32)
    lg4 = lg3.copy()
    sq3 = np.array([[0.95, 0.96, 0.94, 0.0], [0.95, 0.96, 0.94, 0.0]], dtype=np.float32)
    sq4 = np.array([[0.95, 0.96, 0.94, 0.95], [0.95, 0.96, 0.94, 0.95]], dtype=np.float32)

    arms = _triage_all_arms(lg3, sq3, lg4, sq4, rt)
    _, tri3 = arms["always_3l"]

    assert bool(tri3["pred_safe"][0]) and not bool(tri3["pred_indet"][0])
    assert bool(tri3["pred_alert"][1]) and not bool(tri3["pred_indet"][1])
