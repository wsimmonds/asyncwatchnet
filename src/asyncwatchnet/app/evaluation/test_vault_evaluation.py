"""Tests for zero-shot clinical vault evaluation, ROC operating points, and SQI fallback."""

from __future__ import annotations

import numpy as np


def test_clearance_efficiency_roc_and_pure_normal_abstain_diagnostics():
    from asyncwatchnet.app.evaluation.vault import _compute_binary_roc_operating_points, _eval_cohort_modes

    pos = np.array([0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05], dtype=np.float64)
    neg = np.linspace(0.01, 0.50, 100, dtype=np.float64)
    pts = _compute_binary_roc_operating_points(pos, neg)
    assert pts["roc_sens_at_spec_99_pct"] == 50.0  # scores >= 0.50 -> 5/10 positives
    assert pts["roc_sens_at_spec_90_pct"] >= 50.0
    assert pts["roc_youden_sens_pct"] > 0.0 and pts["roc_youden_spec_pct"] > 0.0

    # Verify Pure Normal Yellow-abstain decomposition cleanly separates SQI vs p_ste vs p_isch vs Pericarditis
    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.05, 1: 0.05},
            "p_safe_isch_2d": {0: 0.10, 1: 0.10},
            "p_alert_ste_2d": {0: 0.60, 1: 0.60},
            "p_veto_ste_diff_2d": {0: 0.40, 1: 0.40},
            "p_alert_isch_2d": {0: 0.80, 1: 0.80},
        }
    }
    # 5 Pure Normals + 1 Acute MI:
    # 0: clears T- | 1: fails min_lead SQI | 2: fails p_ste only | 3: fails p_isch only | 4: fails Peric | 5: Acute STEMI
    p = np.array(
        [
            [0.01, 0.02, 0.0, 0.0, 0.0, 0.01],
            [0.01, 0.02, 0.0, 0.0, 0.0, 0.01],
            [0.12, 0.02, 0.0, 0.0, 0.0, 0.01],
            [0.01, 0.25, 0.0, 0.0, 0.0, 0.01],
            [0.01, 0.02, 0.0, 0.0, 0.0, 0.70],
            [0.90, 0.85, 0.0, 0.0, 0.0, 0.01],
        ],
        dtype=np.float32,
    )
    sq4 = np.full((6, 4), 0.92, dtype=np.float32)
    sq4[1, 3] = 0.20  # Dead CR4 on Row 1 -> fails min_lead SQI in 4L!
    policy = {
        "esc_lo_ste": 0.05, "esc_hi_ste": 0.80,
        "esc_lo_isch": 0.10, "esc_hi_isch": 0.80,
        "tau_ber_mimic": 0.15, "tau_scar_mimic": 0.20,
        "uses_conformal_cal_quantiles": False,
    }
    res = _eval_cohort_modes(
        p, sq4[:, :3], conf, p, sq4, conf, conf, policy,
        m_ac=np.array([False, False, False, False, False, True]),
        m_ctrl=np.array([True, True, True, True, True, False]),
        m_norm=np.array([True, True, True, True, True, False]),
        pd3=p[:, 0], pd4=p[:, 0],
    )
    diag4 = res["always_4l"]["pure_normal_abstain_diag"]
    assert res["always_4l"]["pure_normal_safe_pct"] == 20.0  # 1/5 cleared
    assert diag4["fail_sqi_pct"] == 20.0 and diag4["fail_sqi_min_lead_pct"] == 20.0
    assert diag4["pass_sqi_fail_ste_only_pct"] == 20.0
    assert diag4["pass_sqi_fail_isch_only_pct"] == 20.0
    assert diag4["pass_sqi_fail_peric_pct"] == 20.0
    assert set(diag4["per_lead_median_sqi"].keys()) == {"I", "III", "CR2", "CR4"}



def test_eval_cohort_modes_falls_back_to_s3_when_escalated_s4_fails_sqi() -> None:
    from asyncwatchnet.app.evaluation.vault import _eval_cohort_modes

    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.15, 1: 0.15},
            "p_safe_isch_2d": {0: 0.20, 1: 0.20},
            "p_alert_ste_2d": {0: 0.70, 1: 0.70},
            "p_veto_ste_diff_2d": {0: 0.50, 1: 0.50},
            "p_alert_isch_2d": {0: 0.80, 1: 0.80},
        }
    }
    # Row 0: pure normal in escalation gray zone (p_ste=0.10 in [0.05, 0.80]), valid S3 clear, dead CR4 in S4
    # Row 1: acute MI positive so cohort summary computes full metrics
    p3 = np.array([[0.10, 0.02, 0.0, 0.0, 0.0, 0.01], [0.92, 0.85, 0.0, 0.0, 0.0, 0.01]], dtype=np.float32)
    p4 = np.array([[0.10, 0.02, 0.0, 0.0, 0.0, 0.01], [0.95, 0.88, 0.0, 0.0, 0.0, 0.01]], dtype=np.float32)
    sq3 = np.full((2, 4), 0.92, dtype=np.float32)
    sq4 = np.full((2, 4), 0.92, dtype=np.float32)
    sq4[0, 3] = 0.20  # CR4 fails SQI on escalated control Row 0

    policy = {
        "esc_lo_ste": 0.05,
        "esc_hi_ste": 0.80,
        "esc_lo_isch": 0.10,
        "esc_hi_isch": 0.80,
        "tau_ber_mimic": 0.15,
        "tau_scar_mimic": 0.20,
        "uses_conformal_cal_quantiles": False,
    }

    res = _eval_cohort_modes(
        p3, sq3, conf, p4, sq4, conf, conf, policy,
        m_ac=np.array([False, True]),
        m_ctrl=np.array([True, False]),
        m_norm=np.array([True, False]),
        pd3=p3[:, 0],
        pd4=p4[:, 0],
    )

    assert res["always_3l"]["pure_normal_safe_pct"] == 100.0
    assert res["always_4l"]["pure_normal_safe_pct"] == 0.0
    assert res["regime_a_adaptive"]["pure_normal_safe_pct"] == 100.0
    assert res["s4_sqi_fallback_to_s3_pct"] == 50.0



def test_adaptive_probs_with_sqi_fallback_respects_s4_to_s3_fallback() -> None:
    from asyncwatchnet.app.evaluation.vault import _adaptive_probs_with_sqi_fallback

    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.15, 1: 0.15},
            "p_safe_isch_2d": {0: 0.20, 1: 0.20},
            "p_alert_ste_2d": {0: 0.70, 1: 0.70},
            "p_veto_ste_diff_2d": {0: 0.50, 1: 0.50},
            "p_alert_isch_2d": {0: 0.80, 1: 0.80},
        }
    }
    policy = {
        "esc_lo_ste": 0.05,
        "esc_hi_ste": 0.80,
        "esc_lo_isch": 0.10,
        "esc_hi_isch": 0.80,
        "tau_ber_mimic": 0.15,
        "tau_scar_mimic": 0.20,
        "uses_conformal_cal_quantiles": False,
    }
    # Row 0: escalated, S3 passes SQI, S4 fails SQI -> must fall back to p3
    # Row 1: escalated, S3 passes SQI, S4 passes SQI -> must use p4
    # Row 2: not escalated -> must use p3
    p3 = np.array(
        [
            [0.20, 0.05, 0.0, 0.0, 0.0, 0.01],
            [0.25, 0.05, 0.0, 0.0, 0.0, 0.01],
            [0.01, 0.01, 0.0, 0.0, 0.0, 0.01],
        ],
        dtype=np.float32,
    )
    p4 = np.array(
        [
            [0.90, 0.90, 0.0, 0.0, 0.0, 0.01],
            [0.80, 0.80, 0.0, 0.0, 0.0, 0.01],
            [0.70, 0.70, 0.0, 0.0, 0.0, 0.01],
        ],
        dtype=np.float32,
    )
    sq3 = np.full((3, 4), 0.92, dtype=np.float32)
    sq4 = np.full((3, 4), 0.92, dtype=np.float32)
    sq4[0, 3] = 0.20

    p_adap = _adaptive_probs_with_sqi_fallback(p3, sq3, conf, p4, sq4, conf, policy)

    assert np.allclose(p_adap[0], p3[0])
    assert np.allclose(p_adap[1], p4[1])
    assert np.allclose(p_adap[2], p3[2])

