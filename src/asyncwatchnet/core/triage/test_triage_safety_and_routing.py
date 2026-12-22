"""Lifecycle Stage 4: Clinical safety invariants, mimic/pericarditis gates, conformal guarantees, and adaptive routing."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from asyncwatchnet.core.signal.beats import compute_driver_smith
from asyncwatchnet.core.triage import (
    EscalationOutcome,
    TriageReason,
    TriageZone,
    VetoMode,
    merge_s3_s4_escalation,
    resolve_veto_mode,
)
from asyncwatchnet.core.triage.conformal import (
    SQI_LOW,
    _calibrate_single_arm_from_arrays,
    apply_2d_mondrian,
    calc_auprc,
    calc_auroc,
    evaluate_three_zone,
    finite_sample_quantile,
)
from asyncwatchnet.core.triage.routing import (
    allocate_repeat_scan_alphas,
    calibrate_routecert_both_arms,
    execute_mechanism_m1_tq_stepup,
    fit_routecert_tight_policy_on_dev_select,
    fit_routing_policy_on_dev_select,
    fit_voi_triage_flip_router_on_dev_select,
    route_3l_to_4l_regime_a,
    route_3l_to_4l_voi,
)
from asyncwatchnet.core.triage.safety import (
    apply_clinical_triage,
    apply_conformal_triage_peric_aware,
    apply_logit_combiner,
    compute_stage2_differential_probs,
    evaluate_quality_gate,
    fit_multihead_logit_combiner_on_dev_select,
    fit_stage2_ber_veto_on_dev_select,
    fit_stage2_differential_head_on_dev_select,
    select_leads_for_reacquisition,
    strip_sqi_floor_for_k,
)


def test_three_zone_simel_lr_satisfies_bayes_rule_identically():
    """Across Alert (T+), Abstain (T?), and Low-Risk (T-), Prior_Odds * LR(T^z) must equal Posterior_Odds(D+ | T^z)."""
    rng = np.random.default_rng(123)
    y = np.array([1] * 200 + [0] * 600, dtype=np.int64)
    probs = np.concatenate([rng.beta(3.5, 2.0, size=200), rng.beta(2.0, 3.5, size=600)]).astype(np.float32)
    sqis = rng.uniform(0.65, 0.98, size=800).astype(np.float32)

    p_safe = {0: 0.30, 1: 0.22}
    p_alert = {0: 0.78, 1: 0.75}
    res = evaluate_three_zone(y, probs, sqis, p_safe, p_alert)
    c = res["counts"]

    prior_odds = res["n_pos"] / float(res["n_neg"])
    assert math.isclose(prior_odds * res["lr_pos"], c["tp"] / float(c["fp"]), rel_tol=1e-3)
    assert math.isclose(prior_odds * res["lr_abst"], c["abst_pos"] / float(c["abst_neg"]), rel_tol=1e-3)
    assert math.isclose(prior_odds * res["lr_neg"], c["fn"] / float(c["tn"]), rel_tol=1e-3)

    # Low-risk NPV must equal 1 / (1 + Prior_Odds * LR(T-))
    bayes_npv = 100.0 / (1.0 + prior_odds * res["lr_neg"])
    assert math.isclose(bayes_npv, res["npv_pct"], abs_tol=0.05)


def test_finite_sample_quantile_and_ranking_metrics():
    scores = np.arange(1, 101, dtype=np.float64) / 100.0
    # n=100, alpha=0.05 -> ceil(101 * 0.95) = ceil(95.95) = 96th order statistic = 0.96
    assert math.isclose(finite_sample_quantile(scores, 0.05), 0.96, abs_tol=1e-9)

    y = np.array([0, 0, 1, 1], dtype=np.int64)
    s_perfect = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    assert calc_auroc(y, s_perfect) == 1.0
    assert calc_auprc(y, s_perfect) == 1.0


class TestPerChannelAndKScaledBeatSQIGate:
    """Invariant:
      No flatlined or severely degraded active channel may EVER pass into conformal triage (in 3-scan, 4-scan, or
      higher-K modes), and selective re-acquisition MUST cache verified clean channels while requesting re-capture
      only for degraded site(s).
    """

    def test_dead_cr4_channel_in_4scan_mode_is_strictly_blocked(self):
        sqis = np.array([[0.98, 0.98, 0.98, 0.00]], dtype=np.float32)  # Mean = 0.735
        gate_ok, _, active_min, bad_mask = evaluate_quality_gate(sqis, has_lead4=np.array([True]))
        assert not bool(gate_ok[0]), "Dead CR4 channel (`0.00`) slipped past 4-scan quality gate!"
        assert float(active_min[0]) == 0.0
        assert bool(bad_mask[0, 3]) and not bool(bad_mask[0, :3].any())

        # Verify clinical triage forces this strip to Indeterminate (`T?`), never `T+` or `T-`!
        dummy_conf = {
            "unified_acute_triage": {
                "p_safe_ste_2d": {0: 0.15, 1: 0.20},
                "p_safe_isch_2d": {0: 0.15, 1: 0.20},
                "p_alert_ste_2d": {0: 0.70, 1: 0.65},
                "p_alert_isch_2d": {0: 0.70, 1: 0.65},
            }
        }
        p6_extreme = np.array([[0.99, 0.99, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        tri = apply_clinical_triage(p6_extreme, sqis, dummy_conf, has_lead4=np.array([True]))
        assert not bool(tri["pred_alert"][0]) and not bool(tri["pred_safe"][0]) and bool(tri["pred_indet"][0])

    def test_severely_corrupted_single_lead_in_3scan_mode_is_blocked(self):
        sqis_3l = np.array([[0.98, 0.98, 0.25]], dtype=np.float32)  # Mean = 0.737
        gate_ok, _, _, bad_mask = evaluate_quality_gate(sqis_3l)
        assert not bool(gate_ok[0]), "Corrupted CR2 (`0.25`) slipped past 3-scan quality gate!"
        assert bool(bad_mask[0, 2])

    def test_4col_sqi_without_explicit_has_lead4_raises(self):
        sq_4col = np.array([[0.95, 0.96, 0.94, 0.00]], dtype=np.float32)
        with pytest.raises(ValueError, match="has_lead4"):
            evaluate_quality_gate(sq_4col, has_lead4=None)

    def test_k_scaled_strip_floor_mathematically_blocks_zero_channel_for_all_k(self):
        for k in (2, 3, 4, 5, 6):
            fl = strip_sqi_floor_for_k(k)
            max_mean_with_one_dead = (k - 1.0) / float(k)
            assert fl > max_mean_with_one_dead, f"K={k} strip floor {fl} fails to exceed (K-1)/K = {max_mean_with_one_dead}"

    def test_selective_reacquisition_caches_clean_leads_and_targets_only_degraded_site(self):
        res = select_leads_for_reacquisition([0.96, 0.94, 0.95, 0.12], has_lead4=True)
        assert not res["passed"]
        assert res["cached_clean_leads"] == [0, 1, 2]
        assert res["reacquire_leads"] == [3]

        # In 3-scan mode (`has_lead4=False`), zero in slot 3 MUST be ignored so clean 3-lead capture passes!
        res_3l = select_leads_for_reacquisition([0.96, 0.94, 0.95, 0.00], has_lead4=False)
        assert res_3l["passed"]
        assert res_3l["reacquire_leads"] == []


class TestPostSelectionConformalAndRepeatScanValidity:
    """Invariant:
      Adaptive `3L -> 4L` routing MUST be frozen strictly prior to `CONFORMAL-CAL` (Regime A) and `4L` routed
      thresholds MUST be calibrated on the routed `CONFORMAL-CAL` subgroup to maintain finite-sample coverage;
      repeat-scan error allocation MUST reject Šidák and enforce dependence-valid bounds (`sum(alpha_r) <= alpha`).
    """

    def test_regime_a_router_rejects_conformal_cal_derived_policies(self):
        rng = np.random.default_rng(101)
        p_dev = rng.uniform(0.0, 1.0, size=(200, 6))
        y_dev = (p_dev > 0.7).astype(np.float32)
        policy = fit_routing_policy_on_dev_select(p_dev, y_dev)
        assert policy["uses_conformal_cal_quantiles"] is False

        sq_ok = np.full((10, 3), 0.92, dtype=np.float32)
        p_test = np.full((10, 6), 0.50, dtype=np.float32)
        esc = route_3l_to_4l_regime_a(p_test, sq_ok, policy)
        assert esc.shape == (10,) and esc.dtype == bool

        # Explicitly reject any policy claiming dependence on CONFORMAL-CAL quantiles
        bad_policy = dict(policy, uses_conformal_cal_quantiles=True)
        with pytest.raises(ValueError, match="CONFORMAL-CAL"):
            route_3l_to_4l_regime_a(p_test, sq_ok, bad_policy)

    def test_post_selection_4l_calibration_preserves_coverage_on_escalated_subgroup(self):
        # Construct an exchangeable cal/test population where escalated cases are strictly HARDER (lower positive probs)
        # than the marginal population—marginal 4L calibration under-covers, while Regime-A routed calibration covers!
        rng = np.random.default_rng(2026)
        n_cal, n_test = 1200, 1200
        alpha = 0.05

        def _gen_pop(n: int):
            y = np.zeros((n, 6), dtype=np.float32)
            is_pos = rng.random(n) < 0.35
            y[is_pos, 0] = 1.0
            y[is_pos, 1] = 1.0
            m = np.ones_like(y)
            # Easy cases vs hard (ambiguous) cases
            is_hard = rng.random(n) < 0.40
            p3 = np.zeros((n, 6), dtype=np.float32)
            p4 = np.zeros((n, 6), dtype=np.float32)
            # 3L scores: easy pos ~0.92, easy neg ~0.04, hard cases sit in [0.25, 0.65] -> routed to 4L!
            p3[is_pos & (~is_hard), 0] = rng.uniform(0.85, 0.98, size=int((is_pos & (~is_hard)).sum()))
            p3[(~is_pos) & (~is_hard), 0] = rng.uniform(0.01, 0.08, size=int(((~is_pos) & (~is_hard)).sum()))
            p3[is_hard, 0] = rng.uniform(0.25, 0.65, size=int(is_hard.sum()))
            p3[:, 1] = p3[:, 0]
            # 4L scores: easy pos ~0.95, hard pos only ~0.35..0.75 (much harder subgroup!)
            p4[is_pos & (~is_hard), 0] = rng.uniform(0.88, 0.99, size=int((is_pos & (~is_hard)).sum()))
            p4[is_pos & is_hard, 0] = rng.uniform(0.32, 0.78, size=int((is_pos & is_hard).sum()))
            p4[(~is_pos) & (~is_hard), 0] = rng.uniform(0.01, 0.08, size=int(((~is_pos) & (~is_hard)).sum()))
            p4[(~is_pos) & is_hard, 0] = rng.uniform(0.05, 0.35, size=int(((~is_pos) & is_hard).sum()))
            p4[:, 1] = p4[:, 0]
            sq3 = np.full((n, 3), 0.92, dtype=np.float32)
            sq4 = np.full((n, 4), 0.92, dtype=np.float32)
            return p3, sq3, p4, sq4, y, m

        p3_cal, sq3_cal, p4_cal, sq4_cal, y_cal, m_cal = _gen_pop(n_cal)
        p3_te, sq3_te, p4_te, sq4_te, y_te, _ = _gen_pop(n_test)

        # Frozen DEV-SELECT policy (independent of CONFORMAL-CAL)
        policy = {
            "esc_lo_ste": 0.15, "esc_hi_ste": 0.75,
            "esc_lo_isch": 0.15, "esc_hi_isch": 0.75,
            "tau_ber_mimic": 0.15, "tau_scar_mimic": 0.20,
            "uses_conformal_cal_quantiles": False,
        }
        esc_cal = route_3l_to_4l_regime_a(p3_cal, sq3_cal, policy)
        esc_te = route_3l_to_4l_regime_a(p3_te, sq3_te, policy)
        assert int(esc_cal.sum()) > 100 and int(esc_te.sum()) > 100

        c4_routed = _calibrate_single_arm_from_arrays(
            [p4_cal], [sq4_cal], y_cal, m_cal, mode="4lead_regime_a_routed",
            has_lead4_val=True, combiner_cfg=None, row_subset_masks=[esc_cal], alpha_head=alpha,
        )
        assert c4_routed["post_selection_valid"] is True

        tri_te = apply_clinical_triage(p4_te[esc_te], sq4_te[esc_te], c4_routed, has_lead4=np.ones(int(esc_te.sum()), dtype=bool))
        pos_esc = y_te[esc_te, 0] == 1.0
        # Empirical coverage (1 - FNR) on the escalated 4L subgroup MUST hold near >= 1 - alpha (95%)!
        cov = 1.0 - float(tri_te["pred_safe"][pos_esc].mean())
        assert cov >= (1.0 - alpha) - 0.03, f"Post-selection coverage collapsed on escalated 4L arm: {cov:.3f}"

    def test_sidak_repeat_scan_schedule_is_strictly_rejected(self):
        for bad_name in ("sidak", "SIDAK", "šidák", "dunn_sidak"):
            with pytest.raises(ValueError, match="independence"):
                allocate_repeat_scan_alphas(0.05, n_max=3, schedule=bad_name)

    def test_dependence_valid_repeat_scan_schedules_conserve_budget(self):
        bonf = allocate_repeat_scan_alphas(0.05, n_max=3, schedule="bonferroni")
        assert len(bonf["round_alphas"]) == 3
        assert bonf["sum_alphas"] <= 0.05 + 1e-12
        assert all(a > 0.0 for a in bonf["round_alphas"])

        obf = allocate_repeat_scan_alphas(0.05, n_max=3, schedule="obrien_fleming")
        assert obf["sum_alphas"] <= 0.05 + 1e-12
        assert obf["round_alphas"][0] < obf["round_alphas"][-1], "O'Brien-Fleming spend must be front-loaded conservative"

        ev = allocate_repeat_scan_alphas(0.05, n_max=4, schedule="e_value")
        assert ev["anytime_valid"] is True and abs(ev["e_threshold"] - 20.0) < 1e-9


class TestDriverSmithApplicabilityGating:
    """Invariant:
      Driver-Smith scoring on `[I, III, CR2, CR4]` MUST interpolate Virtual `V3` (never plugging raw `STE60_V2` alone
      into the `V3` coefficient, which inflates healthy male BER) AND MUST gate off (`applicable == 0`, `score == 0`)
      for wide QRS (`>= 120 ms`), voltage LVH, or overt upward-convex ST elevation.
    """

    def _base_inputs(self):
        v_st60_8 = torch.zeros((1, 8), dtype=torch.float32)
        qtc_b_ms = torch.tensor([400.0], dtype=torch.float32)
        qrs_ptp8 = torch.full((1, 8), 1.2, dtype=torch.float32)
        r_amp8 = torch.full((1, 8), 1.0, dtype=torch.float32)
        s_amp8 = torch.full((1, 8), 0.3, dtype=torch.float32)
        qrs_width_ms = torch.full((1, 8), 90.0, dtype=torch.float32)
        st_convexity_8 = torch.zeros((1, 8), dtype=torch.float32)
        valid8 = torch.ones((1, 8), dtype=torch.float32)
        return v_st60_8, qtc_b_ms, qrs_ptp8, r_amp8, s_amp8, qrs_width_ms, st_convexity_8, valid8

    def test_healthy_male_ber_does_not_inflate_via_v2_for_v3_substitution(self):
        # Exact audit case: QTc=400 ms, QRS_V2=16 mm (1.6 mV), R_V4=12 mm (1.2 mV), STE60_V2=2.8 mm, STE60_V4=0.2 mm
        # Virtual V3 = 0.5*(2.8 + 0.2) = 1.5 mm -> raw Driver-Smith = 16.76 < 18.2 (comfortably benign, gated < 0!)
        v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8 = self._base_inputs()
        v_st60_8[0, 6] = 0.28  # V2 = 2.8 mm
        v_st60_8[0, 7] = 0.02  # V4 = 0.2 mm -> Virtual V3 = 1.5 mm
        qrs_ptp8[0, 6] = 1.60  # QRS_V2 = 16 mm
        r_amp8[0, 7] = 1.20    # R_V4 = 12 mm

        score, app, ste_v3 = compute_driver_smith(v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8)
        assert float(app[0, 0]) == 1.0
        assert abs(float(ste_v3[0, 0]) - 1.5) < 1e-4
        # Unscaled raw score = score*5 + 18.2 must be ~16.76 (comfortably < 18.2, NOT inflated to 18.14!)
        raw_score = float(score[0, 0]) * 5.0 + 18.2
        assert raw_score < 17.2, f"Healthy male BER suffered V2-for-V3 inflation: raw={raw_score:.2f} (expected ~16.76)"

    def test_wide_qrs_lbbb_gates_driver_smith_off(self):
        v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8 = self._base_inputs()
        v_st60_8[0, 6] = 0.30
        v_st60_8[0, 7] = 0.25
        qrs_w[0, 6] = 148.0  # LBBB wide QRS >= 120 ms
        score, app, _ = compute_driver_smith(v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8)
        assert float(app[0, 0]) == 0.0 and float(score[0, 0]) == 0.0

    def test_voltage_lvh_gates_driver_smith_off(self):
        v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8 = self._base_inputs()
        v_st60_8[0, 6] = 0.20
        v_st60_8[0, 7] = 0.20
        s_amp8[0, 6] = 2.0  # S_V2 = 20 mm
        r_amp8[0, 7] = 2.0  # R_V4 = 20 mm -> S_V2 + R_V4 = 40 mm >= 35 mm LVH!
        score, app, _ = compute_driver_smith(v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8)
        assert float(app[0, 0]) == 0.0 and float(score[0, 0]) == 0.0

    def test_overt_convex_tombstone_stemi_gates_driver_smith_off(self):
        v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8 = self._base_inputs()
        v_st60_8[0, 6] = 0.35
        v_st60_8[0, 7] = 0.30
        conv8[0, 6] = 0.14  # Strong upward-convex bowing
        conv8[0, 7] = 0.12
        score, app, _ = compute_driver_smith(v_st60_8, qtc, qrs_ptp8, r_amp8, s_amp8, qrs_w, conv8, valid8)
        assert float(app[0, 0]) == 0.0 and float(score[0, 0]) == 0.0


def test_combiner_forbids_pericarditis_and_uncorroborated_scar_damping():
    # Even if an adversarial/misconfigured combiner passes negative w_head0[2] and w_head0[5], safety clamp holds!
    cfg = {
        "w_head0": [1.0, 0.0, -0.8, 0.0, -0.5, -1.0],
        "b_head0": 0.0,
        "w_head1": [0.0, 1.0, 0.0, 0.0, -0.3, -0.9],
        "b_head1": 0.0,
        "gamma_ste_ber": 0.50,
        "gamma_isch_ber": 0.20,
    }
    # Vary Head 5 (pericarditis) from -6 to +8 -> Head 0 and Head 1 MUST NOT decrease!
    lg_lo_peric = np.array([[1.5, 1.0, 0.0, 0.0, -4.0, -6.0]], dtype=np.float32)
    lg_hi_peric = np.array([[1.5, 1.0, 0.0, 0.0, -4.0, +8.0]], dtype=np.float32)
    p_lo = apply_logit_combiner(lg_lo_peric, cfg)
    p_hi = apply_logit_combiner(lg_hi_peric, cfg)
    assert p_hi[0, 0] >= p_lo[0, 0] - 1e-7, "Head 5 (Acute Pericarditis) damped Head 0!"
    assert p_hi[0, 1] >= p_lo[0, 1] - 1e-7, "Head 5 (Acute Pericarditis) damped Head 1!"

    # Vary Head 2 (Old Scar) without a verified baseline -> Head 0 MUST NOT decrease!
    lg_lo_scar = np.array([[1.5, 1.0, -4.0, 0.0, -4.0, -4.0]], dtype=np.float32)
    lg_hi_scar = np.array([[1.5, 1.0, +6.0, 0.0, -4.0, -4.0]], dtype=np.float32)
    p_s_lo = apply_logit_combiner(lg_lo_scar, cfg, has_verified_baseline=None)
    p_s_hi = apply_logit_combiner(lg_hi_scar, cfg, has_verified_baseline=None)
    assert p_s_hi[0, 0] >= p_s_lo[0, 0] - 1e-7, "Uncorroborated Old Scar damped single-snapshot Head 0!"

    # Contrast: High Head 4 (BER) DOES cleanly damp Head 0 via the BER-only survival brake!
    lg_hi_ber = np.array([[1.5, 1.0, 0.0, 0.0, +5.0, -4.0]], dtype=np.float32)
    p_ber = apply_logit_combiner(lg_hi_ber, cfg)
    assert p_ber[0, 0] < p_lo[0, 0] - 0.15, "BER survival brake failed to damp benign early repol!"


def test_fitted_dev_select_combiner_enforces_zero_pericarditis_and_scar_weights():
    rng = np.random.default_rng(88)
    n = 400
    y = np.zeros((n, 6), dtype=np.float32)
    y[:80, 0] = 1.0
    y[:120, 1] = 1.0
    y[120:180, 2] = 1.0
    y[180:240, 4] = 1.0
    y[240:280, 5] = 1.0
    lg = rng.normal(0.0, 0.8, size=(n, 6)) + 2.5 * (y - 0.3)
    cfg = fit_multihead_logit_combiner_on_dev_select(lg, y)
    assert cfg["w_head0"][2] >= 0.0, f"Fitted combiner allowed scar damping of Head 0: {cfg['w_head0']}"
    assert cfg["w_head0"][5] >= 0.0, f"Fitted combiner allowed pericarditis damping of Head 0: {cfg['w_head0']}"
    assert cfg["w_head1"][5] >= 0.0


def test_triage_blocks_safe_clearance_for_acute_pericarditis():
    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.10, 1: 0.15},
            "p_safe_isch_2d": {0: 0.10, 1: 0.15},
            "p_alert_ste_2d": {0: 0.70, 1: 0.65},
            "p_alert_isch_2d": {0: 0.70, 1: 0.65},
        }
    }
    sq_clean = np.full((2, 4), 0.94, dtype=np.float32)
    p6 = np.array(
        [
            [0.01, 0.02, 0.01, 0.01, 0.92, 0.05],  # Row 0: Pure BER -> MAY clear safely to T-
            [0.01, 0.02, 0.01, 0.01, 0.05, 0.88],  # Row 1: Acute Pericarditis -> MUST NEVER clear to T-!
        ],
        dtype=np.float32,
    )
    tri = apply_clinical_triage(p6, sq_clean, conf, has_lead4=np.array([True, True]), tau_pericarditis=0.50)
    assert bool(tri["pred_safe"][0]) and not bool(tri["urgent_pericarditis"][0])
    assert bool(tri["urgent_pericarditis"][1]) and not bool(tri["pred_safe"][1]), (
        "CRITICAL SAFETY FAILURE: Acute Pericarditis cleared to T- ('Safe Clearance')!"
    )


def test_stage2_ber_brake_never_clears_to_t_minus_and_flags_ber_indet():
    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.02, 1: 0.02},
            "p_safe_isch_2d": {0: 0.08, 1: 0.08},
            "p_alert_ste_2d": {0: 0.45, 1: 0.45},
            "p_alert_ste_diff_2d": {0: 0.45, 1: 0.45},
            "p_alert_isch_2d": {0: 0.80, 1: 0.80},
        }
    }
    sq_clean = np.full((3, 4), 0.94, dtype=np.float32)
    p6 = np.array(
        [
            [0.005, 0.02, 0.01, 0.01, 0.002, 0.001],
            [0.85, 0.70, 0.05, 0.02, 0.004, 0.002],
            [0.72, 0.45, 0.01, 0.02, 0.82, 0.01],
        ],
        dtype=np.float32,
    )
    p_diff = np.array([0.005, 0.88, 0.001], dtype=np.float32)
    tri = apply_clinical_triage(p6, sq_clean, conf, has_lead4=np.ones(3, dtype=bool), p_ste_diff=p_diff)

    assert bool(tri["pred_safe"][0]) and not bool(tri["pred_alert"][0])
    assert bool(tri["pred_alert"][1]) and not bool(tri["pred_safe"][1])
    assert not bool(tri["pred_alert"][2]), "BER mimic should be held back from false T+ urgent STEMI alert"
    assert not bool(tri["pred_safe"][2]), "CRITICAL SAFETY FAILURE: Stage-2 BER brake pushed elevated-STE patient into T- Safe!"
    assert bool(tri["pred_indet"][2]) and bool(tri["possible_ber_mimic_indet"][2])


def test_stage2_zero_sensitivity_to_pericarditis_and_old_scar_logits():
    for mode in ("legacy", "conditional_ber_veto"):
        cfg = {"enabled": True, "mode": mode, "w_ste": 1.2, "w_isch": 0.3, "gamma_ber": 2.5, "tau_ber": -2.5, "bias": 0.0}
        lg_base = np.array([[1.5, 1.0, -4.0, -3.0, -5.0, -5.0]], dtype=np.float32)
        lg_peric_scar_cond = np.array([[1.5, 1.0, +9.0, +9.0, -5.0, +9.0]], dtype=np.float32)
        p_a = compute_stage2_differential_probs(lg_base, cfg)
        p_b = compute_stage2_differential_probs(lg_peric_scar_cond, cfg)
        assert float(abs(p_a[0] - p_b[0])) == 0.0, f"Scar/BBB/Pericarditis leaked into Stage-2 ({mode})!"


def test_stage2_conditional_veto_is_strictly_monotonic_and_conformal_calibrated():
    # 1. Monotonicity invariant: conditional BER veto can NEVER create a new T+ alert on alert_ste_raw==False
    #    and can NEVER push an alert_ste_raw==True encounter into T- Safe Clearance.
    conf = {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.02, 1: 0.02},
            "p_safe_isch_2d": {0: 0.08, 1: 0.08},
            "p_alert_ste_2d": {0: 0.50, 1: 0.50},
            "p_veto_ste_diff_2d": {0: 0.35, 1: 0.35},
            "p_alert_isch_2d": {0: 0.85, 1: 0.85},
        }
    }
    sq_clean = np.full((4, 4), 0.94, dtype=np.float32)
    p6 = np.array(
        [
            [0.01, 0.02, 0.01, 0.01, 0.01, 0.01],  # Row 0: Pure Normal -> T- Safe (even if p_diff=1.0!)
            [0.30, 0.20, 0.60, 0.10, 0.01, 0.01],  # Row 1: Old Scar (below raw T+) -> stays T?, NEVER promoted to T+!
            [0.85, 0.70, 0.05, 0.05, 0.01, 0.01],  # Row 2: True STEMI (passes raw T+ & veto) -> T+ Alert
            [0.75, 0.15, 0.01, 0.01, 0.88, 0.01],  # Row 3: BER mimic (passes raw T+, fails veto) -> T? BER-indet, NEVER T-!
        ],
        dtype=np.float32,
    )
    p_diff = np.array([1.0, 1.0, 0.92, 0.04], dtype=np.float32)
    tri_base = apply_clinical_triage(p6, sq_clean, conf, has_lead4=np.ones(4, dtype=bool), p_ste_diff=None)
    tri_veto = apply_clinical_triage(p6, sq_clean, conf, has_lead4=np.ones(4, dtype=bool), p_ste_diff=p_diff)

    # Exact T- invariance & monotonic T+ reduction!
    assert np.array_equal(tri_veto["pred_safe"], tri_base["pred_safe"]), "Conditional veto mutated Stage-1 T-!"
    assert bool(np.all(tri_veto["pred_alert"] <= tri_base["pred_alert"])), "Conditional veto created a new T+ alert!"
    assert bool(tri_veto["pred_safe"][0]) and not bool(tri_veto["pred_alert"][0])
    assert not bool(tri_veto["pred_alert"][1]) and bool(tri_veto["pred_indet"][1])
    assert bool(tri_veto["pred_alert"][2])
    assert not bool(tri_veto["pred_alert"][3]) and not bool(tri_veto["pred_safe"][3]) and bool(tri_veto["possible_ber_mimic_indet"][3])

    # 2. Finite-sample conformal calibration of `p_veto_ste_diff_2d` on CONFORMAL-CAL at alpha_veto=0.05
    rng = np.random.default_rng(202632)
    n_norm, n_ste, n_ber = 600, 200, 150
    n_tot = n_norm + n_ste + n_ber
    y_cal = np.zeros((n_tot, 6), dtype=np.float32)
    y_cal[n_norm : n_norm + n_ste, 0] = 1.0
    y_cal[n_norm : n_norm + n_ste, 1] = 1.0
    y_cal[n_norm + n_ste :, 4] = 1.0
    m_cal = np.ones_like(y_cal)
    p6_cal = np.zeros((n_tot, 6), dtype=np.float32)
    p6_cal[:n_norm, 0] = rng.uniform(0.001, 0.05, size=n_norm)
    p6_cal[n_norm : n_norm + n_ste, 0] = rng.uniform(0.55, 0.98, size=n_ste)
    p6_cal[n_norm + n_ste :, 0] = rng.uniform(0.55, 0.90, size=n_ber)
    p6_cal[:, 1] = np.clip(p6_cal[:, 0] * 0.6, 0.0, 0.80)
    p_diff_cal = np.concatenate([
        rng.uniform(0.01, 0.99, size=n_norm),
        rng.uniform(0.65, 0.99, size=n_ste),
        rng.uniform(0.01, 0.25, size=n_ber),
    ]).astype(np.float32)
    sq_cal = np.full((n_tot, 4), 0.93, dtype=np.float32)

    cal_cfg = _calibrate_single_arm_from_arrays(
        [p6_cal], [sq_cal], y_cal, m_cal, mode="4lead_always", has_lead4_val=True, combiner_cfg=None,
        p_ste_diff_list=[p_diff_cal], stage2_diff_cfg={"enabled": True, "mode": "conditional_ber_veto"}, alpha_veto=0.05,
    )
    assert "p_veto_ste_diff_2d" in cal_cfg["unified_acute_triage"]
    assert "p_alert_ste_diff_2d" not in cal_cfg["unified_acute_triage"]
    assert cal_cfg["alpha_veto"] == 0.05
    # Veto threshold should sit near ~0.65 (preserving >=95% of true STEMIs while rejecting 100% of BERs <= 0.25!)
    assert 0.50 <= cal_cfg["unified_acute_triage"]["p_veto_ste_diff_2d"][1] <= 0.80


def test_stage2_one_sided_softplus_leaves_normals_and_stemi_unperturbed():
    cfg = {"enabled": True, "w_ste": 1.0, "w_isch": 0.0, "gamma_ber": 2.5, "tau_ber": -2.0, "bias": 0.0}
    lg = np.array(
        [
            [-6.0, -5.0, -5.0, -5.0, -8.0, -8.0],  # Pure normal (l4 = -8 << -2)
            [+2.0, +1.5, -4.0, -4.0, -7.0, -8.0],  # True STEMI (l4 = -7 << -2)
            [+1.2, +0.5, -4.0, -4.0, +1.5, -4.0],  # BER mimic (l4 = +1.5 >> -2)
        ],
        dtype=np.float32,
    )
    p_diff = compute_stage2_differential_probs(lg, cfg)
    p_raw = 1.0 / (1.0 + np.exp(-lg[:, 0]))
    assert abs(float(p_diff[0]) - float(p_raw[0])) < 1e-3, "Pure normal should NOT shift upward!"
    assert abs(float(p_diff[1]) - float(p_raw[1])) < 0.02, "True STEMI with low p_ber should stay un-damped!"
    assert float(p_diff[2]) < 0.02 and float(p_raw[2]) > 0.70, "High-p_ber mimic must be strongly demoted!"


def test_fit_stage2_differential_head_lifts_ste_vs_ber_without_hurting_global_ste():
    rng = np.random.default_rng(2026)
    lg_norm = np.column_stack([rng.normal(-4.5, 0.8, 400), rng.normal(-4.0, 0.8, 400), np.full((400, 2), -4.0), rng.normal(-5.0, 0.7, 400), np.full(400, -6.0)])
    lg_ste = np.column_stack([rng.normal(+1.2, 0.9, 80), rng.normal(+1.0, 0.8, 80), np.full((80, 2), -3.0), rng.normal(-4.5, 0.8, 80), np.full(80, -5.0)])
    lg_ber = np.column_stack([rng.normal(+0.7, 0.9, 60), rng.normal(-0.5, 0.8, 60), np.full((60, 2), -3.0), rng.normal(+0.8, 0.8, 60), np.full(60, -4.0)])
    lg_all = np.vstack([lg_norm, lg_ste, lg_ber]).astype(np.float32)
    y_all = np.zeros((len(lg_all), 6), dtype=np.float32)
    y_all[400:480, 0] = 1.0
    y_all[400:480, 1] = 1.0
    y_all[480:, 4] = 1.0

    cfg = fit_stage2_differential_head_on_dev_select(lg_all, y_all)
    assert cfg["enabled"] is True
    assert cfg["mode"] == "conditional_ber_veto"
    assert cfg["gamma_ber"] > 0.2
    assert cfg["dev_select_after"]["ste_vs_ber_auroc"] > cfg["dev_select_before"]["ste_vs_ber_auroc"] + 0.15
    assert cfg["dev_select_after"]["ste_vs_all_auroc"] == cfg["dev_select_before"]["ste_vs_all_auroc"]


def test_tail_focused_stage2_ber_veto_uses_onesided_tau_and_zero_peric_scar_leakage():
    rng = np.random.default_rng(202644)
    lg_norm = np.column_stack([rng.normal(-4.5, 0.8, 300), rng.normal(-4.0, 0.8, 300), np.full((300, 2), -4.0), rng.normal(-5.0, 0.7, 300), np.full(300, -6.0)])
    lg_ste = np.column_stack([rng.normal(+1.2, 0.9, 100), rng.normal(+1.0, 0.8, 100), np.full((100, 2), -3.0), rng.normal(-4.2, 0.9, 100), np.full(100, -5.0)])
    lg_ber = np.column_stack([rng.normal(+0.8, 0.9, 80), rng.normal(-0.6, 0.8, 80), np.full((80, 2), -3.0), rng.normal(+0.9, 0.8, 80), np.full(80, -4.0)])
    lg_all = np.vstack([lg_norm, lg_ste, lg_ber]).astype(np.float32)
    y_all = np.zeros((len(lg_all), 6), dtype=np.float32)
    y_all[300:400, 0] = 1.0
    y_all[300:400, 1] = 1.0
    y_all[400:, 4] = 1.0

    cfg = fit_stage2_ber_veto_on_dev_select(lg_all, y_all)
    assert cfg["enabled"] is True and cfg["mode"] == "conditional_ber_veto"
    assert -3.0 <= cfg["tau_ber"] <= -1.0, f"Expected true one-sided tau_ber in [-3.0, -1.0], got {cfg['tau_ber']}"
    assert cfg["dev_select_after"]["ste_vs_ber_auroc"] > cfg["dev_select_before"]["ste_vs_ber_auroc"] + 0.15

    # Zero sensitivity to Old Scar (Head 2), Conduction (Head 3), and Pericarditis (Head 5)
    lg_a = np.array([[1.2, 0.8, -4.0, -4.0, -3.5, -5.0]], dtype=np.float32)
    lg_b = np.array([[1.2, 0.8, +9.0, +9.0, -3.5, +9.0]], dtype=np.float32)
    assert float(abs(compute_stage2_differential_probs(lg_a, cfg)[0] - compute_stage2_differential_probs(lg_b, cfg)[0])) == 0.0


def _dummy_conformal_cfg() -> dict:
    return {
        "head5_acute_pericarditis": {
            "p_safe_2d": {"0": 0.015, "1": 0.008},
            "p_alert_2d": {"0": 0.10, "1": 0.10},
        },
        "unified_acute_triage": {
            "p_safe_ste_2d": {"0": 0.04, "1": 0.03},
            "p_safe_isch_2d": {"0": 0.10, "1": 0.08},
            "p_alert_ste_2d": {"0": 0.55, "1": 0.50},
            "p_alert_isch_2d": {"0": 0.80, "1": 0.75},
            "p_veto_ste_diff_2d": {"0": 0.45, "1": 0.45},
        },
    }


def test_mechanism_m1a_monotonic_safety_and_pericarditis_gate() -> None:
    cfg = _dummy_conformal_cfg()
    # Row 0: Ultra-safe control -> stops at 3L as T-
    # Row 1: Low STE/Isch on 3L, BUT elevated Head-5 Pericarditis (0.04 > 0.008) -> blocked from T-, escalates to S4!
    # Row 2: Borderline 3L T? (p0=0.20), high 4L (p0=0.80, pd4=0.85) -> escalates to S4, upgrades T? -> T+!
    # Row 3: Borderline 3L T? (p0=0.18, e.g. focal inferior/septal), calm 4L (p0=0.01) -> in M1a MUST stay T?, NEVER T-!
    # Row 4: Unambiguous 3L T+ (p0=0.85, pd3=0.90, p5=0.01) -> stops immediately at 3L as T+!
    p3 = np.array([
        [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],
        [0.01, 0.02, 0.01, 0.01, 0.01, 0.040],
        [0.20, 0.15, 0.02, 0.01, 0.05, 0.002],
        [0.18, 0.12, 0.02, 0.01, 0.02, 0.002],
        [0.85, 0.80, 0.01, 0.01, 0.01, 0.005],
    ], dtype=np.float32)
    p4 = np.array([
        [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],
        [0.02, 0.03, 0.01, 0.01, 0.01, 0.650],
        [0.80, 0.70, 0.02, 0.01, 0.03, 0.002],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.001],
        [0.88, 0.82, 0.01, 0.01, 0.01, 0.005],
    ], dtype=np.float32)
    sq3 = np.full((5, 4), 0.92, dtype=np.float32)
    sq4 = np.full((5, 4), 0.92, dtype=np.float32)
    pd3 = np.array([0.05, 0.05, 0.30, 0.25, 0.90], dtype=np.float32)
    pd4 = np.array([0.05, 0.05, 0.85, 0.05, 0.92], dtype=np.float32)

    tri_3l = apply_conformal_triage_peric_aware(p3, sq3[:, :3], cfg, has_lead4=None, p_ste_diff=pd3)
    tri_m1a, esc_m, _, _ = execute_mechanism_m1_tq_stepup(
        p3, sq3, cfg, p4, sq4, cfg, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
    )

    # Row 0 & Row 4 stop at 3 leads; Rows 1, 2, 3 escalate to 4th lead
    assert list(esc_m) == [False, True, True, True, False]
    # Exact monotonic T- invariant: M1a T- equals pericarditis-aware 3L T-
    assert np.array_equal(tri_m1a["pred_safe"], tri_3l["pred_safe"])
    assert list(tri_m1a["pred_safe"]) == [True, False, False, False, False]
    # Row 2 upgraded T? -> T+, Row 4 stopped as T+ at 3L, Row 3 protected from false CR4 reassurance (remains T?)
    assert list(tri_m1a["pred_alert"]) == [False, False, True, False, True]
    assert list(tri_m1a["pred_indet"]) == [False, True, False, True, False]

    # M1c split-alert S4 tightening: stricter S4 T+ threshold prevents marginal S4 false alarms while preserving identical T-
    cfg_s4_strict = _dummy_conformal_cfg()
    cfg_s4_strict["unified_acute_triage"]["p_alert_ste_2d"] = {"0": 0.90, "1": 0.85}
    cfg_s4_strict["unified_acute_triage"]["p_alert_isch_2d"] = {"0": 0.92, "1": 0.88}
    tri_m1c, esc_m1c, _, _ = execute_mechanism_m1_tq_stepup(
        p3, sq3, cfg, p4, sq4, cfg_s4_strict, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
    )
    assert np.array_equal(esc_m1c, esc_m)
    assert np.array_equal(tri_m1c["pred_safe"], tri_m1a["pred_safe"])
    assert list(tri_m1c["pred_alert"]) == [False, False, False, False, True]


def test_routecert_both_arms_and_voi_router() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y = np.zeros((n, 6), dtype=np.float32)
    y[:40, 0] = 1.0
    y[:60, 1] = 1.0
    y[60:75, 4] = 1.0
    y[75:85, 5] = 1.0
    m = np.ones_like(y)

    p3 = np.clip(rng.beta(1.2, 5.0, size=(n, 6)) + 0.45 * y, 0.001, 0.999).astype(np.float32)
    p4 = np.clip(p3 + rng.normal(0.0, 0.08, size=(n, 6)) + 0.12 * y, 0.001, 0.999).astype(np.float32)
    sq3 = np.full((n, 3), 0.90, dtype=np.float32)
    sq4 = np.full((n, 4), 0.90, dtype=np.float32)

    pol_m2 = fit_routecert_tight_policy_on_dev_select(p3, y, m)
    assert pol_m2["esc_lo_ste"] <= 0.20
    assert pol_m2["tau_peric_escalate"] <= 0.05

    pol_m3 = fit_voi_triage_flip_router_on_dev_select(p3, sq3, p4, y, m)
    esc_m3 = route_3l_to_4l_voi(p3, sq3, pol_m3)
    assert esc_m3.shape == (n,)

    c3_s3, c4_s4 = calibrate_routecert_both_arms(
        [p3], [sq3], [p4], [sq4], y, m, [esc_m3],
        combiner_3l=None, combiner_4l=None, pd3_list=None, pd4_list=None, stage2_diff_3l=None, stage2_diff_4l=None,
    )
    assert c3_s3["post_selection_valid"] is True
    assert c4_s4["post_selection_valid"] is True


class TestExplicitTriageStateEnumsAndSchemaInvariants:
    """Explicit TriageZone / TriageReason single source of truth and invariant dict schemas."""

    def test_clinical_triage_zone_and_reason_partition_all_clinical_outcomes(self) -> None:
        # Arrange: 7 encounters covering every distinct TriageZone / TriageReason transition
        cfg = _dummy_conformal_cfg()
        sq = np.array(
            [
                [0.92, 0.92, 0.92, 0.92],  # 0: SAFE / OK
                [0.92, 0.92, 0.92, 0.10],  # 1: INDETERMINATE / SQI_FAILED (dead CR4)
                [0.92, 0.92, 0.92, 0.92],  # 2: ALERT / ACUTE_ALERT
                [0.92, 0.92, 0.92, 0.92],  # 3: ALERT / ACUTE_ALERT_WITH_PERICARDITIS
                [0.92, 0.92, 0.92, 0.92],  # 4: INDETERMINATE / BER_VETO_INDET
                [0.92, 0.92, 0.92, 0.92],  # 5: INDETERMINATE / PERICARDITIS_URGENT
                [0.92, 0.92, 0.92, 0.92],  # 6: INDETERMINATE / UNCERTAIN_SCORE
            ],
            dtype=np.float32,
        )
        p6 = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],  # 0: Safe
                [0.95, 0.95, 0.01, 0.01, 0.01, 0.002],  # 1: SQI fail overrides high score
                [0.85, 0.70, 0.01, 0.01, 0.01, 0.010],  # 2: Acute alert without pericarditis
                [0.85, 0.70, 0.01, 0.01, 0.01, 0.750],  # 3: Acute alert + urgent pericarditis
                [0.75, 0.20, 0.01, 0.01, 0.88, 0.010],  # 4: BER vetoed -> INDETERMINATE
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.720],  # 5: Urgent pericarditis blocks SAFE
                [0.25, 0.30, 0.01, 0.01, 0.01, 0.002],  # 6: Uncertain middle band
            ],
            dtype=np.float32,
        )
        p_diff = np.array([0.05, 0.95, 0.90, 0.90, 0.10, 0.05, 0.30], dtype=np.float32)

        # Act
        tri = apply_clinical_triage(
            p6, sq, cfg, has_lead4=np.ones(len(p6), dtype=bool), tau_pericarditis=0.50, p_ste_diff=p_diff
        )

        # Assert: exact zone & reason codes and 1-to-1 consistency with legacy boolean masks
        assert list(tri["zone"]) == [
            TriageZone.SAFE,
            TriageZone.INDETERMINATE,
            TriageZone.ALERT,
            TriageZone.ALERT,
            TriageZone.INDETERMINATE,
            TriageZone.INDETERMINATE,
            TriageZone.INDETERMINATE,
        ]
        assert list(tri["reason"]) == [
            TriageReason.OK,
            TriageReason.SQI_FAILED,
            TriageReason.ACUTE_ALERT,
            TriageReason.ACUTE_ALERT_WITH_PERICARDITIS,
            TriageReason.BER_VETO_INDET,
            TriageReason.PERICARDITIS_URGENT,
            TriageReason.UNCERTAIN_SCORE,
        ]
        assert np.array_equal(tri["pred_safe"], tri["zone"] == TriageZone.SAFE)
        assert np.array_equal(tri["pred_alert"], tri["zone"] == TriageZone.ALERT)
        assert np.array_equal(tri["pred_indet"], tri["zone"] == TriageZone.INDETERMINATE)
        # Mutually exclusive & exhaustive partition
        assert np.all(
            tri["pred_safe"].astype(int) + tri["pred_alert"].astype(int) + tri["pred_indet"].astype(int) == 1
        )

    def test_peric_aware_triage_keeps_peric_conformal_blocked_schema_invariant(self) -> None:
        # Arrange
        cfg_with_h5 = _dummy_conformal_cfg()
        cfg_no_h5 = {"unified_acute_triage": dict(cfg_with_h5["unified_acute_triage"])}
        sq = np.full((2, 4), 0.92, dtype=np.float32)
        p6 = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],  # Below Head-5 p_safe_2d[1]=0.008 -> SAFE
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.050],  # Above Head-5 p_safe_2d[1]=0.008 -> conformal blocked
            ],
            dtype=np.float32,
        )
        hl4 = np.ones(2, dtype=bool)

        # Act
        tri_enabled = apply_conformal_triage_peric_aware(p6, sq, cfg_with_h5, has_lead4=hl4)
        tri_disabled = apply_conformal_triage_peric_aware(
            p6, sq, cfg_with_h5, has_lead4=hl4, use_conformal_peric_safe_gate=False
        )
        tri_no_h5 = apply_conformal_triage_peric_aware(p6, sq, cfg_no_h5, has_lead4=hl4)

        # Assert: enabled blocks row 1 with explicit reason; disabled/missing-config still return all-False key
        assert list(tri_enabled["peric_conformal_blocked"]) == [False, True]
        assert list(tri_enabled["zone"]) == [TriageZone.SAFE, TriageZone.INDETERMINATE]
        assert list(tri_enabled["reason"]) == [TriageReason.OK, TriageReason.PERICARDITIS_CONFORMAL_BLOCKED]

        for tri_off in (tri_disabled, tri_no_h5):
            assert "peric_conformal_blocked" in tri_off
            assert list(tri_off["peric_conformal_blocked"]) == [False, False]
            assert list(tri_off["zone"]) == [TriageZone.SAFE, TriageZone.SAFE]
            assert list(tri_off["reason"]) == [TriageReason.OK, TriageReason.OK]


class TestMondrianSQIAlignmentAndM1StateTransitions:
    """SQI floor alignment in apply_2d_mondrian, M1b per-sample SQI bins, and S4 SQI-failure fallback."""

    def test_apply_2d_mondrian_aligns_with_k_scaled_and_per_lead_sqi_floors(self) -> None:
        # Arrange
        p_safe = {0: 0.20, 1: 0.20}
        p_alert = {0: 0.80, 1: 0.80}
        probs = np.array([0.95, 0.95], dtype=np.float32)

        # Act: 2D per-lead SQIs where row 0 has dead 4th lead (mean=0.735) and row 1 is clean
        sq_4l = np.array([[0.98, 0.98, 0.98, 0.00], [0.92, 0.92, 0.92, 0.92]], dtype=np.float32)
        decided_2d, alert_2d, _ = apply_2d_mondrian(probs, sq_4l, p_safe, p_alert, has_lead4=np.array([True, True]))

        # Act: 1D strip SQIs right below vs at strip_sqi_floor_for_k(3)
        floor_3l = strip_sqi_floor_for_k(3)
        sq_1d = np.array([floor_3l - 0.01, floor_3l + 0.01], dtype=np.float32)
        decided_1d, alert_1d, _ = apply_2d_mondrian(probs, sq_1d, p_safe, p_alert, k_active=3)

        # Assert
        assert math.isclose(SQI_LOW, floor_3l, rel_tol=1e-9)
        assert list(decided_2d) == [False, True]
        assert list(alert_2d) == [False, True]
        assert list(decided_1d) == [False, True]
        assert list(alert_1d) == [False, True]

    def test_mechanism_m1b_uses_per_sample_sqi_bin_thresholds(self) -> None:
        # Arrange: bin 0 (mod SQI < 0.85) has much stricter p_safe thresholds than bin 1 (high SQI >= 0.85).
        # Both rows escalate from 3L T? (p0=0.05 > p_safe_3l) and have identical 4L p4=(0.004, 0.004).
        # Row 0 has mod SQI (0.82 -> bin 0: ps3_0*1.5=0.03 < 0.05 -> must NOT clear to SAFE).
        # Row 1 has high SQI (0.94 -> bin 1: ps3_0*1.5=0.06 >= 0.05 and ps4_0*0.25=0.01 >= 0.004 -> clears to SAFE).
        cfg = {
            "head5_acute_pericarditis": {
                "p_safe_2d": {"0": 0.05, "1": 0.05},
                "p_alert_2d": {"0": 0.20, "1": 0.20},
            },
            "unified_acute_triage": {
                "p_safe_ste_2d": {"0": 0.02, "1": 0.04},
                "p_safe_isch_2d": {"0": 0.04, "1": 0.08},
                "p_alert_ste_2d": {"0": 0.60, "1": 0.60},
                "p_alert_isch_2d": {"0": 0.80, "1": 0.80},
                "p_veto_ste_diff_2d": {"0": 0.45, "1": 0.45},
            },
        }
        p3 = np.array(
            [
                [0.05, 0.05, 0.01, 0.01, 0.01, 0.001],  # Row 0: mod SQI (bin 0)
                [0.05, 0.05, 0.01, 0.01, 0.01, 0.001],  # Row 1: high SQI (bin 1)
            ],
            dtype=np.float32,
        )
        p4 = np.array(
            [
                [0.004, 0.004, 0.01, 0.01, 0.01, 0.001],
                [0.004, 0.004, 0.01, 0.01, 0.01, 0.001],
            ],
            dtype=np.float32,
        )
        sq3 = np.array([[0.82, 0.82, 0.82, 0.82], [0.94, 0.94, 0.94, 0.94]], dtype=np.float32)
        sq4 = np.array([[0.82, 0.82, 0.82, 0.82], [0.94, 0.94, 0.94, 0.94]], dtype=np.float32)
        pd3 = np.array([0.05, 0.05], dtype=np.float32)
        pd4 = np.array([0.01, 0.01], dtype=np.float32)

        # Act
        tri_m1b, esc_m, _, _ = execute_mechanism_m1_tq_stepup(
            p3, sq3, cfg, p4, sq4, cfg, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=True
        )

        # Assert: bin 0 stays INDETERMINATE while bin 1 clears to SAFE
        assert list(esc_m) == [True, True]
        assert list(tri_m1b["escalation_outcome"]) == [EscalationOutcome.ESCALATED_S4, EscalationOutcome.ESCALATED_S4]
        assert list(tri_m1b["zone"]) == [TriageZone.INDETERMINATE, TriageZone.SAFE]
        assert list(tri_m1b["pred_safe"]) == [False, True]
        assert list(tri_m1b["reason"]) == [TriageReason.UNCERTAIN_SCORE, TriageReason.OK]

    def test_mechanism_m1_s4_sqi_failure_falls_back_to_s3_and_preserves_peric_on_alert(self) -> None:
        # Arrange:
        # Row 0: Clean 3L SAFE -> STOPPED_S3
        # Row 1: Clean 3L T? -> Clean 4L ALERT -> ESCALATED_S4
        # Row 2: Clean 3L T? (Head-5 conformal blocked) -> Dead CR4 (S4 SQI fail) -> FALLBACK_S3_AFTER_S4_SQI_FAIL
        # Row 3: Clean 3L T+ with peric_on_alert (p5=0.25 >= 0.10) -> Dead CR4 (S4 SQI fail) -> FALLBACK_S3 preserves ALERT!
        cfg = _dummy_conformal_cfg()
        p3 = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],
                [0.20, 0.15, 0.01, 0.01, 0.01, 0.002],
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.040],
                [0.85, 0.70, 0.01, 0.01, 0.01, 0.250],
            ],
            dtype=np.float32,
        )
        p4 = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],
                [0.82, 0.72, 0.01, 0.01, 0.01, 0.002],
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.001],
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.001],
            ],
            dtype=np.float32,
        )
        sq3 = np.full((4, 4), 0.92, dtype=np.float32)
        sq4 = np.array(
            [
                [0.92, 0.92, 0.92, 0.92],
                [0.92, 0.92, 0.92, 0.92],
                [0.92, 0.92, 0.92, 0.05],  # Flatlined CR4 -> S4 SQI fail
                [0.92, 0.92, 0.92, 0.05],  # Flatlined CR4 -> S4 SQI fail
            ],
            dtype=np.float32,
        )
        pd3 = np.array([0.05, 0.30, 0.05, 0.90], dtype=np.float32)
        pd4 = np.array([0.05, 0.88, 0.05, 0.05], dtype=np.float32)

        # Act
        tri_m1, esc_m, p_eff, pd_eff = execute_mechanism_m1_tq_stepup(
            p3, sq3, cfg, p4, sq4, cfg, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
        )

        # Assert: explicit 3-way EscalationOutcome
        assert list(esc_m) == [False, True, True, True]
        assert list(tri_m1["escalation_outcome"]) == [
            EscalationOutcome.STOPPED_S3,
            EscalationOutcome.ESCALATED_S4,
            EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL,
            EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL,
        ]
        # Fallback rows preserve valid S3 gate_pass, peric_on_alert monotonicity, and S3 probabilities
        assert list(tri_m1["gate_pass"]) == [True, True, True, True]
        assert list(tri_m1["zone"]) == [
            TriageZone.SAFE,
            TriageZone.ALERT,
            TriageZone.INDETERMINATE,
            TriageZone.ALERT,
        ]
        assert list(tri_m1["reason"]) == [
            TriageReason.OK,
            TriageReason.ACUTE_ALERT,
            TriageReason.PERICARDITIS_CONFORMAL_BLOCKED,
            TriageReason.ACUTE_ALERT,
        ]
        assert list(tri_m1["pred_alert"]) == [False, True, False, True]
        assert list(tri_m1["peric_conformal_blocked"]) == [False, False, True, False]
        assert np.allclose(p_eff[1], p4[1])
        assert np.allclose(p_eff[2], p3[2])
        assert np.allclose(p_eff[3], p3[3])
        assert pd_eff is not None and math.isclose(float(pd_eff[3]), float(pd3[3]), rel_tol=1e-6)


class TestVetoModePericarditisAndEscalationMerge:
    """VetoMode resolution, BER+pericarditis reason preservation, min_lead_floor forwarding, and S3->S4 merge."""

    def test_resolve_veto_mode_handles_all_configs_and_missing_diff_scores(self) -> None:
        # Arrange
        p_diff = np.array([0.5], dtype=np.float32)
        u_none: dict = {"p_alert_ste_2d": {0: 0.5, 1: 0.5}}
        u_legacy = {"p_alert_ste_diff_2d": {0: 0.5, 1: 0.5}}
        u_cond = {"p_veto_ste_diff_2d": {0: 0.4, 1: 0.4}, "p_alert_ste_diff_2d": {0: 0.5, 1: 0.5}}

        # Act & Assert
        assert resolve_veto_mode(u_cond, None) is VetoMode.NONE
        assert resolve_veto_mode(u_none, p_diff) is VetoMode.NONE
        assert resolve_veto_mode(u_legacy, p_diff) is VetoMode.LEGACY_STAGE2
        assert resolve_veto_mode(u_cond, p_diff) is VetoMode.CONDITIONAL_BER_VETO

    def test_ber_veto_cooccurring_with_urgent_pericarditis_emits_explicit_combined_reason(self) -> None:
        # Arrange: encounter triggers raw STE alert, is vetoed by Stage-2 BER head, AND has p5 >= 0.50
        cfg = _dummy_conformal_cfg()
        sq = np.full((1, 4), 0.92, dtype=np.float32)
        p6 = np.array([[0.75, 0.20, 0.01, 0.01, 0.85, 0.72]], dtype=np.float32)
        p_diff = np.array([0.10], dtype=np.float32)

        # Act
        tri = apply_clinical_triage(p6, sq, cfg, has_lead4=np.array([True]), tau_pericarditis=0.50, p_ste_diff=p_diff)

        # Assert
        assert list(tri["zone"]) == [TriageZone.INDETERMINATE]
        assert bool(tri["possible_ber_mimic_indet"][0]) and bool(tri["urgent_pericarditis"][0])
        assert list(tri["reason"]) == [TriageReason.BER_VETO_WITH_PERICARDITIS]

    def test_legacy_stage2_masks_safe_ste_when_pred_alert_is_true(self) -> None:
        # Arrange: low raw p0 (<= p_safe_ste_2d) but high p_ste_diff (>= p_alert_ste_diff_2d) under LEGACY_STAGE2
        cfg = {
            "unified_acute_triage": {
                "p_safe_ste_2d": {0: 0.05, 1: 0.05},
                "p_safe_isch_2d": {0: 0.10, 1: 0.10},
                "p_alert_ste_2d": {0: 0.50, 1: 0.50},
                "p_alert_ste_diff_2d": {0: 0.45, 1: 0.45},
                "p_alert_isch_2d": {0: 0.80, 1: 0.80},
            }
        }
        sq = np.full((1, 4), 0.94, dtype=np.float32)
        p6 = np.array([[0.01, 0.02, 0.01, 0.01, 0.01, 0.01]], dtype=np.float32)
        p_diff = np.array([0.90], dtype=np.float32)

        # Act
        tri = apply_clinical_triage(p6, sq, cfg, has_lead4=np.array([True]), p_ste_diff=p_diff)

        # Assert: ALERT fires and safe_ste is strictly masked False so pred_alert & safe_ste never co-occur
        assert bool(tri["pred_alert"][0])
        assert not bool(tri["safe_ste"][0])
        assert not bool(tri["pred_safe"][0])

    def test_peric_aware_triage_forwards_custom_min_lead_floor(self) -> None:
        # Arrange: lead 2 has SQI=0.62 -> passes default floor (0.55) but fails custom min_lead_floor=0.70
        cfg = _dummy_conformal_cfg()
        sq = np.array([[0.95, 0.95, 0.62]], dtype=np.float32)
        p6 = np.array([[0.01, 0.02, 0.01, 0.01, 0.01, 0.002]], dtype=np.float32)

        # Act
        tri_default = apply_conformal_triage_peric_aware(p6, sq, cfg, has_lead4=None)
        tri_strict = apply_conformal_triage_peric_aware(p6, sq, cfg, has_lead4=None, min_lead_floor=0.70)

        # Assert
        assert bool(tri_default["gate_pass"][0]) and list(tri_default["zone"]) == [TriageZone.SAFE]
        assert not bool(tri_strict["gate_pass"][0])
        assert list(tri_strict["zone"]) == [TriageZone.INDETERMINATE]
        assert list(tri_strict["reason"]) == [TriageReason.SQI_FAILED]

    def test_apply_2d_mondrian_uses_base_strip_floor_consistently_for_1d_and_2d(self) -> None:
        # Arrange: k_active=1 with SQI=0.60, min_lead_floor=0.80.
        # 1D input should gate on strip_sqi_floor_for_k(1, base_floor=SQI_STRIP_BASE_FLOOR=0.55) -> passes,
        # NOT on min_lead_floor=0.80. Explicit base_strip_floor=0.70 should block both 1D and 2D at SQI=0.60.
        p_safe = {0: 0.20, 1: 0.20}
        p_alert = {0: 0.80, 1: 0.80}
        probs = np.array([0.95], dtype=np.float32)
        sq_1d = np.array([0.60], dtype=np.float32)
        sq_2d = np.array([[0.60]], dtype=np.float32)

        # Act
        dec_1d_default, _, _ = apply_2d_mondrian(probs, sq_1d, p_safe, p_alert, min_lead_floor=0.80, k_active=1)
        dec_1d_strict, _, _ = apply_2d_mondrian(
            probs, sq_1d, p_safe, p_alert, min_lead_floor=0.55, k_active=1, base_strip_floor=0.70
        )
        dec_2d_strict, _, _ = apply_2d_mondrian(
            probs, sq_2d, p_safe, p_alert, min_lead_floor=0.55, base_strip_floor=0.70
        )

        # Assert
        assert list(dec_1d_default) == [True]
        assert list(dec_1d_strict) == [False]
        assert list(dec_2d_strict) == [False]

    def test_merge_s3_s4_escalation_enforces_fallback_and_preserves_state_fields(self) -> None:
        # Arrange: 3 rows -> [STOPPED_S3, ESCALATED_S4, FALLBACK_S3_AFTER_S4_SQI_FAIL]
        cfg = _dummy_conformal_cfg()
        p3 = np.array(
            [
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.002],  # 0: S3 SAFE (stopped)
                [0.20, 0.15, 0.01, 0.01, 0.01, 0.002],  # 1: S3 T? -> S4 ALERT
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.040],  # 2: S3 peric conformal blocked -> S4 SQI fail -> fallback S3
            ],
            dtype=np.float32,
        )
        p4 = np.array(
            [
                [0.85, 0.80, 0.01, 0.01, 0.01, 0.002],
                [0.85, 0.80, 0.01, 0.01, 0.01, 0.002],
                [0.01, 0.02, 0.01, 0.01, 0.01, 0.001],
            ],
            dtype=np.float32,
        )
        sq3 = np.full((3, 3), 0.92, dtype=np.float32)
        sq4 = np.array(
            [
                [0.92, 0.92, 0.92, 0.92],
                [0.92, 0.92, 0.92, 0.92],
                [0.92, 0.92, 0.92, 0.05],
            ],
            dtype=np.float32,
        )
        pd3 = np.array([0.05, 0.30, 0.05], dtype=np.float32)
        pd4 = np.array([0.90, 0.90, 0.05], dtype=np.float32)
        tri_3l = apply_conformal_triage_peric_aware(p3, sq3, cfg, has_lead4=None, p_ste_diff=pd3)
        tri_4l = apply_conformal_triage_peric_aware(p4, sq4, cfg, has_lead4=np.ones(3, dtype=bool), p_ste_diff=pd4)
        esc_m = np.array([False, True, True], dtype=bool)

        # Act
        merged, p_eff, pd_eff, eff_s4 = merge_s3_s4_escalation(tri_3l, tri_4l, esc_m, p3, p4, pd3=pd3, pd4=pd4)

        # Assert
        assert list(eff_s4) == [False, True, False]
        assert list(merged["escalation_outcome"]) == [
            EscalationOutcome.STOPPED_S3,
            EscalationOutcome.ESCALATED_S4,
            EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL,
        ]
        assert list(merged["zone"]) == [TriageZone.SAFE, TriageZone.ALERT, TriageZone.INDETERMINATE]
        assert list(merged["reason"]) == [
            TriageReason.OK,
            TriageReason.ACUTE_ALERT,
            TriageReason.PERICARDITIS_CONFORMAL_BLOCKED,
        ]
        assert list(merged["peric_conformal_blocked"]) == [False, False, True]
        assert np.allclose(p_eff[0], p3[0]) and np.allclose(p_eff[1], p4[1]) and np.allclose(p_eff[2], p3[2])
        assert pd_eff is not None and math.isclose(float(pd_eff[1]), float(pd4[1]), rel_tol=1e-6)
        assert math.isclose(float(pd_eff[2]), float(pd3[2]), rel_tol=1e-6)

    def test_m1a_peric_on_alert_preserves_urgent_pericarditis_and_disjoint_zones(self) -> None:
        # Arrange: 3L fires T+ alert WITH urgent_pericarditis (p5=0.72 >= 0.50 -> triggers peric_on_alert escalation),
        # while 4L has low p5=0.05 (urgent_pericarditis=False on 4L) and calm p0/p1 (M1a forces s4_safe=False -> T?).
        cfg = _dummy_conformal_cfg()
        p3 = np.array([[0.85, 0.70, 0.01, 0.01, 0.01, 0.72]], dtype=np.float32)
        p4 = np.array([[0.01, 0.02, 0.01, 0.01, 0.01, 0.05]], dtype=np.float32)
        sq3 = np.full((1, 4), 0.92, dtype=np.float32)
        sq4 = np.full((1, 4), 0.92, dtype=np.float32)
        pd3 = np.array([0.90], dtype=np.float32)
        pd4 = np.array([0.05], dtype=np.float32)

        # Act
        tri_m1a, esc_m, _, _ = execute_mechanism_m1_tq_stepup(
            p3, sq3, cfg, p4, sq4, cfg, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
        )

        # Assert: escalated to S4, urgent_pericarditis preserved from 3L, zone=INDETERMINATE, alert & safe disjoint
        assert list(esc_m) == [True]
        assert list(tri_m1a["escalation_outcome"]) == [EscalationOutcome.ESCALATED_S4]
        assert bool(tri_m1a["urgent_pericarditis"][0])
        assert list(tri_m1a["zone"]) == [TriageZone.INDETERMINATE]
        assert list(tri_m1a["reason"]) == [TriageReason.PERICARDITIS_URGENT]
        assert not (bool(tri_m1a["pred_alert"][0]) and bool(tri_m1a["pred_safe"][0]))

    def test_m1a_and_m1b_preserve_3l_indeterminate_urgent_pericarditis_and_block_safe_clearance(self) -> None:
        # Arrange: pure acute pericarditis on 3L (low STE/Isch, p5=0.60 >= 0.50 -> T? INDETERMINATE / PERICARDITIS_URGENT),
        # while 4L is calm across all heads (p5=0.001). Neither M1a nor M1b may clear to SAFE or drop urgent_pericarditis.
        cfg = _dummy_conformal_cfg()
        p3 = np.array([[0.001, 0.001, 0.0, 0.0, 0.0, 0.60]], dtype=np.float32)
        p4 = np.array([[0.001, 0.001, 0.0, 0.0, 0.0, 0.001]], dtype=np.float32)
        sq3 = np.full((1, 4), 0.95, dtype=np.float32)
        sq4 = np.full((1, 4), 0.95, dtype=np.float32)

        for allow_m1b in (False, True):
            tri, esc_m, _, _ = execute_mechanism_m1_tq_stepup(
                p3, sq3, cfg, p4, sq4, cfg, allow_joint_ultrasafe_s4_clear=allow_m1b
            )
            assert list(esc_m) == [True]
            assert list(tri["escalation_outcome"]) == [EscalationOutcome.ESCALATED_S4]
            assert bool(tri["urgent_pericarditis"][0])
            assert list(tri["zone"]) == [TriageZone.INDETERMINATE]
            assert list(tri["reason"]) == [TriageReason.PERICARDITIS_URGENT]
            assert not bool(tri["pred_safe"][0])


def test_seven_head_combiner_stage2_ber_veto_and_scar_diagnostic() -> None:
    """7-head (CD/LVH split) logits flow cleanly through combiner, Stage-2 BER veto, and scar diagnostic."""
    from .safety import (
        compute_stage2_scar_diagnostic_probs,
        fit_stage2_ber_veto_on_dev_select,
        fit_stage2_differential_head_on_dev_select,
    )

    rng = np.random.default_rng(707)
    n = 240
    y = np.zeros((n, 7), dtype=np.float32)
    y[:40, 0] = 1.0
    y[:55, 1] = 1.0
    y[55:85, 2] = 1.0
    y[85:110, 3] = 1.0
    y[110:140, 4] = 1.0
    y[140:155, 5] = 1.0
    y[155:190, 6] = 1.0
    m = np.ones_like(y)
    lg = (rng.normal(0.0, 0.8, size=(n, 7)) + 2.2 * (y - 0.25)).astype(np.float32)

    comb = fit_multihead_logit_combiner_on_dev_select(lg, y, m)
    assert len(comb["w_head0"]) == 7 and len(comb["w_head1"]) == 7
    p7 = apply_logit_combiner(lg, comb)
    assert p7.shape == (n, 7) and np.isfinite(p7).all()

    for fit_fn in (fit_stage2_ber_veto_on_dev_select, fit_stage2_differential_head_on_dev_select):
        s2 = fit_fn(lg, y, m)
        sc = s2["scar_diagnostic_only"]
        assert len(sc["w"]) == 7
        p_sc = compute_stage2_scar_diagnostic_probs(lg, s2)
        assert p_sc.shape == (n,) and np.isfinite(p_sc).all()


def test_dev_select_metrics_excludes_ambiguous_zero_masked_rows() -> None:
    """compute_dev_select_metrics must ignore m_true_6 == 0 rows in both per-head AUROCs and pair AUROCs."""
    from .safety import compute_dev_select_metrics

    n_clean, n_masked = 60, 60
    y = np.zeros((n_clean + n_masked, 6), dtype=np.float32)
    m = np.ones_like(y)
    p = np.full_like(y, 0.1)

    # Clean rows (m == 1): perfect separation across STE (0), Isch (1), Scar (2), BER (4), Peric (5)
    y[0:15, 0] = 1.0
    y[0:25, 1] = 1.0
    y[25:35, 2] = 1.0
    y[35:45, 4] = 1.0
    y[45:55, 5] = 1.0
    p[:n_clean] = np.where(y[:n_clean] > 0.5, 0.95, 0.05)

    # Ambiguous masked rows (m == 0): completely inverted predictions that would tank AUROC if unmasked!
    y[n_clean : n_clean + 20, 0] = 1.0
    y[n_clean : n_clean + 30, 1] = 1.0
    y[n_clean + 30 : n_clean + 40, 2] = 1.0
    y[n_clean + 40 : n_clean + 50, 4] = 1.0
    y[n_clean + 50 : n_clean + 60, 5] = 1.0
    p[n_clean:] = np.where(y[n_clean:] > 0.5, 0.01, 0.99)
    m[n_clean:] = 0.0

    masked_metrics = compute_dev_select_metrics(y, p, m_true_6=m)
    unmasked_metrics = compute_dev_select_metrics(y, p)

    assert masked_metrics["acute_ste"] == pytest.approx(1.0)
    assert masked_metrics["active_isch"] == pytest.approx(1.0)
    assert masked_metrics["ste_vs_ber"] == pytest.approx(1.0)
    assert masked_metrics["ste_vs_pericarditis"] == pytest.approx(1.0)
    assert masked_metrics["ste_vs_scar"] == pytest.approx(1.0)
    assert masked_metrics["composite"] == pytest.approx(1.0)
    assert unmasked_metrics["acute_ste"] < 0.75
    assert unmasked_metrics["composite"] < 0.75





