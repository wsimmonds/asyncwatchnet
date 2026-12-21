"""Adaptive 3->4-lead escalation routing (Regime-A, Mechanism M1a/M1b, RouteCert conditional split, VoI) and repeat-scan alpha budgets."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..signal.dsp import SQI_MID
from .conformal import _calibrate_single_arm_from_arrays
from .safety import (
    SQI_PER_LEAD_FLOOR,
    TriageReason,
    TriageZone,
    apply_conformal_triage_peric_aware,
    evaluate_quality_gate,
)


class EscalationOutcome(IntEnum):
    """Explicit terminal outcome of the 3-lead -> 4-lead adaptive escalation workflow."""

    STOPPED_S3 = 0
    ESCALATED_S4 = 1
    FALLBACK_S3_AFTER_S4_SQI_FAIL = 2


def merge_s3_s4_escalation(
    tri_3l: Dict[str, np.ndarray],
    tri_4l: Dict[str, np.ndarray],
    esc_m: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    pd3: Optional[np.ndarray] = None,
    pd4: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Merge S3 and S4 triage outputs with total transition `S4_SQI_FAIL -> FALLBACK_S3_AFTER_S4_SQI_FAIL`.

    Preserves `zone`, `reason`, `escalation_outcome`, `peric_conformal_blocked`, and all clinical masks,
    returning `(merged_tri, p_eff, pd_eff, effective_s4_mask)`.
    """
    esc = np.asarray(esc_m, dtype=bool).reshape(-1)
    n = len(esc)
    s3_gate = np.asarray(tri_3l["gate_pass"], dtype=bool).reshape(n)
    s4_gate = np.asarray(tri_4l["gate_pass"], dtype=bool).reshape(n)

    effective_s4_mask = esc & s4_gate
    s4_fallback = esc & (~s4_gate)

    escalation_outcome = np.full(n, EscalationOutcome.STOPPED_S3, dtype=np.int8)
    escalation_outcome[effective_s4_mask] = EscalationOutcome.ESCALATED_S4
    escalation_outcome[s4_fallback] = EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL

    zone = np.where(effective_s4_mask, tri_4l["zone"], tri_3l["zone"]).astype(np.int8)
    reason = np.where(effective_s4_mask, tri_4l["reason"], tri_3l["reason"]).astype(np.int8)

    pcb_3l = tri_3l.get("peric_conformal_blocked", np.zeros(n, dtype=bool))
    pcb_4l = tri_4l.get("peric_conformal_blocked", np.zeros(n, dtype=bool))

    merged_tri: Dict[str, np.ndarray] = {
        "zone": zone,
        "reason": reason,
        "escalation_outcome": escalation_outcome,
        "gate_pass": np.where(effective_s4_mask, s4_gate, s3_gate),
        "pred_alert": zone == TriageZone.ALERT,
        "pred_safe": zone == TriageZone.SAFE,
        "pred_indet": zone == TriageZone.INDETERMINATE,
        "urgent_pericarditis": np.where(
            effective_s4_mask, tri_4l["urgent_pericarditis"], tri_3l["urgent_pericarditis"]
        ),
        "possible_ber_mimic_indet": np.where(
            effective_s4_mask, tri_4l["possible_ber_mimic_indet"], tri_3l["possible_ber_mimic_indet"]
        ),
        "peric_conformal_blocked": np.where(effective_s4_mask, pcb_4l, pcb_3l),
    }
    for opt_k in ("safe_ste", "safe_isch"):
        if opt_k in tri_3l and opt_k in tri_4l:
            merged_tri[opt_k] = np.where(effective_s4_mask, tri_4l[opt_k], tri_3l[opt_k])

    p_eff = np.where(effective_s4_mask[:, None], p4, p3)
    pd_eff = np.where(effective_s4_mask, pd4, pd3) if (pd3 is not None and pd4 is not None) else None
    return merged_tri, p_eff, pd_eff, effective_s4_mask


def allocate_repeat_scan_alphas(
    alpha_total: float,
    n_max: int,
    schedule: str = "bonferroni",
) -> Dict[str, Any]:
    """Allocate repeat-scan error budget across `n_max` rounds using dependence-valid methods ONLY.

    Correlated repeat ECG captures of the same patient violate the statistical-independence assumption required by
    Šidák adjustment (`1 - (1 - alpha)^(1/K)`), so sequential repeat-scan risk control uses Bonferroni, front-loaded
    O'Brien-Fleming-style alpha-spending (`sum(alpha_r) <= alpha_total`), or anytime-valid e-processes
    (`threshold = 1 / alpha_total`).
    """
    sched = str(schedule).strip().lower()
    if sched in ("sidak", "šidák", "dunn_sidak"):
        raise ValueError(
            "Šidák adjustment is forbidden for correlated repeat ECG captures of the same patient (assumes independence). "
            "Use 'bonferroni', 'obrien_fleming', or 'e_value'."
        )
    if not (0.0 < float(alpha_total) < 1.0):
        raise ValueError(f"alpha_total must lie in (0, 1), got {alpha_total}")
    if int(n_max) < 1:
        raise ValueError(f"n_max must be >= 1, got {n_max}")

    k = int(n_max)
    a_tot = float(alpha_total)
    if sched == "bonferroni":
        alphas = [a_tot / float(k)] * k
        return {"schedule": "bonferroni", "alpha_total": a_tot, "n_max": k, "round_alphas": alphas, "sum_alphas": float(sum(alphas))}
    if sched in ("obrien_fleming", "front_loaded", "alpha_spending"):
        # Monotone increasing conservative spend weights (smaller alpha on early rounds, larger on final round)
        raw_w = np.array([2.0 ** r for r in range(k)], dtype=np.float64)
        alphas = [float(a_tot * w / raw_w.sum()) for w in raw_w]
        return {"schedule": "obrien_fleming", "alpha_total": a_tot, "n_max": k, "round_alphas": alphas, "sum_alphas": float(sum(alphas))}
    if sched in ("e_value", "e_process", "martingale"):
        return {
            "schedule": "e_value",
            "alpha_total": a_tot,
            "n_max": k,
            "e_threshold": float(1.0 / a_tot),
            "anytime_valid": True,
        }
    raise ValueError(f"Unknown repeat-scan schedule '{schedule}'. Supported: 'bonferroni', 'obrien_fleming', 'e_value'.")


def fit_routing_policy_on_dev_select(
    p_3l_dev_select: np.ndarray,
    y_dev_select: np.ndarray,
    m_dev_select: Optional[np.ndarray] = None,
    target_esc_lo_q: float = 0.05,
    target_esc_hi_q: float = 0.97,
    tau_ber_mimic: float = 0.15,
    tau_scar_mimic: float = 0.20,
    tau_peric_escalate: float = 0.25,
) -> Dict[str, Any]:
    """Fit Regime A threshold-free `3L -> 4L` escalation router STRICTLY on `DEV-SELECT` (disjoint from `CONFORMAL-CAL`).

    Freezing the deterministic routing rule strictly on `DEV-SELECT` ensures `CONFORMAL-CAL` encounters routed into
    the `4L` arm remain exchangeable with future escalated test encounters (Baghi, `arXiv:2608.15520`).
    """
    p = np.asarray(p_3l_dev_select, dtype=np.float64)
    y = np.asarray(y_dev_select, dtype=np.float32)
    m = np.ones_like(y) if m_dev_select is None else np.asarray(m_dev_select, dtype=np.float32)

    def _band(head_idx: int, def_lo: float, def_hi: float) -> Tuple[float, float]:
        pos = p[(y[:, head_idx] == 1.0) & (m[:, head_idx] > 0.5), head_idx]
        neg = p[(y[:, head_idx] == 0.0) & (m[:, head_idx] > 0.5), head_idx]
        lo = float(np.clip(np.quantile(pos, target_esc_lo_q), 0.03, 0.40)) if len(pos) >= 10 else def_lo
        hi = float(np.clip(np.quantile(neg, target_esc_hi_q), max(lo + 0.10, 0.45), 0.95)) if len(neg) >= 10 else def_hi
        return round(lo, 4), round(hi, 4)

    lo_ste, hi_ste = _band(0, 0.12, 0.72)
    lo_isch, hi_isch = _band(1, 0.15, 0.78)
    return {
        "regime": "Regime-A (DEV-SELECT-frozen routing prior to CONFORMAL-CAL)",
        "esc_lo_ste": lo_ste,
        "esc_hi_ste": hi_ste,
        "esc_lo_isch": lo_isch,
        "esc_hi_isch": hi_isch,
        "tau_ber_mimic": float(tau_ber_mimic),
        "tau_scar_mimic": float(tau_scar_mimic),
        "tau_peric_escalate": float(tau_peric_escalate),
        "uses_conformal_cal_quantiles": False,
    }


def route_3l_to_4l_regime_a(
    p_3l: np.ndarray,
    lead_sqis_3l: np.ndarray,
    routing_policy: Dict[str, Any],
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
) -> np.ndarray:
    """Deterministic `DEV-SELECT`-frozen Regime A router deciding which `3L` encounters escalate to `4L` (`CR4`).

    Triggers `4L` escalation when:
      1. `3L` quality gate passes AND acute scores fall in the `DEV-SELECT` uncertainty band (`T?`-like band), OR
      2. `3L` high-score acute alert co-occurs with elevated `Head 4 (BER)` or `Head 2 (Scar)` mimic ambiguity
         (mimic-aware `T+` escalation), OR
      3. Elevated `Head 5 (Pericarditis)` ambiguity where apical `V4` differentiates focal LAD vs. diffuse pattern.
    """
    if routing_policy.get("uses_conformal_cal_quantiles", False):
        raise ValueError("Regime A routing policy must NEVER depend on CONFORMAL-CAL quantiles.")
    p = np.asarray(p_3l, dtype=np.float64)
    sq3 = np.asarray(lead_sqis_3l, dtype=np.float32)[:, :3]
    gate_ok, _, _, _ = evaluate_quality_gate(sq3, has_lead4=None, min_lead_floor=min_lead_floor)

    lo_ste = float(routing_policy["esc_lo_ste"])
    hi_ste = float(routing_policy["esc_hi_ste"])
    lo_isch = float(routing_policy["esc_lo_isch"])
    hi_isch = float(routing_policy["esc_hi_isch"])
    tau_ber = float(routing_policy["tau_ber_mimic"])
    tau_scar = float(routing_policy["tau_scar_mimic"])
    tau_peric = float(routing_policy.get("tau_peric_escalate", 0.25))

    high_acute = (p[:, 0] >= hi_ste) | (p[:, 1] >= hi_isch)
    low_acute = (p[:, 0] <= lo_ste) & (p[:, 1] <= lo_isch)
    in_uncertain_band = (~high_acute) & (~low_acute)
    mimic_ambig_on_alert = high_acute & ((p[:, 4] >= tau_ber) | (p[:, 2] >= tau_scar))
    peric_ambig = (p[:, 5] >= tau_peric) if p.shape[1] >= 6 else np.zeros(len(p), dtype=bool)
    return gate_ok & (in_uncertain_band | mimic_ambig_on_alert | peric_ambig)


def _compute_m1b_ultrasafe_s4_clear(
    p3: np.ndarray,
    sq3: np.ndarray,
    c3: Dict[str, Any],
    p4: np.ndarray,
    sq4: np.ndarray,
    c4_s4: Dict[str, Any],
    tri_4l: Dict[str, np.ndarray],
    s4_clear_scale_4l: float,
    s4_clear_max_3l_ratio: float,
) -> np.ndarray:
    """Compute M1b ultra-safe S4 clearance mask using per-sample SQI bins (0=mod, 1=high)."""
    hl4_true = np.ones(len(p3), dtype=bool)
    _, mean_3l, _, _ = evaluate_quality_gate(sq3[:, :3], has_lead4=None, min_lead_floor=SQI_PER_LEAD_FLOOR)
    _, mean_4l, _, _ = evaluate_quality_gate(sq4, has_lead4=hl4_true, min_lead_floor=SQI_PER_LEAD_FLOOR)
    high_3l = mean_3l >= SQI_MID
    high_4l = mean_4l >= SQI_MID

    u3 = c3["unified_acute_triage"]
    u4 = c4_s4["unified_acute_triage"]
    u3_s0 = {int(k): float(v) for k, v in u3["p_safe_ste_2d"].items()}
    u3_s1 = {int(k): float(v) for k, v in u3["p_safe_isch_2d"].items()}
    u4_s0 = {int(k): float(v) for k, v in u4["p_safe_ste_2d"].items()}
    u4_s1 = {int(k): float(v) for k, v in u4["p_safe_isch_2d"].items()}

    ps3_0 = np.where(high_3l, u3_s0[1], u3_s0[0])
    ps3_1 = np.where(high_3l, u3_s1[1], u3_s1[0])
    ps4_0 = np.where(high_4l, u4_s0[1], u4_s0[0]) * float(s4_clear_scale_4l)
    ps4_1 = np.where(high_4l, u4_s1[1], u4_s1[0]) * float(s4_clear_scale_4l)

    no_focal_3l = (p3[:, 0] <= ps3_0 * float(s4_clear_max_3l_ratio)) & (
        p3[:, 1] <= ps3_1 * float(s4_clear_max_3l_ratio)
    )
    ultra_4l = tri_4l["pred_safe"] & (p4[:, 0] <= ps4_0) & (p4[:, 1] <= ps4_1)
    return (~tri_4l["pred_alert"]) & no_focal_3l & ultra_4l


def execute_mechanism_m1_tq_stepup(
    p3: np.ndarray,
    sq3: np.ndarray,
    c3: Dict[str, Any],
    p4: np.ndarray,
    sq4: np.ndarray,
    c4_s4: Dict[str, Any],
    pd3: Optional[np.ndarray] = None,
    pd4: Optional[np.ndarray] = None,
    allow_joint_ultrasafe_s4_clear: bool = False,
    s4_clear_scale_4l: float = 0.25,
    s4_clear_max_3l_ratio: float = 1.50,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Mechanism M1 (`M1a` pure monotonic; `M1b` joint ultra-safe):

    Rapid 3-Lead `[I, III, CR2]` Triage First (Salinas Base):
      - `S3` stops immediately (`STOPPED_S3`) when 3-lead Beat-SQI passes AND 3-lead is unambiguous `T-`
        (including conformal Head-5 pericarditis safety) OR unambiguous `T+` (without elevated pericarditis mimic).
      - `S4` steps up to `CR4` ONLY when 3-lead lands in `T?` Indeterminate (or `T+` with pericarditis suspicion).
      - Total transition on `S4` SQI failure: if `S3` passed SQI and escalated (`esc_m`) but `S4` fails SQI
        (`~tri_4l["gate_pass"]`), cleanly falls back to `S3` (`FALLBACK_S3_AFTER_S4_SQI_FAIL`), preserving valid
        `S3` state and `peric_on_alert` monotonicity instead of discarding `S3`.
      - Inside valid `S4` (`ESCALATED_S4`), 4-lead `[I, III, CR2, CR4]` upgrades `T? -> T+` (capturing apical/lateral
        MIs & resolving `BER vs. LAD` via the `V2 -> V4` gradient). In `M1a` (`allow_joint_ultrasafe_s4_clear=False`),
        a calm `CR4` can NEVER override 3-lead suspicion into `T-` (`FNR_M1a <= FNR_Always3L` with exact zero
        selection bias on `T-`).
    """
    n = len(p3)
    hl4_true = np.ones(n, dtype=bool)
    tri_3l = apply_conformal_triage_peric_aware(
        p3, sq3[:, :3], c3, has_lead4=None, p_ste_diff=pd3, use_conformal_peric_safe_gate=True
    )
    tri_4l = apply_conformal_triage_peric_aware(
        p4, sq4, c4_s4, has_lead4=hl4_true, p_ste_diff=pd4, use_conformal_peric_safe_gate=True
    )

    # Escalate to 4th lead (`CR4`) iff 3L passed SQI gate AND landed in T? (or T+ with high pericarditis mimic p5 >= 0.10)
    peric_on_alert = tri_3l["pred_alert"] & (p3[:, 5] >= 0.10)
    esc_m = tri_3l["gate_pass"] & (tri_3l["pred_indet"] | peric_on_alert)

    # Always preserve S3 pericarditis safety flags across escalation (never clear to T- or silently drop)
    s4_urgent_peric = tri_3l["urgent_pericarditis"] | tri_4l["urgent_pericarditis"]
    s3_pcb = tri_3l.get("peric_conformal_blocked", np.zeros(n, dtype=bool))
    s4_pcb = tri_4l.get("peric_conformal_blocked", np.zeros(n, dtype=bool))
    s4_peric_conformal_blocked = s3_pcb | s4_pcb

    # Monotonic S4 aggregation: T? -> T+ if 4L alerts; T? -> T- forbidden in M1a (or ultra-tight joint check in M1b)
    s4_alert = tri_4l["pred_alert"]
    if allow_joint_ultrasafe_s4_clear:
        s4_safe = _compute_m1b_ultrasafe_s4_clear(
            p3, sq3, c3, p4, sq4, c4_s4, tri_4l, s4_clear_scale_4l, s4_clear_max_3l_ratio
        )
    else:
        s4_safe = np.zeros(n, dtype=bool)
    s4_safe = s4_safe & (~s4_alert) & (~s4_urgent_peric) & (~s4_peric_conformal_blocked)

    s4_zone = np.full(n, TriageZone.INDETERMINATE, dtype=np.int8)
    s4_zone[s4_alert] = TriageZone.ALERT
    s4_zone[s4_safe] = TriageZone.SAFE

    s4_reason = np.where(s4_zone == tri_4l["zone"], tri_4l["reason"], TriageReason.UNCERTAIN_SCORE).astype(np.int8)
    peric_carried = s4_urgent_peric & (~tri_4l["urgent_pericarditis"]) & tri_4l["gate_pass"]
    s4_reason[peric_carried & (s4_zone == TriageZone.ALERT)] = TriageReason.ACUTE_ALERT_WITH_PERICARDITIS
    s4_reason[peric_carried & (s4_zone == TriageZone.INDETERMINATE) & (~tri_4l["possible_ber_mimic_indet"])] = (
        TriageReason.PERICARDITIS_URGENT
    )
    s4_reason[peric_carried & (s4_zone == TriageZone.INDETERMINATE) & tri_4l["possible_ber_mimic_indet"]] = (
        TriageReason.BER_VETO_WITH_PERICARDITIS
    )
    pcb_carried = (
        s4_peric_conformal_blocked
        & (~s4_urgent_peric)
        & (~tri_4l["possible_ber_mimic_indet"])
        & (s4_zone == TriageZone.INDETERMINATE)
        & tri_4l["gate_pass"]
    )
    s4_reason[pcb_carried] = TriageReason.PERICARDITIS_CONFORMAL_BLOCKED

    tri_4l_m1 = dict(tri_4l)
    tri_4l_m1["zone"] = s4_zone
    tri_4l_m1["reason"] = s4_reason
    tri_4l_m1["pred_alert"] = s4_zone == TriageZone.ALERT
    tri_4l_m1["pred_safe"] = s4_zone == TriageZone.SAFE
    tri_4l_m1["pred_indet"] = s4_zone == TriageZone.INDETERMINATE
    tri_4l_m1["urgent_pericarditis"] = s4_urgent_peric
    tri_4l_m1["peric_conformal_blocked"] = s4_peric_conformal_blocked

    tri_m1, p_eff, pd_eff, _ = merge_s3_s4_escalation(tri_3l, tri_4l_m1, esc_m, p3, p4, pd3=pd3, pd4=pd4)
    return tri_m1, esc_m, p_eff, pd_eff


def fit_routecert_tight_policy_on_dev_select(
    p_3l_dev_select: np.ndarray,
    y_dev_select: np.ndarray,
    m_dev_select: Optional[np.ndarray] = None,
    target_esc_lo_q: float = 0.01,
    target_esc_hi_q: float = 0.97,
    tau_ber_mimic: float = 0.15,
    tau_scar_mimic: float = 0.20,
    target_peric_safe_q: float = 0.02,
) -> Dict[str, Any]:
    """Fit tightened `DEV-SELECT` router for Mechanism M2 (`RouteCert-Cov`) without clipping `esc_lo` above `0.005`."""
    p = np.asarray(p_3l_dev_select, dtype=np.float64)
    y = np.asarray(y_dev_select, dtype=np.float32)
    m = np.ones_like(y) if m_dev_select is None else np.asarray(m_dev_select, dtype=np.float32)

    def _band_tight(h_idx: int, def_lo: float, def_hi: float) -> Tuple[float, float]:
        pos = p[(y[:, h_idx] == 1.0) & (m[:, h_idx] > 0.5), h_idx]
        neg = p[(y[:, h_idx] == 0.0) & (m[:, h_idx] > 0.5), h_idx]
        lo = float(np.clip(np.quantile(pos, target_esc_lo_q), 0.002, 0.20)) if len(pos) >= 10 else def_lo
        hi = float(np.clip(np.quantile(neg, target_esc_hi_q), max(lo + 0.10, 0.45), 0.95)) if len(neg) >= 10 else def_hi
        return round(lo, 5), round(hi, 5)

    lo_ste, hi_ste = _band_tight(0, 0.008, 0.55)
    lo_isch, hi_isch = _band_tight(1, 0.020, 0.72)
    pos_peric = p[(y[:, 5] == 1.0) & (m[:, 5] > 0.5), 5] if y.shape[1] >= 6 else np.array([])
    tau_peric = float(np.clip(np.quantile(pos_peric, target_peric_safe_q), 0.003, 0.05)) if len(pos_peric) >= 5 else 0.008
    return {
        "regime": "M2-RouteCert-Cov (DEV-SELECT tightened floor; post-selection S3 & S4 conditional conformal)",
        "esc_lo_ste": lo_ste,
        "esc_hi_ste": hi_ste,
        "esc_lo_isch": lo_isch,
        "esc_hi_isch": hi_isch,
        "tau_ber_mimic": float(tau_ber_mimic),
        "tau_scar_mimic": float(tau_scar_mimic),
        "tau_peric_escalate": round(tau_peric, 5),
        "uses_conformal_cal_quantiles": False,
    }


def fit_voi_triage_flip_router_on_dev_select(
    p3_sel: np.ndarray,
    sq3_sel: np.ndarray,
    p4_sel: np.ndarray,
    y_sel: np.ndarray,
    m_sel: np.ndarray,
    flip_prob_threshold: float = 0.18,
) -> Dict[str, Any]:
    """Mechanism M3: Fit a regularized logistic Value-of-Information (`VoI`) router on `DEV-SELECT` predicting
    whether acquiring `CR4` materially shifts injury/mimic evidence (`|p4 - p3| >= 0.12` or resolves acute/mimic).
    """
    p3 = np.asarray(p3_sel, dtype=np.float64)
    p4 = np.asarray(p4_sel, dtype=np.float64)
    sq3 = np.asarray(sq3_sel, dtype=np.float64)[:, :3]
    y = np.asarray(y_sel, dtype=np.float64)
    m = np.asarray(m_sel, dtype=np.float64)

    # Binary target on DEV-SELECT: 4th lead produces meaningful acute/mimic score shift OR sample is borderline acute/peric
    delta_acute = np.maximum(np.abs(p4[:, 0] - p3[:, 0]), np.abs(p4[:, 1] - p3[:, 1]))
    delta_mimic = np.maximum(np.abs(p4[:, 4] - p3[:, 4]), np.abs(p4[:, 5] - p3[:, 5]))
    missed_on_3l = ((y[:, 0] == 1) & (m[:, 0] > 0.5) & (p3[:, 0] < 0.45)) | ((y[:, 5] == 1) & (m[:, 5] > 0.5) & (p3[:, 5] < 0.25))
    target = ((delta_acute >= 0.12) | (delta_mimic >= 0.15) | missed_on_3l).astype(np.float64)

    # 3L uncertainty features: binary entropies H(p0), H(p1), p4_ber, p2_scar, p5_peric, min_sqi3
    def _ent(q: np.ndarray) -> np.ndarray:
        qc = np.clip(q, 1e-5, 1.0 - 1e-5)
        return -(qc * np.log(qc) + (1.0 - qc) * np.log(1.0 - qc))

    X = np.column_stack([
        np.ones(len(p3)),
        _ent(p3[:, 0]),
        _ent(p3[:, 1]),
        p3[:, 4],
        p3[:, 2],
        np.log1p(20.0 * p3[:, 5]),
        1.0 - np.min(sq3, axis=1),
    ])

    def _loss(w: np.ndarray) -> float:
        z = np.clip(X @ w, -25.0, 25.0)
        bce = float(np.mean(np.log1p(np.exp(z)) - target * z))
        return bce + 1e-3 * float(np.sum(w[1:] ** 2))

    res = minimize(_loss, x0=np.zeros(X.shape[1]), method="BFGS")
    w_fit = res.x.tolist()
    return {
        "regime": "M3-VoI-Triage-Flip-Router (DEV-SELECT logistic value-of-4th-lead predictor)",
        "weights": [round(float(v), 6) for v in w_fit],
        "feature_names": ["bias", "H(p0_3L)", "H(p1_3L)", "p4_ber_3L", "p2_scar_3L", "log1p_20_p5_peric_3L", "1_minus_min_sqi3"],
        "flip_prob_threshold": float(flip_prob_threshold),
        "dev_select_positive_voi_rate": round(float(target.mean()), 4),
        "uses_conformal_cal_quantiles": False,
    }


def route_3l_to_4l_voi(
    p3: np.ndarray,
    sq3: np.ndarray,
    voi_policy: Dict[str, Any],
) -> np.ndarray:
    """Apply `DEV-SELECT`-frozen Mechanism M3 `VoI` router to 3-lead probabilities & Beat-SQIs."""
    p = np.asarray(p3, dtype=np.float64)
    sq = np.asarray(sq3, dtype=np.float64)[:, :3]
    gate_ok, _, _, _ = evaluate_quality_gate(sq, has_lead4=None, min_lead_floor=SQI_PER_LEAD_FLOOR)

    def _ent(q: np.ndarray) -> np.ndarray:
        qc = np.clip(q, 1e-5, 1.0 - 1e-5)
        return -(qc * np.log(qc) + (1.0 - qc) * np.log(1.0 - qc))

    X = np.column_stack([
        np.ones(len(p)),
        _ent(p[:, 0]),
        _ent(p[:, 1]),
        p[:, 4],
        p[:, 2],
        np.log1p(20.0 * p[:, 5]),
        1.0 - np.min(sq, axis=1),
    ])
    w = np.asarray(voi_policy["weights"], dtype=np.float64)
    prob_voi = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -25.0, 25.0)))
    return gate_ok & (prob_voi >= float(voi_policy["flip_prob_threshold"]))


def calibrate_routecert_both_arms(
    p3_list: Sequence[np.ndarray],
    sq3_list: Sequence[np.ndarray],
    p4_list: Sequence[np.ndarray],
    sq4_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    m_cal: np.ndarray,
    esc_masks: Sequence[np.ndarray],
    combiner_3l: Optional[Dict[str, Any]],
    combiner_4l: Optional[Dict[str, Any]],
    pd3_list: Optional[Sequence[np.ndarray]],
    pd4_list: Optional[Sequence[np.ndarray]],
    stage2_diff_3l: Optional[Dict[str, Any]],
    stage2_diff_4l: Optional[Dict[str, Any]],
    alpha_head: float = 0.05,
    alpha_union_ste_3l: float = 0.008,
    alpha_union_isch_3l: float = 0.012,
    alpha_union_ste_4l: float = 0.012,
    alpha_union_isch_4l: float = 0.015,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Baghi (`arXiv:2608.15520`) Theorem 1 (`RouteCert-Cov`): Calibrate BOTH `S3` (`~esc_masks`) and `S4` (`esc_masks`)
    conditionally on their respective policy-consistent terminal stopping subsets of `CONFORMAL-CAL`.
    """
    stop_masks = [~np.asarray(m, dtype=bool) for m in esc_masks]
    c3_stopped = _calibrate_single_arm_from_arrays(
        p3_list, sq3_list, y_cal, m_cal,
        mode="3lead_routecert_stopped_s3", has_lead4_val=False, combiner_cfg=combiner_3l,
        row_subset_masks=stop_masks, alpha_head=alpha_head,
        alpha_union_ste=alpha_union_ste_3l, alpha_union_isch=alpha_union_isch_3l,
        p_ste_diff_list=pd3_list, stage2_diff_cfg=stage2_diff_3l, alpha_veto=0.05,
    )
    c3_stopped["post_selection_valid"] = True
    c4_routed = _calibrate_single_arm_from_arrays(
        p4_list, sq4_list, y_cal, m_cal,
        mode="4lead_routecert_escalated_s4", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=esc_masks, alpha_head=alpha_head,
        alpha_union_ste=alpha_union_ste_4l, alpha_union_isch=alpha_union_isch_4l,
        p_ste_diff_list=pd4_list, stage2_diff_cfg=stage2_diff_4l, alpha_veto=0.05,
    )
    c4_routed["post_selection_valid"] = True
    return c3_stopped, c4_routed

