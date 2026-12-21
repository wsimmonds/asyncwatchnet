"""Zero-shot clinical vault evaluation suite across PTB-XL, MIMIC-IV, Georgia, and Chapman."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, lfilter

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts.chapman import ensure_chapman_45k_dual_3l4l_250hz
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...adapters.cohorts.smartwatches import WATCH_DISPLAY_NAMES, ensure_smartwatch_bode_tfs_cached
from ...core.models.clinical import (
    audit_slab_energy,
    infer_ensemble_logits_and_sqi,
    load_clinical_checkpoint,
)
from ...core.signal.dsp import (
    FS,
    derive_bipolar_8lead_chest,
    mix_nstdb_noise,
    slice_sequential_4lead_windows,
    slice_sequential_windows,
)
from ...core.signal.filters import (
    apply_complex_transfer_function,
    reconstruct_minimum_phase_tf,
)
from ...core.triage.conformal import calc_auroc
from ...core.triage.routing import (
    merge_s3_s4_escalation,
    route_3l_to_4l_regime_a,
)
from ...core.triage.safety import (
    SQI_PER_LEAD_FLOOR,
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
    compute_stage2_scar_diagnostic_probs,
)
from ..calibration.capture import (
    BestSQIFallbackConfig,
    _inject_intermittent_motion_burst,
    infer_best_sqi_fb_5s,
)


def _adaptive_probs_with_sqi_fallback(
    p3: np.ndarray,
    sq3: np.ndarray,
    c3: Dict[str, Any],
    p4: np.ndarray,
    sq4: np.ndarray,
    c4_routed: Dict[str, Any],
    routing_policy: Dict[str, Any],
) -> np.ndarray:
    """Compute Regime-A adaptive probabilities via the centralized S3/S4 escalation reducer."""
    n = len(p3)
    tri_3l = apply_clinical_triage(p3, sq3[:, :3], c3, has_lead4=None)
    tri_4l_routed = apply_clinical_triage(p4, sq4, c4_routed, has_lead4=np.ones(n, dtype=bool))
    esc_m = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_policy)
    _, p_adap, _, _ = merge_s3_s4_escalation(tri_3l, tri_4l_routed, esc_m, p3, p4)
    return p_adap



def _compute_binary_roc_operating_points(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> Dict[str, float]:
    """Compute exact binary ROC operating points (zero external deps): Sens@Spec(99/98/95/90), Spec@Sens(95/90), Youden."""
    ps = np.asarray(pos_scores, dtype=np.float64)
    ns = np.asarray(neg_scores, dtype=np.float64)
    if ps.size == 0 or ns.size == 0:
        return {}

    def _sens_at_spec(target_spec: float) -> float:
        # Strict threshold achieving specificity >= target_spec (FPR <= 1 - target_spec)
        thr = float(np.quantile(ns, target_spec, method="higher"))
        return round(100.0 * float(np.mean(ps >= thr)), 2)

    def _spec_at_sens(target_sens: float) -> float:
        # Strict threshold achieving sensitivity >= target_sens
        thr = float(np.quantile(ps, 1.0 - target_sens, method="lower"))
        return round(100.0 * float(np.mean(ns < thr)), 2)

    # Exact Youden-J over unique candidate thresholds
    all_s = np.concatenate([ps, ns])
    all_y = np.concatenate([np.ones(ps.size, dtype=np.int64), np.zeros(ns.size, dtype=np.int64)])
    order = np.argsort(-all_s, kind="mergesort")
    y_ord = all_y[order]
    s_ord = all_s[order]
    tp = np.cumsum(y_ord)
    fp = np.cumsum(1 - y_ord)
    # Keep last index of each distinct score tie group
    distinct = np.r_[np.flatnonzero(np.diff(s_ord)), len(s_ord) - 1]
    tpr = tp[distinct] / float(ps.size)
    tnr = 1.0 - (fp[distinct] / float(ns.size))
    j_idx = int(np.argmax(tpr + tnr - 1.0))

    return {
        "roc_sens_at_spec_99_pct": _sens_at_spec(0.99),
        "roc_sens_at_spec_98_pct": _sens_at_spec(0.98),
        "roc_sens_at_spec_95_pct": _sens_at_spec(0.95),
        "roc_sens_at_spec_90_pct": _sens_at_spec(0.90),
        "roc_spec_at_sens_95_pct": _spec_at_sens(0.95),
        "roc_spec_at_sens_90_pct": _spec_at_sens(0.90),
        "roc_youden_sens_pct": round(100.0 * float(tpr[j_idx]), 2),
        "roc_youden_spec_pct": round(100.0 * float(tnr[j_idx]), 2),
    }



def _eval_cohort_modes(
    p3: np.ndarray,
    sq3: np.ndarray,
    c3: Dict[str, Any],
    p4: np.ndarray,
    sq4: np.ndarray,
    c4_always: Dict[str, Any],
    c4_routed: Dict[str, Any],
    routing_policy: Dict[str, Any],
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    m_ste: Optional[np.ndarray] = None,
    m_ber: Optional[np.ndarray] = None,
    m_peric: Optional[np.ndarray] = None,
    m_old: Optional[np.ndarray] = None,
    m_norm: Optional[np.ndarray] = None,
    m_rbbb_ste: Optional[np.ndarray] = None,
    pd3: Optional[np.ndarray] = None,
    pd4: Optional[np.ndarray] = None,
    psc4: Optional[np.ndarray] = None,
    roc_head_idx: int = 0,
) -> Dict[str, Any]:
    """Evaluate `always_3l`, `always_4l`, and post-selection-valid `regime_a_adaptive` on a single cohort."""
    n = len(p3)
    hl4_true = np.ones(n, dtype=bool)
    tri_3l = apply_clinical_triage(p3, sq3[:, :3], c3, has_lead4=None, p_ste_diff=pd3)
    tri_4l_always = apply_clinical_triage(p4, sq4, c4_always, has_lead4=hl4_true, p_ste_diff=pd4)
    tri_4l_routed = apply_clinical_triage(p4, sq4, c4_routed, has_lead4=hl4_true, p_ste_diff=pd4)
    esc_m = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_policy)
    tri_adap, p_adap, pd_adap, use_4l_eff = merge_s3_s4_escalation(
        tri_3l, tri_4l_routed, esc_m, p3, p4, pd3=pd3, pd4=pd4
    )
    fallback_s4_to_s3 = esc_m & (~use_4l_eff)

    is_cond_veto = (
        ("p_veto_ste_diff_2d" in c4_always.get("unified_acute_triage", {}))
        or ("p_veto_ste_diff_2d" in c3.get("unified_acute_triage", {}))
    )
    sq3_act = np.asarray(sq3[:, :3], dtype=np.float64)
    sq4_act = np.asarray(sq4[:, :4], dtype=np.float64)
    min_sq3, mean_sq3 = sq3_act.min(axis=1), sq3_act.mean(axis=1)
    min_sq4, mean_sq4 = sq4_act.min(axis=1), sq4_act.mean(axis=1)
    min_sq_adap = np.where(use_4l_eff, min_sq4, min_sq3)
    mean_sq_adap = np.where(use_4l_eff, mean_sq4, mean_sq3)

    def _summarize(
        p_eff: np.ndarray,
        tri: Dict[str, np.ndarray],
        avg_scans: float,
        min_sqi_eff: np.ndarray,
        mean_sqi_eff: np.ndarray,
        sq_leads_eff: Optional[np.ndarray] = None,
        subset_m: Optional[np.ndarray] = None,
        pd_eff: Optional[np.ndarray] = None,
        psc_eff: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        sub = np.ones(n, dtype=bool) if subset_m is None else subset_m
        pos = m_ac & sub
        ctrl = m_ctrl & (~m_ac) & sub
        keep = pos | ctrl
        n_pos, n_ctrl = int(pos.sum()), int(ctrl.sum())
        row: Dict[str, Any] = {
            "n_total": int(sub.sum()),
            "n_acute": n_pos,
            "avg_scans": round(float(avg_scans), 3),
        }
        if n_pos > 0 and n_ctrl > 0:
            y = pos[keep].astype(np.int64)
            row["n_ctrl"] = n_ctrl
            row["acute_h0_auroc"] = round(calc_auroc(y, p_eff[keep, 0]), 4)
            row["acute_h1_auroc"] = round(calc_auroc(y, p_eff[keep, 1]), 4)

            tp_alert = int(tri["pred_alert"][pos].sum())
            fn_safe = int(tri["pred_safe"][pos].sum())
            pos_indet = int(tri["pred_indet"][pos].sum())
            fp_alert = int(tri["pred_alert"][ctrl].sum())
            tn_safe = int(tri["pred_safe"][ctrl].sum())
            ctrl_indet = int(tri["pred_indet"][ctrl].sum())

            ro_sens = 1.0 - (fn_safe / float(n_pos))
            ro_spec = tn_safe / float(n_ctrl)
            ri_sens = tp_alert / float(n_pos)
            ri_spec = 1.0 - (fp_alert / float(n_ctrl))
            sel_sens = tp_alert / float(max(tp_alert + fn_safe, 1))
            sel_spec = tn_safe / float(max(tn_safe + fp_alert, 1))
            npv = tn_safe / float(max(tn_safe + fn_safe, 1))
            ppv = tp_alert / float(max(tp_alert + fp_alert, 1))

            # Simel 3-zone prevalence-independent likelihood ratios (with tiny Laplace floor on zero denominators)
            fpr_tplus = fp_alert / float(n_ctrl)
            fnr_tminus = fn_safe / float(n_pos)
            lr_pos = ri_sens / max(fpr_tplus, 1e-6)
            lr_indet = (pos_indet / float(n_pos)) / max(ctrl_indet / float(n_ctrl), 1e-6)
            lr_neg = fnr_tminus / max(ro_spec, 1e-6)

            row["acute_cov_pct"] = round(100.0 * ro_sens, 2)
            row["acute_alert_pct"] = round(100.0 * ri_sens, 2)
            row["ctrl_fa_pct"] = round(100.0 * fpr_tplus, 2)
            row["abstain_pct"] = round(100.0 * float(tri["pred_indet"][sub].mean()), 2)

            # Explicit clinical triage sensitivity, specificity, clearance efficiency, & LRs
            row["rule_out_sens_pct"] = round(100.0 * ro_sens, 2)
            row["rule_out_spec_pct"] = round(100.0 * ro_spec, 2)
            row["rule_in_sens_pct"] = round(100.0 * ri_sens, 2)
            row["rule_in_spec_pct"] = round(100.0 * ri_spec, 2)
            row["selective_sens_pct"] = round(100.0 * sel_sens, 2)
            row["selective_spec_pct"] = round(100.0 * sel_spec, 2)
            row["decision_rate_pct"] = round(100.0 * (1.0 - float(tri["pred_indet"][sub].mean())), 2)
            row["ctrl_decision_rate_pct"] = round(100.0 * (1.0 - (ctrl_indet / float(n_ctrl))), 2)
            row["npv_t_minus_pct"] = round(100.0 * npv, 2)
            row["ppv_t_plus_pct"] = round(100.0 * ppv, 2)
            row["lr_pos_t_plus"] = round(float(lr_pos), 2)
            row["lr_indet_t_q"] = round(float(lr_indet), 2)
            row["lr_neg_t_minus"] = round(float(lr_neg), 4)

            # Binary ROC triage operating curve:
            # - Head 1 for Non-STE ischemia tasks
            # - Pure Stage-1 Head 0 under `conditional_ber_veto` (since Stage-2 is strictly a conditional BER T+ veto!)
            # - Legacy global Stage-2 `pd_eff` otherwise
            roc_score = (
                p_eff[:, roc_head_idx]
                if (roc_head_idx != 0 or is_cond_veto or pd_eff is None)
                else pd_eff
            )
            row.update(_compute_binary_roc_operating_points(roc_score[pos], roc_score[ctrl]))
        if m_ste is not None and m_ber is not None:
            p_s, p_b = m_ste & sub, m_ber & (~m_ste) & sub
            if int(p_s.sum()) > 0 and int(p_b.sum()) > 0:
                kb = p_s | p_b
                row["ste_vs_ber_raw_h0_auroc"] = round(calc_auroc(p_s[kb].astype(np.int64), p_eff[kb, 0]), 4)
                ber_score = pd_eff[kb] if pd_eff is not None else p_eff[kb, 0]
                row["ste_vs_ber_auroc"] = round(calc_auroc(p_s[kb].astype(np.int64), ber_score), 4)
                row["ber_fa_pct"] = round(100.0 * float(tri["pred_alert"][p_b].mean()), 2)
                row["ber_rescued_indet_pct"] = round(100.0 * float(tri["possible_ber_mimic_indet"][p_b].mean()), 2)
        if m_peric is not None:
            pp = m_peric & sub
            if int(pp.sum()) > 0:
                row["pericarditis_n"] = int(pp.sum())
                row["pericarditis_safe_clearance_pct"] = round(100.0 * float(tri["pred_safe"][pp].mean()), 2)
                row["pericarditis_urgent_flag_pct"] = round(100.0 * float(tri["urgent_pericarditis"][pp].mean()), 2)
                neg_p = m_ctrl & (~m_peric) & sub
                if int(neg_p.sum()) > 0:
                    kp = pp | neg_p
                    row["pericarditis_h5_auroc"] = round(calc_auroc(pp[kp].astype(np.int64), p_eff[kp, 5]), 4)
        if m_old is not None:
            po = m_old & (~m_ac) & sub
            if int(po.sum()) > 0:
                row["old_scar_fa_pct"] = round(100.0 * float(tri["pred_alert"][po].mean()), 2)
                if psc_eff is not None and n_pos > 0:
                    ks = pos | po
                    row["acute_vs_scar_diag_auroc"] = round(calc_auroc(pos[ks].astype(np.int64), psc_eff[ks]), 4)
        if m_norm is not None:
            pn = m_norm & sub
            if int(pn.sum()) > 0:
                n_fa = float(tri["pred_alert"][pn].mean())
                n_sf = float(tri["pred_safe"][pn].mean())
                row["pure_normal_n"] = int(pn.sum())
                row["pure_normal_fa_pct"] = round(100.0 * n_fa, 2)
                row["pure_normal_spec_pct"] = round(100.0 * (1.0 - n_fa), 2)
                row["pure_normal_safe_pct"] = round(100.0 * n_sf, 2)

                # Decompose why Pure Normals abstain (`~pred_safe`): Beat-SQI vs. p_ste > T- vs. p_isch > T- vs. Pericarditis
                gp = tri["gate_pass"][pn]
                fail_sqi = ~gp
                fail_min_sqi = fail_sqi & (min_sqi_eff[pn] < SQI_PER_LEAD_FLOOR)
                fail_mean_sqi_only = fail_sqi & (~fail_min_sqi)
                pass_fail_ste = gp & (~tri["safe_ste"][pn])
                pass_fail_isch = gp & (~tri["safe_isch"][pn])
                pass_fail_both = pass_fail_ste & pass_fail_isch
                pass_fail_ste_only = pass_fail_ste & (~pass_fail_isch)
                pass_fail_isch_only = (~pass_fail_ste) & pass_fail_isch
                pass_fail_peric = gp & tri["urgent_pericarditis"][pn]
                diag_norm: Dict[str, Any] = {
                    "fail_sqi_pct": round(100.0 * float(fail_sqi.mean()), 2),
                    "fail_sqi_min_lead_pct": round(100.0 * float(fail_min_sqi.mean()), 2),
                    "fail_sqi_mean_only_pct": round(100.0 * float(fail_mean_sqi_only.mean()), 2),
                    "pass_sqi_fail_p_ste_pct": round(100.0 * float(pass_fail_ste.mean()), 2),
                    "pass_sqi_fail_p_isch_pct": round(100.0 * float(pass_fail_isch.mean()), 2),
                    "pass_sqi_fail_both_ste_isch_pct": round(100.0 * float(pass_fail_both.mean()), 2),
                    "pass_sqi_fail_ste_only_pct": round(100.0 * float(pass_fail_ste_only.mean()), 2),
                    "pass_sqi_fail_isch_only_pct": round(100.0 * float(pass_fail_isch_only.mean()), 2),
                    "pass_sqi_fail_peric_pct": round(100.0 * float(pass_fail_peric.mean()), 2),
                    "median_p_ste": round(float(np.median(p_eff[pn, 0])), 5),
                    "p75_p_ste": round(float(np.quantile(p_eff[pn, 0], 0.75)), 5),
                    "median_p_isch": round(float(np.median(p_eff[pn, 1])), 5),
                    "p75_p_isch": round(float(np.quantile(p_eff[pn, 1], 0.75)), 5),
                    "median_min_sqi": round(float(np.median(min_sqi_eff[pn])), 4),
                    "median_mean_sqi": round(float(np.median(mean_sqi_eff[pn])), 4),
                }
                if sq_leads_eff is not None:
                    lnames = ("I", "III", "CR2", "CR4")[: sq_leads_eff.shape[1]]
                    diag_norm["per_lead_median_sqi"] = {
                        ln: round(float(np.median(sq_leads_eff[pn, li])), 4) for li, ln in enumerate(lnames)
                    }
                row["pure_normal_abstain_diag"] = diag_norm

                if n_pos > 0:
                    roc_score = (
                        p_eff[:, roc_head_idx]
                        if (roc_head_idx != 0 or is_cond_veto or pd_eff is None)
                        else pd_eff
                    )
                    norm_roc = _compute_binary_roc_operating_points(roc_score[pos], roc_score[pn])
                    row["roc_sens_at_norm_spec_99_pct"] = norm_roc["roc_sens_at_spec_99_pct"]
                    row["roc_sens_at_norm_spec_98_pct"] = norm_roc["roc_sens_at_spec_98_pct"]
        if m_rbbb_ste is not None:
            pr = m_rbbb_ste & sub
            if int(pr.sum()) > 0:
                row["rbbb_ste_n"] = int(pr.sum())
                row["rbbb_ste_cov_pct"] = round(100.0 * (1.0 - float(tri["pred_safe"][pr].mean())), 2)
                row["rbbb_ste_alert_pct"] = round(100.0 * float(tri["pred_alert"][pr].mean()), 2)
        return row

    return {
        "always_3l": _summarize(p3, tri_3l, avg_scans=3.0, min_sqi_eff=min_sq3, mean_sqi_eff=mean_sq3, sq_leads_eff=sq3_act, pd_eff=pd3),
        "always_4l": _summarize(p4, tri_4l_always, avg_scans=4.0, min_sqi_eff=min_sq4, mean_sqi_eff=mean_sq4, sq_leads_eff=sq4_act, pd_eff=pd4, psc_eff=psc4),
        "regime_a_adaptive": _summarize(p_adap, tri_adap, avg_scans=3.0 + float(esc_m.mean()), min_sqi_eff=min_sq_adap, mean_sqi_eff=mean_sq_adap, sq_leads_eff=None, pd_eff=pd_adap, psc_eff=psc4),
        "regime_a_escalated_4l_arm": _summarize(p4, tri_4l_routed, avg_scans=4.0, min_sqi_eff=min_sq4, mean_sqi_eff=mean_sq4, sq_leads_eff=sq4_act, subset_m=esc_m, pd_eff=pd4, psc_eff=psc4),
        "escalation_rate_pct": round(100.0 * float(esc_m.mean()), 2),
        "s4_sqi_fallback_to_s3_pct": round(100.0 * float(fallback_s4_to_s3.mean()), 2),
    }



def _build_mimic_f9_stress_indices(
    meta_9: pd.DataFrame,
    Y9_6: np.ndarray,
    max_total: int = 20000,
    seed: int = 3030,
) -> np.ndarray:
    """Keep 100% of STEMI, STE, BER, Acute Pericarditis, & Old Scar plus random controls for fast stress audits."""
    n_tot = len(meta_9)
    if n_tot <= max_total:
        return np.arange(n_tot, dtype=np.int64)
    m_keep = (
        meta_9["flag_acute_mi_stemi"].astype(bool).values
        | (Y9_6[:, 0] == 1.0)
        | (Y9_6[:, 2] == 1.0)
        | (Y9_6[:, 4] == 1.0)
        | (Y9_6[:, 5] == 1.0)
    )
    must_keep = np.flatnonzero(m_keep)
    rem_pool = np.flatnonzero(~m_keep)
    need_rem = max(0, max_total - len(must_keep))
    rng = np.random.default_rng(seed)
    chosen_rem = rng.choice(rem_pool, size=min(need_rem, len(rem_pool)), replace=False) if need_rem > 0 else np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate([must_keep, chosen_rem]))



def print_cohort_validation_summary(rep: Dict[str, Any]) -> None:
    """Print concise summary of AsyncWatchNet-v3 zero-shot validation across cohorts & causal watch Bode."""
    lpf_s = f" | frontend_lpf={rep['frontend_lpf_cutoff_hz']}Hz" if rep.get("frontend_lpf_cutoff_hz") else ""
    print(f"\n=== AsyncWatchNet Zero-Shot Clinical Validation ({rep.get('checkpoint_filename', '')}{lpf_s}) ===")
    for cname, cdata in rep.get("cohorts", {}).items():
        if not isinstance(cdata, dict) or "always_4l" not in cdata:
            continue
        r3, r4, rad, resc = cdata["always_3l"], cdata["always_4l"], cdata["regime_a_adaptive"], cdata["regime_a_escalated_4l_arm"]
        is_h1_task = "terr_isch" in cname
        auc_lbl = "H1" if is_h1_task else "H0"
        auc_key = "acute_h1_auroc" if is_h1_task else "acute_h0_auroc"
        print(
            f"  [{cname:20s}] AUROC({auc_lbl}): 3L={r3.get(auc_key, float('nan')):.4f} -> "
            f"4L={r4.get(auc_key, float('nan')):.4f} | Regime-A({rad.get('avg_scans', 0):.2f} scans): "
            f"Cov={rad.get('acute_cov_pct', float('nan')):.1f}% (Esc4L-Arm Cov={resc.get('acute_cov_pct', float('nan')):.1f}%)"
        )
        norm_safe_s = (
            f" | PureNorm Clear(T-)={rad['pure_normal_safe_pct']:.1f}%, Spec(T+)={rad['pure_normal_spec_pct']:.2f}%"
            if "pure_normal_safe_pct" in rad
            else ""
        )
        print(
            f"                 Triage(Regime-A): RuleOut Sens={rad.get('rule_out_sens_pct', float('nan')):.1f}% / "
            f"Spec(Clear T-)={rad.get('rule_out_spec_pct', float('nan')):.1f}% | "
            f"RuleIn(T+) Sens={rad.get('rule_in_sens_pct', float('nan')):.1f}% / Spec={rad.get('rule_in_spec_pct', float('nan')):.2f}% | "
            f"Selective={rad.get('selective_sens_pct', float('nan')):.1f}%/{rad.get('selective_spec_pct', float('nan')):.1f}% | "
            f"LR+={rad.get('lr_pos_t_plus', float('nan')):.1f}, LR-={rad.get('lr_neg_t_minus', float('nan')):.3f}{norm_safe_s}"
        )
        if "roc_sens_at_spec_95_pct" in rad:
            norm_roc_s = (
                f" | @99%/98% PureNormSpec={rad['roc_sens_at_norm_spec_99_pct']:.1f}%/{rad['roc_sens_at_norm_spec_98_pct']:.1f}%"
                if "roc_sens_at_norm_spec_99_pct" in rad
                else ""
            )
            print(
                f"                 Binary ROC(Reg-A): Sens@Spec(99/98/95/90%)="
                f"{rad['roc_sens_at_spec_99_pct']:.1f}%/{rad['roc_sens_at_spec_98_pct']:.1f}%/"
                f"{rad['roc_sens_at_spec_95_pct']:.1f}%/{rad['roc_sens_at_spec_90_pct']:.1f}% | "
                f"Spec@95%Sens={rad['roc_spec_at_sens_95_pct']:.1f}% | "
                f"Youden={rad['roc_youden_sens_pct']:.1f}%/{rad['roc_youden_spec_pct']:.1f}%{norm_roc_s}"
            )
        if "ste_vs_ber_auroc" in r4 or "pericarditis_n" in r4:
            raw_b = r4.get("ste_vs_ber_raw_h0_auroc", float("nan"))
            s2_b = r4.get("ste_vs_ber_auroc", float("nan"))
            resc_b = r4.get("ber_rescued_indet_pct", 0.0)
            sc_d = r4.get("acute_vs_scar_diag_auroc")
            sc_str = f" | ScarDiag={sc_d:.4f}" if sc_d is not None else ""
            print(
                f"                 BER AUROC={s2_b:.4f} (rawH0={raw_b:.4f}, BER FA={r4.get('ber_fa_pct', float('nan')):.2f}%, "
                f"Rescued={resc_b:.1f}%){sc_str} | "
                f"Pericarditis(n={r4.get('pericarditis_n', 0)}) T- Safe={r4.get('pericarditis_safe_clearance_pct', float('nan')):.2f}% "
                f"(UrgentFlag={r4.get('pericarditis_urgent_flag_pct', float('nan')):.1f}%)"
            )
        nd = rad.get("pure_normal_abstain_diag")
        nd4 = r4.get("pure_normal_abstain_diag")
        if isinstance(nd, dict):
            lsqi_s = ""
            if isinstance(nd4, dict) and isinstance(nd4.get("per_lead_median_sqi"), dict):
                lsqi_s = " | 4L_medSQI=" + "/".join(f"{k}:{v:.2f}" for k, v in nd4["per_lead_median_sqi"].items())
            print(
                f"                 NormAbstainDiag(Reg-A): SQI_fail={nd['fail_sqi_pct']:.1f}% "
                f"(minLead={nd['fail_sqi_min_lead_pct']:.1f}%, meanOnly={nd['fail_sqi_mean_only_pct']:.1f}%) | "
                f"pSTE>T-={nd['pass_sqi_fail_p_ste_pct']:.1f}% (only={nd['pass_sqi_fail_ste_only_pct']:.1f}%) | "
                f"pIsch>T-={nd['pass_sqi_fail_p_isch_pct']:.1f}% (only={nd['pass_sqi_fail_isch_only_pct']:.1f}%) | "
                f"both={nd['pass_sqi_fail_both_ste_isch_pct']:.1f}% | Peric={nd['pass_sqi_fail_peric_pct']:.2f}% | "
                f"med(pSTE/pIsch/minSQI)={nd['median_p_ste']:.4f}/{nd['median_p_isch']:.4f}/{nd['median_min_sqi']:.2f}{lsqi_s}"
            )
    bode = rep.get("causal_smartwatch_bode_ptbxl_f10", {})
    if bode:
        print("\n--- PTB-XL Fold 10 Causal Minimum-Phase Smartwatch Bode Retention ---")
        for k, v in bode.items():
            if isinstance(v, dict) and "results" in v:
                r4 = v["results"]["always_4l"]
                print(f"  {v['display_name']:20s}: 4L H0 AUROC={r4.get('acute_h0_auroc', float('nan')):.4f} | Cov={r4.get('acute_cov_pct', float('nan')):.1f}%")
            elif isinstance(v, dict) and "always_4l" in v:
                r4 = v["always_4l"]
                print(f"  {k:20s}: 4L H0 AUROC={r4.get('acute_h0_auroc', float('nan')):.4f} | Cov={r4.get('acute_cov_pct', float('nan')):.1f}%")



BINARY_SWEEP_SPECIFICITY_TIERS: Tuple[float, ...] = (0.90, 0.941, 0.95, 0.959, 0.98, 0.99, 0.999)


def _binary_score_for_mode(probs: np.ndarray, mode: str) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if mode == "head0":
        return p[:, 0]
    if mode == "head1":
        return p[:, 1]
    if mode == "head2":
        return p[:, 2]
    # Unified acute ischemia (STE or Non-STE ischemia)
    return 1.0 - (1.0 - p[:, 0]) * (1.0 - p[:, 1])



def _compute_tiered_binary_sweep_single(
    scores: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    fa_subgroups: Dict[str, np.ndarray],
    target_specs: Tuple[float, ...] = BINARY_SWEEP_SPECIFICITY_TIERS,
) -> Dict[str, Any]:
    """Compute exact conservative binary Yes/No sensitivity and subgroup FA rates at tiered specificities."""
    s = np.asarray(scores, dtype=np.float64)
    pm = np.asarray(pos_mask, dtype=bool)
    nm = np.asarray(neg_mask, dtype=bool) & (~pm)
    pos_s = s[pm]
    neg_s = s[nm]
    n_pos = int(pos_s.size)
    n_neg = int(neg_s.size)
    if n_pos == 0 or n_neg == 0:
        return {"n_pos": n_pos, "n_neg": n_neg, "auroc": float("nan"), "tiers": {}}

    y_bin = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    auroc = round(calc_auroc(y_bin, np.concatenate([pos_s, neg_s])), 4)
    neg_sorted = np.sort(neg_s)

    tiers: Dict[str, Dict[str, Any]] = {}
    for sp in target_specs:
        key = f"{sp * 100.0:.1f}%"
        max_fp = math.floor((1.0 - float(sp)) * n_neg + 1e-12)
        if max_fp <= 0:
            thr = float(neg_sorted[-1])
        else:
            idx = max(0, n_neg - 1 - max_fp)
            thr = float(neg_sorted[idx])
        pred_yes = s > thr
        sens_pct = round(100.0 * float(pred_yes[pm].mean()), 2)
        actual_spec_pct = round(100.0 * float((~pred_yes[nm]).mean()), 2)
        target_neg_fa_pct = round(100.0 * float(pred_yes[nm].mean()), 2)
        sub_fa: Dict[str, float] = {}
        for sg_name, sg_mask in fa_subgroups.items():
            sg_m = np.asarray(sg_mask, dtype=bool)
            if int(sg_m.sum()) > 0:
                sub_fa[sg_name] = round(100.0 * float(pred_yes[sg_m].mean()), 2)
        tiers[key] = {
            "sens_pct": sens_pct,
            "actual_spec_pct": actual_spec_pct,
            "target_neg_fa_pct": target_neg_fa_pct,
            "threshold": round(thr, 6),
            "fa_subgroups_pct": sub_fa,
        }
    return {"n_pos": n_pos, "n_neg": n_neg, "auroc": auroc, "tiers": tiers}



def _eval_binary_sweep_row(
    task: str,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    mode: str,
    p3: np.ndarray,
    p4: np.ndarray,
    p_adap: np.ndarray,
    fa_subgroups: Dict[str, np.ndarray],
    target_specs: Tuple[float, ...] = BINARY_SWEEP_SPECIFICITY_TIERS,
) -> Dict[str, Any]:
    s3 = _binary_score_for_mode(p3, mode)
    s4 = _binary_score_for_mode(p4, mode)
    sa = _binary_score_for_mode(p_adap, mode)
    r3 = _compute_tiered_binary_sweep_single(s3, pos_mask, neg_mask, fa_subgroups, target_specs)
    r4 = _compute_tiered_binary_sweep_single(s4, pos_mask, neg_mask, fa_subgroups, target_specs)
    ra = _compute_tiered_binary_sweep_single(sa, pos_mask, neg_mask, fa_subgroups, target_specs)
    return {
        "task": task,
        "mode": mode,
        "n_pos": r4["n_pos"],
        "n_neg": r4["n_neg"],
        "fa_subgroup_counts": {k: int(np.asarray(v, dtype=bool).sum()) for k, v in fa_subgroups.items() if int(np.asarray(v, dtype=bool).sum()) > 0},
        "always_3l": {"auroc": r3["auroc"], "tiers": r3["tiers"]},
        "always_4l": {"auroc": r4["auroc"], "tiers": r4["tiers"]},
        "regime_a_adaptive": {"auroc": ra["auroc"], "tiers": ra["tiers"]},
    }



def _resolve_validation_json_name(checkpoint_path: str, use_best_sqi: bool) -> str:
    ckpt_base_l = os.path.basename(checkpoint_path).lower()
    if "v4_3" in ckpt_base_l or "v43" in ckpt_base_l:
        return "asyncwatchnet_v4_3_clinical_validation.json"
    if "v4_2" in ckpt_base_l or "v42" in ckpt_base_l:
        return "asyncwatchnet_v4_2_clinical_validation.json"
    if "v4_1" in ckpt_base_l or "v41" in ckpt_base_l:
        return "asyncwatchnet_v4_1_clinical_validation.json"
    if use_best_sqi:
        return "asyncwatchnet_v4_bestsqi_clinical_validation.json"
    return "asyncwatchnet_v4_clinical_validation.json"



def _snomed_mask(dx_sets: list[set[str]], codes: set[str]) -> np.ndarray:
    return np.array([bool(s & codes) for s in dx_sets], dtype=bool)



def run_clinical_validation_suite(
    cache_dir: str,
    checkpoint_path: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    mimic_stress_cap: int = 20000,
    run_chapman: bool = True,
    capture_mode: str = "auto",
) -> Dict[str, Any]:
    """Run complete zero-shot `AsyncWatchNet-v4` Sealed Vault, Causal Minimum-Phase Bode, & Regime-A validation suite."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")

    models, c4_always, c4_routed, c3, routing_policy, raw_ck, v4_sha = load_clinical_checkpoint(checkpoint_path, device)
    resolved_capture = str(raw_ck.get("capture_mode", "fixed_2.5s")) if capture_mode == "auto" else str(capture_mode)
    use_best_sqi = resolved_capture == "best_sqi_2.5s_fb_5s"
    fb_cfg = BestSQIFallbackConfig.from_checkpoint(raw_ck)
    comb4 = raw_ck.get("logit_combiner_4lead") or c4_always.get("logit_combiner")
    comb3 = raw_ck.get("logit_combiner_3lead") or c3.get("logit_combiner")
    s2_4 = raw_ck.get("stage2_diff_4lead") or c4_always.get("stage2_diff")
    s2_3 = raw_ck.get("stage2_diff_3lead") or c3.get("stage2_diff")
    has_s2_4 = bool(s2_4 and s2_4.get("enabled"))
    has_s2_3 = bool(s2_3 and s2_3.get("enabled"))

    def _s2_probs(lg3: np.ndarray, lg4: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        pd3 = compute_stage2_differential_probs(lg3, s2_3) if has_s2_3 else None
        pd4 = compute_stage2_differential_probs(lg4, s2_4) if has_s2_4 else None
        psc4 = compute_stage2_scar_diagnostic_probs(lg4, s2_4) if (s2_4 and s2_4.get("scar_diagnostic_only")) else None
        return pd3, pd4, psc4

    def _infer_3l_4l_from_10s(bip8_10s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x3_10 = bip8_10s[:, [0, 1, 3], :]
        x4_10 = bip8_10s[:, [0, 1, 3, 5], :]
        if use_best_sqi:
            lg3, sq3, _ = infer_best_sqi_fb_5s(models, x3_10, device=device, config=fb_cfg, batch_size=512)
            lg4, sq4, _ = infer_best_sqi_fb_5s(models, x4_10, device=device, config=fb_cfg, batch_size=512)
            return lg3, sq3, lg4, sq4
        lg3, sq3 = infer_ensemble_logits_and_sqi(models, slice_sequential_windows(x3_10), device=device, batch_size=512)
        lg4, sq4 = infer_ensemble_logits_and_sqi(models, slice_sequential_4lead_windows(x4_10), device=device, batch_size=512)
        return lg3, sq3, lg4, sq4

    nstdb = ensure_nstdb_250hz(cache_dir)
    watch_tfs = ensure_smartwatch_bode_tfs_cached(cache_dir)

    report: Dict[str, Any] = {
        "suite": "AsyncWatchNet-v4 Zero-Shot Sealed Vault, Causal Minimum-Phase Bode & Regime-A Audit",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": v4_sha,
        "capture_mode": resolved_capture,
        "sqi_fallback_thr": fb_cfg.sqi_min_thr if use_best_sqi else None,
        "conformal_thresholds_summary": {
            "always_3l": c3.get("unified_acute_triage", {}),
            "always_4l": c4_always.get("unified_acute_triage", {}),
            "routed_4l": c4_routed.get("unified_acute_triage", {}),
        },
        "slab_energy_audit": {},
        "cohorts": {},
        "binary_multi_specificity_sweep": [],
        "causal_smartwatch_bode_ptbxl_f10": {},
        "motion_noise_ladder_ptbxl_f10": {},
    }

    # -------------------------------------------------------------------------
    # 1. PTB-XL Fold 10 (N = 2,198)
    # -------------------------------------------------------------------------
    print(f"\n[eval 1/5] Evaluating PTB-XL Fold 10 (Europe, Sealed Vault | capture={resolved_capture})...", flush=True)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].iloc[idx_f10].copy().reset_index(drop=True)
    x8_f10 = np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_lat3[idx_f10].astype(np.float32)], axis=1)
    bip8_f10 = derive_bipolar_8lead_chest(x8_f10)
    x_f10_3l = slice_sequential_windows(bip8_f10[:, [0, 1, 3], :])
    x_f10_4l = slice_sequential_4lead_windows(bip8_f10[:, [0, 1, 3, 5], :])
    # Keep exact canonical PTB-XL F10 evaluation label definitions for apples-to-apples comparison with v3
    Y_f10, M_f10 = build_ptbxl_6head_labels(df_f10)

    report["slab_energy_audit"]["ptbxl_f10"] = audit_slab_energy(models, x_f10_4l, device=device, max_n=512)

    f10_ctrl = (Y_f10[:, 0] == 0) & (Y_f10[:, 1] == 0) & (Y_f10[:, 2] == 0) & (M_f10[:, 1] == 1)
    f10_ac = df_f10["is_acute"].values == 1
    f10_mi = df_f10["is_mi"].values == 1
    f10_old = f10_mi & (~f10_ac) & (Y_f10[:, 1] == 0)
    f10_ber = (Y_f10[:, 4] == 1.0) & f10_ctrl
    f10_peric = (Y_f10[:, 5] == 1.0) & f10_ctrl
    f10_norm = (
        np.array(
            [
                float((ast.literal_eval(s) if isinstance(s, str) else dict(s)).get("NORM", 0.0)) >= 50.0
                for s in df_f10["scp_codes"].values
            ],
            dtype=bool,
        )
        & f10_ctrl
        & (Y_f10[:, 3] == 0)
    )

    lg_f10_3, sq_f10_3, lg_f10_4, sq_f10_4 = _infer_3l_4l_from_10s(bip8_f10)
    p_f10_3 = apply_logit_combiner(lg_f10_3, comb3)
    p_f10_4 = apply_logit_combiner(lg_f10_4, comb4)
    pd_f10_3, pd_f10_4, psc_f10_4 = _s2_probs(lg_f10_3, lg_f10_4)

    report["cohorts"]["ptbxl_f10"] = _eval_cohort_modes(
        p_f10_3, sq_f10_3, c3, p_f10_4, sq_f10_4, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, m_ste=(Y_f10[:, 0] == 1.0), m_ber=f10_ber, m_peric=f10_peric,
        m_old=f10_old, m_norm=f10_norm, pd3=pd_f10_3, pd4=pd_f10_4, psc4=psc_f10_4,
    )
    p_f10_adap = _adaptive_probs_with_sqi_fallback(
        p_f10_3, sq_f10_3, c3, p_f10_4, sq_f10_4, c4_routed, routing_policy
    )
    f10_isc = (~f10_mi) & (Y_f10[:, 1] == 1)
    f10_any_isch = f10_ac | f10_isc
    f10_fa_subs = {
        "all_ctrl": f10_ctrl,
        "pure_normal": f10_norm,
        "old_scar": f10_old,
        "ber": f10_ber,
        "conduction": (Y_f10[:, 3] == 1.0) & f10_ctrl,
        "pericarditis": f10_peric,
    }
    report["binary_multi_specificity_sweep"].extend([
        _eval_binary_sweep_row("PTB-XL F10: Any Acute Isch (MI/ISC*) vs Pure Normal", f10_any_isch, f10_norm, "unified", p_f10_3, p_f10_4, p_f10_adap, f10_fa_subs),
        _eval_binary_sweep_row("PTB-XL F10: Any Acute Isch (MI/ISC*) vs All Ctrls", f10_any_isch, f10_ctrl, "unified", p_f10_3, p_f10_4, p_f10_adap, f10_fa_subs),
        _eval_binary_sweep_row("PTB-XL F10: Acute MI (H0) vs Pure Normal", f10_ac, f10_norm, "head0", p_f10_3, p_f10_4, p_f10_adap, f10_fa_subs),
        _eval_binary_sweep_row("PTB-XL F10: Acute MI (H0) vs All Ctrls", f10_ac, f10_ctrl, "head0", p_f10_3, p_f10_4, p_f10_adap, f10_fa_subs),
    ])

    # -------------------------------------------------------------------------
    # 2. Real 4-Smartwatch Causal Minimum-Phase Bode Audit + Motion-Noise Ladder
    # -------------------------------------------------------------------------
    print("[eval 2/5] Running Causal Minimum-Phase 4-Smartwatch Bode & NSTDB Motion-Noise Ladder...", flush=True)
    b_hp, a_hp = butter(2, 0.5 / (0.5 * FS), btype="high")
    if use_best_sqi:
        bip8_iir = lfilter(b_hp, a_hp, bip8_f10, axis=-1).astype(np.float32)
        lg3_iir, sq3_iir, lg4_iir, sq4_iir = _infer_3l_4l_from_10s(bip8_iir)
    else:
        x_f10_3_iir = lfilter(b_hp, a_hp, x_f10_3l, axis=-1).astype(np.float32)
        x_f10_4_iir = lfilter(b_hp, a_hp, x_f10_4l, axis=-1).astype(np.float32)
        lg3_iir, sq3_iir = infer_ensemble_logits_and_sqi(models, x_f10_3_iir, device=device, batch_size=512)
        lg4_iir, sq4_iir = infer_ensemble_logits_and_sqi(models, x_f10_4_iir, device=device, batch_size=512)
    pd3_iir, pd4_iir, _ = _s2_probs(lg3_iir, lg4_iir)
    report["causal_smartwatch_bode_ptbxl_f10"]["causal_05hz_butterworth_iir"] = _eval_cohort_modes(
        apply_logit_combiner(lg3_iir, comb3), sq3_iir, c3,
        apply_logit_combiner(lg4_iir, comb4), sq4_iir, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, pd3=pd3_iir, pd4=pd4_iir,
    )

    for slug, disp in WATCH_DISPLAY_NAMES.items():
        fg = watch_tfs[slug]["f_2048"]
        hv = watch_tfs[slug]["h_2048_paired_bode"]
        f_u, h_min_phase = reconstruct_minimum_phase_tf(fg, hv, n_fft=2048)
        if use_best_sqi:
            bip8_w = apply_complex_transfer_function(bip8_f10, f_u, h_min_phase)
            lg3_w, sq3_w, lg4_w, sq4_w = _infer_3l_4l_from_10s(bip8_w)
        else:
            xw3 = apply_complex_transfer_function(x_f10_3l, f_u, h_min_phase)
            xw4 = apply_complex_transfer_function(x_f10_4l, f_u, h_min_phase)
            lg3_w, sq3_w = infer_ensemble_logits_and_sqi(models, xw3, device=device, batch_size=512)
            lg4_w, sq4_w = infer_ensemble_logits_and_sqi(models, xw4, device=device, batch_size=512)
        pd3_w, pd4_w, _ = _s2_probs(lg3_w, lg4_w)
        report["causal_smartwatch_bode_ptbxl_f10"][slug] = {
            "display_name": disp,
            "causal_minimum_phase": True,
            "results": _eval_cohort_modes(
                apply_logit_combiner(lg3_w, comb3), sq3_w, c3,
                apply_logit_combiner(lg4_w, comb4), sq4_w, c4_always, c4_routed, routing_policy,
                m_ac=f10_ac, m_ctrl=f10_ctrl, pd3=pd3_w, pd4=pd4_w,
            ),
        }

    rng_n = np.random.default_rng(40401)
    for snr_label, snr_val in (("clean", None), ("snr_12db", 12.0), ("snr_6db", 6.0), ("snr_0db", 0.0)):
        if use_best_sqi:
            xn3_10 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3], :], snr_val, rng_n, nstdb)
            xn4_10 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3, 5], :], snr_val, rng_n, nstdb)
            lg3_n, sq3_n, _ = infer_best_sqi_fb_5s(models, xn3_10, device=device, config=fb_cfg, batch_size=512)
            lg4_n, sq4_n, _ = infer_best_sqi_fb_5s(models, xn4_10, device=device, config=fb_cfg, batch_size=512)
        else:
            xn3 = mix_nstdb_noise(x_f10_3l, snr_val, rng_n, nstdb)
            xn4 = mix_nstdb_noise(x_f10_4l, snr_val, rng_n, nstdb)
            lg3_n, sq3_n = infer_ensemble_logits_and_sqi(models, xn3, device=device, batch_size=512)
            lg4_n, sq4_n = infer_ensemble_logits_and_sqi(models, xn4, device=device, batch_size=512)
        pd3_n, pd4_n, _ = _s2_probs(lg3_n, lg4_n)
        report["motion_noise_ladder_ptbxl_f10"][snr_label] = _eval_cohort_modes(
            apply_logit_combiner(lg3_n, comb3), sq3_n, c3,
            apply_logit_combiner(lg4_n, comb4), sq4_n, c4_always, c4_routed, routing_policy,
            m_ac=f10_ac, m_ctrl=f10_ctrl, pd3=pd3_n, pd4=pd4_n,
        )

    # Also log realistic 3.0 s intermittent 0 dB electrode-motion burst
    xb4_10 = _inject_intermittent_motion_burst(bip8_f10[:, [0, 1, 3, 5], :], nstdb, burst_len=750, snr_db=0.0, seed=40499)
    if use_best_sqi:
        lg3_b, sq3_b, _ = infer_best_sqi_fb_5s(models, xb4_10[:, :3, :], device=device, config=fb_cfg, batch_size=512)
        lg4_b, sq4_b, _ = infer_best_sqi_fb_5s(models, xb4_10, device=device, config=fb_cfg, batch_size=512)
    else:
        lg3_b, sq3_b = infer_ensemble_logits_and_sqi(models, slice_sequential_windows(xb4_10[:, :3, :]), device=device, batch_size=512)
        lg4_b, sq4_b = infer_ensemble_logits_and_sqi(models, slice_sequential_4lead_windows(xb4_10), device=device, batch_size=512)
    pd3_b, pd4_b, _ = _s2_probs(lg3_b, lg4_b)
    report["motion_noise_ladder_ptbxl_f10"]["burst_0dB_3s"] = _eval_cohort_modes(
        apply_logit_combiner(lg3_b, comb3), sq3_b, c3,
        apply_logit_combiner(lg4_b, comb4), sq4_b, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, m_norm=f10_norm, pd3=pd3_b, pd4=pd4_b,
    )

    # -------------------------------------------------------------------------
    # 3. US Georgia G12EC (~10.3k Emory ECGs)
    # -------------------------------------------------------------------------
    try:
        print("[eval 3/5] Evaluating US Georgia G12EC (Emory, Zero-Shot External)...", flush=True)
        ga8_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
        bip8_ga = derive_bipolar_8lead_chest(ga8_data["X8_full"].astype(np.float32))
        lg_ga3, sq_ga3, lg_ga4, sq_ga4 = _infer_3l_4l_from_10s(bip8_ga)
        p_ga3 = apply_logit_combiner(lg_ga3, comb3)
        p_ga4 = apply_logit_combiner(lg_ga4, comb4)
        pd_ga3, pd_ga4, _ = _s2_probs(lg_ga3, lg_ga4)
        dx_g = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga8_data["dx_full"]]
        g_mi = _snomed_mask(dx_g, {"164865005", "413444003"})
        g_terr = _snomed_mask(dx_g, {"426434006", "425419005", "425623009"})
        g_ste = _snomed_mask(dx_g, {"164931005"})
        g_qab = _snomed_mask(dx_g, {"164917005"})
        g_ere = _snomed_mask(dx_g, {"428417006"})
        g_nsr = _snomed_mask(dx_g, {"426783006"})
        g_mim = _snomed_mask(dx_g, {"164909002", "59118001", "164873001", "251146004"})
        g_ctrl = ~(g_mi | g_terr | g_ste | g_qab | _snomed_mask(dx_g, {"429622005", "164930006", "164934002", "428750005", "59931005"}))
        g_ste_clean = g_ste & (~g_ere)
        g_norm_clean = g_nsr & g_ctrl & (~g_mim) & (~g_ere)
        report["cohorts"]["georgia_10k"] = _eval_cohort_modes(
            p_ga3, sq_ga3, c3, p_ga4, sq_ga4, c4_always, c4_routed, routing_policy,
            m_ac=g_ste_clean, m_ctrl=g_ctrl, m_ste=g_ste_clean,
            m_ber=g_ere & (~g_ste) & g_ctrl, m_norm=g_norm_clean,
            pd3=pd_ga3, pd4=pd_ga4,
        )
        report["cohorts"]["georgia_10k_terr_isch"] = _eval_cohort_modes(
            p_ga3, sq_ga3, c3, p_ga4, sq_ga4, c4_always, c4_routed, routing_policy,
            m_ac=g_terr & (~g_ste), m_ctrl=g_ctrl, m_norm=g_norm_clean,
            pd3=pd_ga3, pd4=pd_ga4, roc_head_idx=1,
        )
        p_ga_adap = _adaptive_probs_with_sqi_fallback(
            p_ga3, sq_ga3, c3, p_ga4, sq_ga4, c4_routed, routing_policy
        )
        g_act_noq = (g_mi | g_terr | g_ste) & (~g_qab)
        g_fa_subs = {
            "all_ctrl": g_ctrl,
            "pure_normal": g_norm_clean,
            "ber": g_ere & (~g_ste) & g_ctrl,
            "conduction": g_mim & g_ctrl,
        }
        report["binary_multi_specificity_sweep"].extend([
            _eval_binary_sweep_row("Georgia 10k: Active Isch/STE (no-Q) vs Pure NSR", g_act_noq, g_norm_clean, "unified", p_ga3, p_ga4, p_ga_adap, g_fa_subs),
            _eval_binary_sweep_row("Georgia 10k: Active Isch/STE (no-Q) vs All Ctrls", g_act_noq, g_ctrl, "unified", p_ga3, p_ga4, p_ga_adap, g_fa_subs),
            _eval_binary_sweep_row("Georgia 10k: Primary STE (non-BER, H0) vs Pure NSR", g_ste_clean, g_norm_clean, "head0", p_ga3, p_ga4, p_ga_adap, g_fa_subs),
            _eval_binary_sweep_row("Georgia 10k: Terr Non-STE Isch (H1) vs Pure NSR", g_terr & (~g_ste), g_norm_clean, "head1", p_ga3, p_ga4, p_ga_adap, g_fa_subs),
        ])
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        report["cohorts"]["georgia_10k"] = {"available": False, "error": str(exc)}

    # -------------------------------------------------------------------------
    # 4. MIMIC-IV-ECG Fold 9 (Boston, Sealed Vault)
    # -------------------------------------------------------------------------
    has_mimic_f9 = os.path.exists(os.path.join(mimic_dir, "fold_9.npy")) and os.path.exists(
        os.path.join(mimic_dir, "fold_9_lat3.npy")
    )
    if has_mimic_f9:
        print("[eval 4/5] Evaluating MIMIC-IV-ECG Fold 9 (Sealed Vault; BER/Pericarditis & RBBB+STE)...", flush=True)
        x5_f9, meta_f9m = load_mimic_fold(mimic_dir, fold=9, mmap_mode="r")
        xl_f9 = load_mimic_fold_lat3(mimic_dir, fold=9, mmap_mode="r")
        v9_rows = np.flatnonzero(meta_f9m["decode_ok"].astype(bool).values & meta_f9m["is_full_10s"].astype(bool).values)
        meta_9 = meta_f9m.iloc[v9_rows].reset_index(drop=True)
        Y9_6, M9_6, aux9 = build_mimic_6head_labels_deterministic(meta_9)
        keep_u9 = aux9["usable_mask"]
        v9_rows = v9_rows[keep_u9]
        meta_9 = meta_9.iloc[np.flatnonzero(keep_u9)].reset_index(drop=True)
        Y9_6, M9_6 = Y9_6[keep_u9], M9_6[keep_u9]
        aux9 = {k: v[keep_u9] for k, v in aux9.items()}
        sub_idx = _build_mimic_f9_stress_indices(meta_9, Y9_6, max_total=mimic_stress_cap) if mimic_stress_cap > 0 else np.arange(len(v9_rows))
        sel_raw = v9_rows[sub_idx]
        Y9_s = Y9_6[sub_idx]
        aux9_s = {k: v[sub_idx] for k, v in aux9.items()}

        n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
        lg_m9_3 = np.empty((len(sel_raw), n_h), dtype=np.float32)
        sq_m9_3 = np.empty((len(sel_raw), 4), dtype=np.float32)
        lg_m9_4 = np.empty((len(sel_raw), n_h), dtype=np.float32)
        sq_m9_4 = np.empty((len(sel_raw), 4), dtype=np.float32)
        for st_i in range(0, len(sel_raw), 4096):
            ed_i = min(st_i + 4096, len(sel_raw))
            r_sl = sel_raw[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f9[r_sl], dtype=np.float32), np.asarray(xl_f9[r_sl], dtype=np.float32)], axis=1)
            bip8_b = derive_bipolar_8lead_chest(x8_b)
            lg3_b, sq3_b, lg4_b, sq4_b = _infer_3l_4l_from_10s(bip8_b)
            lg_m9_3[st_i:ed_i], sq_m9_3[st_i:ed_i] = lg3_b, sq3_b
            lg_m9_4[st_i:ed_i], sq_m9_4[st_i:ed_i] = lg4_b, sq4_b
        p_m9_3 = apply_logit_combiner(lg_m9_3, comb3)
        p_m9_4 = apply_logit_combiner(lg_m9_4, comb4)
        pd_m9_3, pd_m9_4, psc_m9_4 = _s2_probs(lg_m9_3, lg_m9_4)

        m9_ctrl = aux9_s["is_control"]
        m9_ac = aux9_s["is_definite_acute_mi"]
        m9_ste = Y9_s[:, 0] == 1.0
        m9_old = (Y9_s[:, 2] == 1.0) & (Y9_s[:, 0] == 0.0) & (Y9_s[:, 1] == 0.0)
        m9_ber = (Y9_s[:, 4] == 1.0) & m9_ctrl
        m9_peric = (Y9_s[:, 5] == 1.0) & m9_ctrl
        m9_norm = aux9_s["is_pure_normal"]
        m9_rbbb_ste = m9_ste & aux9_s["has_rbbb"]

        report["cohorts"]["mimic_f9"] = _eval_cohort_modes(
            p_m9_3, sq_m9_3, c3, p_m9_4, sq_m9_4, c4_always, c4_routed, routing_policy,
            m_ac=m9_ac, m_ctrl=m9_ctrl, m_ste=m9_ste, m_ber=m9_ber, m_peric=m9_peric,
            m_old=m9_old, m_norm=m9_norm, m_rbbb_ste=m9_rbbb_ste,
            pd3=pd_m9_3, pd4=pd_m9_4, psc4=psc_m9_4,
        )
        p_m9_adap = _adaptive_probs_with_sqi_fallback(
            p_m9_3, sq_m9_3, c3, p_m9_4, sq_m9_4, c4_routed, routing_policy
        )
        m9_nste = (Y9_s[:, 1] == 1.0) & (Y9_s[:, 0] == 0.0) & (Y9_s[:, 2] == 0.0)
        m9_any_isch = m9_ac | m9_ste | m9_nste
        m9_fa_subs = {
            "all_ctrl": m9_ctrl,
            "pure_normal": m9_norm,
            "old_scar": m9_old,
            "ber": m9_ber,
            "conduction": (Y9_s[:, 3] == 1.0) & m9_ctrl,
            "pericarditis": m9_peric,
        }
        report["binary_multi_specificity_sweep"].extend([
            _eval_binary_sweep_row("MIMIC F9: Any Acute Isch vs Pure Normal", m9_any_isch, m9_norm, "unified", p_m9_3, p_m9_4, p_m9_adap, m9_fa_subs),
            _eval_binary_sweep_row("MIMIC F9: Any Acute Isch vs All Ctrls", m9_any_isch, m9_ctrl, "unified", p_m9_3, p_m9_4, p_m9_adap, m9_fa_subs),
            _eval_binary_sweep_row("MIMIC F9: Acute MI / STEMI (H0) vs Pure Normal", m9_ac, m9_norm, "head0", p_m9_3, p_m9_4, p_m9_adap, m9_fa_subs),
            _eval_binary_sweep_row("MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls", m9_ac, m9_ctrl, "head0", p_m9_3, p_m9_4, p_m9_adap, m9_fa_subs),
            _eval_binary_sweep_row("MIMIC F9: Active Non-STE Isch (H1) vs All Ctrls", m9_nste, m9_ctrl, "head1", p_m9_3, p_m9_4, p_m9_adap, m9_fa_subs),
        ])

    # -------------------------------------------------------------------------
    # 5. External 3rd-Continent Validation: Chapman-Shaoxing (45,150 ECGs)
    # -------------------------------------------------------------------------
    if run_chapman:
        try:
            print("[eval 5/5] Evaluating Chapman-Shaoxing (Asia, 45k Zero-Shot External)...", flush=True)
            chap_data, _ = ensure_chapman_45k_dual_3l4l_250hz(cache_dir)
            x_ch_3l = chap_data["X_3l"].astype(np.float32)
            x_ch_4l = chap_data["X_4l"].astype(np.float32)
            dx_sets = [set(str(s).replace(" ", "").split(",")) - {""} for s in chap_data["dx"]]
            ch_mi = np.array(["164865005" in s for s in dx_sets], dtype=bool)
            ch_pure_sr = np.array([s == {"426783006"} for s in dx_sets], dtype=bool)
            ch_ste = np.array([bool(s & {"164930006", "164931005"}) for s in dx_sets], dtype=bool)
            # SNOMED `426177001` is Sinus Bradycardia (not an ST-T abnormality) — excluded from `ch_any_stt`
            ch_any_stt = ch_ste | np.array([bool(s & {"429622005", "428750005", "164934002", "59931005", "164861001", "54329005", "57054005", "70422006"}) for s in dx_sets], dtype=bool)
            ch_clean_ctrl = (~ch_mi) & (~ch_any_stt)
            lg_ch3, sq_ch3 = infer_ensemble_logits_and_sqi(models, x_ch_3l, device=device, batch_size=512)
            lg_ch4, sq_ch4 = infer_ensemble_logits_and_sqi(models, x_ch_4l, device=device, batch_size=512)
            p_ch3 = apply_logit_combiner(lg_ch3, comb3)
            p_ch4 = apply_logit_combiner(lg_ch4, comb4)
            pd_ch3, pd_ch4, _ = _s2_probs(lg_ch3, lg_ch4)
            report["cohorts"]["chapman_45k"] = _eval_cohort_modes(
                p_ch3, sq_ch3, c3, p_ch4, sq_ch4, c4_always, c4_routed, routing_policy,
                m_ac=ch_mi, m_ctrl=ch_clean_ctrl, m_ste=ch_ste, m_norm=ch_pure_sr,
                pd3=pd_ch3, pd4=pd_ch4,
            )
            p_ch_adap = _adaptive_probs_with_sqi_fallback(
                p_ch3, sq_ch3, c3, p_ch4, sq_ch4, c4_routed, routing_policy
            )
            ch_fa_subs = {
                "all_ctrl": ch_clean_ctrl,
                "pure_normal": ch_pure_sr,
            }
            report["binary_multi_specificity_sweep"].extend([
                _eval_binary_sweep_row("Chapman 45k: Strict MI vs Pure NSR", ch_mi, ch_pure_sr, "unified", p_ch3, p_ch4, p_ch_adap, ch_fa_subs),
                _eval_binary_sweep_row("Chapman 45k: Strict MI vs Clean Ctrls", ch_mi, ch_clean_ctrl, "unified", p_ch3, p_ch4, p_ch_adap, ch_fa_subs),
            ])
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            report["cohorts"]["chapman_45k"] = {"available": False, "error": str(exc)}

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    json_name = _resolve_validation_json_name(checkpoint_path, use_best_sqi)
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_j, json_path)
    report["json_artifact"] = json_name
    return report



def print_clinical_validation_summary(rep: Dict[str, Any]) -> None:
    """Print concise summary of AsyncWatchNet-v4 zero-shot validation + Slab Energy audit."""
    cm = rep.get("capture_mode", "fixed_2.5s")
    print(f"\n[AsyncWatchNet Eval | capture_mode={cm} | ckpt={rep.get('checkpoint_filename', '')}]")
    se = rep.get("slab_energy_audit", {}).get("ptbxl_f10", {})
    if se:
        print("\n--- AsyncWatchNet Slab Activation & Head-0 / Head-4 Energy (PTB-XL F10) ---")
        for k, v in se.items():
            print(f"  {k:22s}: fused={v['fused_pct']:5.1f}% | H0_proj={v['h0_proj_pct']:5.1f}% | H4_proj={v['h4_proj_pct']:5.1f}%")
    print_cohort_validation_summary(rep)
    ladder = rep.get("motion_noise_ladder_ptbxl_f10", {})
    if ladder:
        print("\n--- PTB-XL Fold 10 NSTDB Motion-Noise & Intermittent Burst Ladder (Regime-A) ---")
        for k, v in ladder.items():
            ra = v.get("regime_a_adaptive", {})
            a4 = v.get("always_4l", {})
            print(
                f"  {k:14s}: 4L AUROC={a4.get('acute_h0_auroc', float('nan')):.4f} | "
                f"Reg-A Cov={ra.get('acute_cov_pct', float('nan')):5.1f}% | "
                f"RI Sens={ra.get('rule_in_sens_pct', float('nan')):5.1f}% / Spec={ra.get('rule_in_spec_pct', float('nan')):5.2f}%"
            )
    sweep = rep.get("binary_multi_specificity_sweep", [])
    if sweep:
        print("\n--- Binary Yes/No Multi-Specificity Sweep (Always-4L Sens% | AllCtrl FA% / Norm FA%) ---")
        for r in sweep:
            t4 = r.get("always_4l", {}).get("tiers", {})
            parts = []
            for tk in ("90.0%", "94.1%", "95.9%", "98.0%", "99.0%", "99.9%"):
                tv = t4.get(tk)
                if tv:
                    ac_fa = tv.get("fa_subgroups_pct", {}).get("all_ctrl", float("nan"))
                    parts.append(f"@{tk}={tv['sens_pct']:5.1f}%(CtrlFA={ac_fa:4.1f}%)")
            print(f"  {r['task']:48s} ({r['n_pos']}/{r['n_neg']}): " + " | ".join(parts))



class EvalCommand(Command):
    name = "eval"
    help = "Evaluate a checkpoint on all held-out hospital cohorts (PTB-XL, MIMIC, Georgia, Chapman), simulated smartwatch filters, and mimic-safety checks."
    stage = CommandStage.EVALUATION
    tier = CommandTier.BASIC
    make_target = "eval"
    default_gpu = "H100"
    memory_gb = 32
    timeout_s = 5400
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_clinical_validation.json", "{out_dir}/asyncwatchnet_v4_clinical_validation.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", gpu_hint="H100")
        add_checkpoint_arg(parser)
        parser.add_argument("--mimic-stress-cap", type=int, default=20000, help="Stratified MIMIC F9 cap (0 = all).")
        parser.add_argument("--skip-chapman", action="store_true", help="Skip 45k Chapman-Shaoxing external evaluation.")
        parser.add_argument(
            "--capture-mode",
            choices=("auto", "fixed_2.5s", "best_sqi_2.5s_fb_5s"),
            default="auto",
            help="Window capture mode (default: auto from checkpoint).",
        )

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ...adapters.providers import run_clinical_eval_on_modal
        from ..runtime import resolve_device

        shared_kwargs = {
            "checkpoint_path": args.checkpoint,
            "out_artifacts_dir": args.out_dir,
            "mimic_stress_cap": args.mimic_stress_cap,
            "run_chapman": not args.skip_chapman,
            "capture_mode": args.capture_mode,
        }
        if use_modal:
            report = run_clinical_eval_on_modal(gpu=args.gpu, env_file=args.env_file, **shared_kwargs)
        else:
            report = run_clinical_validation_suite(
                cache_dir=args.cache_dir,
                device=resolve_device(args.device),
                packed_mimic_dir=args.packed_dir,
                **shared_kwargs,
            )
        print_clinical_validation_summary(report)
        print(f"\n[OK] Completed clinical validation in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0

