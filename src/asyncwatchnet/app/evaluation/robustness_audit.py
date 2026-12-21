"""Manuscript revision supplement evaluation suite (territories, electrode misplacement, 60s drift, Table 4 CIs)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, freqz, group_delay, lfilter

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts.chapman import ensure_chapman_45k_dual_3l4l_250hz
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz
from ...adapters.cohorts.mimic.cohort import build_mimic_territory_masks
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels,
    build_ptbxl_territory_masks,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...adapters.cohorts.smartwatches import WATCH_DISPLAY_NAMES, ensure_smartwatch_bode_tfs_cached
from ...core.metrics.statistics import (
    _encode_clusters,
    clopper_pearson_ci95,
    patient_clustered_auroc_ci95,
    patient_clustered_lr_ci95,
    patient_clustered_three_zone_summary,
)
from ...core.models.clinical import (
    infer_ensemble_logits_and_sqi,
    load_clinical_checkpoint,
)
from ...core.signal.beats import BEAT_ANCHOR, BEAT_LEN, extract_base_beats_and_features_gpu
from ...core.signal.dsp import (
    FS,
    apply_inter_lead_physiological_drift,
    derive_bipolar_8lead_chest,
    mix_nstdb_noise,
    slice_sequential_4lead_windows,
    slice_sequential_windows,
)
from ...core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_complex_transfer_function,
    build_linear_phase_lpf_kernel,
    reconstruct_minimum_phase_tf,
)
from ...core.triage.routing import merge_s3_s4_escalation, route_3l_to_4l_regime_a
from ...core.triage.safety import (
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
from .vault import _build_mimic_f9_stress_indices


def build_figure2_dsp_curves(
    watch_tfs: Dict[str, Dict[str, Any]],
    bip8_f10: np.ndarray,
    m_acute_f10: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute exact magnitude, phase, group-delay curves and real acute-STEMI median-beat ST60 distortion traces."""
    n_fft = 2048
    # Log-spaced + dense diagnostic frequency grid from 0.15 Hz to 80 Hz
    f_plot = np.unique(
        np.concatenate([
            np.linspace(0.15, 2.0, 60),
            np.linspace(2.0, 15.0, 50),
            np.linspace(15.0, 80.0, 60),
        ])
    )

    def _sample_tf_curves(f_u: np.ndarray, h_c: np.ndarray) -> Dict[str, List[float]]:
        mag = np.abs(h_c)
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-4))
        phase_rad = np.unwrap(np.angle(h_c))
        phase_deg = np.degrees(phase_rad)
        df = float(f_u[1] - f_u[0])
        gd_sec = -np.gradient(phase_rad, 2.0 * np.pi * df)
        gd_ms = np.clip(gd_sec * 1000.0, -50.0, 600.0)
        return {
            "mag_linear": [round(float(v), 4) for v in np.interp(f_plot, f_u, mag)],
            "mag_db": [round(float(v), 3) for v in np.interp(f_plot, f_u, mag_db)],
            "phase_deg": [round(float(v), 2) for v in np.interp(f_plot, f_u, phase_deg)],
            "group_delay_ms": [round(float(v), 2) for v in np.interp(f_plot, f_u, gd_ms)],
        }

    curves: Dict[str, Any] = {
        "f_hz": [round(float(v), 4) for v in f_plot],
        "watches_causal_min_phase": {},
    }
    for slug, disp in WATCH_DISPLAY_NAMES.items():
        fg = watch_tfs[slug]["f_2048"]
        hv = watch_tfs[slug]["h_2048_paired_bode"]
        f_u, h_min = reconstruct_minimum_phase_tf(fg, hv, n_fft=n_fft)
        c_dict = _sample_tf_curves(f_u, h_min)
        c_dict["display_name"] = disp
        curves["watches_causal_min_phase"][slug] = c_dict

    # 51-tap 42 Hz Linear-Phase FIR (exact zero phase after centered symmetric application)
    fir_k = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).view(-1).cpu().numpy().astype(np.float64)
    _w_fir, h_fir = freqz(fir_k, [1.0], worN=f_plot, fs=float(FS))
    mag_fir = np.abs(h_fir)
    curves["linear_phase_42hz_fir"] = {
        "display_name": "42 Hz 51-Tap Linear-Phase FIR (Zero-Phase Centered)",
        "mag_linear": [round(float(v), 4) for v in mag_fir],
        "mag_db": [round(float(v), 3) for v in 20.0 * np.log10(np.maximum(mag_fir, 1e-4))],
        "phase_deg": [0.0 for _ in f_plot],
        "group_delay_ms": [0.0 for _ in f_plot],
    }

    # Causal 0.5 Hz 2nd-order Butterworth HPF
    b_hp, a_hp = butter(2, 0.5 / (0.5 * float(FS)), btype="high")
    _, h_hp = freqz(b_hp, a_hp, worN=f_plot, fs=float(FS))
    _, gd_hp_samp = group_delay((b_hp, a_hp), w=f_plot, fs=float(FS))
    curves["causal_05hz_butterworth_hpf"] = {
        "display_name": "Causal 0.5 Hz 2nd-Order Butterworth HPF",
        "mag_linear": [round(float(v), 4) for v in np.abs(h_hp)],
        "mag_db": [round(float(v), 3) for v in 20.0 * np.log10(np.maximum(np.abs(h_hp), 1e-4))],
        "phase_deg": [round(float(v), 2) for v in np.degrees(np.unwrap(np.angle(h_hp)))],
        "group_delay_ms": [round(float(v), 2) for v in np.clip(np.nan_to_num(gd_hp_samp, nan=0.0) * (1000.0 / float(FS)), -50.0, 600.0)],
    }

    # Anonymized aggregate acute-STEMI CR2 median beat: Clean vs. 42 Hz Linear-Phase FIR vs. Causal 0.5 Hz HPF
    ac_idx = np.flatnonzero(m_acute_f10)
    if len(ac_idx) > 0:
        x_ac4 = bip8_f10[ac_idx][:, [0, 1, 3, 5], :]  # (n_ac, 4, 2500)
        x_ac4_iir = lfilter(b_hp, a_hp, x_ac4, axis=-1).astype(np.float32)
        # Apply symmetric 42 Hz FIR cleanly
        from scipy.ndimage import convolve1d
        x_ac4_fir = convolve1d(x_ac4, fir_k.astype(np.float32), axis=-1, mode="nearest").astype(np.float32)

        def _extract_v2_cr2_beats(x_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            xb = torch.from_numpy(np.ascontiguousarray(x_in, dtype=np.float32)).to(device)
            hl4 = torch.ones((xb.shape[0],), dtype=torch.float32, device=device)
            b10, _sq, _ = extract_base_beats_and_features_gpu(xb, has_lead4=hl4)
            # Channel 6 = Virtual V2, Channel 8 = Raw CR2
            return b10[:, 6, :].cpu().numpy(), b10[:, 8, :].cpu().numpy()

        v2_cln, _ = _extract_v2_cr2_beats(x_ac4)
        v2_fir, _ = _extract_v2_cr2_beats(x_ac4_fir)
        v2_iir, _ = _extract_v2_cr2_beats(x_ac4_iir)

        # Pick cases with positive anterior ST60 >= +0.10 mV (+1.0 mm) to show clear anterior STE phase droop
        st60_idx = BEAT_ANCHOR + 35  # ~140 ms post Q-onset (~J+60 ms)
        pos_ste = np.mean(v2_cln[:, st60_idx - 2 : st60_idx + 3], axis=1) >= 0.08
        use = pos_ste if int(pos_ste.sum()) >= 3 else np.ones(len(ac_idx), dtype=bool)
        t_ms = ((np.arange(BEAT_LEN) - BEAT_ANCHOR) * (1000.0 / float(FS))).tolist()

        m_cln = np.median(v2_cln[use], axis=0)
        m_fir = np.median(v2_fir[use], axis=0)
        m_iir = np.median(v2_iir[use], axis=0)
        st60_cln_mm = float(np.mean(m_cln[st60_idx - 2 : st60_idx + 3]) * 10.0)
        st60_fir_mm = float(np.mean(m_fir[st60_idx - 2 : st60_idx + 3]) * 10.0)
        st60_iir_mm = float(np.mean(m_iir[st60_idx - 2 : st60_idx + 3]) * 10.0)
        curves["acute_stemi_aggregate_beat_v2"] = {
            "n_anterior_ste_cases_averaged": int(use.sum()),
            "t_ms_rel_qrs_onset": [round(float(v), 1) for v in t_ms],
            "clean_mv": [round(float(v), 4) for v in m_cln],
            "fir_42hz_mv": [round(float(v), 4) for v in m_fir],
            "causal_05hz_hpf_mv": [round(float(v), 4) for v in m_iir],
            "st60_clean_mm": round(st60_cln_mm, 3),
            "st60_fir_42hz_mm": round(st60_fir_mm, 3),
            "st60_causal_05hz_hpf_mm": round(st60_iir_mm, 3),
            "delta_st60_fir_mm": round(st60_fir_mm - st60_cln_mm, 3),
            "delta_st60_causal_05hz_hpf_mm": round(st60_iir_mm - st60_cln_mm, 3),
        }
    return curves


def _evaluate_cohort_with_cis(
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
    cluster_ids: Optional[np.ndarray] = None,
    m_ste: Optional[np.ndarray] = None,
    m_ber: Optional[np.ndarray] = None,
    m_peric: Optional[np.ndarray] = None,
    m_old: Optional[np.ndarray] = None,
    m_norm: Optional[np.ndarray] = None,
    m_cond: Optional[np.ndarray] = None,
    m_rbbb_ste: Optional[np.ndarray] = None,
    pd3: Optional[np.ndarray] = None,
    pd4: Optional[np.ndarray] = None,
    psc4: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Compute complete 3-zone routing & patient-clustered 95% CIs across all operating arms."""
    n = len(p3)
    hl4_true = np.ones(n, dtype=bool)
    tri_3l = apply_clinical_triage(p3, sq3[:, :3], c3, has_lead4=None, p_ste_diff=pd3)
    tri_4l_always = apply_clinical_triage(p4, sq4, c4_always, has_lead4=hl4_true, p_ste_diff=pd4)
    tri_4l_routed = apply_clinical_triage(p4, sq4, c4_routed, has_lead4=hl4_true, p_ste_diff=pd4)

    esc_m = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_policy)
    tri_adap, p_adap, pd_adap, _ = merge_s3_s4_escalation(
        tri_3l, tri_4l_routed, esc_m, p3, p4, pd3=pd3, pd4=pd4
    )

    def _arm_summary(
        p_eff: np.ndarray,
        tri: Dict[str, np.ndarray],
        avg_scans: float,
        subset_m: Optional[np.ndarray] = None,
        pd_eff: Optional[np.ndarray] = None,
        psc_eff: Optional[np.ndarray] = None,
        arm_seed: int = 0,
    ) -> Dict[str, Any]:
        sub = np.ones(n, dtype=bool) if subset_m is None else np.asarray(subset_m, dtype=bool)
        pos = m_ac & sub
        ctrl = m_ctrl & (~m_ac) & sub
        keep = pos | ctrl
        c_keep = None if cluster_ids is None else np.asarray(cluster_ids)[keep]
        c_sub_all = None if cluster_ids is None else np.asarray(cluster_ids)[sub]
        _, n_pat_sub = _encode_clusters(c_sub_all, int(sub.sum()))

        out: Dict[str, Any] = {
            "n_total": int(sub.sum()),
            "n_patients_total": int(n_pat_sub),
            "avg_scans": round(float(avg_scans), 3),
            "acute_h0_auroc": patient_clustered_auroc_ci95(pos[keep].astype(np.int64), p_eff[keep, 0], c_keep, n_boot=n_boot, seed=seed + arm_seed + 1),
            "acute_h1_auroc": patient_clustered_auroc_ci95(pos[keep].astype(np.int64), p_eff[keep, 1], c_keep, n_boot=n_boot, seed=seed + arm_seed + 2),
            "zones": {
                "acute": patient_clustered_three_zone_summary(pos, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 3),
                "all_controls": patient_clustered_three_zone_summary(ctrl, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 4),
            },
            "likelihood_ratios": patient_clustered_lr_ci95(pos, ctrl, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 5),
        }
        if m_norm is not None:
            pn = m_norm & sub
            if int(pn.sum()) > 0:
                out["zones"]["pure_normals"] = patient_clustered_three_zone_summary(pn, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 6)
        if m_ber is not None:
            pb = m_ber & (~m_ac) & sub
            if int(pb.sum()) > 0:
                out["zones"]["ber"] = patient_clustered_three_zone_summary(pb, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 7)
                if m_ste is not None:
                    ps = m_ste & sub
                    if int(ps.sum()) > 0:
                        kb = ps | pb
                        ber_sc = pd_eff[kb] if pd_eff is not None else p_eff[kb, 0]
                        c_kb = None if cluster_ids is None else np.asarray(cluster_ids)[kb]
                        out["ste_vs_ber_auroc"] = patient_clustered_auroc_ci95(ps[kb].astype(np.int64), ber_sc, c_kb, n_boot=n_boot, seed=seed + arm_seed + 8)
        if m_peric is not None:
            pp = m_peric & sub
            if int(pp.sum()) > 0:
                out["zones"]["acute_pericarditis"] = patient_clustered_three_zone_summary(
                    pp, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 9, include_peric_flag=True
                )
                neg_p = m_ctrl & (~m_peric) & sub
                if int(neg_p.sum()) > 0:
                    kp = pp | neg_p
                    c_kp = None if cluster_ids is None else np.asarray(cluster_ids)[kp]
                    out["pericarditis_h5_auroc"] = patient_clustered_auroc_ci95(pp[kp].astype(np.int64), p_eff[kp, 5], c_kp, n_boot=n_boot, seed=seed + arm_seed + 10)
        if m_old is not None:
            po = m_old & (~m_ac) & sub
            if int(po.sum()) > 0:
                out["zones"]["isolated_old_scar"] = patient_clustered_three_zone_summary(po, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 11)
                if psc_eff is not None and int(pos.sum()) > 0:
                    ks = pos | po
                    c_ks = None if cluster_ids is None else np.asarray(cluster_ids)[ks]
                    out["acute_vs_scar_diag_auroc"] = patient_clustered_auroc_ci95(pos[ks].astype(np.int64), psc_eff[ks], c_ks, n_boot=n_boot, seed=seed + arm_seed + 12)
        if m_cond is not None:
            pc = m_cond & sub
            if int(pc.sum()) > 0:
                out["zones"]["conduction_mimics"] = patient_clustered_three_zone_summary(pc, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 13)
        if m_rbbb_ste is not None:
            pr = m_rbbb_ste & sub
            if int(pr.sum()) > 0:
                out["zones"]["concurrent_rbbb_ste"] = patient_clustered_three_zone_summary(pr, tri, cluster_ids, n_boot=n_boot, seed=seed + arm_seed + 14)
        return out

    return {
        "always_3l": _arm_summary(p3, tri_3l, 3.0, pd_eff=pd3, arm_seed=100),
        "always_4l": _arm_summary(p4, tri_4l_always, 4.0, pd_eff=pd4, psc_eff=psc4, arm_seed=200),
        "regime_a_adaptive": _arm_summary(p_adap, tri_adap, 3.0 + float(esc_m.mean()), pd_eff=pd_adap, psc_eff=psc4, arm_seed=300),
        "regime_a_stopped_3l_arm": _arm_summary(p3, tri_3l, 3.0, subset_m=~esc_m, pd_eff=pd3, arm_seed=350),
        "regime_a_escalated_4l_arm": _arm_summary(p4, tri_4l_routed, 4.0, subset_m=esc_m, pd_eff=pd4, psc_eff=psc4, arm_seed=400),
        "escalation_rate_pct": round(100.0 * float(esc_m.mean()), 2),
        "_triage_cache": {
            "tri_3l": tri_3l,
            "tri_4l_always": tri_4l_always,
            "tri_adap": tri_adap,
            "p_adap": p_adap,
        },
    }


def _strip_cache(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _evaluate_territory_breakdown(
    terr_masks: Dict[str, np.ndarray],
    m_ctrl: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    p_adap: np.ndarray,
    tri_3l: Dict[str, np.ndarray],
    tri_4l: Dict[str, np.ndarray],
    tri_adap: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray],
    n_boot: int = 2000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Stratify rule-out coverage, 3-zone outcomes, and AUROC with 95% CIs by anatomical infarct territory."""
    out: Dict[str, Any] = {}
    for idx_t, (tname, tm) in enumerate(terr_masks.items()):
        t_pos = np.asarray(tm, dtype=bool)
        if int(t_pos.sum()) == 0:
            out[tname] = {"n": 0, "n_patients": 0}
            continue
        ctrl = np.asarray(m_ctrl, dtype=bool) & (~t_pos)
        keep = t_pos | ctrl
        c_keep = None if cluster_ids is None else np.asarray(cluster_ids)[keep]
        out[tname] = {
            "always_3l": {
                "h0_auroc": patient_clustered_auroc_ci95(t_pos[keep].astype(np.int64), p3[keep, 0], c_keep, n_boot=n_boot, seed=seed + idx_t * 30 + 1),
                "zones": patient_clustered_three_zone_summary(t_pos, tri_3l, cluster_ids, n_boot=n_boot, seed=seed + idx_t * 30 + 2),
            },
            "always_4l": {
                "h0_auroc": patient_clustered_auroc_ci95(t_pos[keep].astype(np.int64), p4[keep, 0], c_keep, n_boot=n_boot, seed=seed + idx_t * 30 + 3),
                "zones": patient_clustered_three_zone_summary(t_pos, tri_4l, cluster_ids, n_boot=n_boot, seed=seed + idx_t * 30 + 4),
            },
            "regime_a_adaptive": {
                "h0_auroc": patient_clustered_auroc_ci95(t_pos[keep].astype(np.int64), p_adap[keep, 0], c_keep, n_boot=n_boot, seed=seed + idx_t * 30 + 5),
                "zones": patient_clustered_three_zone_summary(t_pos, tri_adap, cluster_ids, n_boot=n_boot, seed=seed + idx_t * 30 + 6),
            },
        }
    return out


def build_table4_wearable_exact_cis() -> Dict[str, Any]:
    """Compute exact Clopper-Pearson 95% CIs for legacy v4.2 Table 4 open-access wearable counts.

    NOTE (retrospective audit, Dec 2026): These tuples reflect historical v4.2 snapshot counts tested by
    `test_v4_manuscript_supplement.py`; forward v4.3+ complete wearable & polarity-guard accounting (including
    `-CR2`, `CL2` hand-swap, and full `wECGdb`/`SJLIFE` subgroup sums) is emitted by
    `v4_remediation.build_complete_wearable_and_polarity_table()`.
    """
    specs = {
        "sjlife_watchmyheart_rolling_sqi_pass": (427, 427),
        "sjlife_live_apple_s7_fa": (4, 243),      # 1.6%
        "sjlife_clinical_12l_fa": (3, 243),       # 1.2%
        "sjlife_3zone_concordance": (213, 243),   # 87.7%
        "wecgdb_clin_n92_stemi_cov": (20, 21),    # 95.2%
        "wecgdb_clin_n92_stemi_ri": (4, 21),      # 19.0%
        "wecgdb_clin_n92_healthy_tplus_spec": (51, 51),
        "wecgdb_clin_n92_ctrl_tplus_spec": (62, 63),
        "wecgdb_clin_n92_rbbb_fa": (0, 8),
        "wecgdb_clin_n92_myocarditis_safe": (0, 4),
        "wecgdb_wearable_n64_stemi_cov": (8, 9),  # 88.9%
        "wecgdb_wearable_n64_stemi_ri": (2, 9),   # 22.2%
        "wecgdb_wearable_n64_healthy_tplus_spec": (44, 44),
        "wecgdb_wearable_n64_ctrl_tplus_spec": (47, 49),
        "wecgdb_wearable_n64_rbbb_fa": (0, 6),
        "wecgdb_wearable_n64_myocarditis_safe": (0, 4),
        "polarity_guard_wecgdb_lead_i_recall": (63, 64),
        "polarity_guard_wecgdb_false_warn": (0, 64),
        "polarity_guard_sjlife_lead_i_recall": (229, 243),
        "polarity_guard_sjlife_live_false_warn": (1, 241),
    }
    return {
        k: {
            "count": int(num),
            "n": int(den),
            "pct": round(100.0 * num / float(den), 2),
            "ci95_exact_binomial": list(clopper_pearson_ci95(num, den)),
        }
        for k, (num, den) in specs.items()
    }


def _evaluate_mimic_multiminute_drift(
    meta_9: pd.DataFrame,
    v9_rows: np.ndarray,
    x5_f9: Any,
    xl_f9: Any,
    subj_9: np.ndarray,
    m9_ac: np.ndarray,
    m9_ctrl: np.ndarray,
    m9_norm: np.ndarray,
    infer_4ch: Any,
    s2_probs: Any,
    comb3: Optional[Dict[str, Any]],
    comb4: Optional[Dict[str, Any]],
    c3: Dict[str, Any],
    c4_always: Dict[str, Any],
    c4_routed: Dict[str, Any],
    routing_policy: Dict[str, Any],
    n_boot: int,
) -> Optional[Dict[str, Any]]:
    """Evaluate real human multi-minute asynchronous drift on concordant MIMIC Fold 9 pairs (1-60 min apart)."""
    print("[supplement 4a/5] Real Human Multi-Minute Asynchronous Drift (MIMIC Fold 9 pairs 1-60 min apart)...", flush=True)
    n_m9 = len(v9_rows)
    dt_min = meta_9["days_since_prev"].values.astype(np.float64) * 1440.0
    same_subj_prev = np.zeros(n_m9, dtype=bool)
    same_subj_prev[1:] = subj_9[1:] == subj_9[:-1]
    if "prev_study_id" in meta_9.columns and "study_id" in meta_9.columns:
        st_ids = meta_9["study_id"].values
        pr_ids = meta_9["prev_study_id"].values
        same_subj_prev[1:] &= pr_ids[1:] == st_ids[:-1]
    in_win_60 = same_subj_prev & np.isfinite(dt_min) & (dt_min >= 1.0) & (dt_min <= 60.0)
    pair_curr = np.flatnonzero(in_win_60)
    pair_prev = pair_curr - 1
    both_ac = m9_ac[pair_prev] & m9_ac[pair_curr]
    both_ctrl = m9_ctrl[pair_prev] & m9_ctrl[pair_curr]
    conc_keep = both_ac | both_ctrl
    p_t0 = pair_prev[conc_keep]
    p_t1 = pair_curr[conc_keep]
    p_dt = dt_min[p_t1]
    p_is_ac = both_ac[conc_keep]
    p_is_ctrl = both_ctrl[conc_keep]
    p_is_norm = m9_norm[p_t0] & m9_norm[p_t1]
    p_subj = subj_9[p_t1]

    delta_hr_stats: Dict[str, Any] = {}
    if "rr_interval" in meta_9.columns:
        rr0 = pd.to_numeric(meta_9["rr_interval"].iloc[p_t0], errors="coerce").values.astype(np.float64)
        rr1 = pd.to_numeric(meta_9["rr_interval"].iloc[p_t1], errors="coerce").values.astype(np.float64)
        ok_rr = np.isfinite(rr0) & np.isfinite(rr1) & (rr0 > 200.0) & (rr0 < 2500.0) & (rr1 > 200.0) & (rr1 < 2500.0)
        if int(ok_rr.sum()) > 0:
            hr0 = 60000.0 / rr0[ok_rr]
            hr1 = 60000.0 / rr1[ok_rr]
            dhr = np.abs(hr1 - hr0)
            delta_hr_stats = {
                "n_pairs_with_rr": int(ok_rr.sum()),
                "abs_delta_hr_bpm_median": round(float(np.median(dhr)), 2),
                "abs_delta_hr_bpm_iqr": [round(float(np.quantile(dhr, 0.25)), 2), round(float(np.quantile(dhr, 0.75)), 2)],
                "abs_delta_hr_bpm_p90": round(float(np.quantile(dhr, 0.90)), 2),
            }

    n_pairs = len(p_t0)
    if n_pairs < 20 or int(p_is_ac.sum()) < 5 or int(p_is_ctrl.sum()) < 10:
        return None

    raw_t0 = v9_rows[p_t0]
    raw_t1 = v9_rows[p_t1]

    def _infer_cross_visit_pairs(mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lg3_o: Optional[np.ndarray] = None
        sq3_o = np.empty((n_pairs, 4), dtype=np.float32)
        lg4_o: Optional[np.ndarray] = None
        sq4_o = np.empty((n_pairs, 4), dtype=np.float32)
        for st_i in range(0, n_pairs, 2048):
            ed_i = min(st_i + 2048, n_pairs)
            r0, r1 = raw_t0[st_i:ed_i], raw_t1[st_i:ed_i]
            x8_0 = np.concatenate([np.asarray(x5_f9[r0], dtype=np.float32), np.asarray(xl_f9[r0], dtype=np.float32)], axis=1)
            b4_0 = derive_bipolar_8lead_chest(x8_0)[:, [0, 1, 3, 5], :]
            if mode == "same_visit_t0":
                x4_mix = b4_0
            else:
                x8_1 = np.concatenate([np.asarray(x5_f9[r1], dtype=np.float32), np.asarray(xl_f9[r1], dtype=np.float32)], axis=1)
                b4_1 = derive_bipolar_8lead_chest(x8_1)[:, [0, 1, 3, 5], :]
                if mode == "limb_t0_chest_t1":
                    x4_mix = np.stack([b4_0[:, 0, :], b4_0[:, 1, :], b4_1[:, 2, :], b4_1[:, 3, :]], axis=1)
                else:
                    x4_mix = np.stack([b4_0[:, 0, :], b4_1[:, 1, :], b4_1[:, 2, :], b4_1[:, 3, :]], axis=1)
            lg3_b, sq3_b, lg4_b, sq4_b = infer_4ch(x4_mix)
            if lg3_o is None or lg4_o is None:
                n_h = int(lg3_b.shape[1])
                lg3_o = np.empty((n_pairs, n_h), dtype=np.float32)
                lg4_o = np.empty((n_pairs, n_h), dtype=np.float32)
            lg3_o[st_i:ed_i], sq3_o[st_i:ed_i] = lg3_b, sq3_b
            lg4_o[st_i:ed_i], sq4_o[st_i:ed_i] = lg4_b, sq4_b
        return lg3_o, sq3_o, lg4_o, sq4_o

    real_drift_out: Dict[str, Any] = {
        "n_concordant_pairs_1_to_60min": int(n_pairs),
        "n_unique_patients": len(np.unique(p_subj)),
        "n_acute_pairs": int(p_is_ac.sum()),
        "n_control_pairs": int(p_is_ctrl.sum()),
        "n_pure_normal_pairs": int(p_is_norm.sum()),
        "dt_minutes_median": round(float(np.median(p_dt)), 2),
        "dt_minutes_iqr": [round(float(np.quantile(p_dt, 0.25)), 2), round(float(np.quantile(p_dt, 0.75)), 2)],
        "delta_hr_stats": delta_hr_stats,
        "arms": {},
    }
    for a_i, (m_key, m_lbl) in enumerate((
        ("same_visit_t0", "Same-Timestamp 10 s Reference (All 4 Leads at t0)"),
        ("limb_t0_chest_t1", "Cross-Visit Async (Leads I, III at t0; CR2, CR4 at t1 = 1-60 min later)"),
        ("lead1_t0_rest_t1", "Cross-Visit Async (Lead I at t0; III, CR2, CR4 at t1 = 1-60 min later)"),
    )):
        lg3_p, sq3_p, lg4_p, sq4_p = _infer_cross_visit_pairs(m_key)
        pd3_p, pd4_p, _ = s2_probs(lg3_p, lg4_p)
        r_p = _evaluate_cohort_with_cis(
            apply_logit_combiner(lg3_p, comb3), sq3_p, c3,
            apply_logit_combiner(lg4_p, comb4), sq4_p, c4_always, c4_routed, routing_policy,
            m_ac=p_is_ac, m_ctrl=p_is_ctrl, cluster_ids=p_subj, m_norm=p_is_norm,
            pd3=pd3_p, pd4=pd4_p, n_boot=n_boot, seed=4600 + a_i * 50,
        )
        real_drift_out["arms"][m_key] = {
            "label": m_lbl,
            "regime_a_adaptive": r_p["regime_a_adaptive"],
            "always_4l": r_p["always_4l"],
        }
    return real_drift_out


def _infer_3l_4l_pair(
    models: List[torch.nn.Module],
    x3_10s: np.ndarray,
    x4_10s: np.ndarray,
    *,
    device: torch.device,
    use_best_sqi: bool,
    fb_cfg: BestSQIFallbackConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 3-lead and 4-lead inference under the resolved capture mode (`best_sqi_2.5s_fb_5s` or `fixed_2.5s`)."""
    if use_best_sqi:
        lg3, sq3, _ = infer_best_sqi_fb_5s(models, x3_10s, device=device, config=fb_cfg, batch_size=512)
        lg4, sq4, _ = infer_best_sqi_fb_5s(models, x4_10s, device=device, config=fb_cfg, batch_size=512)
        return lg3, sq3, lg4, sq4
    lg3, sq3 = infer_ensemble_logits_and_sqi(models, slice_sequential_windows(x3_10s), device=device, batch_size=512)
    lg4, sq4 = infer_ensemble_logits_and_sqi(models, slice_sequential_4lead_windows(x4_10s), device=device, batch_size=512)
    return lg3, sq3, lg4, sq4


def run_manuscript_supplement_suite(
    cache_dir: str,
    checkpoint_path: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    n_boot: int = 2000,
    mimic_misplacement_cap: int = 20000,
    run_chapman: bool = True,
) -> Dict[str, Any]:
    """Run complete zero-shot manuscript revision supplement audit on a frozen `AsyncWatchNet` checkpoint."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")

    models, c4_always, c4_routed, c3, routing_policy, raw_ck, v4_sha = load_clinical_checkpoint(checkpoint_path, device)
    resolved_capture = str(raw_ck.get("capture_mode", "best_sqi_2.5s_fb_5s"))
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

    def _infer_3l_4l_from_4ch10s(x4_10s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return _infer_3l_4l_pair(
            models, x4_10s[:, :3, :], x4_10s, device=device, use_best_sqi=use_best_sqi, fb_cfg=fb_cfg
        )

    def _infer_3l_4l_from_bip8(bip8_10s: np.ndarray, ch3_idx: int = 3, ch4_idx: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return _infer_3l_4l_from_4ch10s(bip8_10s[:, [0, 1, ch3_idx, ch4_idx], :])

    nstdb = ensure_nstdb_250hz(cache_dir)
    watch_tfs = ensure_smartwatch_bode_tfs_cached(cache_dir)

    report: Dict[str, Any] = {
        "suite": "AsyncWatchNet Manuscript Revision Supplement (Full 136k Vault, 95% CIs, Territory, Misplacement, 60s Drift, DSP Curves)",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": v4_sha,
        "capture_mode": resolved_capture,
        "n_bootstrap": int(n_boot),
        "cohorts_full_3zone_ci95": {},
        "mimic_f9_phenotyping_governance": {},
        "territory_breakdown": {},
        "electrode_misplacement_matrix": {},
        "physiological_drift_stress": {},
        "causal_bode_and_motion_ci95_ptbxl_f10": {},
        "figure2_dsp_curves": {},
        "table4_wearable_exact_cis": build_table4_wearable_exact_cis(),
    }

    # -------------------------------------------------------------------------
    # 1. PTB-XL Fold 10 (N = 2,198; 1,904 Unique Patients) + Territory + Misplacement + Synth Drift + Bode/Noise CIs + Fig 2
    # -------------------------------------------------------------------------
    print("[supplement 1/5] PTB-XL Fold 10: Full 3-zone CIs, Territory, Misplacement, 60s Drift, Bode/Noise CIs, & Fig 2 DSP...", flush=True)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].iloc[idx_f10].copy().reset_index(drop=True)
    x8_f10 = np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_lat3[idx_f10].astype(np.float32)], axis=1)
    bip8_f10 = derive_bipolar_8lead_chest(x8_f10)
    Y_f10, M_f10 = build_ptbxl_6head_labels(df_f10)
    pat_f10 = df_f10["patient_id"].values

    f10_ctrl = (Y_f10[:, 0] == 0) & (Y_f10[:, 1] == 0) & (Y_f10[:, 2] == 0) & (M_f10[:, 1] == 1)
    f10_ac = df_f10["is_acute"].values == 1
    f10_mi = df_f10["is_mi"].values == 1
    f10_old = f10_mi & (~f10_ac) & (Y_f10[:, 1] == 0)
    f10_ber = (Y_f10[:, 4] == 1.0) & f10_ctrl
    f10_peric = (Y_f10[:, 5] == 1.0) & f10_ctrl
    f10_cond = (Y_f10[:, 3] == 1.0) & f10_ctrl
    f10_norm = (
        np.array(
            [float((ast.literal_eval(s) if isinstance(s, str) else dict(s)).get("NORM", 0.0)) >= 50.0 for s in df_f10["scp_codes"].values],
            dtype=bool,
        )
        & f10_ctrl
        & (Y_f10[:, 3] == 0)
    )

    lg_f10_3, sq_f10_3, lg_f10_4, sq_f10_4 = _infer_3l_4l_from_bip8(bip8_f10, 3, 5)
    p_f10_3 = apply_logit_combiner(lg_f10_3, comb3)
    p_f10_4 = apply_logit_combiner(lg_f10_4, comb4)
    pd_f10_3, pd_f10_4, psc_f10_4 = _s2_probs(lg_f10_3, lg_f10_4)

    res_f10 = _evaluate_cohort_with_cis(
        p_f10_3, sq_f10_3, c3, p_f10_4, sq_f10_4, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10,
        m_ste=(Y_f10[:, 0] == 1.0), m_ber=f10_ber, m_peric=f10_peric,
        m_old=f10_old, m_norm=f10_norm, m_cond=f10_cond,
        pd3=pd_f10_3, pd4=pd_f10_4, psc4=psc_f10_4, n_boot=n_boot, seed=1001,
    )
    tc_f10 = res_f10["_triage_cache"]
    report["cohorts_full_3zone_ci95"]["ptbxl_f10"] = _strip_cache(res_f10)

    # PTB-XL Territory Breakdown
    ptb_terr_masks, ptb_scp_counts = build_ptbxl_territory_masks(df_f10, f10_ac)
    report["territory_breakdown"]["ptbxl_f10"] = {
        "acute_scp_code_counts": ptb_scp_counts,
        "territories": _evaluate_territory_breakdown(
            ptb_terr_masks, f10_ctrl, p_f10_3, p_f10_4, tc_f10["p_adap"],
            tc_f10["tri_3l"], tc_f10["tri_4l_always"], tc_f10["tri_adap"],
            cluster_ids=pat_f10, n_boot=n_boot, seed=1200,
        ),
    }

    # PTB-XL Electrode-Misplacement Perturbation Matrix
    misplace_configs: List[Tuple[str, str, int, int]] = [
        ("canonical_CR2_CR4", "Canonical (CR2, CR4)", 3, 5),
        ("medial_CR1_CR4", "Site 3 Medial -1 Space (CR1, CR4)", 2, 5),
        ("lateral_CR3_CR4", "Site 3 Lateral +1 Space (CR3, CR4)", 4, 5),
        ("medial_CR2_CR3", "Site 4 Medial -1 Space (CR2, CR3)", 3, 4),
        ("lateral_CR2_CR5", "Site 4 Lateral +1 Space (CR2, CR5)", 3, 6),
        ("wecgdb_CR3_CR5", "Dual Lateral Shift — wECGdb Geometry (CR3, CR5)", 4, 6),
        ("extreme_CR1_CR6", "Extreme Dual-Site Offset (CR1, CR6)", 2, 7),
    ]
    ptb_misp: Dict[str, Any] = {}
    for m_idx, (m_key, m_label, c3_i, c4_i) in enumerate(misplace_configs):
        if m_key == "canonical_CR2_CR4":
            r_m = res_f10
        else:
            lg3_m, sq3_m, lg4_m, sq4_m = _infer_3l_4l_from_bip8(bip8_f10, c3_i, c4_i)
            pd3_m, pd4_m, _ = _s2_probs(lg3_m, lg4_m)
            r_m = _evaluate_cohort_with_cis(
                apply_logit_combiner(lg3_m, comb3), sq3_m, c3,
                apply_logit_combiner(lg4_m, comb4), sq4_m, c4_always, c4_routed, routing_policy,
                m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, m_norm=f10_norm,
                pd3=pd3_m, pd4=pd4_m, n_boot=n_boot, seed=1500 + m_idx * 50,
            )
        ptb_misp[m_key] = {
            "label": m_label,
            "regime_a_adaptive": r_m["regime_a_adaptive"],
            "always_4l": r_m["always_4l"],
        }
    report["electrode_misplacement_matrix"]["ptbxl_f10"] = ptb_misp

    # PTB-XL Synthetic 60-Second Inter-Lead Physiological Drift Stress Test
    x4_f10_canon = bip8_f10[:, [0, 1, 3, 5], :]
    synth_drift_res: Dict[str, Any] = {
        "clean_reference": {
            "label": "Clean Simultaneous-Slice Reference (10 s)",
            "regime_a_adaptive": res_f10["regime_a_adaptive"],
            "always_4l": res_f10["always_4l"],
        }
    }
    for d_key, d_lbl, rr_m, resp_m, gain_m, bw_m, d_seed in (
        ("mild_60s_drift", "Mild 60 s Drift (±6% RR, ±15% Resp, ±10% Gain, 0.06 mV Wander)", 0.06, 0.15, 0.10, 0.06, 202601),
        ("severe_60s_drift", "Severe 60 s Drift (±12% RR, ±25% Resp, ±18% Gain, 0.12 mV Wander)", 0.12, 0.25, 0.18, 0.12, 202602),
    ):
        x4_dr = apply_inter_lead_physiological_drift(
            x4_f10_canon, rr_stretch_max=rr_m, resp_amp_mod_max=resp_m,
            gain_jitter_max=gain_m, wander_mv_max=bw_m, seed=d_seed,
        )
        lg3_d, sq3_d, lg4_d, sq4_d = _infer_3l_4l_from_4ch10s(x4_dr)
        pd3_d, pd4_d, _ = _s2_probs(lg3_d, lg4_d)
        r_d = _evaluate_cohort_with_cis(
            apply_logit_combiner(lg3_d, comb3), sq3_d, c3,
            apply_logit_combiner(lg4_d, comb4), sq4_d, c4_always, c4_routed, routing_policy,
            m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, m_norm=f10_norm,
            pd3=pd3_d, pd4=pd4_d, n_boot=n_boot, seed=d_seed,
        )
        synth_drift_res[d_key] = {
            "label": d_lbl,
            "regime_a_adaptive": r_d["regime_a_adaptive"],
            "always_4l": r_d["always_4l"],
        }
    report["physiological_drift_stress"]["ptbxl_f10_synthetic_60s"] = synth_drift_res

    # Table 3: Causal Minimum-Phase 4-Watch Bode & NSTDB Motion Ladder with 95% CIs
    bode_ci: Dict[str, Any] = {
        "clean_reference": {
            "label": "Clean Reference",
            "regime_a_adaptive": res_f10["regime_a_adaptive"],
            "always_4l": res_f10["always_4l"],
        }
    }
    b_hp, a_hp = butter(2, 0.5 / (0.5 * FS), btype="high")
    bip8_iir = lfilter(b_hp, a_hp, bip8_f10, axis=-1).astype(np.float32)
    lg3_i, sq3_i, lg4_i, sq4_i = _infer_3l_4l_from_bip8(bip8_iir, 3, 5)
    pd3_i, pd4_i, _ = _s2_probs(lg3_i, lg4_i)
    r_iir = _evaluate_cohort_with_cis(
        apply_logit_combiner(lg3_i, comb3), sq3_i, c3,
        apply_logit_combiner(lg4_i, comb4), sq4_i, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, pd3=pd3_i, pd4=pd4_i, n_boot=n_boot, seed=2100,
    )
    bode_ci["causal_05hz_butterworth_iir"] = {
        "label": "Causal 0.5 Hz Butterworth HPF",
        "regime_a_adaptive": r_iir["regime_a_adaptive"],
        "always_4l": r_iir["always_4l"],
    }

    for w_i, (slug, disp) in enumerate(WATCH_DISPLAY_NAMES.items()):
        fg = watch_tfs[slug]["f_2048"]
        hv = watch_tfs[slug]["h_2048_paired_bode"]
        f_u, h_min_phase = reconstruct_minimum_phase_tf(fg, hv, n_fft=2048)
        bip8_w = apply_complex_transfer_function(bip8_f10, f_u, h_min_phase)
        lg3_w, sq3_w, lg4_w, sq4_w = _infer_3l_4l_from_bip8(bip8_w, 3, 5)
        pd3_w, pd4_w, _ = _s2_probs(lg3_w, lg4_w)
        r_w = _evaluate_cohort_with_cis(
            apply_logit_combiner(lg3_w, comb3), sq3_w, c3,
            apply_logit_combiner(lg4_w, comb4), sq4_w, c4_always, c4_routed, routing_policy,
            m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, pd3=pd3_w, pd4=pd4_w, n_boot=n_boot, seed=2200 + w_i * 50,
        )
        bode_ci[slug] = {
            "label": disp,
            "regime_a_adaptive": r_w["regime_a_adaptive"],
            "always_4l": r_w["always_4l"],
        }

    rng_n = np.random.default_rng(40401)
    # Match exact v4_eval RNG draw sequence (`clean` consumes 0 draws, then 12, 6, 0 dB)
    for n_i, (snr_label, snr_val) in enumerate((("snr_12db", 12.0), ("snr_6db", 6.0), ("snr_0db", 0.0))):
        xn3_10 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3], :], snr_val, rng_n, nstdb)
        xn4_10 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3, 5], :], snr_val, rng_n, nstdb)
        lg3_n, sq3_n, lg4_n, sq4_n = _infer_3l_4l_pair(
            models, xn3_10, xn4_10, device=device, use_best_sqi=use_best_sqi, fb_cfg=fb_cfg
        )
        pd3_n, pd4_n, _ = _s2_probs(lg3_n, lg4_n)
        r_n = _evaluate_cohort_with_cis(
            apply_logit_combiner(lg3_n, comb3), sq3_n, c3,
            apply_logit_combiner(lg4_n, comb4), sq4_n, c4_always, c4_routed, routing_policy,
            m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, pd3=pd3_n, pd4=pd4_n, n_boot=n_boot, seed=2500 + n_i * 50,
        )
        bode_ci[snr_label] = {
            "label": f"Continuous NSTDB Motion ({snr_val:+.0f} dB)",
            "regime_a_adaptive": r_n["regime_a_adaptive"],
            "always_4l": r_n["always_4l"],
        }

    xb4_10 = _inject_intermittent_motion_burst(bip8_f10[:, [0, 1, 3, 5], :], nstdb, burst_len=750, snr_db=0.0, seed=40499)
    lg3_b, sq3_b, lg4_b, sq4_b = _infer_3l_4l_from_4ch10s(xb4_10)
    pd3_b, pd4_b, _ = _s2_probs(lg3_b, lg4_b)
    r_b = _evaluate_cohort_with_cis(
        apply_logit_combiner(lg3_b, comb3), sq3_b, c3,
        apply_logit_combiner(lg4_b, comb4), sq4_b, c4_always, c4_routed, routing_policy,
        m_ac=f10_ac, m_ctrl=f10_ctrl, cluster_ids=pat_f10, pd3=pd3_b, pd4=pd4_b, n_boot=n_boot, seed=2700,
    )
    bode_ci["burst_0dB_3s"] = {
        "label": "Intermittent 0 dB Motion Burst (3.0 s)",
        "regime_a_adaptive": r_b["regime_a_adaptive"],
        "always_4l": r_b["always_4l"],
    }
    report["causal_bode_and_motion_ci95_ptbxl_f10"] = bode_ci
    report["figure2_dsp_curves"] = build_figure2_dsp_curves(watch_tfs, bip8_f10, f10_ac, device=device)

    # -------------------------------------------------------------------------
    # 2. US Georgia G12EC (N = 10,292; External Emory Hospital)
    # -------------------------------------------------------------------------
    print("[supplement 2/5] US Georgia G12EC (10,292): Full 3-zone routing & 95% CIs...", flush=True)
    ga8_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
    bip8_ga = derive_bipolar_8lead_chest(ga8_data["X8_full"].astype(np.float32))
    lg_ga3, sq_ga3, lg_ga4, sq_ga4 = _infer_3l_4l_from_bip8(bip8_ga, 3, 5)
    p_ga3 = apply_logit_combiner(lg_ga3, comb3)
    p_ga4 = apply_logit_combiner(lg_ga4, comb4)
    pd_ga3, pd_ga4, _ = _s2_probs(lg_ga3, lg_ga4)
    dx_g = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga8_data["dx_full"]]

    def _gm(cs: set[str]) -> np.ndarray:
        return np.array([bool(s & cs) for s in dx_g], dtype=bool)
    g_mi = _gm({"164865005", "413444003"})
    g_terr = _gm({"426434006", "425419005", "425623009"})
    g_ste = _gm({"164931005"})
    g_qab = _gm({"164917005"})
    g_ere = _gm({"428417006"})
    g_nsr = _gm({"426783006"})
    g_mim = _gm({"164909002", "59118001", "164873001", "251146004"})
    g_ctrl = ~(g_mi | g_terr | g_ste | g_qab | _gm({"429622005", "164930006", "164934002", "428750005", "59931005"}))
    g_ste_clean = g_ste & (~g_ere)
    g_norm_clean = g_nsr & g_ctrl & (~g_mim) & (~g_ere)

    res_ga_ste = _evaluate_cohort_with_cis(
        p_ga3, sq_ga3, c3, p_ga4, sq_ga4, c4_always, c4_routed, routing_policy,
        m_ac=g_ste_clean, m_ctrl=g_ctrl, cluster_ids=None,
        m_ste=g_ste_clean, m_ber=g_ere & (~g_ste) & g_ctrl, m_norm=g_norm_clean, m_cond=g_mim & g_ctrl,
        pd3=pd_ga3, pd4=pd_ga4, n_boot=n_boot, seed=3001,
    )
    res_ga_terr = _evaluate_cohort_with_cis(
        p_ga3, sq_ga3, c3, p_ga4, sq_ga4, c4_always, c4_routed, routing_policy,
        m_ac=g_terr & (~g_ste), m_ctrl=g_ctrl, cluster_ids=None,
        m_norm=g_norm_clean, m_cond=g_mim & g_ctrl,
        pd3=pd_ga3, pd4=pd_ga4, n_boot=n_boot, seed=3101,
    )
    report["cohorts_full_3zone_ci95"]["georgia_10k_ste"] = _strip_cache(res_ga_ste)
    report["cohorts_full_3zone_ci95"]["georgia_10k_terr_isch"] = _strip_cache(res_ga_terr)

    # -------------------------------------------------------------------------
    # 3. FULL UNSAMPLED MIMIC-IV-ECG Fold 9 (ALL 78,607 ECGs; 16,111 Patients)
    # -------------------------------------------------------------------------
    has_mimic_f9 = os.path.exists(os.path.join(mimic_dir, "fold_9.npy")) and os.path.exists(
        os.path.join(mimic_dir, "fold_9_lat3.npy")
    )
    if has_mimic_f9:
        print("[supplement 3/5] MIMIC-IV-ECG Fold 9 FULL (ALL 78,607 ECGs, ZERO subsampling): 3-Zone CIs & Territory...", flush=True)
        x5_f9, meta_f9m = load_mimic_fold(mimic_dir, fold=9, mmap_mode="r")
        xl_f9 = load_mimic_fold_lat3(mimic_dir, fold=9, mmap_mode="r")
        v9_rows = np.flatnonzero(meta_f9m["decode_ok"].astype(bool).values & meta_f9m["is_full_10s"].astype(bool).values)
        meta_9_raw = meta_f9m.iloc[v9_rows].reset_index(drop=True)
        Y9_6_raw, _m9_6_raw, aux9_raw = build_mimic_6head_labels_deterministic(meta_9_raw)
        n_m9_raw = len(v9_rows)
        keep_u9 = aux9_raw["usable_mask"]
        n_m9_excl = int((~keep_u9).sum())
        v9_rows = v9_rows[keep_u9]
        meta_9 = meta_9_raw.iloc[np.flatnonzero(keep_u9)].reset_index(drop=True)
        Y9_6 = Y9_6_raw[keep_u9]
        aux9 = {k: v[keep_u9] for k, v in aux9_raw.items()}
        subj_9 = meta_9["subject_id"].values

        n_m9 = len(v9_rows)
        n_h_m9 = int(getattr(models[0], "n_heads", 6)) if models else 6
        lg_m9_3 = np.empty((n_m9, n_h_m9), dtype=np.float32)
        sq_m9_3 = np.empty((n_m9, 4), dtype=np.float32)
        lg_m9_4 = np.empty((n_m9, n_h_m9), dtype=np.float32)
        sq_m9_4 = np.empty((n_m9, 4), dtype=np.float32)
        for st_i in range(0, n_m9, 4096):
            ed_i = min(st_i + 4096, n_m9)
            r_sl = v9_rows[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f9[r_sl], dtype=np.float32), np.asarray(xl_f9[r_sl], dtype=np.float32)], axis=1)
            bip8_b = derive_bipolar_8lead_chest(x8_b)
            lg3_b, sq3_b, lg4_b, sq4_b = _infer_3l_4l_from_bip8(bip8_b, 3, 5)
            lg_m9_3[st_i:ed_i], sq_m9_3[st_i:ed_i] = lg3_b, sq3_b
            lg_m9_4[st_i:ed_i], sq_m9_4[st_i:ed_i] = lg4_b, sq4_b

        p_m9_3 = apply_logit_combiner(lg_m9_3, comb3)
        p_m9_4 = apply_logit_combiner(lg_m9_4, comb4)
        pd_m9_3, pd_m9_4, psc_m9_4 = _s2_probs(lg_m9_3, lg_m9_4)

        m9_ctrl = aux9["is_control"]
        m9_ac = aux9["is_definite_acute_mi"]
        m9_ste = Y9_6[:, 0] == 1.0
        m9_old = (Y9_6[:, 2] == 1.0) & (Y9_6[:, 0] == 0.0) & (Y9_6[:, 1] == 0.0)
        m9_ber = (Y9_6[:, 4] == 1.0) & m9_ctrl
        m9_peric = (Y9_6[:, 5] == 1.0) & m9_ctrl
        m9_cond = (Y9_6[:, 3] == 1.0) & m9_ctrl
        m9_norm = aux9["is_pure_normal"]
        txt9 = meta_9["report_text"].fillna("").astype(str).str.lower()
        m9_rbbb_ste = m9_ste & aux9["has_rbbb"]

        report["mimic_f9_phenotyping_governance"] = {
            "label_source": "Exhaustively verified deterministic parser (3,723/3,723 atomic statements, 0 unknown) on per-waveform PhysioNet MIMIC-IV-ECG v1.0 machine_measurements.csv (report_0..report_17); ZERO admission-level ICD-10 codes used.",
            "n_total_valid_10s_ecgs_raw": int(n_m9_raw),
            "n_quality_excluded_ecgs": int(n_m9_excl),
            "n_total_valid_10s_ecgs": int(n_m9),
            "n_unique_patients": len(np.unique(subj_9)),
            "nonempty_report_text_pct": round(100.0 * float((txt9.str.len() > 0).mean()), 2),
            "acute_mi_stemi_n": int(m9_ac.sum()),
            "acute_mi_stemi_patients": len(np.unique(subj_9[m9_ac])),
            "acute_mi_stemi_prevalence_pct": round(100.0 * float(m9_ac.mean()), 3),
            "primary_ste_head0_n": int(m9_ste.sum()),
            "all_non_ischemic_controls_n": int(m9_ctrl.sum()),
            "pure_normals_n": int(m9_norm.sum()),
            "ber_n": int(m9_ber.sum()),
            "acute_pericarditis_n": int(m9_peric.sum()),
            "isolated_old_scar_n": int(m9_old.sum()),
            "conduction_mimics_n": int(m9_cond.sum()),
            "concurrent_rbbb_ste_n": int(m9_rbbb_ste.sum()),
        }

        res_m9 = _evaluate_cohort_with_cis(
            p_m9_3, sq_m9_3, c3, p_m9_4, sq_m9_4, c4_always, c4_routed, routing_policy,
            m_ac=m9_ac, m_ctrl=m9_ctrl, cluster_ids=subj_9,
            m_ste=m9_ste, m_ber=m9_ber, m_peric=m9_peric,
            m_old=m9_old, m_norm=m9_norm, m_cond=m9_cond, m_rbbb_ste=m9_rbbb_ste,
            pd3=pd_m9_3, pd4=pd_m9_4, psc4=psc_m9_4, n_boot=n_boot, seed=4001,
        )
        tc_m9 = res_m9["_triage_cache"]
        report["cohorts_full_3zone_ci95"]["mimic_f9_full_78k"] = _strip_cache(res_m9)

        # MIMIC Fold 9 Anatomical Territory Breakdown (Full 78,607 ECGs!)
        m9_terr_masks = build_mimic_territory_masks(meta_9["report_text"], m9_ac)
        report["territory_breakdown"]["mimic_f9_full_78k"] = _evaluate_territory_breakdown(
            m9_terr_masks, m9_ctrl, p_m9_3, p_m9_4, tc_m9["p_adap"],
            tc_m9["tri_3l"], tc_m9["tri_4l_always"], tc_m9["tri_adap"],
            cluster_ids=subj_9, n_boot=n_boot, seed=4200,
        )

        # ---------------------------------------------------------------------
        # 4a. Real Human Multi-Minute Asynchronous Acquisition Stress Test (MIMIC Fold 9 pairs 1-60 min apart!)
        # ---------------------------------------------------------------------
        real_drift_out = _evaluate_mimic_multiminute_drift(
            meta_9=meta_9, v9_rows=v9_rows, x5_f9=x5_f9, xl_f9=xl_f9,
            subj_9=subj_9, m9_ac=m9_ac, m9_ctrl=m9_ctrl, m9_norm=m9_norm,
            infer_4ch=_infer_3l_4l_from_4ch10s, s2_probs=_s2_probs,
            comb3=comb3, comb4=comb4, c3=c3, c4_always=c4_always, c4_routed=c4_routed,
            routing_policy=routing_policy, n_boot=n_boot,
        )
        if real_drift_out is not None:
            report["physiological_drift_stress"]["mimic_f9_real_multiminute_pairs"] = real_drift_out

        # ---------------------------------------------------------------------
        # 4b. MIMIC Fold 9 Electrode-Misplacement Matrix (retaining 100% of all 1,466 Acute MIs!)
        # ---------------------------------------------------------------------
        print(f"[supplement 4b/5] MIMIC Fold 9 Electrode-Misplacement Matrix (cap={mimic_misplacement_cap:,}, 100% acute retained)...", flush=True)
        sub_idx = _build_mimic_f9_stress_indices(meta_9, Y9_6, max_total=mimic_misplacement_cap) if mimic_misplacement_cap > 0 else np.arange(n_m9)
        sel_raw_m = v9_rows[sub_idx]
        m_ac_s = m9_ac[sub_idx]
        m_ctrl_s = m9_ctrl[sub_idx]
        m_norm_s = m9_norm[sub_idx]
        subj_s = subj_9[sub_idx]

        mimic_misp: Dict[str, Any] = {
            "n_total": len(sub_idx),
            "n_acute_retained": int(m_ac_s.sum()),
            "n_controls": int(m_ctrl_s.sum()),
            "configs": {},
        }
        for m_idx, (m_key, m_label, c3_i, c4_i) in enumerate(misplace_configs):
            if m_key == "canonical_CR2_CR4":
                r_mm = _evaluate_cohort_with_cis(
                    p_m9_3[sub_idx], sq_m9_3[sub_idx], c3,
                    p_m9_4[sub_idx], sq_m9_4[sub_idx], c4_always, c4_routed, routing_policy,
                    m_ac=m_ac_s, m_ctrl=m_ctrl_s, cluster_ids=subj_s, m_norm=m_norm_s,
                    pd3=pd_m9_3[sub_idx] if pd_m9_3 is not None else None,
                    pd4=pd_m9_4[sub_idx] if pd_m9_4 is not None else None,
                    n_boot=n_boot, seed=5000,
                )
            else:
                lg3_ms = np.empty((len(sub_idx), n_h_m9), dtype=np.float32)
                sq3_ms = np.empty((len(sub_idx), 4), dtype=np.float32)
                lg4_ms = np.empty((len(sub_idx), n_h_m9), dtype=np.float32)
                sq4_ms = np.empty((len(sub_idx), 4), dtype=np.float32)
                for st_i in range(0, len(sub_idx), 4096):
                    ed_i = min(st_i + 4096, len(sub_idx))
                    r_sl = sel_raw_m[st_i:ed_i]
                    x8_b = np.concatenate([np.asarray(x5_f9[r_sl], dtype=np.float32), np.asarray(xl_f9[r_sl], dtype=np.float32)], axis=1)
                    bip8_b = derive_bipolar_8lead_chest(x8_b)
                    lg3_b, sq3_b, lg4_b, sq4_b = _infer_3l_4l_from_bip8(bip8_b, c3_i, c4_i)
                    lg3_ms[st_i:ed_i], sq3_ms[st_i:ed_i] = lg3_b, sq3_b
                    lg4_ms[st_i:ed_i], sq4_ms[st_i:ed_i] = lg4_b, sq4_b
                pd3_ms, pd4_ms, _ = _s2_probs(lg3_ms, lg4_ms)
                r_mm = _evaluate_cohort_with_cis(
                    apply_logit_combiner(lg3_ms, comb3), sq3_ms, c3,
                    apply_logit_combiner(lg4_ms, comb4), sq4_ms, c4_always, c4_routed, routing_policy,
                    m_ac=m_ac_s, m_ctrl=m_ctrl_s, cluster_ids=subj_s, m_norm=m_norm_s,
                    pd3=pd3_ms, pd4=pd4_ms, n_boot=n_boot, seed=5000 + m_idx * 50,
                )
            mimic_misp["configs"][m_key] = {
                "label": m_label,
                "regime_a_adaptive": r_mm["regime_a_adaptive"],
                "always_4l": r_mm["always_4l"],
            }
        report["electrode_misplacement_matrix"]["mimic_f9"] = mimic_misp

    # -------------------------------------------------------------------------
    # 5. Chapman-Shaoxing-Ningbo (Asia, N = 45,150)
    # -------------------------------------------------------------------------
    if run_chapman:
        print("[supplement 5/5] Chapman-Shaoxing (45,150): Full 3-zone routing & 95% CIs...", flush=True)
        chap_data, _ = ensure_chapman_45k_dual_3l4l_250hz(cache_dir)
        x_ch_3l = chap_data["X_3l"].astype(np.float32)
        x_ch_4l = chap_data["X_4l"].astype(np.float32)
        dx_sets = [set(str(s).replace(" ", "").split(",")) - {""} for s in chap_data["dx"]]
        ch_mi = np.array(["164865005" in s for s in dx_sets], dtype=bool)
        ch_pure_sr = np.array([s == {"426783006"} for s in dx_sets], dtype=bool)
        ch_ste = np.array([bool(s & {"164930006", "164931005"}) for s in dx_sets], dtype=bool)
        # SNOMED `426177001` is Sinus Bradycardia (not an ST-T abnormality) — excluded from `ch_any_stt`
        ch_any_stt = ch_ste | np.array(
            [bool(s & {"429622005", "428750005", "164934002", "59931005", "164861001", "54329005", "57054005", "70422006"}) for s in dx_sets],
            dtype=bool,
        )
        ch_clean_ctrl = (~ch_mi) & (~ch_any_stt)
        lg_ch3, sq_ch3 = infer_ensemble_logits_and_sqi(models, x_ch_3l, device=device, batch_size=512)
        lg_ch4, sq_ch4 = infer_ensemble_logits_and_sqi(models, x_ch_4l, device=device, batch_size=512)
        p_ch3 = apply_logit_combiner(lg_ch3, comb3)
        p_ch4 = apply_logit_combiner(lg_ch4, comb4)
        pd_ch3, pd_ch4, _ = _s2_probs(lg_ch3, lg_ch4)
        res_ch = _evaluate_cohort_with_cis(
            p_ch3, sq_ch3, c3, p_ch4, sq_ch4, c4_always, c4_routed, routing_policy,
            m_ac=ch_mi, m_ctrl=ch_clean_ctrl, cluster_ids=None, m_ste=ch_ste, m_norm=ch_pure_sr,
            pd3=pd_ch3, pd4=pd_ch4, n_boot=n_boot, seed=6001,
        )
        report["cohorts_full_3zone_ci95"]["chapman_45k"] = _strip_cache(res_ch)

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    ckpt_base_l = os.path.basename(checkpoint_path).lower()
    is_v43 = any(tok in ckpt_base_l for tok in ("v4_3", "v43"))
    json_name = "asyncwatchnet_v4_3_manuscript_supplement.json" if is_v43 else "asyncwatchnet_v4_2_manuscript_supplement.json"
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_j, json_path)
    report["json_artifact"] = json_name
    return report


def print_manuscript_supplement_summary(rep: Dict[str, Any]) -> None:
    """Print crisp summary of the full 136k 3-zone CIs, territory breakdown, misplacement, and 60 s drift tests."""
    print(f"\n=== {rep.get('suite', 'Manuscript Supplement')} ({rep.get('elapsed_seconds', 0):.1f}s) ===")
    print(f"  Checkpoint : {rep.get('checkpoint_filename', '')} (sha256={str(rep.get('checkpoint_sha256', ''))[:12]}...)")

    print("\n--- 1. Full 4-Cohort 3-Zone Routing & Patient-Clustered 95% CIs (Regime-A Adaptive) ---")
    for cname, cdata in rep.get("cohorts_full_3zone_ci95", {}).items():
        ra = cdata.get("regime_a_adaptive", {})
        auc = ra.get("acute_h0_auroc", {})
        z_ac = ra.get("zones", {}).get("acute", {})
        z_ct = ra.get("zones", {}).get("all_controls", {})
        z_nm = ra.get("zones", {}).get("pure_normals", {})
        cov = z_ac.get("rule_out_coverage", {})
        u_ac = z_ac.get("urgent_t_plus", {})
        q_ac = z_ac.get("indet_t_q", {})
        s_ct = z_ct.get("safe_t_minus", {})
        q_ct = z_ct.get("indet_t_q", {})
        s_nm = z_nm.get("safe_t_minus", {})
        print(
            f"  {cname:22s} (N={ra.get('n_total', 0):,}): "
            f"H0={auc.get('point')} {auc.get('ci95')} | "
            f"Acute Cov={cov.get('pct')}% {cov.get('ci95')} (T+={u_ac.get('pct')}%, T?={q_ac.get('pct')}%) | "
            f"Ctrl Safe/Indet={s_ct.get('pct')}%/{q_ct.get('pct')}% | PureNorm Clear={s_nm.get('pct')}%"
        )

    m_terr = rep.get("territory_breakdown", {}).get("mimic_f9_full_78k", {})
    if m_terr:
        print("\n--- 2. MIMIC-IV-ECG Fold 9 (Full 78,607) Anatomical Territory Breakdown (Regime-A Adaptive) ---")
        for tname, td in m_terr.items():
            ra = td.get("regime_a_adaptive", {})
            z = ra.get("zones", {})
            cov = z.get("rule_out_coverage", {})
            auc = ra.get("h0_auroc", {})
            print(f"  {tname:42s} (n={z.get('n', 0):4d}): H0={auc.get('point')} {auc.get('ci95')} | Cov={cov.get('pct')}% {cov.get('ci95')}")

    m_misp = rep.get("electrode_misplacement_matrix", {}).get("mimic_f9", {}).get("configs", {})
    if m_misp:
        print("\n--- 3. Electrode-Misplacement Stability Matrix (MIMIC Fold 9, Regime-A Adaptive) ---")
        for k, v in m_misp.items():
            ra = v.get("regime_a_adaptive", {})
            auc = ra.get("acute_h0_auroc", {})
            cov = ra.get("zones", {}).get("acute", {}).get("rule_out_coverage", {})
            print(f"  {k:20s}: H0={auc.get('point')} {auc.get('ci95')} | Cov={cov.get('pct')}% {cov.get('ci95')}")

    rd = rep.get("physiological_drift_stress", {}).get("mimic_f9_real_multiminute_pairs", {})
    if rd:
        print(
            f"\n--- 4. Real Multi-Minute Inter-Lead Drift (MIMIC Fold 9: {rd.get('n_concordant_pairs_1_to_60min', 0)} pairs, "
            f"median dt={rd.get('dt_minutes_median')} min, med |ΔHR|={rd.get('delta_hr_stats', {}).get('abs_delta_hr_bpm_median')} bpm) ---"
        )
        for k, v in rd.get("arms", {}).items():
            ra = v.get("regime_a_adaptive", {})
            auc = ra.get("acute_h0_auroc", {})
            cov = ra.get("zones", {}).get("acute", {}).get("rule_out_coverage", {})
            print(f"  {k:22s}: H0={auc.get('point')} {auc.get('ci95')} | Cov={cov.get('pct')}% {cov.get('ci95')}")


class EvalSupplementCommand(Command):
    name = "eval-supplement"
    help = "Run extended robustness stress tests: bootstrap 95%% confidence intervals, infarct-territory breakdowns, electrode misplacement, and 60 s heart-rate drift."
    stage = CommandStage.EVALUATION
    tier = CommandTier.ADVANCED
    make_target = "eval-supplement"
    default_gpu = "H100"
    memory_gb = 32
    timeout_s = 5400
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_3_manuscript_supplement.json", "{out_dir}/asyncwatchnet_v4_3_manuscript_supplement.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", gpu_hint="H100")
        add_checkpoint_arg(parser)
        parser.add_argument("--n-boot", type=int, default=2000, help="Patient-clustered bootstrap replicates (default: 2000).")
        parser.add_argument(
            "--mimic-misplacement-cap",
            type=int,
            default=20000,
            help="Stratified MIMIC F9 cap for 7-offset misplacement matrix (0 = all).",
        )
        parser.add_argument("--skip-chapman", action="store_true", help="Skip 45k Chapman-Shaoxing external evaluation.")

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ...adapters.providers import run_manuscript_supplement_on_modal
        from ..runtime import resolve_device

        shared_kwargs = {
            "checkpoint_path": args.checkpoint,
            "out_artifacts_dir": args.out_dir,
            "n_boot": args.n_boot,
            "mimic_misplacement_cap": args.mimic_misplacement_cap,
            "run_chapman": not args.skip_chapman,
        }
        if use_modal:
            report = run_manuscript_supplement_on_modal(gpu=args.gpu, env_file=args.env_file, **shared_kwargs)
        else:
            report = run_manuscript_supplement_suite(
                cache_dir=args.cache_dir,
                device=resolve_device(args.device),
                packed_mimic_dir=args.packed_dir,
                **shared_kwargs,
            )
        print_manuscript_supplement_summary(report)
        print(f"\n[OK] Completed manuscript supplement in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0

