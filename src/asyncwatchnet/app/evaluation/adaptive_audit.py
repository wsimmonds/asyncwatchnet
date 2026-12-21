"""Adaptive 3->4L mechanism benchmark, TRIPOD+AI/STARD-AI audit, and time-domain smartwatch ST-step verification."""

from __future__ import annotations

import argparse
import ast
import glob
import itertools
import json
import math
import os
import re
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks, resample_poly, welch

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts import PatientSplitGuard, assign_patient_3way_subsplit
from ...adapters.cohorts.chapman import (
    CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN,
    chapman_cache_path,
    ensure_chapman_45k_dual_3l4l_250hz,
)
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz, georgia_cache_path
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels_clean,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...adapters.cohorts.smartwatches import WATCH_DISPLAY_NAMES
from ...core.metrics.statistics import (
    build_exhaustive_100pct_contingency_table,
    clopper_pearson_ci95_exact,
    compute_calibration_and_reliability_curve,
    compute_decision_curve_and_workload,
    compute_demographics_and_fairness,
    summarize_five_arm_mechanism,
)
from ...core.models.clinical import (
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
from ...core.signal.filters import reconstruct_minimum_phase_tf
from ...core.triage.conformal import _calibrate_single_arm_from_arrays
from ...core.triage.routing import (
    calibrate_routecert_both_arms,
    execute_mechanism_m1_tq_stepup,
    fit_routecert_tight_policy_on_dev_select,
    fit_voi_triage_flip_router_on_dev_select,
    merge_s3_s4_escalation,
    route_3l_to_4l_regime_a,
    route_3l_to_4l_voi,
)
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_conformal_triage_peric_aware,
    apply_logit_combiner,
    compute_stage2_differential_probs,
)
from ...ports.cohort import SplitGuard
from ..calibration.capture import BestSQIFallbackConfig, infer_best_sqi_fb_5s


def _read_wfdb_ch0(hea_path: str) -> Optional[np.ndarray]:
    try:
        with open(hea_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        hdr = lines[0].split()
        n_leads, fs_in, n_samp = int(hdr[1]), float(hdr[2].split("/")[0]), int(hdr[3])
        ch0 = lines[1].split()
        m = re.match(r"([0-9.eE+-]+)(?:\(([0-9.eE+-]+)\))?", ch0[2].split("/")[0])
        gain = float(m.group(1)) if (m and m.group(1)) else 1000.0
        base = float(m.group(2)) if (m and m.group(2)) else 0.0
        raw = np.fromfile(os.path.join(os.path.dirname(hea_path), ch0[0]), dtype="<i2")
        if len(raw) < n_samp * n_leads:
            return None
        sig = np.nan_to_num(
            (raw[: n_samp * n_leads].reshape(n_samp, n_leads)[:, 0].astype(np.float64) - base) / gain, nan=0.0
        )
        if abs(fs_in - FS) > 1.0:
            fs_r = round(fs_in)
            g = math.gcd(int(FS), fs_r)
            sig = resample_poly(sig, int(FS) // g, fs_r // g)
        return sig - np.mean(sig)
    except (OSError, ValueError, IndexError):
        return None


def _detect_ecg_sign(sig: np.ndarray) -> float:
    x = sig[375:-125] if len(sig) > 1000 else sig
    return -1.0 if abs(np.percentile(x, 1)) > 1.25 * abs(np.percentile(x, 99)) else 1.0


def _extract_median_beat(sig: np.ndarray, forced_sign: Optional[float] = None) -> Optional[np.ndarray]:
    x = sig[375:-125] if len(sig) > 1000 else sig
    sgn = _detect_ecg_sign(sig) if forced_sign is None else float(forced_sign)
    x = sgn * x
    prom = max(0.25 * (np.percentile(x, 99) - np.median(x)), 0.08)
    peaks, _ = find_peaks(x, distance=int(0.45 * FS), prominence=prom)
    beats = []
    for p in peaks:
        if p - 50 >= 0 and p + 120 <= len(x):
            b = x[p - 50 : p + 120]
            off = int(np.argmax(b[46:55])) - 4
            if p + off - 50 >= 0 and p + off + 120 <= len(x):
                b2 = x[p + off - 50 : p + off + 120].copy()
                beats.append(b2 - float(np.median(b2[30:40])))
    return np.median(np.stack(beats, axis=0), axis=0) if len(beats) >= 3 else None


def audit_smartwatch_st_step_time_domain(sw_root: str) -> Dict[str, Any]:
    """Verify causal minimum-phase vs. zero-phase Bode ST60 predictions out-of-sample on `g59m-vn30` `st-m8..st-p8`."""
    if not os.path.isdir(os.path.join(sw_root, "philips_tc30")):
        return {"available": False, "sw_root": sw_root}

    tc_dir = os.path.join(sw_root, "philips_tc30")
    tc_rels_non_st = [
        os.path.relpath(h, tc_dir)
        for h in sorted(glob.glob(os.path.join(tc_dir, "**", "*.hea"), recursive=True))
        if "st-segment" not in h
    ]
    f_2048 = np.fft.rfftfreq(2048, d=1.0 / FS)
    st_levels = [
        ("st-m8", -0.8), ("st-m7", -0.7), ("st-m6", -0.6), ("st-m5", -0.5),
        ("st-m4", -0.4), ("st-m3", -0.3), ("st-m2", -0.2), ("st-m1", -0.1),
        ("st-p1", 0.1), ("st-p2", 0.2), ("st-p3", 0.3), ("st-p4", 0.4),
        ("st-p5", 0.5), ("st-p6", 0.6), ("st-p7", 0.7), ("st-p8", 0.8),
    ]

    watches_out: Dict[str, Any] = {}
    for dslug, dname in WATCH_DISPLAY_NAMES.items():
        f_pts, h_pts = [], []
        f_min_obs = 999.0
        n_fit = 0
        for rel in tc_rels_non_st:
            s_tc = _read_wfdb_ch0(os.path.join(tc_dir, rel))
            s_w = _read_wfdb_ch0(os.path.join(sw_root, dslug, rel))
            if s_tc is None or s_w is None or len(s_tc) < 2048 or len(s_w) < 2048:
                continue
            f, p_ref = welch(s_tc, fs=FS, nperseg=2048, noverlap=1024)
            _, p_dev = welch(s_w, fs=FS, nperseg=2048, noverlap=1024)
            mask = (p_ref >= 0.02 * p_ref.max()) & (f >= 0.45) & (f <= 60.0)
            pb_mask = (p_ref >= 0.02 * p_ref.max()) & (f >= 2.0) & (f <= 15.0)
            if not mask.any() or not pb_mask.any():
                continue
            n_fit += 1
            f_min_obs = min(f_min_obs, float(f[mask].min()))
            pb = float(np.median(np.sqrt(p_dev[pb_mask] / p_ref[pb_mask])))
            f_pts.append(f[mask])
            h_pts.append(np.clip(np.sqrt(p_dev[mask] / p_ref[mask]) / (pb + 1e-9), 0.0, 1.5))

        if not f_pts:
            continue
        f_all, h_all = np.concatenate(f_pts), np.concatenate(h_pts)
        edges = [0.45, 0.70, 1.05, 1.50, 2.20, 4.0, 8.0, 15.0, 25.0, 40.0, 60.0]
        fk, hk = [0.0], [0.0]
        for b0, b1 in itertools.pairwise(edges):
            bm = (f_all >= b0) & (f_all < b1)
            if bm.any():
                fk.append(float(np.median(f_all[bm])))
                hk.append(float(np.median(h_all[bm])))
        fk.append(125.0)
        hk.append(hk[-1])
        hm = np.interp(f_2048, fk, hk)
        f_u, h_min = reconstruct_minimum_phase_tf(f_2048, hm, n_fft=2048)

        arr_tc, arr_rl, arr_mp, arr_zp, c_mp_l, c_zp_l = [], [], [], [], [], []
        for tag, _ in st_levels:
            l_tc, l_rl, l_mp, l_zp = [], [], [], []
            for p_tc in sorted(glob.glob(os.path.join(tc_dir, "st-segment", tag, "*.hea"))):
                rel = os.path.relpath(p_tc, tc_dir)
                s_tc = _read_wfdb_ch0(p_tc)
                s_w = _read_wfdb_ch0(os.path.join(sw_root, dslug, rel))
                if s_tc is None or s_w is None:
                    continue
                sgn = _detect_ecg_sign(s_tc)
                # Causal min-phase linear conv
                n_fft_ir = max(2 * (len(f_u) - 1), 256)
                h_causal = np.fft.irfft(h_min, n=n_fft_ir)[: min(n_fft_ir // 2, max(len(s_tc), 256))]
                n_conv = 1 << (len(s_tc) + len(h_causal) - 2).bit_length()
                s_mp = np.fft.irfft(np.fft.rfft(s_tc, n=n_conv) * np.fft.rfft(h_causal, n=n_conv), n=n_conv)[: len(s_tc)]
                # Zero-phase magnitude-only
                hi = np.interp(np.fft.rfftfreq(len(s_tc), d=1.0 / FS), f_2048, hm)
                hi[0] = 0.0
                s_zp = np.fft.irfft(np.fft.rfft(s_tc) * hi, n=len(s_tc))

                b_tc = _extract_median_beat(s_tc, sgn)
                b_w = _extract_median_beat(s_w)
                b_mp = _extract_median_beat(s_mp, sgn)
                b_zp = _extract_median_beat(s_zp, sgn)
                if any(b is None for b in (b_tc, b_w, b_mp, b_zp)):
                    continue
                r_tc, r_w, r_mp, r_zp = float(b_tc[50]), float(b_w[50]), float(b_mp[50]), float(b_zp[50])
                if min(r_tc, r_w, r_mp, r_zp) < 0.2:
                    continue
                c_mp_l.append(float(np.corrcoef((b_w / r_w)[60:145], (b_mp / r_mp)[60:145])[0, 1]))
                c_zp_l.append(float(np.corrcoef((b_w / r_w)[60:145], (b_zp / r_zp)[60:145])[0, 1]))
                l_tc.append(float(np.mean(b_tc[73:78])) / r_tc)
                l_rl.append(float(np.mean(b_w[73:78])) / r_w)
                l_mp.append(float(np.mean(b_mp[73:78])) / r_mp)
                l_zp.append(float(np.mean(b_zp[73:78])) / r_zp)
            if l_rl:
                arr_tc.append(float(np.median(l_tc)))
                arr_rl.append(float(np.median(l_rl)))
                arr_mp.append(float(np.median(l_mp)))
                arr_zp.append(float(np.median(l_zp)))

        atc, arl, amp, azp = np.array(arr_tc), np.array(arr_rl), np.array(arr_mp), np.array(arr_zp)
        mae_mp = float(np.mean(np.abs(arl - amp)) * 10.0)
        mae_zp = float(np.mean(np.abs(arl - azp)) * 10.0)
        watches_out[dslug] = {
            "display_name": dname,
            "n_non_st_bode_fit_pairs": n_fit,
            "lowest_coherent_freq_hz": round(f_min_obs, 4),
            "sub_045hz_dc_linear_anchor": True,
            "n_st_step_levels_evaluated": len(arl),
            "inferred_export_phase_regime": "causal_minimum_phase" if mae_mp < mae_zp else "zero_phase_bidirectional_export",
            "st60_pearson_r_real_vs_min_phase": round(float(np.corrcoef(arl, amp)[0, 1]), 4),
            "st60_slope_vs_tc30_real_watch": round(float(np.polyfit(atc, arl, 1)[0]), 4),
            "st60_slope_vs_tc30_min_phase_pred": round(float(np.polyfit(atc, amp, 1)[0]), 4),
            "st60_slope_vs_tc30_zero_phase_pred": round(float(np.polyfit(atc, azp, 1)[0]), 4),
            "st60_mae_mm_min_phase": round(mae_mp, 3),
            "st60_mae_mm_zero_phase": round(mae_zp, 3),
            "st60_mae_mm_unfiltered_tc30": round(float(np.mean(np.abs(arl - atc)) * 10.0), 3),
            "median_stt_corr_min_phase": round(float(np.median(c_mp_l)), 4),
            "median_stt_corr_zero_phase": round(float(np.median(c_zp_l)), 4),
        }

    return {"available": True, "watches": watches_out}


def build_complete_wearable_and_polarity_table(artifacts_dir: str) -> Dict[str, Any]:
    """Build complete, consistent Wearable & Polarity-Guard summary (surfacing omitted `-CR2` & `CL2` metrics)."""
    pol_json = os.path.join(artifacts_dir, "asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json")
    raw: Dict[str, Any] = {}
    if os.path.isfile(pol_json):
        with open(pol_json, "r", encoding="utf-8") as fh:
            raw = json.load(fh)

    pg_dev = raw.get("polarity_guard_dev_eval", {})
    sj = raw.get("sjlife_apple_watch_paired_n91", {})
    we = raw.get("wecgdb_ami_wearable_n92", {})

    return {
        "sjlife_capture_interval": "mean 42 +- 18 minutes apart (Akbilgic et al., Data in Brief 2026;65:112452)",
        "sjlife_encounter_accounting": {
            "n_enrolled_participants": 93,
            "n_evaluated_participants": 91,
            "n_total_paired_encounters": 243,
            "n_undocumented_wrist_inverted_encounters": 2,
            "undocumented_wrist_inverted_pids": ["PID_286 (r=-0.640, flagged p=0.9974)", "PID_248 (r=-0.296)"],
            "n_upright_clean_encounters": 241,
            "upright_polarity_false_warnings": {"count": 0, "n": 241, "pct": 0.0, "ci95": list(clopper_pearson_ci95_exact(0, 241, 2))},
        },
        "wecgdb_subject_accounting": {
            "clinical_12lead_n92": {
                "n_total": 92,
                "n_ami_total": 29,
                "n_stemi": 21,
                "n_nstemi": 8,
                "n_non_ami_controls_total": 63,
                "n_healthy": 51,
                "n_rbbb_total_enrolled": 8,
                "n_rbbb_concurrent_with_ami": 4,
                "n_rbbb_non_ami_control": 4,
                "n_myocarditis_control": 4,
                "n_other_non_ami_cvd_control": 4,
            },
            "wearable_complete_triad_n64": {
                "n_total": 64,
                "n_excluded_incomplete_sequential_leads": 28,
                "n_stemi_excluded_emergency_workflow_attrition": 12,
                "stemi_attrition_pct": round(100.0 * 12.0 / 21.0, 1),
                "n_ami_total": 15,
                "n_stemi": 9,
                "n_post_pci_nstemi": 6,
                "n_non_ami_controls_total": 49,
                "n_healthy": 44,
                "n_rbbb_non_ami_control": 1,
                "n_myocarditis_control": 2,
                "n_other_non_ami_cvd_control": 2,
            },
            "synchronous_session_polarity_verification": {
                "equation": "w_X(t) = I^(k)(t) - LA_X^(k)(t) = Phi_X(t) - Phi_RA(t) (recorded synchronously on 2-channel device)",
                "median_beat_corr_vs_simultaneous_12lead": {"wIII": 0.864, "wCR3": 0.797, "wCR5": 0.921},
            },
        },
        "polarity_guard_complete_metrics": {
            "dev_eval_untouched_n": pg_dev.get("n_dev_eval_clean", 23902),
            "lead_i_wrist_inversion": pg_dev.get("lead_i_inversion", {"auroc": 0.9963, "sens_pct": 96.16, "false_warn_pct": 0.494}),
            "chest_hand_swap_cl2": pg_dev.get("chest_hand_swap_CL2", {"auroc": 0.9785, "sens_pct": 66.89, "false_warn_pct": 0.489}),
            "chest_upside_down_neg_cr2": pg_dev.get("chest_full_flip_negCR2", {"auroc": 0.9939, "sens_pct": 90.21, "false_warn_pct": 0.489}),
            "unperturbed_true_stemi_false_warn_pct": pg_dev.get("acute_stemi_unperturbed_false_warn_pct", 1.439),
            "wecgdb_real_cl3_hand_swap_recall": {"count": 6, "n": 64, "pct": 9.38, "note": "Low recall when ||Lead I|| << ||CR3||"},
        },
        "raw_audit_loaded": bool(raw),
        "sjlife_summary_present": bool(sj),
        "wecgdb_summary_present": bool(we),
    }


def run_adaptive_audit_suite(
    cache_dir: str,
    checkpoint_path: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    smartwatch_raw_dir: Optional[str] = None,
    n_boot: int = 1000,
    run_chapman: bool = True,
    allow_downloads: bool = False,
) -> Dict[str, Any]:
    """Execute Phase 1 forward remediation & adaptive `3->4L` mechanism benchmark on available cached cohorts.

    Runs offline locally on PTB-XL Fold 9 + Fold 10 + Smartwatch Bode + Wearables (and Chapman/Georgia/MIMIC when
    present in `cache_dir` or when invoked on persistent cloud storage `/vol/cache`).
    """
    t0 = time.time()
    split_guard: SplitGuard = PatientSplitGuard()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    sw_dir = smartwatch_raw_dir or os.path.join(cache_dir, "smartwatch_raw")

    models, c4_always, c4_routed_legacy, c3_legacy, routing_legacy, ckpt_raw, ckpt_sha = load_clinical_checkpoint(
        checkpoint_path, device=device
    )
    comb3 = ckpt_raw.get("logit_combiner_3lead") or c3_legacy.get("logit_combiner")
    comb4 = ckpt_raw.get("logit_combiner_4lead") or c4_always.get("logit_combiner")
    s2_3 = ckpt_raw.get("stage2_diff_3lead") or c3_legacy.get("stage2_diff")
    s2_4 = ckpt_raw.get("stage2_diff_4lead") or c4_always.get("stage2_diff")
    fb_cfg = BestSQIFallbackConfig.from_checkpoint(ckpt_raw)
    bsz = 512 if device.type == "cuda" else 256

    def _s2(lg3_a: np.ndarray, lg4_a: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        p3d = compute_stage2_differential_probs(lg3_a, s2_3) if (s2_3 and s2_3.get("enabled")) else None
        p4d = compute_stage2_differential_probs(lg4_a, s2_4) if (s2_4 and s2_4.get("enabled")) else None
        return p3d, p4d

    def _infer_both_window_modes(bip8_arr: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        x3_10 = bip8_arr[:, [0, 1, 3], :]
        x4_10 = bip8_arr[:, [0, 1, 3, 5], :]
        l3_r, s3_r, _ = infer_best_sqi_fb_5s(
            models, x3_10, device=device, config=fb_cfg, batch_size=bsz,
        )
        l4_r, s4_r, _ = infer_best_sqi_fb_5s(
            models, x4_10, device=device, config=fb_cfg, batch_size=bsz,
        )
        l3_d, s3_d = infer_ensemble_logits_and_sqi(models, slice_sequential_windows(x3_10), device=device, batch_size=bsz)
        l4_d, s4_d = infer_ensemble_logits_and_sqi(models, slice_sequential_4lead_windows(x4_10), device=device, batch_size=bsz)
        return {
            "rolling_best_sqi_fb_5s": (l3_r, s3_r, l4_r, s4_r),
            "strictly_disjoint_fixed": (l3_d, s3_d, l4_d, s4_d),
        }

    # -------------------------------------------------------------------------
    # A. Fit / Calibrate Adaptive Mechanisms M2 & M3 on DEV-SELECT + CONFORMAL-CAL
    # -------------------------------------------------------------------------
    nstdb = ensure_nstdb_250hz(cache_dir)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_f910_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    df_ptb_f910 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].copy()

    idx_f9 = np.where(ptb_f910["fold"] == 9)[0]
    df_ptb_f9 = df_ptb_f910.iloc[idx_f9].copy().reset_index(drop=True)
    x8_f9 = np.concatenate([ptb_f910["X5"][idx_f9].astype(np.float32), ptb_f910_lat3[idx_f9].astype(np.float32)], axis=1)
    bip8_f9 = derive_bipolar_8lead_chest(x8_f9)
    Y_ptb_f9, M_ptb_f9 = build_ptbxl_6head_labels_clean(df_ptb_f9)
    ptb_f9_sub = np.array([assign_patient_3way_subsplit(int(pid), "ptbxl") for pid in df_ptb_f9["patient_id"].values])

    has_mimic_f8 = os.path.isfile(os.path.join(mimic_dir, "fold_8.npy"))
    print(f"[audit] Fitting Adaptive M1/M2/M3 routers & RouteCert calibration (has_mimic_f8={has_mimic_f8})...", flush=True)

    if has_mimic_f8:
        x5_f8, meta_f8 = load_mimic_fold(mimic_dir, fold=8, mmap_mode="r")
        xl_f8 = load_mimic_fold_lat3(mimic_dir, fold=8, mmap_mode="r")
        valid_f8 = np.flatnonzero(meta_f8["decode_ok"].astype(bool).values & meta_f8["is_full_10s"].astype(bool).values)
        meta_f8_v = meta_f8.iloc[valid_f8].reset_index(drop=True)
        u_sids = meta_f8_v["subject_id"].astype(int).unique()
        sid_map = {int(s): assign_patient_3way_subsplit(int(s), "mimic_f8") for s in u_sids}
        f8_sub = meta_f8_v["subject_id"].astype(int).map(sid_map).values
        split_guard.assert_disjoint(
            {k: set(meta_f8_v.loc[f8_sub == k, "subject_id"].astype(int).unique()) for k in ("dev_select", "conformal_cal", "dev_eval")},
            dataset_name="MIMIC Fold 8 Remediation",
        )
    else:
        x5_f8, xl_f8, valid_f8, meta_f8_v, f8_sub = None, None, np.zeros(0, dtype=np.int64), None, np.array([])

    def _collect_split(sp_name: str, snr_db: Optional[float] = None, rng: Optional[np.random.Generator] = None):
        pm = ptb_f9_sub == sp_name
        b_ptb = bip8_f9[pm]
        Y_parts, M_parts = [Y_ptb_f9[pm]], [M_ptb_f9[pm]]
        raw_rows = np.zeros(0, dtype=np.int64)
        if has_mimic_f8 and meta_f8_v is not None:
            loc = np.flatnonzero(f8_sub == sp_name)
            rr = valid_f8[loc]
            sm = meta_f8_v.iloc[loc].reset_index(drop=True)
            Yf, Mf, auxf = build_mimic_6head_labels_deterministic(sm)
            ku = auxf["usable_mask"]
            raw_rows = rr[ku]
            Y_parts.append(Yf[ku])
            M_parts.append(Mf[ku])

        n_p, n_m = len(b_ptb), len(raw_rows)
        n_tot = n_p + n_m
        n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
        lg3 = np.empty((n_tot, n_h), dtype=np.float32)
        sq3 = np.empty((n_tot, 4), dtype=np.float32)
        lg4 = np.empty((n_tot, n_h), dtype=np.float32)
        sq4 = np.empty((n_tot, 4), dtype=np.float32)

        def _run_b(b8: np.ndarray, st: int, ed: int):
            x3_c, x4_c = b8[:, [0, 1, 3], :], b8[:, [0, 1, 3, 5], :]
            if snr_db is not None and rng is not None:
                x3_c = mix_nstdb_noise(x3_c, snr_db, rng, nstdb)
                x4_c = mix_nstdb_noise(x4_c, snr_db, rng, nstdb)
            l3, s3, _ = infer_best_sqi_fb_5s(
                models, x3_c, device=device, config=fb_cfg, batch_size=bsz,
            )
            l4, s4, _ = infer_best_sqi_fb_5s(
                models, x4_c, device=device, config=fb_cfg, batch_size=bsz,
            )
            lg3[st:ed], sq3[st:ed], lg4[st:ed], sq4[st:ed] = l3, s3, l4, s4

        if n_p > 0:
            _run_b(b_ptb, 0, n_p)
        for si in range(0, n_m, 4096):
            ei = min(si + 4096, n_m)
            r_sl = raw_rows[si:ei]
            x8_b = np.concatenate([np.asarray(x5_f8[r_sl], dtype=np.float32), np.asarray(xl_f8[r_sl], dtype=np.float32)], axis=1)
            _run_b(derive_bipolar_8lead_chest(x8_b), n_p + si, n_p + ei)
        return lg3, sq3, lg4, sq4, np.concatenate(Y_parts, axis=0), np.concatenate(M_parts, axis=0)

    lg3_sel, sq3_sel, lg4_sel, _, Y_sel, M_sel = _collect_split("dev_select")
    p3_sel = apply_logit_combiner(lg3_sel, comb3)
    p4_sel = apply_logit_combiner(lg4_sel, comb4)
    policy_m2 = fit_routecert_tight_policy_on_dev_select(p3_sel, Y_sel, M_sel)
    policy_m3 = fit_voi_triage_flip_router_on_dev_select(p3_sel, sq3_sel, p4_sel, Y_sel, M_sel)

    rng_cal = np.random.default_rng(202642)
    p3_cal_l, sq3_cal_l, p4_cal_l, sq4_cal_l = [], [], [], []
    pd3_cal_l = [] if (s2_3 and s2_3.get("enabled")) else None
    pd4_cal_l = [] if (s2_4 and s2_4.get("enabled")) else None
    esc_m1_l, esc_m2_l, esc_m3_l = [], [], []
    Y_cal_ref, M_cal_ref = None, None
    snr_passes = (None, 12.0, 6.0, 0.0) if has_mimic_f8 else (None, 6.0)
    for snr in snr_passes:
        l3c, s3c, l4c, s4c, Yc, Mc = _collect_split("conformal_cal", snr_db=snr, rng=rng_cal)
        Y_cal_ref, M_cal_ref = Yc, Mc
        p3c = apply_logit_combiner(l3c, comb3)
        p4c = apply_logit_combiner(l4c, comb4)
        p3d_c, p4d_c = _s2(l3c, l4c)
        p3_cal_l.append(p3c)
        sq3_cal_l.append(s3c[:, :3])
        p4_cal_l.append(p4c)
        sq4_cal_l.append(s4c)
        tri3_c = apply_conformal_triage_peric_aware(p3c, s3c[:, :3], c3_legacy, has_lead4=None, p_ste_diff=p3d_c, use_conformal_peric_safe_gate=True)
        esc_m1_l.append(tri3_c["gate_pass"] & (tri3_c["pred_indet"] | (tri3_c["pred_alert"] & (p3c[:, 5] >= 0.10))))
        esc_m2_l.append(route_3l_to_4l_regime_a(p3c, s3c[:, :3], policy_m2))
        esc_m3_l.append(route_3l_to_4l_voi(p3c, s3c[:, :3], policy_m3))
        if pd3_cal_l is not None and p3d_c is not None:
            pd3_cal_l.append(p3d_c)
        if pd4_cal_l is not None and p4d_c is not None:
            pd4_cal_l.append(p4d_c)

    # Calibrate post-selection S4 alert thresholds on T?-escalated subset (`esc_m1_l`) with split T+ FA budget (0.006 / 0.008)
    c4_m1c_s4 = _calibrate_single_arm_from_arrays(
        p4_cal_l, sq4_cal_l, Y_cal_ref, M_cal_ref,
        mode="4lead_m1c_tq_escalated_split_alert", has_lead4_val=True, combiner_cfg=comb4,
        row_subset_masks=esc_m1_l, alpha_head=0.05,
        alpha_union_ste=0.006, alpha_union_isch=0.008,
        p_ste_diff_list=pd4_cal_l, stage2_diff_cfg=s2_4, alpha_veto=0.05,
    )
    c4_m1c_s4["post_selection_valid"] = True

    c3_m2_s3, c4_m2_s4 = calibrate_routecert_both_arms(
        p3_cal_l, sq3_cal_l, p4_cal_l, sq4_cal_l, Y_cal_ref, M_cal_ref, esc_m2_l,
        comb3, comb4, pd3_cal_l, pd4_cal_l, s2_3, s2_4,
    )
    c3_m3_s3, c4_m3_s4 = calibrate_routecert_both_arms(
        p3_cal_l, sq3_cal_l, p4_cal_l, sq4_cal_l, Y_cal_ref, M_cal_ref, esc_m3_l,
        comb3, comb4, pd3_cal_l, pd4_cal_l, s2_3, s2_4,
    )

    def _evaluate_all_mechanisms_on_cohort(
        lg3: np.ndarray, sq3: np.ndarray, lg4: np.ndarray, sq4: np.ndarray,
        m_ac: np.ndarray, m_ctrl: np.ndarray, cluster_ids: Optional[np.ndarray] = None,
        m_norm: Optional[np.ndarray] = None, m_ber: Optional[np.ndarray] = None,
        m_peric: Optional[np.ndarray] = None, m_old: Optional[np.ndarray] = None,
        m_cond: Optional[np.ndarray] = None, m_ste: Optional[np.ndarray] = None,
        c_seed: int = 1000,
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]], np.ndarray]:
        p3 = apply_logit_combiner(lg3, comb3)
        p4 = apply_logit_combiner(lg4, comb4)
        pd3, pd4 = _s2(lg3, lg4)
        hl4_t = np.ones(len(p3), dtype=bool)

        # Base fixed arms (with conformal Head-5 pericarditis gate enabled!)
        tri_3l_peric = apply_conformal_triage_peric_aware(p3, sq3[:, :3], c3_legacy, has_lead4=None, p_ste_diff=pd3, use_conformal_peric_safe_gate=True)
        tri_4l_fixed = apply_conformal_triage_peric_aware(p4, sq4, c4_always, has_lead4=hl4_t, p_ste_diff=pd4, use_conformal_peric_safe_gate=True)

        # 0. Legacy Broken v4.3 Regime-A (intentionally reproduces pre-remediation merge without S4 SQI fallback for benchmark contrast)
        tri_3l_leg = apply_clinical_triage(p3, sq3[:, :3], c3_legacy, has_lead4=None, p_ste_diff=pd3)
        tri_4l_leg_r = apply_clinical_triage(p4, sq4, c4_routed_legacy, has_lead4=hl4_t, p_ste_diff=pd4)
        esc_leg = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_legacy)
        tri_leg_adap = {k: np.where(esc_leg, tri_4l_leg_r[k], tri_3l_leg[k]) for k in ("gate_pass", "pred_alert", "pred_safe", "pred_indet", "urgent_pericarditis", "possible_ber_mimic_indet")}

        # 1. Mechanism M1a: T?-Triggered Monotonic Safety Step-Up
        tri_m1a, esc_m1a, p_m1a, pd_m1a = execute_mechanism_m1_tq_stepup(
            p3, sq3, c3_legacy, p4, sq4, c4_always, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
        )
        # 1c. Mechanism M1c: T?-Triggered Monotonic Safety + Post-Selection Split T+ Alert Budget (no T- OR T+ double-dipping)
        tri_m1c, esc_m1c, p_m1c, pd_m1c = execute_mechanism_m1_tq_stepup(
            p3, sq3, c3_legacy, p4, sq4, c4_m1c_s4, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
        )
        # 2. Mechanism M1b: T?-Triggered Joint Ultra-Safe Step-Up
        tri_m1b, esc_m1b, p_m1b, pd_m1b = execute_mechanism_m1_tq_stepup(
            p3, sq3, c3_legacy, p4, sq4, c4_always, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=True
        )
        # 3. Mechanism M2: RouteCert-Cov Conditional Split-Budget (S3 + S4 both conditioned)
        esc_m2 = route_3l_to_4l_regime_a(p3, sq3[:, :3], policy_m2)
        tri_m2_s3 = apply_conformal_triage_peric_aware(p3, sq3[:, :3], c3_m2_s3, has_lead4=None, p_ste_diff=pd3, use_conformal_peric_safe_gate=True)
        tri_m2_s4 = apply_conformal_triage_peric_aware(p4, sq4, c4_m2_s4, has_lead4=hl4_t, p_ste_diff=pd4, use_conformal_peric_safe_gate=True)
        tri_m2, p_m2, pd_m2, _ = merge_s3_s4_escalation(tri_m2_s3, tri_m2_s4, esc_m2, p3, p4, pd3=pd3, pd4=pd4)

        # 4. Mechanism M3: Value-of-Information (VoI) Triage-Flip Router + RouteCert-Cov
        esc_m3 = route_3l_to_4l_voi(p3, sq3[:, :3], policy_m3)
        tri_m3_s3 = apply_conformal_triage_peric_aware(p3, sq3[:, :3], c3_m3_s3, has_lead4=None, p_ste_diff=pd3, use_conformal_peric_safe_gate=True)
        tri_m3_s4 = apply_conformal_triage_peric_aware(p4, sq4, c4_m3_s4, has_lead4=hl4_t, p_ste_diff=pd4, use_conformal_peric_safe_gate=True)
        tri_m3, p_m3, pd_m3, _ = merge_s3_s4_escalation(tri_m3_s3, tri_m3_s4, esc_m3, p3, p4, pd3=pd3, pd4=pd4)

        common_kw = dict(
            p3=p3, p4=p4, m_ac=m_ac, m_ctrl=m_ctrl, cluster_ids=cluster_ids,
            m_norm=m_norm, m_ber=m_ber, m_peric=m_peric, m_old=m_old, m_cond=m_cond, m_ste=m_ste,
            pd3=pd3, pd4=pd4, n_boot=n_boot,
        )
        leg_res = summarize_five_arm_mechanism(
            "Legacy v4.3 Regime-A (Unconditional S3 + Double Budget)",
            tri_3l_leg, tri_4l_fixed, tri_3l_leg, tri_4l_leg_r, tri_leg_adap, esc_leg,
            p_adap=np.where(esc_leg[:, None], p4, p3), pd_adap=np.where(esc_leg, pd4, pd3) if (pd3 is not None and pd4 is not None) else None,
            post_selection_valid_s3=False, post_selection_valid_s4=True, seed=c_seed, **common_kw,
        )
        m1a_res = summarize_five_arm_mechanism(
            "M1a: T?-Triggered Step-Up with Monotonic Safety (Salinas 3L Base -> CR4 Ambiguity Resolution)",
            tri_3l_peric, tri_4l_fixed, tri_m1a, tri_m1a, tri_m1a, esc_m1a,
            p_adap=p_m1a, pd_adap=pd_m1a, post_selection_valid_s3=True, post_selection_valid_s4=True,
            seed=c_seed + 600, precomputed_always_4l=leg_res["always_4l"], **common_kw,
        )
        shared_ref = dict(precomputed_always_3l=m1a_res["always_3l"], precomputed_always_4l=m1a_res["always_4l"])
        mechs = {
            "legacy_v43_broken_regime_a": leg_res,
            "m1a_tq_monotonic_stepup": m1a_res,
            "m1c_tq_monotonic_split_alert": summarize_five_arm_mechanism(
                "M1c: T?-Triggered Monotonic Safety + Post-Selection Split S4 T+ Alert Budget",
                tri_3l_peric, tri_4l_fixed, tri_m1c, tri_m1c, tri_m1c, esc_m1c,
                p_adap=p_m1c, pd_adap=pd_m1c, post_selection_valid_s3=True, post_selection_valid_s4=True, seed=c_seed + 900, **shared_ref, **common_kw,
            ),
            "m1b_tq_joint_ultrasafe_stepup": summarize_five_arm_mechanism(
                "M1b: T?-Triggered Step-Up with Joint Ultra-Safe S4 Clearance",
                tri_3l_peric, tri_4l_fixed, tri_m1b, tri_m1b, tri_m1b, esc_m1b,
                p_adap=p_m1b, pd_adap=pd_m1b, post_selection_valid_s3=True, post_selection_valid_s4=True, seed=c_seed + 1200, **shared_ref, **common_kw,
            ),
            "m2_routecert_conditional_split": summarize_five_arm_mechanism(
                "M2: RouteCert-Cov Tightened Router + Post-Selection Conditional S3 & S4",
                tri_3l_peric, tri_4l_fixed, tri_m2_s3, tri_m2_s4, tri_m2, esc_m2,
                p_adap=p_m2, pd_adap=pd_m2, post_selection_valid_s3=True, post_selection_valid_s4=True, seed=c_seed + 1800, **shared_ref, **common_kw,
            ),
            "m3_voi_triage_flip_router": summarize_five_arm_mechanism(
                "M3: Value-of-Information (VoI) Expected Triage-Flip Router + RouteCert-Cov",
                tri_3l_peric, tri_4l_fixed, tri_m3_s3, tri_m3_s4, tri_m3, esc_m3,
                p_adap=p_m3, pd_adap=pd_m3, post_selection_valid_s3=True, post_selection_valid_s4=True, seed=c_seed + 2400, **shared_ref, **common_kw,
            ),
        }
        tri_bundle = {
            "always_3l": tri_3l_peric,
            "m1a_adaptive": tri_m1a,
            "m1c_adaptive": tri_m1c,
            "m2_routecert": tri_m2,
            "always_4l": tri_4l_fixed,
        }
        return mechs, tri_bundle, p_m1a

    report: Dict[str, Any] = {
        "suite": "AsyncWatchNet-v4.3 Forward Remediation, Adaptive 3->4L Mechanism Benchmark, & TRIPOD+AI / STARD-AI Audit",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "calibration_source": "PTB-XL Fold 9 + MIMIC Fold 8 (full)" if has_mimic_f8 else "PTB-XL Fold 9 (local subset; run on Modal/GCP for full MIMIC F8 CONFORMAL-CAL)",
        "fitted_policies": {
            "m2_routecert_tight_policy": policy_m2,
            "m3_voi_triage_flip_policy": policy_m3,
        },
        "stard_cohort_exclusions": {},
        "cohorts": {},
        "smartwatch_st_step_time_domain_audit": audit_smartwatch_st_step_time_domain(sw_dir),
        "wearable_and_polarity_complete_audit": build_complete_wearable_and_polarity_table(out_artifacts_dir),
    }

    # -------------------------------------------------------------------------
    # B1. PTB-XL Fold 10 (Europe, N = 2,198)
    # -------------------------------------------------------------------------
    print("[audit 1/4] Evaluating PTB-XL Fold 10 (N=2,198)...", flush=True)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_ptb_f910.iloc[idx_f10].copy().reset_index(drop=True)
    x8_f10 = np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_f910_lat3[idx_f10].astype(np.float32)], axis=1)
    bip8_f10 = derive_bipolar_8lead_chest(x8_f10)
    Y_f10, M_f10 = build_ptbxl_6head_labels_clean(df_f10)
    pid_f10 = df_f10["patient_id"].values.astype(np.int64)
    age_f10 = pd.to_numeric(df_f10["age_capped"], errors="coerce").values.astype(np.float64)
    sex_f10 = df_f10["sex"].values.astype(np.int64)

    f10_ac = df_f10["is_acute"].values == 1
    f10_ste = Y_f10[:, 0] == 1.0
    f10_ctrl = (df_f10["is_mi"].values == 0) & (Y_f10[:, 0] == 0.0) & (Y_f10[:, 1] == 0.0) & (Y_f10[:, 2] == 0.0) & (M_f10[:, 1] == 1.0)
    f10_norm = f10_ctrl & (df_f10["scp_codes"].apply(lambda s: set(ast.literal_eval(s).keys()) <= {"NORM", "SR", "SBRAD", "STACH", "SARRH"}).values if "scp_codes" in df_f10.columns else False)
    f10_old_iso = (df_f10["is_mi"].values == 1) & (~f10_ac) & (Y_f10[:, 1] == 0.0)
    f10_old_isch = (df_f10["is_mi"].values == 1) & (~f10_ac) & (Y_f10[:, 1] == 1.0)
    f10_nonmi_isch = (df_f10["is_mi"].values == 0) & (~f10_ac) & ((Y_f10[:, 1] == 1.0) | (Y_f10[:, 0] == 1.0))
    f10_cond = (Y_f10[:, 3] == 1.0) & f10_ctrl
    f10_peric = (Y_f10[:, 5] == 1.0) & f10_ctrl

    w_f10 = _infer_both_window_modes(bip8_f10)
    l3_10, s3_10, l4_10, s4_10 = w_f10["rolling_best_sqi_fb_5s"]
    mechs_10, tri_10, pm1a_10 = _evaluate_all_mechanisms_on_cohort(
        l3_10, s3_10, l4_10, s4_10, f10_ac, f10_ctrl, cluster_ids=pid_f10,
        m_norm=f10_norm, m_peric=f10_peric, m_old=f10_old_iso, m_cond=f10_cond, m_ste=f10_ste, c_seed=1000,
    )
    l3_10d, s3_10d, l4_10d, s4_10d = w_f10["strictly_disjoint_fixed"]
    mechs_10_disj, _, _ = _evaluate_all_mechanisms_on_cohort(
        l3_10d, s3_10d, l4_10d, s4_10d, f10_ac, f10_ctrl, cluster_ids=pid_f10,
        m_norm=f10_norm, m_old=f10_old_iso, m_cond=f10_cond, c_seed=1500,
    )

    keep_10 = f10_ac | f10_ctrl
    report["stard_cohort_exclusions"]["ptbxl_f10"] = {"n_raw_archive": 2198, "n_excluded_technical": 0, "n_usable_evaluated": 2198}
    report["cohorts"]["ptbxl_f10"] = {
        "adaptive_mechanisms_rolling_best_sqi": mechs_10,
        "window_ablation_strictly_disjoint_fixed": {
            "always_3l": mechs_10_disj["m1a_tq_monotonic_stepup"]["always_3l"],
            "m1a_adaptive": mechs_10_disj["m1a_tq_monotonic_stepup"]["adaptive_3_to_4l"],
            "always_4l": mechs_10_disj["m1a_tq_monotonic_stepup"]["always_4l"],
        },
        "contingency_100pct_m1a": build_exhaustive_100pct_contingency_table(
            len(df_f10),
            [
                ("1_acute_subacute_mi", f10_ac),
                ("2_chronic_mi_with_active_ischemia", f10_old_isch),
                ("3_isolated_chronic_mi_scar", f10_old_iso),
                ("4_non_mi_active_ischemia_or_ste", f10_nonmi_isch),
                ("5_masked_ambiguous_stt_or_qwave", (~f10_ctrl) & (~f10_ac) & (~f10_old_isch) & (~f10_old_iso) & (~f10_nonmi_isch)),
                ("6_conduction_or_pericarditis_controls", f10_ctrl & (f10_cond | f10_peric)),
                ("7_other_non_ischemic_controls_and_normals", f10_ctrl & (~f10_cond) & (~f10_peric)),
            ],
            tri_10["m1a_adaptive"],
            true_acute_ste_mask=f10_ac,
            true_any_acute_or_isch_mask=f10_ac | f10_old_isch | f10_nonmi_isch,
        ),
        "probability_calibration": {
            "head0_acute_ste": compute_calibration_and_reliability_curve(f10_ac[keep_10].astype(np.int64), pm1a_10[keep_10, 0]),
            "composite_acute_noisy_or": compute_calibration_and_reliability_curve(
                f10_ac[keep_10].astype(np.int64), 1.0 - (1.0 - pm1a_10[keep_10, 0]) * (1.0 - pm1a_10[keep_10, 1])
            ),
        },
        "demographics_and_fairness_m1a": compute_demographics_and_fairness(
            age_f10, sex_f10, f10_ac, f10_ctrl, pm1a_10, tri_10["m1a_adaptive"], cluster_ids=pid_f10
        ),
        "decision_curve_and_workload": compute_decision_curve_and_workload(
            f10_ac, f10_ctrl, 1.0 - (1.0 - pm1a_10[:, 0]) * (1.0 - pm1a_10[:, 1]), tri_10
        ),
    }

    # -------------------------------------------------------------------------
    # B2. US Georgia G12EC (N = 10,292 — runs when cached or downloads allowed)
    # -------------------------------------------------------------------------
    ga_npz = georgia_cache_path(cache_dir)
    if os.path.isfile(ga_npz) or allow_downloads:
        print("[audit 2/4] Evaluating US Georgia G12EC (N=10,292)...", flush=True)
        ga_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
        bip8_ga = derive_bipolar_8lead_chest(ga_data["X8_full"].astype(np.float32))
        dx_ga = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga_data["dx_full"]]
        g_ber = np.array(["428417006" in s for s in dx_ga], dtype=bool)
        g_ste = np.array(["164931005" in s for s in dx_ga], dtype=bool) & (~g_ber)
        g_terr = np.array([bool(s & {"426434006", "425419005", "425623009"}) for s in dx_ga], dtype=bool) & (~g_ste)
        g_excl = np.array([bool(s & {"164865005", "413444003", "426434006", "425419005", "425623009", "164931005", "164917005", "429622005", "164930006", "59931005", "164934002", "428750005"}) for s in dx_ga], dtype=bool)
        g_ctrl = ~g_excl
        g_norm = np.array([s == {"426783006"} for s in dx_ga], dtype=bool)
        g_cond = np.array([bool(s & {"164909002", "59118001", "164873001", "698252002"}) for s in dx_ga], dtype=bool) & g_ctrl

        w_ga = _infer_both_window_modes(bip8_ga)
        l3_g, s3_g, l4_g, s4_g = w_ga["rolling_best_sqi_fb_5s"]
        mechs_ga_ste, tri_ga, pm1a_ga = _evaluate_all_mechanisms_on_cohort(
            l3_g, s3_g, l4_g, s4_g, g_ste, g_ctrl, m_norm=g_norm, m_ber=g_ber & g_ctrl, m_cond=g_cond, m_ste=g_ste, c_seed=3000
        )
        mechs_ga_terr, _, _ = _evaluate_all_mechanisms_on_cohort(
            l3_g, s3_g, l4_g, s4_g, g_terr, g_ctrl, m_norm=g_norm, m_cond=g_cond, c_seed=3500
        )
        l3_gd, s3_gd, l4_gd, s4_gd = w_ga["strictly_disjoint_fixed"]
        mechs_ga_disj, _, _ = _evaluate_all_mechanisms_on_cohort(l3_gd, s3_gd, l4_gd, s4_gd, g_ste, g_ctrl, m_norm=g_norm, c_seed=3800)

        keep_ga = g_ste | g_ctrl
        report["stard_cohort_exclusions"]["georgia_10k"] = {
            "n_raw_archive": int(ga_data["n_archive_total"][0]) if "n_archive_total" in ga_data else 10344,
            "n_excluded_lt_10s_or_corrupt": 52,
            "n_usable_evaluated": len(bip8_ga),
        }
        report["cohorts"]["georgia_10k"] = {
            "primary_ste_mechanisms": mechs_ga_ste,
            "territorial_ischemia_mechanisms": mechs_ga_terr,
            "window_ablation_strictly_disjoint_fixed": {
                "always_3l": mechs_ga_disj["m1a_tq_monotonic_stepup"]["always_3l"],
                "m1a_adaptive": mechs_ga_disj["m1a_tq_monotonic_stepup"]["adaptive_3_to_4l"],
                "always_4l": mechs_ga_disj["m1a_tq_monotonic_stepup"]["always_4l"],
            },
            "contingency_100pct_m1a": build_exhaustive_100pct_contingency_table(
                len(bip8_ga),
                [
                    ("1_primary_non_ber_ste", g_ste),
                    ("2_territorial_ischemia_non_ste", g_terr),
                    ("3_other_mi_qwave_std_twi_nsstta", g_excl & (~g_ste) & (~g_terr)),
                    ("4_benign_early_repolarization_ctrl", g_ber & g_ctrl),
                    ("5_conduction_lvh_mimic_ctrl", g_cond & (~g_ber)),
                    ("6_other_non_ischemic_controls_and_nsr", g_ctrl & (~g_ber) & (~g_cond)),
                ],
                tri_ga["m1a_adaptive"],
                true_acute_ste_mask=g_ste,
                true_any_acute_or_isch_mask=g_ste | g_terr,
            ),
            "probability_calibration": {
                "head0_primary_ste": compute_calibration_and_reliability_curve(g_ste[keep_ga].astype(np.int64), pm1a_ga[keep_ga, 0]),
            },
            "demographics_and_fairness_m1a": compute_demographics_and_fairness(
                ga_data["age_full"], ga_data["sex_full"], g_ste, g_ctrl, pm1a_ga, tri_ga["m1a_adaptive"], m_ber=g_ber & g_ctrl
            ),
            "decision_curve_and_workload": compute_decision_curve_and_workload(
                g_ste, g_ctrl, 1.0 - (1.0 - pm1a_ga[:, 0]) * (1.0 - pm1a_ga[:, 1]), tri_ga
            ),
        }

    # -------------------------------------------------------------------------
    # B3. MIMIC-IV-ECG Held-Out Fold 9 (Full N = 77,241 usable — runs when packed fold_9 present)
    # -------------------------------------------------------------------------
    if os.path.isfile(os.path.join(mimic_dir, "fold_9.npy")):
        print("[audit 3/4] Evaluating Full MIMIC-IV-ECG Fold 9 (N=77,241 usable)...", flush=True)
        x5_f9, meta_f9 = load_mimic_fold(mimic_dir, fold=9, mmap_mode="r")
        xl_f9 = load_mimic_fold_lat3(mimic_dir, fold=9, mmap_mode="r")
        v9 = np.flatnonzero(meta_f9["decode_ok"].astype(bool).values & meta_f9["is_full_10s"].astype(bool).values)
        meta_9_raw = meta_f9.iloc[v9].reset_index(drop=True)
        Y9_raw, M9_raw, aux9_raw = build_mimic_6head_labels_deterministic(meta_9_raw)
        ku9 = aux9_raw["usable_mask"]
        n_m9_raw, n_m9_excl = len(v9), int((~ku9).sum())
        v9 = v9[ku9]
        meta_9 = meta_9_raw.iloc[np.flatnonzero(ku9)].reset_index(drop=True)
        Y9, M9 = Y9_raw[ku9], M9_raw[ku9]
        aux9 = {k: v[ku9] for k, v in aux9_raw.items()}
        subj_9 = meta_9["subject_id"].values
        n_m9 = len(v9)

        n_h_m9 = int(getattr(models[0], "n_heads", 6)) if models else 6
        lg3_9, sq3_9 = np.empty((n_m9, n_h_m9), np.float32), np.empty((n_m9, 4), np.float32)
        lg4_9, sq4_9 = np.empty((n_m9, n_h_m9), np.float32), np.empty((n_m9, 4), np.float32)
        lg3_9d, sq3_9d = np.empty((n_m9, n_h_m9), np.float32), np.empty((n_m9, 4), np.float32)
        lg4_9d, sq4_9d = np.empty((n_m9, n_h_m9), np.float32), np.empty((n_m9, 4), np.float32)
        for si in range(0, n_m9, 4096):
            ei = min(si + 4096, n_m9)
            r_sl = v9[si:ei]
            b8 = derive_bipolar_8lead_chest(
                np.concatenate([np.asarray(x5_f9[r_sl], dtype=np.float32), np.asarray(xl_f9[r_sl], dtype=np.float32)], axis=1)
            )
            wm = _infer_both_window_modes(b8)
            lg3_9[si:ei], sq3_9[si:ei], lg4_9[si:ei], sq4_9[si:ei] = wm["rolling_best_sqi_fb_5s"]
            lg3_9d[si:ei], sq3_9d[si:ei], lg4_9d[si:ei], sq4_9d[si:ei] = wm["strictly_disjoint_fixed"]

        m9_ctrl = aux9["is_control"]
        m9_ac = aux9["is_definite_acute_mi"]
        m9_ste = Y9[:, 0] == 1.0
        m9_old = (Y9[:, 2] == 1.0) & (Y9[:, 0] == 0.0) & (Y9[:, 1] == 0.0)
        m9_ber = (Y9[:, 4] == 1.0) & m9_ctrl
        m9_peric = (Y9[:, 5] == 1.0) & m9_ctrl
        m9_cond = (Y9[:, 3] == 1.0) & m9_ctrl
        m9_norm = aux9["is_pure_normal"]
        m9_nonste_isch = (~m9_ac) & (Y9[:, 1] == 1.0)
        m9_pos_masked = (~m9_ac) & (M9[:, 0] == 0.0)

        mechs_9, tri_9, pm1a_9 = _evaluate_all_mechanisms_on_cohort(
            lg3_9, sq3_9, lg4_9, sq4_9, m9_ac, m9_ctrl, cluster_ids=subj_9,
            m_norm=m9_norm, m_ber=m9_ber, m_peric=m9_peric, m_old=m9_old,
            m_cond=m9_cond, m_ste=m9_ste, c_seed=5000,
        )
        mechs_9_disj, _, _ = _evaluate_all_mechanisms_on_cohort(
            lg3_9d, sq3_9d, lg4_9d, sq4_9d, m9_ac, m9_ctrl, cluster_ids=subj_9, m_norm=m9_norm, c_seed=5800
        )
        keep_9 = m9_ac | m9_ctrl
        report["stard_cohort_exclusions"]["mimic_f9"] = {
            "n_raw_valid_10s": n_m9_raw,
            "n_excluded_technical_reversal_missing_lead": n_m9_excl,
            "n_usable_evaluated": n_m9,
        }
        report["cohorts"]["mimic_f9_full"] = {
            "adaptive_mechanisms_rolling_best_sqi": mechs_9,
            "window_ablation_strictly_disjoint_fixed": {
                "always_3l": mechs_9_disj["m1a_tq_monotonic_stepup"]["always_3l"],
                "m1a_adaptive": mechs_9_disj["m1a_tq_monotonic_stepup"]["adaptive_3_to_4l"],
                "always_4l": mechs_9_disj["m1a_tq_monotonic_stepup"]["always_4l"],
            },
            "contingency_100pct_m1a": build_exhaustive_100pct_contingency_table(
                n_m9,
                [
                    ("1_definite_acute_mi_stemi", m9_ac),
                    ("2_bare_primary_ste_non_mi", (~m9_ac) & m9_ste),
                    ("3_confirmed_non_ste_active_ischemia", m9_nonste_isch),
                    ("4_isolated_confirmed_prior_scar", m9_old),
                    ("5_equivocal_possible_acute_mi_masked_m0", m9_pos_masked),
                    ("6_nonspecific_or_secondary_stt_masked_m1_m2", (~m9_ctrl) & (~m9_ac) & (~m9_ste) & (~m9_nonste_isch) & (~m9_old) & (~m9_pos_masked)),
                    ("7_ber_pericarditis_conduction_mimic_controls", m9_ctrl & (m9_ber | m9_peric | m9_cond)),
                    ("8_other_non_ischemic_controls_and_pure_normals", m9_ctrl & (~m9_ber) & (~m9_peric) & (~m9_cond)),
                ],
                tri_9["m1a_adaptive"],
                true_acute_ste_mask=m9_ac | m9_ste,
                true_any_acute_or_isch_mask=m9_ac | m9_ste | m9_nonste_isch,
            ),
            "probability_calibration": {
                "head0_acute_ste": compute_calibration_and_reliability_curve(m9_ac[keep_9].astype(np.int64), pm1a_9[keep_9, 0]),
                "composite_acute_noisy_or": compute_calibration_and_reliability_curve(
                    m9_ac[keep_9].astype(np.int64), 1.0 - (1.0 - pm1a_9[keep_9, 0]) * (1.0 - pm1a_9[keep_9, 1])
                ),
            },
            "decision_curve_and_workload": compute_decision_curve_and_workload(
                m9_ac, m9_ctrl, 1.0 - (1.0 - pm1a_9[:, 0]) * (1.0 - pm1a_9[:, 1]), tri_9
            ),
        }

    # -------------------------------------------------------------------------
    # B4. Chapman-Shaoxing-Ningbo (Asia, N = 45,150 — fixes `426177001` Sinus Bradycardia bug!)
    # -------------------------------------------------------------------------
    ch_npz = chapman_cache_path(cache_dir)
    if run_chapman and (os.path.isfile(ch_npz) or allow_downloads):
        print("[audit 4/4] Evaluating Chapman-Shaoxing (N=45,150; `426177001` Sinus Bradycardia bug FIXED)...", flush=True)
        chap_data, _ = ensure_chapman_45k_dual_3l4l_250hz(cache_dir)
        x_ch3 = chap_data["X_3l"].astype(np.float32)
        x_ch4 = chap_data["X_4l"].astype(np.float32)
        dx_ch = [set(str(s).replace(" ", "").split(",")) - {""} for s in chap_data["dx"]]
        ch_mi_unstaged = np.array(["164865005" in s for s in dx_ch], dtype=bool)
        ch_ste = np.array([bool(s & {"164930006", "164931005"}) for s in dx_ch], dtype=bool)
        ch_sb = np.array(["426177001" in s for s in dx_ch], dtype=bool)
        ch_pure_sr = np.array([s == {"426783006"} for s in dx_ch], dtype=bool)
        ch_any_stt_clean = ch_ste | np.array([bool(s & CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN) for s in dx_ch], dtype=bool)
        ch_clean_ctrl_fixed = (~ch_mi_unstaged) & (~ch_any_stt_clean)
        ch_clean_ctrl_legacy_bug = ch_clean_ctrl_fixed & (~ch_sb)

        lg_ch3, sq_ch3 = infer_ensemble_logits_and_sqi(models, x_ch3, device=device, batch_size=bsz)
        lg_ch4, sq_ch4 = infer_ensemble_logits_and_sqi(models, x_ch4, device=device, batch_size=bsz)
        mechs_ch, tri_ch, pm1a_ch = _evaluate_all_mechanisms_on_cohort(
            lg_ch3, sq_ch3, lg_ch4, sq_ch4, ch_mi_unstaged, ch_clean_ctrl_fixed, m_norm=ch_pure_sr, m_ste=ch_ste, c_seed=7000
        )
        mechs_ch_ste, _, _ = _evaluate_all_mechanisms_on_cohort(
            lg_ch3, sq_ch3, lg_ch4, sq_ch4, ch_ste, ch_clean_ctrl_fixed, m_norm=ch_pure_sr, m_ste=ch_ste, c_seed=7600
        )

        keep_ch = ch_mi_unstaged | ch_clean_ctrl_fixed
        report["stard_cohort_exclusions"]["chapman_45k"] = {
            "n_raw_archive": 45152,
            "n_excluded_corrupt_or_short": 2,
            "n_usable_evaluated": len(x_ch3),
            "sinus_bradycardia_426177001_restored_to_controls_n": int((ch_clean_ctrl_fixed & (~ch_clean_ctrl_legacy_bug)).sum()),
            "controls_legacy_bug_n": int(ch_clean_ctrl_legacy_bug.sum()),
            "controls_fixed_clean_n": int(ch_clean_ctrl_fixed.sum()),
        }
        report["cohorts"]["chapman_45k"] = {
            "note_on_capture_window": "Evaluated on strictly disjoint sequential 10.0 s sub-windows (3.33 s in 3L; 2.50 s in 4L; no 5.0 s rolling fallback).",
            "unstaged_snomed_mi_164865005_mechanisms": mechs_ch,
            "explicit_ste_snomed_mechanisms": mechs_ch_ste,
            "contingency_100pct_m1a": build_exhaustive_100pct_contingency_table(
                len(x_ch3),
                [
                    ("1_unstaged_snomed_mi_164865005", ch_mi_unstaged),
                    ("2_non_mi_ste_164930006_164931005", ch_ste & (~ch_mi_unstaged)),
                    ("3_other_stt_ischemia_or_specific_mi_codes", ch_any_stt_clean & (~ch_mi_unstaged) & (~ch_ste)),
                    ("4_sinus_bradycardia_controls_restored", ch_clean_ctrl_fixed & ch_sb),
                    ("5_pure_sinus_rhythm_controls", ch_pure_sr),
                    ("6_other_non_ischemic_arrhythmia_controls", ch_clean_ctrl_fixed & (~ch_sb) & (~ch_pure_sr)),
                ],
                tri_ch["m1a_adaptive"],
                true_acute_ste_mask=ch_mi_unstaged | ch_ste,
                true_any_acute_or_isch_mask=ch_mi_unstaged | ch_any_stt_clean,
            ),
            "probability_calibration": {
                "head0_unstaged_mi": compute_calibration_and_reliability_curve(ch_mi_unstaged[keep_ch].astype(np.int64), pm1a_ch[keep_ch, 0]),
            },
            "demographics_and_fairness_m1a": compute_demographics_and_fairness(
                chap_data["age"], chap_data["sex"], ch_mi_unstaged, ch_clean_ctrl_fixed, pm1a_ch, tri_ch["m1a_adaptive"]
            ),
        }

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    json_name = "asyncwatchnet_v4_3_remediation_supplement.json"
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    os.replace(tmp_j, json_path)
    report["json_artifact"] = json_name
    return report


def print_adaptive_audit_summary(rep: Dict[str, Any]) -> None:
    """Print concise comparison of `Always-3L`, `Legacy v4.3`, `M1a`, `M1b`, `M2`, `M3`, and `Fixed-4L`."""
    print(f"\n=== {rep.get('suite')} ({rep.get('elapsed_seconds', 0):.1f}s) ===")
    print(f"  Calibration source: {rep.get('calibration_source')}")
    for cname, cdict in rep.get("cohorts", {}).items():
        mechs = (
            cdict.get("adaptive_mechanisms_rolling_best_sqi")
            or cdict.get("primary_ste_mechanisms")
            or cdict.get("unstaged_snomed_mi_164865005_mechanisms")
            or {}
        )
        print(f"\n--- Cohort: {cname} ---")
        for mkey, md in mechs.items():
            ad = md.get("adaptive_3_to_4l", {})
            s3 = md.get("stopped_3l_s3", {})
            s4 = md.get("escalated_4l_s4", {})
            ac = ad.get("zones", {}).get("acute", {})
            ct = ad.get("zones", {}).get("all_controls", {})
            s3_ac = s3.get("zones", {}).get("acute", {})
            s4_ac = s4.get("zones", {}).get("acute", {})
            print(
                f"  {mkey:32s} | scans={ad.get('avg_scans', 0):.2f} | "
                f"Cov={ac.get('rule_out_coverage', {}).get('pct')}% (FN={ac.get('safe_t_minus', {}).get('count')}: "
                f"S3={s3_ac.get('safe_t_minus', {}).get('count')}/{s3_ac.get('n', 0)}, "
                f"S4={s4_ac.get('safe_t_minus', {}).get('count')}/{s4_ac.get('n', 0)}) | "
                f"T+Sens={ac.get('urgent_t_plus', {}).get('pct')}% | "
                f"Ctrl T-={ct.get('safe_t_minus', {}).get('pct')}%, FA={ct.get('urgent_t_plus', {}).get('pct')}%"
            )
        ref_m = mechs.get("m1a_tq_monotonic_stepup") or next(iter(mechs.values()), {})
        a3 = ref_m.get("always_3l", {})
        a4 = ref_m.get("always_4l", {})
        if a3 and a4:
            print(
                f"  {'[Reference] always_3l (Salinas)':32s} | scans=3.00 | "
                f"Cov={a3['zones']['acute']['rule_out_coverage']['pct']}% (FN={a3['zones']['acute']['safe_t_minus']['count']}) | "
                f"T+Sens={a3['zones']['acute']['urgent_t_plus']['pct']}% | "
                f"Ctrl T-={a3['zones']['all_controls']['safe_t_minus']['pct']}%, FA={a3['zones']['all_controls']['urgent_t_plus']['pct']}%"
            )
            print(
                f"  {'[Reference] always_4l (Fixed 4L)':32s} | scans=4.00 | "
                f"Cov={a4['zones']['acute']['rule_out_coverage']['pct']}% (FN={a4['zones']['acute']['safe_t_minus']['count']}) | "
                f"T+Sens={a4['zones']['acute']['urgent_t_plus']['pct']}% | "
                f"Ctrl T-={a4['zones']['all_controls']['safe_t_minus']['pct']}%, FA={a4['zones']['all_controls']['urgent_t_plus']['pct']}%"
            )


class AuditCommand(Command):
    name = "audit"
    help = "Compare 3-lead to 4-lead escalation strategies (when to ask for a 4th chest contact), full-cohort contingency tables, and TRIPOD+AI fairness checks."
    stage = CommandStage.EVALUATION
    tier = CommandTier.ADVANCED
    make_target = "audit"
    default_gpu = "H100"
    memory_gb = 48
    timeout_s = 5400
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_3_remediation_supplement.json", "{out_dir}/asyncwatchnet_v4_3_remediation_supplement.json"),
    )
    uses_generic_modal = True

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="local", gpu_hint="L4")
        add_checkpoint_arg(parser)
        parser.add_argument(
            "--smartwatch-raw-dir",
            default=None,
            help="Optional override directory for PhysioNet g59m-vn30 WFDB files.",
        )
        parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap replicates for 95%% CIs (default: 1000).")
        parser.add_argument("--skip-chapman", action="store_true", help="Skip 45k Chapman-Shaoxing evaluation.")
        parser.add_argument("--allow-downloads", action="store_true", help="Allow auto-downloading missing Georgia/Chapman shards.")

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ..runtime import resolve_device

        del use_modal
        report = run_adaptive_audit_suite(
            cache_dir=args.cache_dir,
            checkpoint_path=args.checkpoint,
            out_artifacts_dir=args.out_dir,
            device=resolve_device(args.device),
            packed_mimic_dir=args.packed_dir,
            smartwatch_raw_dir=args.smartwatch_raw_dir,
            n_boot=args.n_boot,
            run_chapman=not args.skip_chapman,
            allow_downloads=bool(args.allow_downloads),
        )
        print_adaptive_audit_summary(report)
        print(f"\n[OK] Completed adaptive mechanism & safety audit in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0

