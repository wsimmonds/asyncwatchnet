"""Deterministic evaluation pipelines reproducing all internal, DSP, control, and external validation artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from typing import Dict, Tuple

import numpy as np
import torch

from .conformal import (
    SQI_LOW,
    SQI_MID,
    apply_2d_mondrian,
    calc_auprc,
    calc_auroc,
    calc_probability_calibration,
    evaluate_three_zone,
    finite_sample_quantile,
    simel_lr_ci,
)
from .data import (
    ensure_chapman_45k_cr2_250hz,
    ensure_nstdb_250hz,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_metadata,
    ensure_smartwatch_benchmark,
)
from .dsp import (
    FS,
    FULL_LEN,
    SEG_LEN,
    apply_highpass_filter,
    apply_transfer_function,
    compute_strip_sqis,
    derive_bipolar_chest_leads,
    estimate_smartwatch_transfer_functions,
    mix_nstdb_noise,
    slice_sequential_windows,
)
from .models import infer_ensemble, load_checkpoint, load_sync_controls
from .progress import ProgressBar


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def verify_checkpoints(weights_dir: str) -> Dict[str, str]:
    """Verify SHA-256 digests against weights/SHA256SUMS and confirm every PyTorch ensemble deserializes cleanly."""
    sums_path = os.path.join(weights_dir, "SHA256SUMS")
    if not os.path.exists(sums_path):
        raise FileNotFoundError(f"Missing checksum manifest: {sums_path}")

    expected: Dict[str, str] = {}
    with open(sums_path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            digest, fname = ln.split(None, 1)
            expected[fname.strip()] = digest.strip()

    verified: Dict[str, str] = {}
    cpu = torch.device("cpu")
    for fname, exp_hash in expected.items():
        fpath = os.path.join(weights_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing checkpoint file: {fpath}")
        h = hashlib.sha256()
        with open(fpath, "rb") as bf:
            for chunk in iter(lambda: bf.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != exp_hash:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {exp_hash}, got {got}")
        if fname == "syncwatchnet_control.pt":
            u_m, b_m = load_sync_controls(fpath, cpu)
            arch_desc = f"SyncWatchNetUnipolar({len(u_m)}) + SyncWatchNet({len(b_m)})"
        else:
            ms, arch = load_checkpoint(fpath, cpu)
            arch_desc = f"{arch}({len(ms)}-seed ensemble)"
        verified[fname] = f"{got[:12]}... [{arch_desc}]"
    return verified


def calibrate_fold9_2d_mondrian(
    models,
    x_cal_cr2: np.ndarray,
    y_cal: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[dict, dict, dict, dict, np.ndarray]:
    """Calibrate locked Fold-9 2D (Class x SQI) Mondrian thresholds at alpha=0.05 and alpha=0.025."""
    rng_m2d = np.random.default_rng(1620)
    strata_pos: Dict[int, list] = {0: [], 1: []}
    strata_neg: Dict[int, list] = {0: [], 1: []}
    p_cal_clean = None
    snrs = (None, 12.0, 6.0, 0.0)
    with ProgressBar(total=len(snrs), desc="Fold-9 2D Mondrian calibration", unit="SNR") as pbar:
        for snr in snrs:
            xc = mix_nstdb_noise(x_cal_cr2, snr, rng_m2d, nstdb)
            pc = infer_ensemble(models, xc, device)
            if snr is None:
                p_cal_clean = pc
            sqc = compute_strip_sqis(xc, "mean")
            for i in range(len(y_cal)):
                if sqc[i] < SQI_LOW:
                    continue
                b = 1 if sqc[i] >= SQI_MID else 0
                if y_cal[i] == 1:
                    strata_pos[b].append(1.0 - float(pc[i]))
                else:
                    strata_neg[b].append(float(pc[i]))
            pbar.update(1, postfix="clean" if snr is None else f"{int(snr)}dB")

    p_safe_05 = {b: float(np.clip(1.0 - finite_sample_quantile(strata_pos[b], 0.05), 0.02, 0.45)) for b in (0, 1)}
    p_alert_05 = {b: float(np.clip(finite_sample_quantile(strata_neg[b], 0.05), 0.55, 0.98)) for b in (0, 1)}
    p_safe_025 = {b: float(np.clip(1.0 - finite_sample_quantile(strata_pos[b], 0.025), 0.01, 0.45)) for b in (0, 1)}
    p_alert_025 = {b: float(np.clip(finite_sample_quantile(strata_neg[b], 0.025), 0.55, 0.99)) for b in (0, 1)}
    assert p_cal_clean is not None
    return p_safe_05, p_alert_05, p_safe_025, p_alert_025, p_cal_clean


def run_internal_and_smartwatch_suite(
    cache_dir: str,
    weights_dir: str,
    out_dir: str,
    device: torch.device,
    include_smartwatches: bool = True,
) -> dict:
    """Reproduce PTB-XL internal validation, calibration, fairness, repeat-scan curve, and smartwatch Bode suite."""
    df = ensure_ptbxl_metadata(cache_dir)
    ptb = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    nstdb = ensure_nstdb_250hz(cache_dir)

    demographics = {
        "ptbxl_total_ecgs": int(len(df)),
        "ptbxl_unique_patients": int(df["patient_id"].nunique()),
        "splits": {},
    }
    for sname, mask in (
        ("train_folds_1_8", df["strat_fold"] <= 8),
        ("cal_fold_9", df["strat_fold"] == 9),
        ("test_fold_10", df["strat_fold"] == 10),
    ):
        sub = df[mask]
        ag = sub["age_capped"].dropna()
        demographics["splits"][sname] = {
            "n_ecgs": int(len(sub)),
            "n_unique_patients": int(sub["patient_id"].nunique()),
            "n_mi": int(sub["is_mi"].sum()),
            "mi_prevalence_pct": round(100.0 * float(sub["is_mi"].mean()), 2),
            "n_acute_subacute_mi": int(sub["is_acute"].sum()),
            "n_chronic_mi": int(sub["is_mi"].sum() - sub["is_acute"].sum()),
            "age_median": round(float(ag.median()), 1),
            "age_iqr": [round(float(ag.quantile(0.25)), 1), round(float(ag.quantile(0.75)), 1)],
            "age_ge65_pct": round(100.0 * float((ag >= 65.0).mean()), 1),
            "female_n": int((sub["sex"] == 1).sum()),
            "female_pct": round(100.0 * float((sub["sex"] == 1).mean()), 1),
        }

    x5 = ptb["X5"]
    fold_arr = ptb["fold"]
    df_f910 = df[df["strat_fold"].isin([9, 10])].copy()
    y_all = df_f910["is_mi"].values.astype(np.int64)
    ac_all = df_f910["is_acute"].values.astype(np.int64)
    sex_all = df_f910["sex"].values.astype(np.int64)
    age_all = df_f910["age_capped"].fillna(df_f910["age_capped"].median()).values.astype(np.float32)
    pid_all = df_f910["patient_id"].values.astype(np.int64)

    idx_cal = np.where(fold_arr == 9)[0]
    idx_test = np.where(fold_arr == 10)[0]
    x_cr = derive_bipolar_chest_leads(x5)

    models, _ = load_checkpoint(os.path.join(weights_dir, "asyncwatchnet_bipolar.pt"), device)
    print("  [1/3] Calibrating Fold-9 2D Mondrian thresholds...", flush=True)
    x_cal_cr2 = slice_sequential_windows(x_cr[idx_cal][:, [0, 1, 3]])
    p_safe_05, p_alert_05, p_safe_025, p_alert_025, p_cal_clean = calibrate_fold9_2d_mondrian(
        models, x_cal_cr2, y_all[idx_cal], nstdb, device
    )

    y_te = y_all[idx_test]
    ac_te = ac_all[idx_test]
    sex_te = sex_all[idx_test]
    age_te = age_all[idx_test]
    pids_te = pid_all[idx_test]

    x_te_cr2 = slice_sequential_windows(x_cr[idx_test][:, [0, 1, 3]])
    regimes = [
        ("bipolar_cr2", x_te_cr2),
        ("bipolar_cl2", slice_sequential_windows(x_cr[idx_test][:, [0, 1, 5]])),
        ("unipolar_v2", slice_sequential_windows(x5[idx_test][:, [0, 1, 3]])),
        ("drift_cr1", slice_sequential_windows(x_cr[idx_test][:, [0, 1, 2]])),
        ("drift_cr3", slice_sequential_windows(x_cr[idx_test][:, [0, 1, 4]])),
        ("hpf_zerophase", apply_highpass_filter(x_te_cr2, cutoff_hz=0.5, fs=FS, causal=False)),
        ("hpf_causal", apply_highpass_filter(x_te_cr2, cutoff_hz=0.5, fs=FS, causal=True)),
    ]

    print("  [2/3] Evaluating Fold-10 biophysical regimes, calibration, fairness, and 0 dB repeat loop...", flush=True)
    fold10_regimes: Dict[str, dict] = {}
    p_cr2 = sq_cr2 = p_v2 = None
    with ProgressBar(total=len(regimes), desc="Fold-10 biophysical regimes", unit="regimes") as pbar:
        for key, xin in regimes:
            p = infer_ensemble(models, xin, device)
            sq = compute_strip_sqis(xin, "mean")
            if key == "bipolar_cr2":
                p_cr2, sq_cr2 = p, sq
            elif key == "unipolar_v2":
                p_v2 = p
            fold10_regimes[key] = evaluate_three_zone(y_te, p, sq, p_safe_05, p_alert_05)
            pbar.update(1, postfix=key)

    assert p_cr2 is not None and sq_cr2 is not None and p_v2 is not None
    sqi_min_sensitivity = evaluate_three_zone(y_te, p_cr2, compute_strip_sqis(x_te_cr2, "min"), p_safe_05, p_alert_05)

    # Acute/Subacute vs Chronic MI breakdown
    ac_mask = (y_te == 0) | (ac_te == 1)
    ch_mask = (y_te == 0) | ((y_te == 1) & (ac_te == 0))
    acute_vs_chronic = {
        "acute_subacute_mi": evaluate_three_zone(y_te[ac_mask], p_cr2[ac_mask], sq_cr2[ac_mask], p_safe_05, p_alert_05),
        "chronic_old_mi": evaluate_three_zone(y_te[ch_mask], p_cr2[ch_mask], sq_cr2[ch_mask], p_safe_05, p_alert_05),
    }

    # Probability calibration (raw weighted-BCE vs Fold-9 prior-odds recalibrated)
    cal_raw = calc_probability_calibration(y_te, p_cr2)
    f9_cal_fit = calc_probability_calibration(y_all[idx_cal], p_cal_clean)
    a_f9 = f9_cal_fit["citl_intercept"]
    logits_te = np.log(np.clip(p_cr2, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_cr2, 1e-6, 1.0 - 1e-6)))
    p_cr2_prior_adj = 1.0 / (1.0 + np.exp(-np.clip(a_f9 + logits_te, -30.0, 30.0)))
    cal_prior_adj = calc_probability_calibration(y_te, p_cr2_prior_adj)

    # Sex and age fairness strata
    fairness_f10 = {}
    for gname, gmask in (
        ("female", sex_te == 1),
        ("male", sex_te == 0),
        ("age_lt65", age_te < 65.0),
        ("age_ge65", age_te >= 65.0),
    ):
        fairness_f10[gname] = evaluate_three_zone(y_te[gmask], p_cr2[gmask], sq_cr2[gmask], p_safe_05, p_alert_05)

    # Counterfactual 0 dB two-step repeat curve (unsplit vs asymmetric vs symmetric Bonferroni)
    rng_rep = np.random.default_rng(1699)
    x_0 = mix_nstdb_noise(x_te_cr2, 0.0, rng_rep, nstdb)
    p_0 = infer_ensemble(models, x_0, device)
    sq_0 = compute_strip_sqis(x_0, "mean")

    acc0_05, pa0_05, ps0_05 = apply_2d_mondrian(p_0, sq_0, p_safe_05, p_alert_05)
    acc0_025, pa0_025, ps0_025 = apply_2d_mondrian(p_0, sq_0, p_safe_025, p_alert_05)
    acc0_sb, pa0_sb, ps0_sb = apply_2d_mondrian(p_0, sq_0, p_safe_025, p_alert_025)

    def _summarize_custom(y_arr: np.ndarray, acc_b: np.ndarray, pa_b: np.ndarray, ps_b: np.ndarray) -> dict:
        pos, neg = y_arr == 1, y_arr == 0
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        tp, fn = int((pa_b & pos).sum()), int((ps_b & pos).sum())
        fp, tn = int((pa_b & neg).sum()), int((ps_b & neg).sum())
        dec_pos, dec_neg = tp + fn, fp + tn
        lr_pos, _ = simel_lr_ci(tp, n_pos, fp, n_neg)
        lr_neg, _ = simel_lr_ci(fn, n_pos, tn, n_neg)
        return {
            "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "abst_pos": n_pos - dec_pos, "abst_neg": n_neg - dec_neg},
            "decision_rate_pct": round(100.0 * float(acc_b.mean()), 1),
            "marg_fa_pct": round(100.0 * fp / n_neg, 1),
            "marg_miss_pct": round(100.0 * fn / n_pos, 1),
            "sel_fa_pct": round(100.0 * fp / max(dec_neg, 1), 1),
            "sel_miss_pct": round(100.0 * fn / max(dec_pos, 1), 1),
            "npv_pct": round(100.0 * tn / max(tn + fn, 1), 1),
            "lr_pos": lr_pos,
            "lr_neg": lr_neg,
        }

    repeat_table: Dict[str, dict] = {
        "step1_0db_alpha005": evaluate_three_zone(y_te, p_0, sq_0, p_safe_05, p_alert_05),
        "step1_0db_alpha0025": evaluate_three_zone(y_te, p_0, sq_0, p_safe_025, p_alert_05),
        "unsplit_005_005": {},
        "asymmetric_005_0025": {},
        "symmetric_bonferroni_0025_0025": {},
        "symmetric_bonferroni_both_0025": {},
    }
    gains_rep = (0.0, 3.0, 6.0, 9.0)
    with ProgressBar(total=len(gains_rep), desc="0 dB 2-step repeat-scan curve", unit="SNR") as pbar:
        for gain in gains_rep:
            x_2 = mix_nstdb_noise(x_te_cr2, gain, rng_rep, nstdb)
            p_2 = infer_ensemble(models, x_2, device)
            sq_2 = compute_strip_sqis(x_2, "mean")
            gkey = f"plus_{int(gain)}db"
            acc2_05, pa2_05, ps2_05 = apply_2d_mondrian(p_2, sq_2, p_safe_05, p_alert_05)
            acc2_025, pa2_025, ps2_025 = apply_2d_mondrian(p_2, sq_2, p_safe_025, p_alert_05)
            acc2_sb, pa2_sb, ps2_sb = apply_2d_mondrian(p_2, sq_2, p_safe_025, p_alert_025)

            repeat_table["unsplit_005_005"][gkey] = _summarize_custom(
                y_te, np.where(acc0_05, acc0_05, acc2_05), np.where(acc0_05, pa0_05, pa2_05), np.where(acc0_05, ps0_05, ps2_05)
            )
            repeat_table["asymmetric_005_0025"][gkey] = _summarize_custom(
                y_te, np.where(acc0_05, acc0_05, acc2_025), np.where(acc0_05, pa0_05, pa2_025), np.where(acc0_05, ps0_05, ps2_025)
            )
            repeat_table["symmetric_bonferroni_0025_0025"][gkey] = _summarize_custom(
                y_te, np.where(acc0_025, acc0_025, acc2_025), np.where(acc0_025, pa0_025, pa2_025), np.where(acc0_025, ps0_025, ps2_025)
            )
            repeat_table["symmetric_bonferroni_both_0025"][gkey] = _summarize_custom(
                y_te, np.where(acc0_sb, acc0_sb, acc2_sb), np.where(acc0_sb, pa0_sb, pa2_sb), np.where(acc0_sb, ps0_sb, ps2_sb)
            )
            pbar.update(1, postfix=f"+{int(gain)}dB")

    # Patient-clustered 1,000-bootstrap 95% CIs
    uniq_pids = np.unique(pids_te)
    pid_to_rows = {pid: np.where(pids_te == pid)[0] for pid in uniq_pids}
    rng_boot = np.random.default_rng(2027)
    b_auc, b_auprc, b_dxy, b_diff_v2 = [], [], [], []
    with ProgressBar(total=1000, desc="Fold-10 patient-clustered bootstrap", unit="iter") as pbar:
        for b_idx in range(1000):
            sp = rng_boot.choice(uniq_pids, len(uniq_pids), replace=True)
            bi = np.concatenate([pid_to_rows[pid] for pid in sp])
            yb = y_te[bi]
            if yb.sum() == 0 or (yb == 0).sum() == 0:
                continue
            a_cr2 = calc_auroc(yb, p_cr2[bi])
            a_v2 = calc_auroc(yb, p_v2[bi])
            b_auc.append(a_cr2)
            b_dxy.append(2.0 * a_cr2 - 1.0)
            b_auprc.append(calc_auprc(yb, p_cr2[bi]))
            b_diff_v2.append(a_cr2 - a_v2)
            if (b_idx + 1) % 50 == 0:
                pbar.update(50)

    bootstrap_f10 = {
        "n_unique_patients": int(len(uniq_pids)),
        "auroc_ci95": [round(float(np.percentile(b_auc, 2.5)), 4), round(float(np.percentile(b_auc, 97.5)), 4)],
        "somers_dxy_ci95": [round(float(np.percentile(b_dxy, 2.5)), 4), round(float(np.percentile(b_dxy, 97.5)), 4)],
        "auprc_point": fold10_regimes["bipolar_cr2"]["auprc"],
        "auprc_ci95": [round(float(np.percentile(b_auprc, 2.5)), 4), round(float(np.percentile(b_auprc, 97.5)), 4)],
        "delta_auroc_cr2_minus_unipolar_v2": round(fold10_regimes["bipolar_cr2"]["auroc"] - fold10_regimes["unipolar_v2"]["auroc"], 4),
        "delta_auroc_cr2_minus_unipolar_v2_ci95": [
            round(float(np.percentile(b_diff_v2, 2.5)), 4),
            round(float(np.percentile(b_diff_v2, 97.5)), 4),
        ],
    }

    # Commercial smartwatch empirical Bode transfer functions (PhysioNet 10.13026/g59m-vn30)
    smartwatch_dsp = {}
    if include_smartwatches:
        print("  [3/3] Evaluating paired harmonic-masked Bode filters across 4 commercial smartwatches...", flush=True)
        sw_root = ensure_smartwatch_benchmark(cache_dir)
        tfs = estimate_smartwatch_transfer_functions(sw_root)
        label_map = {
            "applewatch_serie9": "Apple Watch Series 9",
            "samsunggalaxy6": "Samsung Galaxy Watch 6",
            "fitbitsense2": "Fitbit Sense 2",
            "withingsscanwatch": "Withings ScanWatch",
        }
        with ProgressBar(total=len(label_map), desc="Smartwatch Bode Fold-10 evaluation", unit="watches") as pbar:
            for dslug, dname in label_map.items():
                tf = tfs[dslug]
                x_512 = apply_transfer_function(x_te_cr2, tf["f_512"], tf["h_512"])
                x_2048_unm = apply_transfer_function(x_te_cr2, tf["f_2048"], tf["h_2048_unmasked"])
                x_2048_bode = apply_transfer_function(x_te_cr2, tf["f_2048"], tf["h_2048_paired_bode"])
                smartwatch_dsp[dslug] = {
                    "device_name": dname,
                    "interharmonic_noisefloor_bin_pct_012_2hz": tf["interharmonic_noisefloor_bin_pct"],
                    "paired_bode_gain_045_085hz": tf["bode_gain_045_085hz"],
                    "welch_512_049hz": evaluate_three_zone(
                        y_te, infer_ensemble(models, x_512, device), compute_strip_sqis(x_512, "mean"), p_safe_05, p_alert_05
                    ),
                    "welch_2048_unmasked_0122hz": evaluate_three_zone(
                        y_te, infer_ensemble(models, x_2048_unm, device), compute_strip_sqis(x_2048_unm, "mean"), p_safe_05, p_alert_05
                    ),
                    "paired_harmonic_bode_0122hz": evaluate_three_zone(
                        y_te, infer_ensemble(models, x_2048_bode, device), compute_strip_sqis(x_2048_bode, "mean"), p_safe_05, p_alert_05
                    ),
                }
                pbar.update(1, postfix=dname)

    # Symptomatic triage yield per 1,000 episodic chest-pain scans
    m_cr2 = fold10_regimes["bipolar_cr2"]
    c_cr2 = m_cr2["counts"]
    sens_marg = c_cr2["tp"] / float(m_cr2["n_pos"])
    fnr_marg = c_cr2["fn"] / float(m_cr2["n_pos"])
    fpr_marg = c_cr2["fp"] / float(m_cr2["n_neg"])
    tnr_marg = c_cr2["tn"] / float(m_cr2["n_neg"])
    triage_utility = {}
    for prev in (0.05, 0.10, 0.15, 0.001):
        n_d = 1000.0 * prev
        n_nd = 1000.0 * (1.0 - prev)
        tp_k, fn_k = n_d * sens_marg, n_d * fnr_marg
        fp_k, tn_k = n_nd * fpr_marg, n_nd * tnr_marg
        abst_k = 1000.0 - (tp_k + fn_k + fp_k + tn_k)
        abst_mi_k = n_d - (tp_k + fn_k)
        ppv_k = 100.0 * tp_k / (tp_k + fp_k)
        post_low_risk_pct = 100.0 * fn_k / (tn_k + fn_k)
        nb_pt10 = (tp_k / 1000.0) - (fp_k / 1000.0) * (0.10 / 0.90)
        triage_utility[f"prev_{100*prev:.1f}pct"] = {
            "pre_test_prev_pct": round(100.0 * prev, 1),
            "per_1000_tp_alert": round(tp_k, 1),
            "per_1000_fp_alert": round(fp_k, 1),
            "per_1000_abstain_total": round(abst_k, 1),
            "per_1000_abstain_mi": round(abst_mi_k, 1),
            "per_1000_tn_low_risk": round(tn_k, 1),
            "per_1000_fn_missed_mi": round(fn_k, 2),
            "alert_post_test_ppv_pct": round(ppv_k, 1),
            "low_risk_post_test_mi_prob_pct": round(post_low_risk_pct, 2),
            "low_risk_npv_pct": round(100.0 - post_low_risk_pct, 2),
            "net_benefit_at_10pct_threshold": round(nb_pt10, 4),
        }

    summary = {
        "demographics_ptbxl_v103": demographics,
        "fold9_2d_mondrian_thresholds": {
            "alpha_005": {"mod": [round(p_safe_05[0], 4), round(p_alert_05[0], 4)], "high": [round(p_safe_05[1], 4), round(p_alert_05[1], 4)]},
            "alpha_0025": {
                "mod": [round(p_safe_025[0], 4), round(p_alert_025[0], 4)],
                "high": [round(p_safe_025[1], 4), round(p_alert_025[1], 4)],
            },
        },
        "fold10_regimes": fold10_regimes,
        "sqi_min_aggregation_sensitivity": sqi_min_sensitivity,
        "fold10_acute_vs_chronic": acute_vs_chronic,
        "fold10_probability_calibration": {
            "raw_pos_weight_440": cal_raw,
            "fold9_prior_intercept_shift": round(a_f9, 4),
            "fold9_intercept_recalibrated": cal_prior_adj,
        },
        "fold10_sex_age_subgroups": fairness_f10,
        "table4_repeat_scan_0db": repeat_table,
        "fold10_bootstrap_1000": bootstrap_f10,
        "dsp_g59m_vn30_simulator_audit": {
            "watches": smartwatch_dsp,
        },
        "symptomatic_vs_screening_utility_per_1000": triage_utility,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ptbxl_internal_and_smartwatch_bode.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_synchronous_controls_suite(cache_dir: str, weights_dir: str, device: torch.device) -> dict:
    """Evaluate matched-backbone 250 Hz synchronous controls (unipolar 10 s and bipolar 3.33 s) under asynchronous shift."""
    df = ensure_ptbxl_metadata(cache_dir)
    ptb = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    nstdb = ensure_nstdb_250hz(cache_dir)
    sync_unipolar, sync_bipolar = load_sync_controls(os.path.join(weights_dir, "syncwatchnet_control.pt"), device)

    x5 = ptb["X5"]
    fold_arr = ptb["fold"]
    y_all = df[df["strat_fold"].isin([9, 10])]["is_mi"].values.astype(np.int64)
    idx_cal = np.where(fold_arr == 9)[0]
    idx_te = np.where(fold_arr == 10)[0]
    y_cal, y_te = y_all[idx_cal], y_all[idx_te]

    # 1. Unipolar 10 s matched 250 Hz synchronous control
    rng_c = np.random.default_rng(1501)
    sp_c, sn_c = [], []
    x_cal_v2 = x5[idx_cal][:, [0, 1, 3]]
    snrs_c = (None, 12.0, 6.0, 0.0)
    with ProgressBar(total=len(snrs_c), desc="SyncWatchNet-Unipolar Fold-9 cal", unit="SNR") as pbar:
        for snr in snrs_c:
            xc = mix_nstdb_noise(x_cal_v2, snr, rng_c, nstdb)
            pc = infer_ensemble(sync_unipolar, xc, device)
            sqc = compute_strip_sqis(xc, "mean")
            for i in range(len(y_cal)):
                if sqc[i] < SQI_LOW:
                    continue
                if y_cal[i] == 1:
                    sp_c.append(1.0 - float(pc[i]))
                else:
                    sn_c.append(float(pc[i]))
            pbar.update(1, postfix="clean" if snr is None else f"{int(snr)}dB")
    p_safe_1d = float(np.clip(1.0 - np.quantile(sp_c, 0.95), 0.03, 0.45))
    p_alert_1d = float(np.clip(np.quantile(sn_c, 0.95), 0.55, 0.97))

    def _roll_async(x3: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = x3.copy()
        for i in range(len(out)):
            out[i, 1] = np.roll(out[i, 1], int(rng.integers(350, 1250)))
            out[i, 2] = np.roll(out[i, 2], int(rng.integers(500, 1800)))
        return out

    def _add_hum_dropout(x3: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = x3.copy()
        t = np.arange(FULL_LEN, dtype=np.float32) / float(FS)
        for i in range(len(out)):
            for c in range(3):
                out[i, c] += 0.08 * np.sin(2.0 * np.pi * 60.0 * t + rng.uniform(0, 2 * np.pi))
            dc = int(rng.integers(0, 3))
            ds = int(rng.integers(250, 1800))
            out[i, dc, ds : ds + 375] = 0.0
        return out

    rng_t = np.random.default_rng(1502)
    x_te_v2 = x5[idx_te][:, [0, 1, 3]]
    x_te_v3 = x5[idx_te][:, [0, 1, 4]]
    x_async = _roll_async(x_te_v2, rng_t)
    x_drop = _add_hum_dropout(x_te_v2, rng_t)
    x_0db = mix_nstdb_noise(x_async, 0.0, rng_t, nstdb)
    x_cmb = mix_nstdb_noise(_roll_async(x_te_v3, rng_t), 6.0, rng_t, nstdb)

    unipolar_stress = {}
    uni_scenarios = (
        ("0_clean_synchronous", x_te_v2),
        ("1_sequential_async", x_async),
        ("3_dry_hum_dropout_sync", x_drop),
        ("4_async_0db_nstdb", x_0db),
        ("5_combo_async_v3_6db", x_cmb),
    )
    with ProgressBar(total=len(uni_scenarios), desc="SyncWatchNet-Unipolar Fold-10 eval", unit="regimes") as pbar:
        for sname, xin in uni_scenarios:
            p = infer_ensemble(sync_unipolar, xin, device)
            sq = compute_strip_sqis(xin, "mean")
            acc = (sq >= SQI_LOW) & ((p >= p_alert_1d) | (p <= p_safe_1d))
            pa = (sq >= SQI_LOW) & (p >= p_alert_1d)
            ps = (sq >= SQI_LOW) & (p <= p_safe_1d)
            unipolar_stress[sname] = {
                "auroc": round(calc_auroc(y_te, p), 4),
                "auprc": round(calc_auprc(y_te, p), 4),
                "cov": round(100.0 * float(acc.mean()), 1),
                "marg_fa": round(100.0 * float(pa[y_te == 0].mean()), 1),
                "marg_miss": round(100.0 * float(ps[y_te == 1].mean()), 1),
                "sel_fa": round(100.0 * float(pa[acc & (y_te == 0)].mean()), 1) if (acc & (y_te == 0)).any() else 0.0,
                "sel_miss": round(100.0 * float(ps[acc & (y_te == 1)].mean()), 1) if (acc & (y_te == 1)).any() else 0.0,
                "npv": round(100.0 * float((y_te[ps] == 0).mean()), 1) if ps.any() else 100.0,
            }
            pbar.update(1, postfix=sname)

    # 2. Bipolar 3.33 s matched 250 Hz synchronous control
    x_cr = derive_bipolar_chest_leads(x5)
    x_cal_sync3 = x_cr[idx_cal][:, [0, 1, 3], :SEG_LEN]
    ps2_2d, pa2_2d, _, _, _ = calibrate_fold9_2d_mondrian(sync_bipolar, x_cal_sync3, y_cal, nstdb, device)

    x_te_sync3 = x_cr[idx_te][:, [0, 1, 3], :SEG_LEN]
    x_te_seq3 = slice_sequential_windows(x_cr[idx_te][:, [0, 1, 3]])
    x_te_seq3_cmb = mix_nstdb_noise(slice_sequential_windows(x_cr[idx_te][:, [0, 1, 4]]), 6.0, np.random.default_rng(1777), nstdb)

    bipolar_sync_vs_seq = {}
    bip_scenarios = (
        ("synchronous_3_33s_cr2", x_te_sync3),
        ("disjoint_sequential_3_33s_cr2", x_te_seq3),
        ("disjoint_sequential_cr3_6db", x_te_seq3_cmb),
    )
    with ProgressBar(total=len(bip_scenarios), desc="SyncWatchNet Bipolar Fold-10 eval", unit="regimes") as pbar:
        for cname, xin in bip_scenarios:
            bipolar_sync_vs_seq[cname] = evaluate_three_zone(
                y_te, infer_ensemble(sync_bipolar, xin, device), compute_strip_sqis(xin, "mean"), ps2_2d, pa2_2d
            )
            pbar.update(1, postfix=cname)

    return {
        "unipolar_10s_matched_250hz_sync_control": unipolar_stress,
        "bipolar_3_33s_matched_250hz_sync_control": bipolar_sync_vs_seq,
    }


def run_external_and_controls_suite(cache_dir: str, weights_dir: str, out_dir: str, device: torch.device) -> dict:
    """Reproduce complete 45,150-record Chapman-Shaoxing-Ningbo zero-shot validation and synchronous control benchmarks."""
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    nstdb = ensure_nstdb_250hz(cache_dir)

    x_cr_ptb = derive_bipolar_chest_leads(ptb["X5"])
    idx_cal = np.where(ptb["fold"] == 9)[0]
    y_cal = df_ptb[df_ptb["strat_fold"].isin([9, 10])]["is_mi"].values.astype(np.int64)[idx_cal]

    models, _ = load_checkpoint(os.path.join(weights_dir, "asyncwatchnet_bipolar.pt"), device)
    p_safe_05, p_alert_05, _, _, p_cal_clean = calibrate_fold9_2d_mondrian(
        models, slice_sequential_windows(x_cr_ptb[idx_cal][:, [0, 1, 3]]), y_cal, nstdb, device
    )
    fold9_prior_shift = calc_probability_calibration(y_cal, p_cal_clean)["citl_intercept"]

    chap_data, snomed_df = ensure_chapman_45k_cr2_250hz(cache_dir)
    x_cr2_all = chap_data["X_cr2"].astype(np.float32)
    age_ext = chap_data["age"]
    sex_ext = chap_data["sex"]
    dx_ext = chap_data["dx"]
    n_ext = len(x_cr2_all)

    code_to_name = {
        str(r.get("Snomed_CT", "")).strip(): f"{r.get('Acronym Name', '')} ({r.get('Full Name', '')})"
        for _, r in snomed_df.iterrows()
        if str(r.get("Snomed_CT", "")).strip()
    }

    dx_sets = [set(str(s).split(",")) - {""} for s in dx_ext]
    y_mi = np.array([1 if ("164865005" in s) else 0 for s in dx_sets], dtype=np.int64)
    y_pure_sr = np.array([1 if (s == {"426783006"}) else 0 for s in dx_sets], dtype=np.int64)

    ste_c, stdd_c, sttc_c = {"164930006", "164931005"}, {"429622005"}, {"428750005"}
    twc_c = {"164934002", "426177001", "164861001", "54329005", "57054005", "70422006"}
    lbbb_c, lvh_c, rbbb_c = {"164909002", "698252002"}, {"164873001"}, {"59118001"}

    has_ste = np.array([bool(s & ste_c) for s in dx_sets], dtype=bool)
    has_stdd = np.array([bool(s & stdd_c) for s in dx_sets], dtype=bool)
    has_sttc = np.array([bool(s & sttc_c) for s in dx_sets], dtype=bool)
    has_twc = np.array([bool(s & twc_c) for s in dx_sets], dtype=bool)
    has_lbbb = np.array([bool(s & lbbb_c) for s in dx_sets], dtype=bool)
    has_lvh = np.array([bool(s & lvh_c) for s in dx_sets], dtype=bool)
    has_rbbb = np.array([bool(s & rbbb_c) for s in dx_sets], dtype=bool)
    has_any_ischemic_stt = has_ste | has_stdd | has_sttc | has_twc
    has_any_mimic_or_stt = has_any_ischemic_stt | has_lbbb | has_lvh | has_rbbb

    valid_ages = age_ext[~np.isnan(age_ext)]
    known_sex = sex_ext[sex_ext >= 0]
    chapman_demographics = {
        "n_records_in_archive": int(chap_data["n_hea_total"][0]),
        "n_excluded_short_or_corrupt": int(chap_data["n_excluded"][0]),
        "n_evaluated": int(n_ext),
        "n_strict_mi_164865005": int(y_mi.sum()),
        "mi_prevalence_pct": round(100.0 * float(y_mi.mean()), 3),
        "n_pure_sinus_426783006": int(y_pure_sr.sum()),
        "age_median": round(float(np.median(valid_ages)), 1),
        "age_iqr": [round(float(np.percentile(valid_ages, 25)), 1), round(float(np.percentile(valid_ages, 75)), 1)],
        "age_ge65_pct": round(100.0 * float((valid_ages >= 65.0).mean()), 1),
        "female_n": int((sex_ext == 1).sum()),
        "female_pct": round(100.0 * float((known_sex == 1).mean()), 1),
        "non_mi_controls_with_ste": int(((y_mi == 0) & has_ste).sum()),
        "non_mi_controls_with_stdd": int(((y_mi == 0) & has_stdd).sum()),
        "non_mi_controls_with_sttc": int(((y_mi == 0) & has_sttc).sum()),
        "non_mi_controls_with_twc_isc": int(((y_mi == 0) & has_twc).sum()),
        "non_mi_controls_with_lbbb": int(((y_mi == 0) & has_lbbb).sum()),
        "non_mi_controls_with_lvh": int(((y_mi == 0) & has_lvh).sum()),
        "non_mi_controls_with_rbbb": int(((y_mi == 0) & has_rbbb).sum()),
    }

    p_clean = infer_ensemble(models, x_cr2_all, device, batch_size=512, desc="Chapman 45k clean inference")
    sq_clean = compute_strip_sqis(x_cr2_all, "mean", desc="Chapman 45k clean Beat-SQI")

    rng_6 = np.random.default_rng(43)
    p_6db_parts, sq_6db_parts = [], []
    with ProgressBar(total=n_ext, desc="Chapman 45k +6 dB NSTDB eval", unit="ECGs") as pbar:
        for start in range(0, n_ext, 2048):
            xb = mix_nstdb_noise(x_cr2_all[start : start + 2048], 6.0, rng_6, nstdb)
            p_6db_parts.append(infer_ensemble(models, xb, device, batch_size=512))
            sq_6db_parts.append(compute_strip_sqis(xb, "mean"))
            pbar.update(len(xb))
    p_6db = np.concatenate(p_6db_parts)
    sq_6db = np.concatenate(sq_6db_parts)

    def _audit_regime(probs: np.ndarray, sqis: np.ndarray) -> dict:
        base = evaluate_three_zone(y_mi, probs, sqis, p_safe_05, p_alert_05)
        sr_mask = (y_mi == 1) | (y_pure_sr == 1)
        sr_ref = evaluate_three_zone(y_mi[sr_mask], probs[sr_mask], sqis[sr_mask], p_safe_05, p_alert_05)
        no_stt_mask = (y_mi == 1) | (~has_any_ischemic_stt)
        no_stt_ref = evaluate_three_zone(y_mi[no_stt_mask], probs[no_stt_mask], sqis[no_stt_mask], p_safe_05, p_alert_05)

        _, palert, _ = apply_2d_mondrian(probs, sqis, p_safe_05, p_alert_05)
        fa_mask = (y_mi == 0) & palert
        n_fa = int(fa_mask.sum())
        tag_counter: Counter = Counter()
        for idx in np.where(fa_mask)[0]:
            for c in dx_sets[idx]:
                tag_counter[c] += 1
        top_tags = [
            {"snomed": code, "name": code_to_name.get(code, "Unknown"), "count": cnt, "pct_of_fa": round(100.0 * cnt / max(n_fa, 1), 1)}
            for code, cnt in tag_counter.most_common(12)
        ]
        base["vs_pure_sinus_secondary"] = {"auroc": sr_ref["auroc"]}
        base["excluding_unlabelled_stt_controls"] = {
            "n_controls": no_stt_ref["n_neg"],
            "auroc": no_stt_ref["auroc"],
            "auprc": no_stt_ref["auprc"],
            "marg_fa_pct": no_stt_ref["marg_fa_pct"],
            "sel_fa_pct": no_stt_ref["sel_fa_pct"],
            "lr_pos": no_stt_ref["lr_pos"],
            "lr_neg": no_stt_ref["lr_neg"],
            "counts": no_stt_ref["counts"],
            "decision_rate_pct": no_stt_ref["decision_rate_pct"],
            "conformal_mi_coverage_pct": no_stt_ref["conformal_mi_coverage_pct"],
            "marg_miss_pct": no_stt_ref["marg_miss_pct"],
            "lr_abst": no_stt_ref["lr_abst"],
        }
        base["false_alarm_pathology_audit"] = {
            "n_false_alarms_total": n_fa,
            "with_ste_164930006": {"n": int((fa_mask & has_ste).sum()), "pct": round(100.0 * float((fa_mask & has_ste).sum()) / max(n_fa, 1), 1)},
            "with_stdd_429622005": {"n": int((fa_mask & has_stdd).sum()), "pct": round(100.0 * float((fa_mask & has_stdd).sum()) / max(n_fa, 1), 1)},
            "with_sttc_428750005": {"n": int((fa_mask & has_sttc).sum()), "pct": round(100.0 * float((fa_mask & has_sttc).sum()) / max(n_fa, 1), 1)},
            "with_twc_or_isc": {"n": int((fa_mask & has_twc).sum()), "pct": round(100.0 * float((fa_mask & has_twc).sum()) / max(n_fa, 1), 1)},
            "with_any_ischemic_stt": {
                "n": int((fa_mask & has_any_ischemic_stt).sum()),
                "pct": round(100.0 * float((fa_mask & has_any_ischemic_stt).sum()) / max(n_fa, 1), 1),
            },
            "with_lbbb": {"n": int((fa_mask & has_lbbb).sum()), "pct": round(100.0 * float((fa_mask & has_lbbb).sum()) / max(n_fa, 1), 1)},
            "with_lvh": {"n": int((fa_mask & has_lvh).sum()), "pct": round(100.0 * float((fa_mask & has_lvh).sum()) / max(n_fa, 1), 1)},
            "with_rbbb": {"n": int((fa_mask & has_rbbb).sum()), "pct": round(100.0 * float((fa_mask & has_rbbb).sum()) / max(n_fa, 1), 1)},
            "with_any_ischemic_stt_or_mimic": {
                "n": int((fa_mask & has_any_mimic_or_stt).sum()),
                "pct": round(100.0 * float((fa_mask & has_any_mimic_or_stt).sum()) / max(n_fa, 1), 1),
            },
            "top_12_snomed_codes_in_fa": top_tags,
        }
        return base

    chap_clean_res = _audit_regime(p_clean, sq_clean)
    chap_6db_res = _audit_regime(p_6db, sq_6db)

    rng_b = np.random.default_rng(2028)
    pos_idx = np.where(y_mi == 1)[0]
    neg_idx = np.where(y_mi == 0)[0]
    b_auc_c, b_auprc_c, b_auc_6, b_auprc_6 = [], [], [], []
    with ProgressBar(total=1000, desc="Chapman 45k 1,000-iter bootstrap", unit="iter") as pbar:
        for b_idx in range(1000):
            sp = rng_b.choice(pos_idx, len(pos_idx), replace=True)
            sn = rng_b.choice(neg_idx, len(neg_idx), replace=True)
            bi = np.concatenate([sp, sn])
            yb = y_mi[bi]
            b_auc_c.append(calc_auroc(yb, p_clean[bi]))
            b_auprc_c.append(calc_auprc(yb, p_clean[bi]))
            b_auc_6.append(calc_auroc(yb, p_6db[bi]))
            b_auprc_6.append(calc_auprc(yb, p_6db[bi]))
            if (b_idx + 1) % 50 == 0:
                pbar.update(50)

    chap_clean_res["auroc_ci95"] = [round(float(np.percentile(b_auc_c, 2.5)), 4), round(float(np.percentile(b_auc_c, 97.5)), 4)]
    chap_clean_res["auprc_ci95"] = [round(float(np.percentile(b_auprc_c, 2.5)), 4), round(float(np.percentile(b_auprc_c, 97.5)), 4)]
    chap_6db_res["auroc_ci95"] = [round(float(np.percentile(b_auc_6, 2.5)), 4), round(float(np.percentile(b_auc_6, 97.5)), 4)]
    chap_6db_res["auprc_ci95"] = [round(float(np.percentile(b_auprc_6, 2.5)), 4), round(float(np.percentile(b_auprc_6, 97.5)), 4)]

    chap_fairness = {}
    for gname, gmask in (
        ("female", sex_ext == 1),
        ("male", sex_ext == 0),
        ("age_lt65", (~np.isnan(age_ext)) & (age_ext < 65.0)),
        ("age_ge65", (~np.isnan(age_ext)) & (age_ext >= 65.0)),
    ):
        chap_fairness[gname] = evaluate_three_zone(y_mi[gmask], p_clean[gmask], sq_clean[gmask], p_safe_05, p_alert_05)

    logits_ext = np.log(np.clip(p_clean, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(p_clean, 1e-6, 1.0 - 1e-6)))
    p_ext_f9prior = 1.0 / (1.0 + np.exp(-np.clip(fold9_prior_shift + logits_ext, -30.0, 30.0)))
    chap_prob_cal = {
        "raw_pos_weight_scores": calc_probability_calibration(y_mi, p_clean),
        "german_fold9_calibrated_probs_under_prevalence_shift": calc_probability_calibration(y_mi, p_ext_f9prior),
        "note": (
            "Under 68x prevalence shift (18.4% PTB-XL -> 0.27% Chapman), unadjusted posterior probabilities necessarily "
            "over-predict absolute risk (calibration-in-the-large shift), whereas class-conditional 2D Mondrian quantiles "
            "condition separately on Y=1 and Y=0 and remain mathematically invariant to disease prevalence."
        ),
    }

    sync_res = run_synchronous_controls_suite(cache_dir, weights_dir, device)

    out_json = {
        "matched_250hz_synchronous_controls": sync_res,
        "chapman_full_demographics": chapman_demographics,
        "chapman_full_clean_async": chap_clean_res,
        "chapman_full_6db_nstdb_async": chap_6db_res,
        "chapman_full_sex_age_subgroups": chap_fairness,
        "chapman_full_probability_calibration": chap_prob_cal,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "chapman_external_and_sync_controls.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    return out_json


def run_unipolar_stress_suite(cache_dir: str, weights_dir: str, out_dir: str, device: torch.device) -> dict:
    """Reproduce AsyncWatchNet-Unipolar (3-seed, 250 Hz, 10 s I/III/V2) Fold-10 stress benchmark."""
    df = ensure_ptbxl_metadata(cache_dir)
    ptb = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    nstdb = ensure_nstdb_250hz(cache_dir)
    models, _ = load_checkpoint(os.path.join(weights_dir, "asyncwatchnet_unipolar.pt"), device)

    x5 = ptb["X5"]
    fold_arr = ptb["fold"]
    df_f910 = df[df["strat_fold"].isin([9, 10])].copy()
    y_all = df_f910["is_mi"].values.astype(np.int64)
    ac_all = df_f910["is_acute"].values.astype(np.int64)
    idx_cal = np.where(fold_arr == 9)[0]
    idx_te = np.where(fold_arr == 10)[0]
    y_cal, y_te, ac_te = y_all[idx_cal], y_all[idx_te], ac_all[idx_te]

    rng_c = np.random.default_rng(1501)
    sp_c, sn_c = [], []
    x_cal_v2 = x5[idx_cal][:, [0, 1, 3]]
    for snr in (None, 12.0, 6.0, 0.0):
        xc = mix_nstdb_noise(x_cal_v2, snr, rng_c, nstdb)
        pc = infer_ensemble(models, xc, device)
        sqc = compute_strip_sqis(xc, "mean")
        for i in range(len(y_cal)):
            if sqc[i] < SQI_LOW:
                continue
            if y_cal[i] == 1:
                sp_c.append(1.0 - float(pc[i]))
            else:
                sn_c.append(float(pc[i]))
    p_safe = float(np.clip(1.0 - np.quantile(sp_c, 0.95), 0.03, 0.45))
    p_alert = float(np.clip(np.quantile(sn_c, 0.95), 0.55, 0.97))

    def _roll_async(x3: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = x3.copy()
        for i in range(len(out)):
            out[i, 1] = np.roll(out[i, 1], int(rng.integers(350, 1250)))
            out[i, 2] = np.roll(out[i, 2], int(rng.integers(500, 1800)))
        return out

    def _add_hum_dropout(x3: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = x3.copy()
        t = np.arange(FULL_LEN, dtype=np.float32) / float(FS)
        for i in range(len(out)):
            for c in range(3):
                out[i, c] += 0.08 * np.sin(2.0 * np.pi * 60.0 * t + rng.uniform(0, 2 * np.pi))
            dc = int(rng.integers(0, 3))
            ds = int(rng.integers(250, 1800))
            out[i, dc, ds : ds + 375] = 0.0
        return out

    rng_t = np.random.default_rng(1502)
    x_te_v2 = x5[idx_te][:, [0, 1, 3]]
    x_te_v1 = x5[idx_te][:, [0, 1, 2]]
    x_te_v3 = x5[idx_te][:, [0, 1, 4]]
    scenarios = (
        ("0_clean_baseline", x_te_v2),
        ("1_sequential_async_watch", _roll_async(x_te_v2, rng_t)),
        ("2a_chest_drift_v2_to_v1", x_te_v1),
        ("2b_chest_drift_v2_to_v3", x_te_v3),
        ("3_dry_hum_and_dropout", _add_hum_dropout(x_te_v2, rng_t)),
        ("4_async_0db_heavy_nstdb", mix_nstdb_noise(_roll_async(x_te_v2, rng_t), 0.0, rng_t, nstdb)),
        ("5_combo_async_v3_6db_nstdb", mix_nstdb_noise(_roll_async(x_te_v3, rng_t), 6.0, rng_t, nstdb)),
    )

    stress: Dict[str, dict] = {}
    p_clean = None
    with ProgressBar(total=len(scenarios), desc="AsyncWatchNet-Unipolar Fold-10 stress", unit="regimes") as pbar:
        for sname, xin in scenarios:
            p = infer_ensemble(models, xin, device)
            if sname == "0_clean_baseline":
                p_clean = p
            sq = compute_strip_sqis(xin, "mean")
            acc = (sq >= SQI_LOW) & ((p >= p_alert) | (p <= p_safe))
            pa = (sq >= SQI_LOW) & (p >= p_alert)
            ps = (sq >= SQI_LOW) & (p <= p_safe)
            thr90 = float(np.quantile(p[y_te == 0], 0.90))
            stress[sname] = {
                "auroc": round(calc_auroc(y_te, p), 4),
                "sens90": round(100.0 * float((p[y_te == 1] >= thr90).mean()), 1),
                "conf1_cov": round(100.0 * float(acc.mean()), 1),
                "conf1_fpr": round(100.0 * float(pa[acc & (y_te == 0)].mean()), 1) if (acc & (y_te == 0)).any() else 0.0,
                "conf1_fnr": round(100.0 * float(ps[acc & (y_te == 1)].mean()), 1) if (acc & (y_te == 1)).any() else 0.0,
                "npv": round(100.0 * float((y_te[ps] == 0).mean()), 1) if ps.any() else 100.0,
            }
            pbar.update(1, postfix=sname)

    assert p_clean is not None
    ac_mask = (y_te == 0) | (ac_te == 1)
    ch_mask = (y_te == 0) | ((y_te == 1) & (ac_te == 0))
    out_json = {
        "experiment": "asyncwatchnet_unipolar_250hz_stress_benchmark",
        "model": "AsyncWatchNet-Unipolar (3-seed ensemble, 250 Hz, I/III/V2)",
        "conformal_fold9": {"sqi_min": SQI_LOW, "p_safe_normal": round(p_safe, 3), "p_high_alert": round(p_alert, 3)},
        "fold10_stress_benchmark": stress,
        "acute_vs_chronic_mi_fold10": {
            "acute_subacute_mi": {"n": int(ac_te.sum()), "auroc": round(calc_auroc(y_te[ac_mask], p_clean[ac_mask]), 4)},
            "old_chronic_mi": {"n": int(((y_te == 1) & (ac_te == 0)).sum()), "auroc": round(calc_auroc(y_te[ch_mask], p_clean[ch_mask]), 4)},
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "unipolar_stress_benchmark.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    return out_json


class _SEBlock1D(torch.nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc1 = torch.nn.Linear(ch, max(ch // r, 8))
        self.fc2 = torch.nn.Linear(max(ch // r, 8), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(torch.nn.functional.silu(self.fc1(x.mean(dim=-1))))).unsqueeze(-1)
        return x * w


class _ResBlock1D(torch.nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, drop: float = 0.1):
        super().__init__()
        self.conv1 = torch.nn.Conv1d(c_in, c_out, 7, stride=stride, padding=3, bias=False)
        self.bn1 = torch.nn.BatchNorm1d(c_out)
        self.conv2 = torch.nn.Conv1d(c_out, c_out, 7, stride=1, padding=3, bias=False)
        self.bn2 = torch.nn.BatchNorm1d(c_out)
        self.se = _SEBlock1D(c_out)
        self.drop = torch.nn.Dropout(drop)
        self.short = torch.nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.short = torch.nn.Sequential(
                torch.nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                torch.nn.BatchNorm1d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(torch.nn.functional.silu(self.bn1(self.conv1(x))))
        h = self.se(self.bn2(self.conv2(h)))
        return torch.nn.functional.silu(h + self.short(x))


class _SEResNet1D(torch.nn.Module):
    """100 Hz SE-ResNet1D-18 baseline used for 12-lead hospital ceiling and 1-lead wrist smartwatch comparisons."""

    def __init__(self, in_ch: int = 12):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv1d(in_ch, 48, 11, stride=2, padding=5, bias=False),
            torch.nn.BatchNorm1d(48),
            torch.nn.SiLU(),
        )
        self.layer1 = torch.nn.Sequential(_ResBlock1D(48, 64, 2), _ResBlock1D(64, 64, 1))
        self.layer2 = torch.nn.Sequential(_ResBlock1D(64, 128, 2), _ResBlock1D(128, 128, 1))
        self.layer3 = torch.nn.Sequential(_ResBlock1D(128, 192, 2), _ResBlock1D(192, 192, 1))
        self.layer4 = torch.nn.Sequential(_ResBlock1D(192, 256, 2), _ResBlock1D(256, 256, 1))
        self.head = torch.nn.Sequential(
            torch.nn.Linear(512, 128),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.25),
            torch.nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)).squeeze(-1)


def _empirical_roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray, n_grid: int = 160) -> dict:
    """Compute exact empirical ROC staircase and sample a dense, low-FPR-enriched operating-point grid."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]

    distinct_idx = np.where(np.diff(p_sorted))[0]
    thr_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1 + thr_idx) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / float(max((y == 0).sum(), 1))
    tpr = tps / float(max((y == 1).sum(), 1))

    # Dense FPR grid enriched in the clinical low-FPR region [0, 0.30]
    g_low = np.linspace(0.0, 0.30, n_grid // 2 + 1)
    g_high = np.linspace(0.30, 1.0, n_grid - len(g_low) + 2)[1:]
    fpr_grid = np.unique(np.round(np.concatenate([[0.0, 0.048, 0.05, 0.065, 0.10, 0.20, 0.28], g_low, g_high, [1.0]]), 4))
    tpr_interp = np.interp(fpr_grid, fpr, tpr)

    sens_5 = round(100.0 * float(np.interp(0.05, fpr, tpr)), 1)
    sens_10 = round(100.0 * float(np.interp(0.10, fpr, tpr)), 1)
    return {
        "n_ecgs": int(len(y)),
        "n_mi": int((y == 1).sum()),
        "auroc": round(calc_auroc(y, p), 4),
        "auprc": round(calc_auprc(y, p), 4),
        "sens_at_95spec_pct": sens_5,
        "sens_at_90spec_pct": sens_10,
        "points": [[round(float(fx), 4), round(float(ty), 4)] for fx, ty in zip(fpr_grid, tpr_interp)],
    }


def _train_100hz_seresnet_baseline(
    x12_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    leads: list[int],
    nstdb_250: Dict[str, np.ndarray],
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    """Train exact 12-epoch 100 Hz SE-ResNet1D-18 baseline on Folds 1-8 (selected on Fold 9) and return Fold-10 probabilities."""
    idx_tr = np.where(folds <= 8)[0]
    idx_cal = np.where(folds == 9)[0]
    idx_te = np.where(folds == 10)[0]

    def _resamp_100(arr_250: np.ndarray) -> torch.Tensor:
        n_out = int(arr_250.shape[1] * 100 / 250)
        grid = np.linspace(0, arr_250.shape[1] - 1, n_out)
        src = np.arange(arr_250.shape[1])
        c0 = np.interp(grid, src, arr_250[0]).astype(np.float32)
        c1 = np.interp(grid, src, arr_250[1]).astype(np.float32)
        c0 = (c0 - c0.mean()) / (c0.std() + 1e-6)
        c1 = (c1 - c1.mean()) / (c1.std() + 1e-6)
        return torch.from_numpy(np.stack([c0, c1], axis=0)).to(device)

    em_t = _resamp_100(nstdb_250["em"])
    ma_t = _resamp_100(nstdb_250["ma"])
    bw_t = _resamp_100(nstdb_250["bw"])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_sub = x12_all[:, leads, :]
    in_ch = len(leads)

    x_tr_t = torch.from_numpy(x_sub[idx_tr]).to(device)
    y_tr_t = torch.from_numpy(y_all[idx_tr].astype(np.float32)).to(device)
    x_cal_np = x_sub[idx_cal] - x_sub[idx_cal].mean(axis=-1, keepdims=True)
    x_te_np = x_sub[idx_te] - x_sub[idx_te].mean(axis=-1, keepdims=True)
    x_cal_t = torch.from_numpy(x_cal_np).to(device)
    x_te_t = torch.from_numpy(x_te_np).to(device)

    model = _SEResNet1D(in_ch).to(device)
    pos_w = torch.tensor(
        [(len(idx_tr) - y_all[idx_tr].sum()) / max(y_all[idx_tr].sum(), 1)],
        dtype=torch.float32,
        device=device,
    )
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)

    best_auc, best_st = 0.0, None
    n_tr = len(idx_tr)
    t_off = torch.arange(1000, device=device).view(1, 1, 1000)
    l_n = em_t.shape[1] - 1001
    cp_idx = torch.tensor([ld & 1 for ld in leads], dtype=torch.long, device=device).view(1, in_ch, 1)
    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.float16 if device.type == "mps" else torch.bfloat16
    for _ in range(12):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_tr)).long().to(device)
        for st in range(0, n_tr, 256):
            bi = perm[st : st + 256]
            xb = x_tr_t[bi].clone()
            bsz = len(bi)
            nm = np.where(rng.random(bsz) < 0.50)[0]
            if len(nm) > 0:
                bn = len(nm)
                snrs = torch.from_numpy(rng.choice(np.array([18.0, 12.0, 6.0], dtype=np.float32), size=bn)).to(device)
                starts = torch.from_numpy(rng.integers(0, l_n, size=(3, bn, in_ch, 1))).long().to(device)
                ns = (
                    0.55 * em_t[cp_idx, starts[0] + t_off]
                    + 0.30 * ma_t[cp_idx, starts[1] + t_off]
                    + 0.15 * bw_t[cp_idx, starts[2] + t_off]
                )
                nt = ns / (ns.std(dim=-1, keepdim=True) + 1e-6)
                it = torch.from_numpy(nm).long().to(device)
                sp = (xb[it] ** 2).mean(dim=(1, 2), keepdim=True) + 1e-8
                xb[it] = xb[it] + torch.sqrt(sp / (10.0 ** (snrs.view(bn, 1, 1) / 10.0))) * nt
            xb = xb - xb.mean(dim=-1, keepdim=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = crit(model(xb), y_tr_t[bi])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            p_va = torch.sigmoid(model(x_cal_t)).float().cpu().numpy()
        auc = calc_auroc(y_all[idx_cal], p_va)
        if auc > best_auc:
            best_auc = auc
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_st is not None
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        return torch.sigmoid(model(x_te_t)).float().cpu().numpy()


def run_roc_curves_suite(cache_dir: str, weights_dir: str, out_dir: str, device: torch.device) -> dict:
    """Compute exact empirical ROC curves across 12-lead, 3-lead watch, 1-lead watch, collapsed sync, and 45k external cohorts."""
    df = ensure_ptbxl_metadata(cache_dir)
    ptb = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    nstdb = ensure_nstdb_250hz(cache_dir)

    y_all = df["is_mi"].values.astype(np.int64)
    folds = df["strat_fold"].values
    y_f910 = df[df["strat_fold"].isin([9, 10])]["is_mi"].values.astype(np.int64)
    idx_te_910 = np.where(ptb["fold"] == 10)[0]
    y_te = y_f910[idx_te_910]

    # 1. Sequential Bipolar 3-Lead AsyncWatchNet (I, III, CR2, disjoint 3.33 s) + 2D-Mondrian Selective Decided Set
    x_cr = derive_bipolar_chest_leads(ptb["X5"])
    idx_cal_910 = np.where(ptb["fold"] == 9)[0]
    x_cal_cr2 = slice_sequential_windows(x_cr[idx_cal_910][:, [0, 1, 3]])
    x_te_cr2 = slice_sequential_windows(x_cr[idx_te_910][:, [0, 1, 3]])
    async_models, _ = load_checkpoint(os.path.join(weights_dir, "asyncwatchnet_bipolar.pt"), device)
    p_safe_05, p_alert_05, _, _, _ = calibrate_fold9_2d_mondrian(
        async_models, x_cal_cr2, y_f910[idx_cal_910], nstdb, device
    )
    p_cr2 = infer_ensemble(async_models, x_te_cr2, device, desc="ROC: AsyncWatchNet Bipolar CR2")
    sq_cr2 = compute_strip_sqis(x_te_cr2, "mean")
    dec_mask, _, _ = apply_2d_mondrian(p_cr2, sq_cr2, p_safe_05, p_alert_05)

    # 2. Matched 250 Hz SyncWatchNet on Disjoint Sequential 3.33 s CR2 (collapsed) & Simultaneous 3.33 s CR2
    _, sync_bipolar = load_sync_controls(os.path.join(weights_dir, "syncwatchnet_control.pt"), device)
    p_sync_seq = infer_ensemble(sync_bipolar, x_te_cr2, device, desc="ROC: SyncWatchNet Disjoint Seq CR2")

    # 3. 100 Hz 12-Lead Hospital Ceiling & 1-Lead Wrist Smartwatch (Lead I)
    npz_12l = os.path.join(cache_dir, "ptbxl_all_12lead_100hz.npz")
    alt_npz_12l = os.path.join(os.path.dirname(os.path.abspath(cache_dir)), "..", "data_cache", "ptbxl_all_12lead_100hz.npz")
    if os.path.exists(npz_12l):
        x12 = np.load(npz_12l)["X12"]
    elif os.path.exists(alt_npz_12l):
        x12 = np.load(alt_npz_12l)["X12"]
    else:
        raw_dir = os.path.join(cache_dir, "ptbxl_raw")
        fnames = df["filename_hr"].values
        x12 = np.zeros((len(fnames), 12, 1000), dtype=np.float32)
        for i, rel in enumerate(fnames):
            raw = np.fromfile(os.path.join(raw_dir, rel + ".dat"), dtype="<i2").reshape(5000, 12)
            x12[i] = raw.reshape(1000, 5, 12).mean(axis=1).T.astype(np.float32) / 1000.0
        np.savez_compressed(npz_12l, X12=x12)

    print("  [ROC] Training/evaluating 12-lead hospital ceiling & 1-lead wrist watch baselines...", flush=True)
    p_12lead = _train_100hz_seresnet_baseline(x12, y_all, folds, list(range(12)), nstdb, device, seed=42)
    p_1lead = _train_100hz_seresnet_baseline(x12, y_all, folds, [0], nstdb, device, seed=42)

    # 4. External 45,150-patient Chapman-Shaoxing-Ningbo zero-shot sequential CR2
    alt_chap = os.path.join(os.path.dirname(os.path.abspath(cache_dir)), "..", "data_cache", "chapman_full_45k_cr2_250hz.npz")
    local_chap = os.path.join(cache_dir, "chapman_full_45k_cr2_250hz.npz")
    if not os.path.exists(local_chap) and os.path.exists(alt_chap):
        chap_npz = np.load(alt_chap, allow_pickle=True)
    else:
        chap_npz, _ = ensure_chapman_45k_cr2_250hz(cache_dir)
    x_chap = chap_npz["X_cr2"].astype(np.float32)
    y_chap = np.array([1 if ("164865005" in (set(str(s).split(",")) - {""})) else 0 for s in chap_npz["dx"]], dtype=np.int64)
    p_chap = infer_ensemble(async_models, x_chap, device, batch_size=512, desc="ROC: Chapman 45k Zero-Shot CR2")

    out_json = {
        "experiment": "empirical_roc_curves_fold10_and_chapman45k",
        "curves": {
            "asyncwatchnet_selective_decided_fold10": _empirical_roc_curve_points(y_te[dec_mask], p_cr2[dec_mask]),
            "hospital_12lead_fold10": _empirical_roc_curve_points(y_te, p_12lead),
            "asyncwatchnet_bipolar_cr2_fold10": _empirical_roc_curve_points(y_te, p_cr2),
            "chapman_45k_external_cr2": _empirical_roc_curve_points(y_chap, p_chap),
            "wrist_1lead_fold10": _empirical_roc_curve_points(y_te, p_1lead),
            "syncwatchnet_collapsed_seq_cr2_fold10": _empirical_roc_curve_points(y_te, p_sync_seq),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "roc_curves_fold10_and_external.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    return out_json
