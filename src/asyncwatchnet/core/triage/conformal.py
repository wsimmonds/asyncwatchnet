"""2D (Class x SQI) Mondrian Split Conformal Prediction, Simel 3-zone likelihood ratios, and biostatistics."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize

from ..signal.dsp import SQI_MID, SQI_PER_LEAD_FLOOR, mix_nstdb_noise

SQI_LOW = max(SQI_PER_LEAD_FLOOR, 2.0 / 3.0 + 0.05)

# Single source of truth for split-conformal & Best-SQI calibration defaults (shared by `train` and `recalibrate`).
DEFAULT_ALPHA_HEAD = 0.05
DEFAULT_ALPHA_UNION_STE_3L = 0.008
DEFAULT_ALPHA_UNION_ISCH_3L = 0.012
DEFAULT_ALPHA_UNION_STE_4L = 0.012
DEFAULT_ALPHA_UNION_ISCH_4L = 0.015
DEFAULT_ALPHA_VETO = 0.05
DEFAULT_SQI_FALLBACK_THR = 0.60
DEFAULT_SQI_MEAN_THR_4L = 0.82
DEFAULT_SQI_MEAN_THR_3L = 0.75


def calc_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U statistic with mid-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i, n = 0, len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    u = float(ranks[y_sorted == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def calc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact stepwise Average Precision (Area Under the Precision-Recall Curve)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thr_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thr_idxs].astype(np.float64)
    fps = (1 + thr_idxs - tps).astype(np.float64)
    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / float(n_pos)
    rec_diff = np.r_[rec[0], np.diff(rec)]
    return float(np.sum(rec_diff * prec))


def calc_probability_calibration(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute Brier score, logistic calibration-in-the-large, logistic calibration intercept/slope, and 10-bin ECE."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    brier = float(np.mean((p - y) ** 2))

    res_citl = minimize(
        lambda a: float(np.mean(np.log1p(np.exp(np.clip(a[0] + logits, -30.0, 30.0))) - y * np.clip(a[0] + logits, -30.0, 30.0))),
        x0=[0.0],
        method="BFGS",
    )
    res_ab = minimize(
        lambda ab: float(
            np.mean(
                np.log1p(np.exp(np.clip(ab[0] + ab[1] * logits, -30.0, 30.0)))
                - y * np.clip(ab[0] + ab[1] * logits, -30.0, 30.0)
            )
        ),
        x0=[0.0, 1.0],
        method="BFGS",
    )

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        m = (p >= bins[b]) & (p < bins[b + 1] if b < 9 else p <= bins[b + 1])
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean() - p[m].mean()))

    return {
        "brier": round(brier, 4),
        "mean_pred_prob": round(float(p.mean()), 4),
        "observed_prev": round(float(y.mean()), 4),
        "citl_intercept": round(float(res_citl.x[0]), 4),
        "cal_intercept": round(float(res_ab.x[0]), 4),
        "cal_slope": round(float(res_ab.x[1]), 4),
        "ece_10bin": round(float(ece), 4),
    }


def finite_sample_quantile(scores: List[float] | np.ndarray, alpha: float) -> float:
    """Exact split-conformal finite-sample order statistic k = ceil((n + 1) * (1 - alpha))."""
    n = len(scores)
    if n == 0:
        return 1.0
    k = min(max(math.ceil((n + 1) * (1.0 - alpha)), 1), n)
    return float(np.sort(np.asarray(scores, dtype=np.float64))[k - 1])




def apply_2d_mondrian(
    probs: np.ndarray,
    sqis: np.ndarray,
    p_safe_2d: Dict[int, float],
    p_alert_2d: Dict[int, float],
    has_lead4: Optional[np.ndarray] = None,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
    k_active: int = 3,
    base_strip_floor: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition strips into 3 zones: High-Likelihood Alert (T+), Low-Risk (T-), or Indeterminate/Abstain (T?).

    When `sqis` is 2D `(N, C)` per-lead Beat-SQI, enforces both per-lead (`min_lead_floor`) and K-scaled strip-mean
    gates via `evaluate_quality_gate`. When `sqis` is 1D `(N,)` aggregate strip SQI, applies `strip_sqi_floor_for_k`.
    """
    from .safety import SQI_STRIP_BASE_FLOOR, evaluate_quality_gate, strip_sqi_floor_for_k

    sq = np.asarray(sqis, dtype=np.float64)
    pr = np.asarray(probs, dtype=np.float64)
    strip_floor = SQI_STRIP_BASE_FLOOR if base_strip_floor is None else float(base_strip_floor)
    if sq.ndim == 2:
        valid, sq_mean, _, _ = evaluate_quality_gate(
            sq, has_lead4=has_lead4, min_lead_floor=min_lead_floor, base_strip_floor=strip_floor
        )
    else:
        sq_mean = sq
        valid = sq_mean >= strip_sqi_floor_for_k(k_active, base_floor=strip_floor)
    mod = valid & (sq_mean < SQI_MID)
    high = valid & (sq_mean >= SQI_MID)

    pred_alert = (mod & (pr >= p_alert_2d[0])) | (high & (pr >= p_alert_2d[1]))
    pred_safe = (~pred_alert) & ((mod & (pr <= p_safe_2d[0])) | (high & (pr <= p_safe_2d[1])))
    decided = pred_alert | pred_safe
    return decided, pred_alert, pred_safe


def simel_lr_ci(num_pos: int, n_pos: int, num_neg: int, n_neg: int) -> Tuple[float, List[float]]:
    """Stratum-specific likelihood ratio P(T^z | D+) / P(T^z | D-) and log-method 95% CI (Simel et al., 1991)."""
    p1 = (num_pos + 0.5) / (n_pos + 1.0) if num_pos == 0 else num_pos / float(n_pos)
    p0 = (num_neg + 0.5) / (n_neg + 1.0) if num_neg == 0 else num_neg / float(n_neg)
    lr = (num_pos / float(n_pos)) / (num_neg / float(n_neg)) if (num_pos > 0 and num_neg > 0) else p1 / p0
    se_log = math.sqrt((1.0 - p1) / max(num_pos, 0.5) + (1.0 - p0) / max(num_neg, 0.5))
    lo = math.exp(math.log(max(lr, 1e-9)) - 1.96 * se_log)
    hi = math.exp(math.log(max(lr, 1e-9)) + 1.96 * se_log)
    return round(lr, 4), [round(lo, 4), round(hi, 4)]


def evaluate_three_zone(
    y_true: np.ndarray,
    probs: np.ndarray,
    sqis: np.ndarray,
    p_safe_2d: Dict[int, float],
    p_alert_2d: Dict[int, float],
    include_ranking: bool = True,
) -> dict:
    """Compute complete 3-zone contingency counts, marginal/selective risks, and Bayes-consistent stratum LRs."""
    y = np.asarray(y_true, dtype=np.int64)
    decided, palert, psafe = apply_2d_mondrian(probs, sqis, p_safe_2d, p_alert_2d)
    pabst = ~decided

    pos, neg = y == 1, y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    tp, fn, abst_pos = int((palert & pos).sum()), int((psafe & pos).sum()), int((pabst & pos).sum())
    fp, tn, abst_neg = int((palert & neg).sum()), int((psafe & neg).sum()), int((pabst & neg).sum())
    dec_pos, dec_neg = tp + fn, fp + tn

    marg_fnr = 100.0 * fn / max(n_pos, 1)
    marg_fpr = 100.0 * fp / max(n_neg, 1)
    lr_pos, lr_pos_ci = simel_lr_ci(tp, n_pos, fp, n_neg)
    lr_abst, lr_abst_ci = simel_lr_ci(abst_pos, n_pos, abst_neg, n_neg)
    lr_neg, lr_neg_ci = simel_lr_ci(fn, n_pos, tn, n_neg)

    out = {
        "n_total": len(y),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "counts": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "abst_pos": abst_pos,
            "abst_neg": abst_neg,
            "decided_pos": dec_pos,
            "decided_neg": dec_neg,
        },
        "decision_rate_pct": round(100.0 * (dec_pos + dec_neg) / max(len(y), 1), 1),
        "decision_rate_pos_pct": round(100.0 * dec_pos / max(n_pos, 1), 1),
        "decision_rate_neg_pct": round(100.0 * dec_neg / max(n_neg, 1), 1),
        "conformal_mi_coverage_pct": round(100.0 - marg_fnr, 1),
        "marg_fa_pct": round(marg_fpr, 1),
        "marg_miss_pct": round(marg_fnr, 1),
        "sel_sens_pct": round(100.0 * tp / max(dec_pos, 1), 1),
        "sel_miss_pct": round(100.0 * fn / max(dec_pos, 1), 1),
        "sel_spec_pct": round(100.0 * tn / max(dec_neg, 1), 1),
        "sel_fa_pct": round(100.0 * fp / max(dec_neg, 1), 1),
        "npv_pct": round(100.0 * tn / max(tn + fn, 1), 2),
        "ppv_pct": round(100.0 * tp / max(tp + fp, 1), 2),
        "lr_pos": lr_pos,
        "lr_pos_ci95": lr_pos_ci,
        "lr_abst": lr_abst,
        "lr_abst_ci95": lr_abst_ci,
        "lr_neg": lr_neg,
        "lr_neg_ci95": lr_neg_ci,
    }
    if include_ranking and n_pos > 0 and n_neg > 0:
        auc = calc_auroc(y, probs)
        out["auroc"] = round(auc, 4)
        out["somers_dxy"] = round(2.0 * auc - 1.0, 4)
        out["auprc"] = round(calc_auprc(y, probs), 4)
    return out


def _quantiles_to_safe_alert(
    pos_scores_by_bin: Dict[int, List[float]],
    neg_scores_by_bin: Dict[int, List[float]],
    alpha_pos: float = 0.05,
    alpha_neg: float = 0.05,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    p_safe: Dict[int, float] = {}
    p_alert: Dict[int, float] = {}
    for b in (0, 1):
        ps = float(np.clip(1.0 - finite_sample_quantile(pos_scores_by_bin[b], alpha_pos), 0.005, 0.90))
        pa = float(np.clip(finite_sample_quantile(neg_scores_by_bin[b], alpha_neg), 0.10, 0.995))
        if ps >= pa:
            mid = 0.5 * (ps + pa)
            ps = max(0.005, mid - 0.02)
            pa = min(0.995, mid + 0.02)
        p_safe[b] = ps
        p_alert[b] = pa
    return p_safe, p_alert


def normalize_conformal_2d_dict(c2d_in: Any) -> Dict[str, Any]:
    """Normalize loaded `conformal_2d` integer bin keys and backfill `unified_acute_triage['p_safe_ste_2d']`."""
    if not isinstance(c2d_in, dict):
        return {}
    d: Dict[str, Any] = copy.deepcopy(c2d_in)
    for _, hv in d.items():
        if isinstance(hv, dict):
            for qk, qv in list(hv.items()):
                if isinstance(qv, dict) and qv and all(str(x).isdigit() for x in qv):
                    hv[qk] = {int(x): float(y) for x, y in qv.items()}

    ucfg = d.get("unified_acute_triage")
    h0_cfg = d.get("head0_acute_ste")
    if (
        isinstance(ucfg, dict)
        and "p_safe_ste_2d" not in ucfg
        and isinstance(h0_cfg, dict)
        and isinstance(h0_cfg.get("p_safe_2d"), dict)
    ):
        ucfg["p_safe_ste_2d"] = {int(k): float(v) for k, v in h0_cfg["p_safe_2d"].items()}
    return d


def _calibrate_conditional_veto_thresholds(
    veto_cache: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y_cal: np.ndarray,
    m_cal: np.ndarray,
    u_alert_ste: Dict[int, float],
    alpha_veto: float,
) -> Tuple[Dict[int, float], Dict[int, int]]:
    """Compute finite-sample conformal lower bounds on `p_ste_diff` among true Acute STE alerts."""
    veto_pos_alert_bins: Dict[int, List[float]] = {0: [], 1: []}
    veto_pos_all_bins: Dict[int, List[float]] = {0: [], 1: []}
    pos0_cal = (y_cal[:, 0] == 1.0) & (m_cal[:, 0] > 0.5)
    for p6_64, p_diff_64, keep_m, active_mean in veto_cache:
        for i in np.flatnonzero(keep_m & pos0_cal):
            b = 1 if active_mean[i] >= SQI_MID else 0
            s_nc = float(1.0 - p_diff_64[i])
            veto_pos_all_bins[b].append(s_nc)
            if p6_64[i, 0] >= u_alert_ste[b]:
                veto_pos_alert_bins[b].append(s_nc)
    pooled_alert = veto_pos_alert_bins[0] + veto_pos_alert_bins[1]
    pooled_all = veto_pos_all_bins[0] + veto_pos_all_bins[1]
    u_veto_ste_diff: Dict[int, float] = {}
    for b in (0, 1):
        if len(veto_pos_alert_bins[b]) >= 15:
            sc_b = veto_pos_alert_bins[b]
        elif len(pooled_alert) >= 5:
            sc_b = pooled_alert
        else:
            sc_b = pooled_all
        q_veto = finite_sample_quantile(sc_b, alpha_veto) if sc_b else 0.99
        u_veto_ste_diff[b] = float(np.clip(1.0 - q_veto, 0.01, 0.99))
    n_pos_bins = {b: len(veto_pos_alert_bins[b]) for b in (0, 1)}
    return u_veto_ste_diff, n_pos_bins


def _calibrate_single_arm_from_arrays(
    p6_list: Sequence[np.ndarray],
    lead_sqi_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    m_cal: np.ndarray,
    mode: str,
    has_lead4_val: bool,
    combiner_cfg: Optional[Dict[str, Any]],
    row_subset_masks: Optional[Sequence[np.ndarray]] = None,
    alpha_head: float = 0.05,
    alpha_union_ste: float = 0.015,
    alpha_union_isch: float = 0.018,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
    p_ste_diff_list: Optional[Sequence[np.ndarray]] = None,
    stage2_diff_cfg: Optional[Dict[str, Any]] = None,
    alpha_veto: float = 0.05,
) -> Dict[str, Any]:
    """Fit 2D (Class x SQI) Mondrian split-conformal thresholds on held-out `CONFORMAL-CAL` arrays.

    How thresholds are fit:
        For each class (positive vs. negative) and signal-quality stratum (`bin 0`: moderate SQI < `SQI_MID`;
        `bin 1`: high SQI >= `SQI_MID`), computes the exact finite-sample order statistic
        ``k = ceil((n + 1) * (1 - alpha))`` across the NSTDB noise ladder:
          - ``p_safe`` (lower cutoff) is fit on true positives so at most ``alpha`` fall below into Safe.
          - ``p_alert`` (upper cutoff) is fit on true negatives so at most ``alpha`` rise above into Alert.
          - Scores between ``p_safe`` and ``p_alert`` abstain to Indeterminate (12-lead referral).

    Why 2D SQI stratification:
        Separating moderate-SQI from high-SQI strips widens the Indeterminate abstention band on noisier
        recordings without sacrificing Safe clearance on clean recordings.

    Why these default risk budgets (``alpha``):
        - ``alpha_union_ste = 0.015`` (1.5%): Tightest budget on Acute ST-Elevation (highest-acuity OMI/STEMI).
        - ``alpha_union_isch = 0.018`` (1.8%): Budget on Acute Ischemia; combined via union bound with STE so
          overall missed-acute-MI risk stays around ~3.3% (~96.7% coverage) while bounding false alerts.
        - ``alpha_head = 0.05`` (5%): Per-head risk budget for individual heads (including Head-5 Pericarditis).
        - ``alpha_veto = 0.05`` (5%): Caps the fraction of true Acute STE alerts that the Stage-2 BER veto
          may downgrade to Indeterminate.

    Split hygiene:
        Must be called strictly on `CONFORMAL-CAL` (patient-disjoint from `DEV-SELECT` where combiners,
        Stage-2 BER veto, and 3L->4L routing are fit, and strictly disjoint from the Sealed Test Vault).
    """
    head_specs = (
        ("head0_acute_ste", 0),
        ("head1_active_isch", 1),
        ("head2_prior_scar", 2),
        ("head4_benign_early_repol", 4),
        ("head5_acute_pericarditis", 5),
        ("coronary_noisy_or", -1),
    )
    scores_pos: Dict[str, Dict[int, List[float]]] = {nm: {0: [], 1: []} for nm, _ in head_specs}
    scores_neg: Dict[str, Dict[int, List[float]]] = {nm: {0: [], 1: []} for nm, _ in head_specs}
    diff_neg_bins: Dict[int, List[float]] = {0: [], 1: []}
    is_cond_veto = bool(p_ste_diff_list is not None and (stage2_diff_cfg or {}).get("mode") == "conditional_ber_veto")
    # Cache per-pass (p6, p_diff, keep_m, active_mean) for exact conditional-veto calibration once `u_alert_ste` is known
    veto_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    y_cor = ((y_cal[:, 0] == 1.0) | (y_cal[:, 1] == 1.0) | (y_cal[:, 2] == 1.0)).astype(np.int64)
    m_cor = (m_cal[:, 1] > 0.5) | (y_cor == 1)
    n_routed_total = 0

    from .safety import evaluate_quality_gate, strip_sqi_floor_for_k

    for s_idx, (p6, lsqi) in enumerate(zip(p6_list, lead_sqi_list, strict=True)):
        p6_64 = np.asarray(p6, dtype=np.float64)
        p_diff_64 = (
            np.asarray(p_ste_diff_list[s_idx], dtype=np.float64)
            if p_ste_diff_list is not None
            else None
        )
        hl4_arr = np.full(len(y_cal), has_lead4_val, dtype=bool) if lsqi.shape[1] == 4 else None
        gate_ok, active_mean, _, _ = evaluate_quality_gate(
            lsqi, has_lead4=hl4_arr, min_lead_floor=min_lead_floor
        )
        keep_m = gate_ok & np.asarray(row_subset_masks[s_idx], dtype=bool) if row_subset_masks is not None else gate_ok
        n_routed_total += int(keep_m.sum())
        if is_cond_veto and p_diff_64 is not None:
            veto_cache.append((p6_64, p_diff_64, keep_m, active_mean))
        p_cor = 1.0 - (1.0 - p6_64[:, 1]) * (1.0 - p6_64[:, 2])

        for i in np.flatnonzero(keep_m):
            b = 1 if active_mean[i] >= SQI_MID else 0
            if (not is_cond_veto) and p_diff_64 is not None and m_cal[i, 0] > 0.5 and y_cal[i, 0] == 0.0:
                diff_neg_bins[b].append(float(p_diff_64[i]))
            for h_name, h_idx in head_specs:
                if h_idx >= 0:
                    if m_cal[i, h_idx] <= 0.5:
                        continue
                    yi = int(y_cal[i, h_idx] == 1.0)
                    pi = float(p6_64[i, h_idx])
                else:
                    if not m_cor[i]:
                        continue
                    yi = int(y_cor[i])
                    pi = float(p_cor[i])
                if yi == 1:
                    scores_pos[h_name][b].append(1.0 - pi)
                else:
                    scores_neg[h_name][b].append(pi)

    out: Dict[str, Any] = {
        "mode": mode,
        "alpha_safe": alpha_head,
        "alpha_alert": alpha_head,
        "alpha_union_ste": alpha_union_ste,
        "alpha_union_isch": alpha_union_isch,
        "min_lead_sqi_floor": min_lead_floor,
        "strip_sqi_floor": strip_sqi_floor_for_k(4 if has_lead4_val else 3),
        "n_calibrated_encounters": int(n_routed_total),
        "confidence_masked": True,
        "post_selection_valid": row_subset_masks is not None,
        "logit_combiner": combiner_cfg,
        "stage2_diff": stage2_diff_cfg,
    }
    for h_name, _ in head_specs:
        # Safe pooled fallback if one SQI bin in a routed subset has too few samples
        pos_all = scores_pos[h_name][0] + scores_pos[h_name][1]
        neg_all = scores_neg[h_name][0] + scores_neg[h_name][1]
        pos_bins = {b: (scores_pos[h_name][b] if len(scores_pos[h_name][b]) >= 5 else (pos_all if pos_all else [0.85])) for b in (0, 1)}
        neg_bins = {b: (scores_neg[h_name][b] if len(scores_neg[h_name][b]) >= 5 else (neg_all if neg_all else [0.70])) for b in (0, 1)}
        ps, pa = _quantiles_to_safe_alert(pos_bins, neg_bins, alpha_pos=alpha_head, alpha_neg=alpha_head)
        out[h_name] = {
            "p_safe_2d": ps,
            "p_alert_2d": pa,
            "n_pos_bins": {b: len(scores_pos[h_name][b]) for b in (0, 1)},
            "n_neg_bins": {b: len(scores_neg[h_name][b]) for b in (0, 1)},
        }

    u_alert_ste: Dict[int, float] = {}
    u_alert_isch: Dict[int, float] = {}
    u_alert_ste_diff: Dict[int, float] = {}
    for b in (0, 1):
        neg0 = scores_neg["head0_acute_ste"][b] if len(scores_neg["head0_acute_ste"][b]) >= 5 else (scores_neg["head0_acute_ste"][0] + scores_neg["head0_acute_ste"][1])
        neg1 = scores_neg["head1_active_isch"][b] if len(scores_neg["head1_active_isch"][b]) >= 5 else (scores_neg["head1_active_isch"][0] + scores_neg["head1_active_isch"][1])
        q0 = finite_sample_quantile(neg0, alpha_union_ste) if neg0 else 0.80
        q1 = finite_sample_quantile(neg1, alpha_union_isch) if neg1 else 0.85
        u_alert_ste[b] = float(np.clip(q0, max(out["head0_acute_ste"]["p_safe_2d"][b] + 0.04, 0.30), 0.999))
        u_alert_isch[b] = float(np.clip(q1, max(out["head1_active_isch"]["p_safe_2d"][b] + 0.04, 0.30), 0.999))
        if (not is_cond_veto) and p_ste_diff_list is not None:
            negd = diff_neg_bins[b] if len(diff_neg_bins[b]) >= 5 else (diff_neg_bins[0] + diff_neg_bins[1])
            qd = finite_sample_quantile(negd, alpha_union_ste) if negd else u_alert_ste[b]
            u_alert_ste_diff[b] = float(np.clip(qd, 0.15, 0.999))

    u_veto_ste_diff: Dict[int, float] = {}
    if is_cond_veto:
        u_veto_ste_diff, n_veto_bins = _calibrate_conditional_veto_thresholds(
            veto_cache, y_cal, m_cal, u_alert_ste, alpha_veto
        )
        out["alpha_veto"] = float(alpha_veto)
        out["n_veto_cal_pos_alert_bins"] = n_veto_bins

    out["unified_acute_triage"] = {
        "p_safe_isch_2d": dict(out["head1_active_isch"]["p_safe_2d"]),
        "p_safe_ste_2d": dict(out["head0_acute_ste"]["p_safe_2d"]),
        "p_alert_ste_2d": u_alert_ste,
        "p_alert_isch_2d": u_alert_isch,
    }
    if u_veto_ste_diff:
        out["unified_acute_triage"]["p_veto_ste_diff_2d"] = u_veto_ste_diff
    elif u_alert_ste_diff:
        out["unified_acute_triage"]["p_alert_ste_diff_2d"] = u_alert_ste_diff
    return out


def calibrate_regime_a_conformal(
    models: Sequence[Any],
    x_cal_3l: np.ndarray,
    x_cal_4l: np.ndarray,
    y_cal: np.ndarray,
    m_cal: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    device: torch.device,
    combiner_3l: Optional[Dict[str, Any]],
    combiner_4l: Optional[Dict[str, Any]],
    routing_policy_dev_select: Dict[str, Any],
    alpha_head: float = 0.05,
    alpha_union_ste: float = 0.015,
    alpha_union_isch: float = 0.018,
    alpha_veto: float = 0.05,
    batch_size: int = 1024,
    stage2_diff_3l: Optional[Dict[str, Any]] = None,
    stage2_diff_4l: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Post-selection-valid Regime-A conformal calibration for `AsyncWatchNet-v4` on untouched `CONFORMAL-CAL`."""
    from ..models.clinical import infer_ensemble_logits_and_sqi
    from .routing import route_3l_to_4l_regime_a
    from .safety import apply_logit_combiner, compute_stage2_differential_probs

    rng = np.random.default_rng(202640)
    p3_list, sq3_list, p4_list, sq4_list, esc_masks = [], [], [], [], []
    pd3_list: Optional[List[np.ndarray]] = [] if (stage2_diff_3l and stage2_diff_3l.get("enabled")) else None
    pd4_list: Optional[List[np.ndarray]] = [] if (stage2_diff_4l and stage2_diff_4l.get("enabled")) else None
    hl4_false = np.zeros(len(y_cal), dtype=bool)
    hl4_true = np.ones(len(y_cal), dtype=bool)

    for snr in (None, 12.0, 6.0, 0.0):
        xc3 = mix_nstdb_noise(x_cal_3l, snr, rng, nstdb)
        xc4 = mix_nstdb_noise(x_cal_4l, snr, rng, nstdb)
        lg3, lsqi3 = infer_ensemble_logits_and_sqi(models, xc3, device=device, has_lead4=hl4_false, batch_size=batch_size)
        lg4, lsqi4 = infer_ensemble_logits_and_sqi(models, xc4, device=device, has_lead4=hl4_true, batch_size=batch_size)
        p3 = apply_logit_combiner(lg3, combiner_3l)
        p4 = apply_logit_combiner(lg4, combiner_4l)
        esc_m = route_3l_to_4l_regime_a(p3, lsqi3[:, :3], routing_policy_dev_select)
        p3_list.append(p3)
        sq3_list.append(lsqi3[:, :3])
        p4_list.append(p4)
        sq4_list.append(lsqi4)
        esc_masks.append(esc_m)
        if pd3_list is not None:
            pd3_list.append(compute_stage2_differential_probs(lg3, stage2_diff_3l))
        if pd4_list is not None:
            pd4_list.append(compute_stage2_differential_probs(lg4, stage2_diff_4l))

    c3 = _calibrate_single_arm_from_arrays(
        p3_list, sq3_list, y_cal, m_cal, mode="3lead", has_lead4_val=False, combiner_cfg=combiner_3l,
        row_subset_masks=None, alpha_head=alpha_head, alpha_union_ste=alpha_union_ste, alpha_union_isch=alpha_union_isch,
        p_ste_diff_list=pd3_list, stage2_diff_cfg=stage2_diff_3l, alpha_veto=alpha_veto,
    )
    c4_always = _calibrate_single_arm_from_arrays(
        p4_list, sq4_list, y_cal, m_cal, mode="4lead_always", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=None, alpha_head=alpha_head, alpha_union_ste=alpha_union_ste, alpha_union_isch=alpha_union_isch,
        p_ste_diff_list=pd4_list, stage2_diff_cfg=stage2_diff_4l, alpha_veto=alpha_veto,
    )
    c4_routed = _calibrate_single_arm_from_arrays(
        p4_list, sq4_list, y_cal, m_cal, mode="4lead_regime_a_routed", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=esc_masks, alpha_head=alpha_head, alpha_union_ste=alpha_union_ste, alpha_union_isch=alpha_union_isch,
        p_ste_diff_list=pd4_list, stage2_diff_cfg=stage2_diff_4l, alpha_veto=alpha_veto,
    )
    return c3, c4_always, c4_routed

