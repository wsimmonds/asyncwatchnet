"""2D (Class x SQI) Mondrian Split Conformal Prediction, Simel 3-zone likelihood ratios, and biostatistics."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

SQI_LOW = 0.72
SQI_MID = 0.85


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
    k = min(max(int(math.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return float(np.sort(np.asarray(scores, dtype=np.float64))[k - 1])


def thresholds_from_strata(
    strata_pos: Dict[int, List[float]],
    strata_neg: Dict[int, List[float]],
    alpha_mi: float = 0.05,
    alpha_neg: float = 0.05,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    p_safe = {b: float(np.clip(1.0 - finite_sample_quantile(strata_pos[b], alpha_mi), 0.01, 0.45)) for b in (0, 1)}
    p_alert = {b: float(np.clip(finite_sample_quantile(strata_neg[b], alpha_neg), 0.55, 0.99)) for b in (0, 1)}
    return p_safe, p_alert


def apply_2d_mondrian(
    probs: np.ndarray,
    sqis: np.ndarray,
    p_safe_2d: Dict[int, float],
    p_alert_2d: Dict[int, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition strips into 3 zones: High-Likelihood Alert (T+), Low-Risk (T-), or Indeterminate/Abstain (T?)."""
    sq = np.asarray(sqis)
    pr = np.asarray(probs)
    valid = sq >= SQI_LOW
    mod = valid & (sq < SQI_MID)
    high = valid & (sq >= SQI_MID)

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
        "n_total": int(len(y)),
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
