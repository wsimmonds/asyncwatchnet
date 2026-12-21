"""Clinical evaluation statistics: exact Clopper-Pearson CIs, patient-clustered bootstrap, weighted AUROC, contingency tables, calibration & DCA."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

from ..triage.conformal import calc_auprc, calc_auroc, calc_probability_calibration


def clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval in percent `[0.0, 100.0]`."""
    k_i = int(k)
    n_i = int(n)
    if n_i <= 0:
        return (float("nan"), float("nan"))
    k_i = max(0, min(k_i, n_i))
    lo = 0.0 if k_i == 0 else float(beta_dist.ppf(0.025, k_i, n_i - k_i + 1))
    hi = 1.0 if k_i == n_i else float(beta_dist.ppf(0.975, k_i + 1, n_i - k_i))
    return (round(100.0 * lo, 4), round(100.0 * hi, 4))


def weighted_auroc_exact_ties(
    y_true: np.ndarray,
    scores: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> float:
    """Exact tie-aware weighted Mann-Whitney AUROC (`O(N log N)` once; matches `calc_auroc` to machine precision)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    w = np.ones_like(y, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    pos_w = w * (y > 0.5)
    neg_w = w * (y <= 0.5)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    pw_ord = pos_w[order]
    nw_ord = neg_w[order]

    # Collapse exact score ties so tied pairs contribute exactly 0.5 weight
    grp_ends = np.r_[np.flatnonzero(np.diff(s_ord) != 0.0), len(s_ord) - 1]
    cum_pw = np.cumsum(pw_ord)[grp_ends]
    cum_nw = np.cumsum(nw_ord)[grp_ends]
    grp_pw = np.diff(np.r_[0.0, cum_pw])
    grp_nw = np.diff(np.r_[0.0, cum_nw])
    nw_strictly_below = np.r_[0.0, cum_nw[:-1]]

    concordant = float(np.sum(grp_pw * (nw_strictly_below + 0.5 * grp_nw)))
    return float(concordant / (tot_pos * tot_neg))


def _encode_clusters(cluster_ids: Optional[np.ndarray], n: int) -> Tuple[np.ndarray, int]:
    """Map arbitrary cluster/patient IDs to contiguous `0..C-1` integer indices."""
    if cluster_ids is None:
        return np.arange(n, dtype=np.int64), n
    _, inv = np.unique(np.asarray(cluster_ids), return_inverse=True)
    inv_i64 = inv.astype(np.int64)
    return inv_i64, int(np.max(inv_i64)) + 1 if len(inv_i64) > 0 else 0


def patient_clustered_auroc_ci95(
    y_true: np.ndarray,
    scores: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Compute point AUROC and patient-clustered bootstrap 95% CI using pre-sorted unique-score compression."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n == 0 or n_pos == 0 or n_neg == 0:
        return {"point": None, "ci95": [None, None], "n_pos": n_pos, "n_neg": n_neg}

    pt = weighted_auroc_exact_ties(y, s)
    c_idx, n_clusters = _encode_clusters(cluster_ids, n)
    if n_clusters < 2 or n_boot <= 0:
        return {"point": round(pt, 4), "ci95": [round(pt, 4), round(pt, 4)], "n_pos": n_pos, "n_neg": n_neg}

    # Sort once by score and group exact ties once; each bootstrap draw is purely vectorized over sorted arrays
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order] == 1
    c_ord = c_idx[order]
    grp_ends = np.r_[np.flatnonzero(np.diff(s_ord) != 0.0), n - 1]
    has_ties = len(grp_ends) < n

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / float(n_clusters), dtype=np.float64) if n_clusters < 2048 else None
    boots = np.empty(n_boot, dtype=np.float64)
    valid = 0
    chunk = max(16, min(128, 2_000_000 // max(n, 1)))
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        if probs is not None:
            cw = rng.multinomial(n_clusters, probs, size=m).astype(np.float64)  # (m, C)
        else:
            # Exact uniform multinomial via SIMD integer sampling + bincount (~30x faster for C >= 30,000)
            draws = rng.integers(0, n_clusters, size=(m, n_clusters), dtype=np.int64)
            draws += np.arange(m, dtype=np.int64)[:, None] * n_clusters
            cw = np.bincount(draws.ravel(), minlength=m * n_clusters).reshape(m, n_clusters).astype(np.float64)
        w_ord = cw[:, c_ord]  # (m, n)
        pw = np.where(y_ord[None, :], w_ord, 0.0)
        nw = np.where(~y_ord[None, :], w_ord, 0.0)
        tot_p = pw.sum(axis=1)
        tot_n = nw.sum(axis=1)
        ok = (tot_p > 0.0) & (tot_n > 0.0)
        if not np.any(ok):
            continue
        pw_ok = pw[ok]
        nw_ok = nw[ok]
        cum_nw = np.cumsum(nw_ok, axis=1)
        if has_ties:
            cum_pw_g = np.cumsum(pw_ok, axis=1)[:, grp_ends]
            cum_nw_g = cum_nw[:, grp_ends]
            z0 = np.zeros((pw_ok.shape[0], 1), dtype=np.float64)
            grp_pw = np.diff(np.concatenate([z0, cum_pw_g], axis=1), axis=1)
            grp_nw = np.diff(np.concatenate([z0, cum_nw_g], axis=1), axis=1)
            nw_below = np.concatenate([z0, cum_nw_g[:, :-1]], axis=1)
            conc = np.sum(grp_pw * (nw_below + 0.5 * grp_nw), axis=1)
        else:
            nw_below = cum_nw - nw_ok
            conc = np.sum(pw_ok * nw_below, axis=1)
        aucs = conc / (tot_p[ok] * tot_n[ok])
        k_ok = len(aucs)
        boots[valid : valid + k_ok] = aucs
        valid += k_ok

    if valid < 20:
        return {"point": round(pt, 4), "ci95": [round(pt, 4), round(pt, 4)], "n_pos": n_pos, "n_neg": n_neg}
    lo, hi = np.quantile(boots[:valid], [0.025, 0.975])
    return {
        "point": round(pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_clusters": int(n_clusters),
    }


def patient_clustered_three_zone_summary(
    mask: np.ndarray,
    tri: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261218,
    include_peric_flag: bool = False,
) -> Dict[str, Any]:
    """Compute complete 3-zone routing counts, percentages, exact Clopper-Pearson & patient-clustered bootstrap 95% CIs."""
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "n_patients": 0}

    u = np.asarray(tri["pred_alert"][m], dtype=np.int64)
    q = np.asarray(tri["pred_indet"][m], dtype=np.int64)
    s = np.asarray(tri["pred_safe"][m], dtype=np.int64)
    cov = 1 - s  # Rule-out coverage = Urgent + Indeterminate

    n_u = int(u.sum())
    n_q = int(q.sum())
    n_s = int(s.sum())
    n_cov = int(cov.sum())

    c_sub = None if cluster_ids is None else np.asarray(cluster_ids)[m]
    c_idx, n_pat = _encode_clusters(c_sub, n)
    is_clustered = n_pat < n

    # Fast matrix-multiply cluster bootstrap for proportions
    # Columns: [total, urgent, indet, safe, cov, (optional urgent_pericarditis)]
    cols = [np.ones(n, dtype=np.float64), u.astype(np.float64), q.astype(np.float64), s.astype(np.float64), cov.astype(np.float64)]
    if include_peric_flag and "urgent_pericarditis" in tri:
        pf = np.asarray(tri["urgent_pericarditis"][m], dtype=np.float64)
        cols.append(pf)
    mat_rec = np.stack(cols, axis=1)  # (n, K)
    # Aggregate per unique patient cluster
    mat_cl = np.zeros((n_pat, mat_rec.shape[1]), dtype=np.float64)
    np.add.at(mat_cl, c_idx, mat_rec)

    rng = np.random.default_rng(seed)
    probs = np.full(n_pat, 1.0 / float(n_pat), dtype=np.float64)
    if n_pat >= 2 and n_boot > 0:
        cw = rng.multinomial(n_pat, probs, size=n_boot).astype(np.float64)  # (B, C)
        sums = cw @ mat_cl  # (B, K)
        denom = np.maximum(sums[:, 0:1], 1.0)
        rates = 100.0 * (sums[:, 1:] / denom)  # (B, K-1)
        b_lo = np.quantile(rates, 0.025, axis=0)
        b_hi = np.quantile(rates, 0.975, axis=0)
    else:
        pts = 100.0 * mat_rec[:, 1:].mean(axis=0)
        b_lo = pts
        b_hi = pts

    def _pack_metric(k_cnt: int, col_i: int) -> Dict[str, Any]:
        pt_pct = round(100.0 * k_cnt / float(n), 2)
        cp = list(clopper_pearson_ci95(k_cnt, n))
        bt = [round(float(b_lo[col_i]), 2), round(float(b_hi[col_i]), 2)]
        # Use exact Clopper-Pearson when failure/success count <= 5 (avoids discrete cluster-bootstrap 100.0% boundary artifact) or unclustered
        use_cp = (min(k_cnt, n - k_cnt) <= 5) or (not is_clustered)
        ci_primary = cp if use_cp else bt
        return {
            "count": int(k_cnt),
            "pct": pt_pct,
            "ci95": ci_primary,
            "ci95_method": "clopper_pearson_exact" if use_cp else "patient_clustered_bootstrap",
            "ci95_exact_binomial": cp,
            "ci95_cluster_bootstrap": bt,
        }

    out: Dict[str, Any] = {
        "n": n,
        "n_patients": int(n_pat),
        "urgent_t_plus": _pack_metric(n_u, 0),
        "indet_t_q": _pack_metric(n_q, 1),
        "safe_t_minus": _pack_metric(n_s, 2),
        "rule_out_coverage": _pack_metric(n_cov, 3),
        "rule_in_spec_pct": round(100.0 * (1.0 - n_u / float(n)), 2),
        "rule_in_spec_ci95": [
            round(100.0 - _pack_metric(n_u, 0)["ci95"][1], 2),
            round(100.0 - _pack_metric(n_u, 0)["ci95"][0], 2),
        ],
    }
    if include_peric_flag and "urgent_pericarditis" in tri:
        n_pf = int(np.asarray(tri["urgent_pericarditis"][m], dtype=np.int64).sum())
        out["urgent_pericarditis_flag"] = _pack_metric(n_pf, 4)
    return out


def patient_clustered_lr_ci95(
    pos_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    tri: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Compute Simel 3-zone stratum likelihood ratios (`LR+`, `LR?`, `LR-`) with patient-clustered bootstrap 95% CIs."""
    pm = np.asarray(pos_mask, dtype=bool)
    cm = np.asarray(ctrl_mask, dtype=bool) & (~pm)
    keep = pm | cm
    n_pos = int(pm.sum())
    n_ctrl = int(cm.sum())
    if n_pos == 0 or n_ctrl == 0:
        return {}

    tp = int(tri["pred_alert"][pm].sum())
    pq = int(tri["pred_indet"][pm].sum())
    fn = int(tri["pred_safe"][pm].sum())
    fp = int(tri["pred_alert"][cm].sum())
    cq = int(tri["pred_indet"][cm].sum())
    tn = int(tri["pred_safe"][cm].sum())

    def _calc_lrs(tp_v: np.ndarray, pq_v: np.ndarray, fn_v: np.ndarray, fp_v: np.ndarray, cq_v: np.ndarray, tn_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        np_v = np.maximum(tp_v + pq_v + fn_v, 1.0)
        nc_v = np.maximum(fp_v + cq_v + tn_v, 1.0)
        # Mild continuity check only on exact zero denominators for bootstrap stability
        lr_p = (tp_v / np_v) / np.maximum(fp_v / nc_v, 1e-6)
        lr_q = (pq_v / np_v) / np.maximum(cq_v / nc_v, 1e-6)
        lr_m = (fn_v / np_v) / np.maximum(tn_v / nc_v, 1e-6)
        return lr_p, lr_q, lr_m

    lr_p0, lr_q0, lr_m0 = _calc_lrs(
        np.array([float(tp)]), np.array([float(pq)]), np.array([float(fn)]),
        np.array([float(fp)]), np.array([float(cq)]), np.array([float(tn)]),
    )

    c_sub = None if cluster_ids is None else np.asarray(cluster_ids)[keep]
    c_idx, n_cl = _encode_clusters(c_sub, int(keep.sum()))
    p_k = pm[keep].astype(np.float64)
    c_k = cm[keep].astype(np.float64)
    al_k = tri["pred_alert"][keep].astype(np.float64)
    iq_k = tri["pred_indet"][keep].astype(np.float64)
    sf_k = tri["pred_safe"][keep].astype(np.float64)
    mat_rec = np.stack([p_k * al_k, p_k * iq_k, p_k * sf_k, c_k * al_k, c_k * iq_k, c_k * sf_k], axis=1)
    mat_cl = np.zeros((n_cl, 6), dtype=np.float64)
    np.add.at(mat_cl, c_idx, mat_rec)

    rng = np.random.default_rng(seed)
    probs = np.full(n_cl, 1.0 / float(n_cl), dtype=np.float64)
    cw = rng.multinomial(n_cl, probs, size=n_boot).astype(np.float64)
    s = cw @ mat_cl
    ok = ((s[:, 0] + s[:, 1] + s[:, 2]) > 0.0) & ((s[:, 3] + s[:, 4] + s[:, 5]) > 0.0)
    s_ok = s[ok]
    bp, bq, bm = _calc_lrs(s_ok[:, 0], s_ok[:, 1], s_ok[:, 2], s_ok[:, 3], s_ok[:, 4], s_ok[:, 5])

    # For exact zero FP or zero FN, bootstrap percentiles can cap at 1e6 or 0; report Simel/Haldane-Anscombe fallback when zero
    lr_pos_ci = (
        [round(float(np.quantile(bp, 0.025)), 2), round(float(np.quantile(bp, 0.975)), 2)]
        if fp > 0
        else [round(float(np.quantile(bp[np.isfinite(bp)], 0.025)), 2), None]
    )
    lr_neg_ci = (
        [round(float(np.quantile(bm, 0.025)), 4), round(float(np.quantile(bm, 0.975)), 4)]
        if fn > 0
        else [0.0, round(float((clopper_pearson_ci95(0, n_pos)[1] / 100.0) / max(tn / float(n_ctrl), 1e-6)), 4)]
    )
    return {
        "lr_pos_t_plus": {"point": round(float(lr_p0[0]), 2), "ci95": lr_pos_ci},
        "lr_indet_t_q": {
            "point": round(float(lr_q0[0]), 2),
            "ci95": [round(float(np.quantile(bq, 0.025)), 2), round(float(np.quantile(bq, 0.975)), 2)],
        },
        "lr_neg_t_minus": {"point": round(float(lr_m0[0]), 4), "ci95": lr_neg_ci},
    }


def clopper_pearson_ci95_exact(k: int, n: int, decimals: int = 4) -> Tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI in percent `[0.0, 100.0]` without premature 2-decimal rounding."""
    k_i = int(k)
    n_i = int(n)
    if n_i <= 0:
        return (float("nan"), float("nan"))
    k_i = max(0, min(k_i, n_i))
    lo = 0.0 if k_i == 0 else float(beta_dist.ppf(0.025, k_i, n_i - k_i + 1))
    hi = 1.0 if k_i == n_i else float(beta_dist.ppf(0.975, k_i + 1, n_i - k_i))
    return (round(100.0 * lo, decimals), round(100.0 * hi, decimals))


def _fast_cluster_bootstrap_sums(
    mat_cl: np.ndarray,
    n_pat: int,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact O(G) multinomial cluster bootstrap via identical-row aggregation (`G << n_pat`).

    Collapses 38,000-55,000 cluster categories into the `G` (~3-60) unique integer count rows
    with exact multinomial probabilities `counts / n_pat` (~1,000x faster on CPU, zero approximation).
    """
    mat_i64 = np.rint(mat_cl).astype(np.int64)
    uniq_rows, counts = np.unique(mat_i64, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / float(n_pat)
    gw = rng.multinomial(n_pat, probs, size=n_boot).astype(np.float64)
    return gw @ uniq_rows.astype(np.float64)


def safe_three_zone_summary(
    mask: np.ndarray,
    tri: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261219,
    small_event_floor: int = 5,
) -> Dict[str, Any]:
    """Compute 3-zone counts, percentages, and 95% CIs using exact Clopper-Pearson whenever `min(k, n-k) <= 5`.

    Eliminates the discrete cluster-bootstrap boundary artifact where `k = n - 1` (`29/30` or `88/89`) yields a
    degenerate `100.0%` upper confidence bound because the single failure cluster is omitted in ~36.8% (`e^-1`) of draws.
    """
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "n_patients": 0}

    u = np.asarray(tri["pred_alert"][m], dtype=np.int64)
    q = np.asarray(tri["pred_indet"][m], dtype=np.int64)
    s = np.asarray(tri["pred_safe"][m], dtype=np.int64)
    cov = 1 - s

    n_u, n_q, n_s, n_cov = int(u.sum()), int(q.sum()), int(s.sum()), int(cov.sum())
    c_sub = None if cluster_ids is None else np.asarray(cluster_ids)[m]
    c_idx, n_pat = _encode_clusters(c_sub, n)
    is_clustered = (cluster_ids is not None) and (n_pat < n)

    mat_rec = np.column_stack([np.ones(n, dtype=np.float64), u, q, s, cov]).astype(np.float64)
    mat_cl = np.zeros((n_pat, 5), dtype=np.float64)
    np.add.at(mat_cl, c_idx, mat_rec)

    rng = np.random.default_rng(seed)
    if n_pat >= 2 and n_boot > 0:
        sums = _fast_cluster_bootstrap_sums(mat_cl, n_pat, n_boot, rng)
        rates = 100.0 * (sums[:, 1:] / np.maximum(sums[:, 0:1], 1.0))
        b_lo = np.quantile(rates, 0.025, axis=0)
        b_hi = np.quantile(rates, 0.975, axis=0)
    else:
        pts = 100.0 * mat_rec[:, 1:].mean(axis=0)
        b_lo, b_hi = pts, pts

    def _pack(k_cnt: int, col_i: int) -> Dict[str, Any]:
        pt = round(100.0 * k_cnt / float(n), 2)
        cp_hi_prec = list(clopper_pearson_ci95_exact(k_cnt, n, decimals=4))
        bt = [round(float(b_lo[col_i]), 4), round(float(b_hi[col_i]), 4)]
        use_cp = (min(k_cnt, n - k_cnt) <= int(small_event_floor)) or (not is_clustered)
        primary = cp_hi_prec if use_cp else bt
        return {
            "count": int(k_cnt),
            "pct": pt,
            "ci95": [round(primary[0], 2), round(primary[1], 2)],
            "ci95_1dec": [round(primary[0], 1), round(primary[1], 1)],
            "ci95_4dec": primary,
            "ci95_method": "clopper_pearson_exact" if use_cp else "patient_clustered_bootstrap",
            "ci95_exact_binomial_4dec": cp_hi_prec,
            "ci95_cluster_bootstrap_4dec": bt,
        }

    u_pack = _pack(n_u, 0)
    return {
        "n": n,
        "n_patients": int(n_pat),
        "urgent_t_plus": u_pack,
        "indet_t_q": _pack(n_q, 1),
        "safe_t_minus": _pack(n_s, 2),
        "rule_out_coverage": _pack(n_cov, 3),
        "rule_in_spec_pct": round(100.0 * (1.0 - n_u / float(n)), 2),
        "rule_in_spec_ci95": [round(100.0 - u_pack["ci95_4dec"][1], 2), round(100.0 - u_pack["ci95_4dec"][0], 2)],
    }


def compute_lrs_and_predictive_values(
    pos_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    tri: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261219,
    std_prevalences: Sequence[float] = (0.02, 0.05, 0.15),
) -> Dict[str, Any]:
    """Compute 4-decimal Simel 3-zone LRs (`LR+`, `LR?`, `LR-`) and native + Bayes-standardized `PPV(T+)` & `NPV(T-)`."""
    pm = np.asarray(pos_mask, dtype=bool)
    cm = np.asarray(ctrl_mask, dtype=bool) & (~pm)
    n_pos, n_ctrl = int(pm.sum()), int(cm.sum())
    if n_pos == 0 or n_ctrl == 0:
        return {}

    tp = int(tri["pred_alert"][pm].sum())
    pq = int(tri["pred_indet"][pm].sum())
    fn = int(tri["pred_safe"][pm].sum())
    fp = int(tri["pred_alert"][cm].sum())
    cq = int(tri["pred_indet"][cm].sum())
    tn = int(tri["pred_safe"][cm].sum())

    def _lrs(tp_v, pq_v, fn_v, fp_v, cq_v, tn_v):
        np_v = np.maximum(tp_v + pq_v + fn_v, 1.0)
        nc_v = np.maximum(fp_v + cq_v + tn_v, 1.0)
        lr_p = (tp_v / np_v) / np.maximum(fp_v / nc_v, 1e-6)
        lr_q = (pq_v / np_v) / np.maximum(cq_v / nc_v, 1e-6)
        lr_n = (fn_v / np_v) / np.maximum(tn_v / nc_v, 1e-6)
        return lr_p, lr_q, lr_n

    pt_p, pt_q, pt_n = _lrs(float(tp), float(pq), float(fn), float(fp), float(cq), float(tn))

    keep = pm | cm
    c_sub = None if cluster_ids is None else np.asarray(cluster_ids)[keep]
    c_idx, n_pat = _encode_clusters(c_sub, int(keep.sum()))
    p_k, c_k = pm[keep].astype(np.float64), cm[keep].astype(np.float64)
    al_k = tri["pred_alert"][keep].astype(np.float64)
    in_k = tri["pred_indet"][keep].astype(np.float64)
    sf_k = tri["pred_safe"][keep].astype(np.float64)
    mat_rec = np.column_stack([p_k * al_k, p_k * in_k, p_k * sf_k, c_k * al_k, c_k * in_k, c_k * sf_k])
    mat_cl = np.zeros((n_pat, 6), dtype=np.float64)
    np.add.at(mat_cl, c_idx, mat_rec)

    rng = np.random.default_rng(seed)
    if n_pat >= 2 and n_boot > 0:
        s = _fast_cluster_bootstrap_sums(mat_cl, n_pat, n_boot, rng)
        bp, bq, bn = _lrs(s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5])
        valid_b = (s[:, 0] + s[:, 1] + s[:, 2] > 0) & (s[:, 3] + s[:, 4] + s[:, 5] > 0)
        bp, bq, bn = bp[valid_b], bq[valid_b], bn[valid_b]
    else:
        bp, bq, bn = np.array([pt_p]), np.array([pt_q]), np.array([pt_n])

    native_ppv = 100.0 * tp / float(tp + fp) if (tp + fp) > 0 else float("nan")
    native_npv = 100.0 * tn / float(tn + fn) if (tn + fn) > 0 else float("nan")

    bayes_std: Dict[str, Dict[str, float]] = {}
    for prev in std_prevalences:
        odds0 = float(prev) / max(1.0 - float(prev), 1e-9)
        odds_pos = odds0 * float(pt_p)
        odds_q = odds0 * float(pt_q)
        odds_neg = odds0 * float(pt_n)
        ppv_p = 100.0 * odds_pos / (1.0 + odds_pos) if math.isfinite(odds_pos) else 100.0
        post_q = 100.0 * odds_q / (1.0 + odds_q)
        npv_n = 100.0 * (1.0 / (1.0 + odds_neg))
        bayes_std[f"prevalence_{round(prev * 100)}pct"] = {
            "pre_test_prevalence_pct": round(100.0 * float(prev), 2),
            "ppv_t_plus_pct": round(ppv_p, 2),
            "post_test_prob_t_q_pct": round(post_q, 2),
            "npv_t_minus_pct": round(npv_n, 3),
            "false_omission_rate_t_minus_pct": round(100.0 - npv_n, 3),
        }

    return {
        "lr_pos_t_plus": {
            "point": round(float(pt_p), 2) if fp > 0 else float("inf"),
            "ci95": [round(float(np.quantile(bp, 0.025)), 2), round(float(np.quantile(bp, 0.975)), 2)] if fp > 0 else None,
        },
        "lr_indet_t_q": {
            "point": round(float(pt_q), 3),
            "ci95": [round(float(np.quantile(bq, 0.025)), 3), round(float(np.quantile(bq, 0.975)), 3)],
        },
        "lr_neg_t_minus": {
            "point_4dec": round(float(pt_n), 4),
            "ci95_4dec": [round(float(np.quantile(bn, 0.025)), 4), round(float(np.quantile(bn, 0.975)), 4)],
        },
        "native_ppv_t_plus": {
            "count": int(tp),
            "denom": int(tp + fp),
            "pct": round(native_ppv, 2) if not math.isnan(native_ppv) else None,
            "ci95_exact": list(clopper_pearson_ci95_exact(tp, tp + fp, decimals=2)) if (tp + fp) > 0 else None,
        },
        "native_npv_t_minus": {
            "count": int(tn),
            "denom": int(tn + fn),
            "pct": round(native_npv, 3) if not math.isnan(native_npv) else None,
            "ci95_exact": list(clopper_pearson_ci95_exact(tn, tn + fn, decimals=3)) if (tn + fn) > 0 else None,
        },
        "bayes_standardized_predictive_values": bayes_std,
    }


def summarize_five_arm_mechanism(
    name: str,
    tri_3l_base: Dict[str, np.ndarray],
    tri_4l_fixed: Dict[str, np.ndarray],
    tri_s3_arm: Dict[str, np.ndarray],
    tri_s4_arm: Dict[str, np.ndarray],
    tri_adaptive: Dict[str, np.ndarray],
    esc_m: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    p_adap: np.ndarray,
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    cluster_ids: Optional[np.ndarray] = None,
    m_norm: Optional[np.ndarray] = None,
    m_ber: Optional[np.ndarray] = None,
    m_peric: Optional[np.ndarray] = None,
    m_old: Optional[np.ndarray] = None,
    m_cond: Optional[np.ndarray] = None,
    m_ste: Optional[np.ndarray] = None,
    pd3: Optional[np.ndarray] = None,
    pd4: Optional[np.ndarray] = None,
    pd_adap: Optional[np.ndarray] = None,
    post_selection_valid_s3: bool = True,
    post_selection_valid_s4: bool = True,
    n_boot: int = 1000,
    seed: int = 20261219,
    precomputed_always_3l: Optional[Dict[str, Any]] = None,
    precomputed_always_4l: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize all 5 arms (`always_3l`, `stopped_3l_s3`, `escalated_4l_s4`, `adaptive_3_to_4l`, `always_4l`)."""
    n = len(p3)
    esc = np.asarray(esc_m, dtype=bool)
    stop = ~esc

    def _pack_arm(p_e: np.ndarray, tri: Dict[str, np.ndarray], scans: float, sub_m: Optional[np.ndarray], pd_e: Optional[np.ndarray], a_seed: int) -> Dict[str, Any]:
        sub = np.ones(n, dtype=bool) if sub_m is None else np.asarray(sub_m, dtype=bool)
        pos = m_ac & sub
        ctrl = m_ctrl & (~m_ac) & sub
        keep = pos | ctrl
        c_keep = None if cluster_ids is None else np.asarray(cluster_ids)[keep]
        out: Dict[str, Any] = {
            "n_subset": int(sub.sum()),
            "avg_scans": round(float(scans), 3),
            "acute_h0_auroc": patient_clustered_auroc_ci95(pos[keep].astype(np.int64), p_e[keep, 0], c_keep, n_boot=n_boot, seed=seed + a_seed + 1) if (int(pos.sum()) > 0 and int(ctrl.sum()) > 0) else {},
            "zones": {
                "acute": safe_three_zone_summary(pos, tri, cluster_ids, n_boot=n_boot, seed=seed + a_seed + 2),
                "all_controls": safe_three_zone_summary(ctrl, tri, cluster_ids, n_boot=n_boot, seed=seed + a_seed + 3),
            },
            "lrs_and_ppv": compute_lrs_and_predictive_values(pos, ctrl, tri, cluster_ids, n_boot=n_boot, seed=seed + a_seed + 4),
        }
        for z_name, z_mask, z_off in (
            ("pure_normals", m_norm, 5),
            ("ber", m_ber, 6),
            ("acute_pericarditis", m_peric, 7),
            ("isolated_old_scar", m_old, 8),
            ("conduction_mimics", m_cond, 9),
        ):
            if z_mask is not None:
                zm = np.asarray(z_mask, dtype=bool) & (~m_ac if z_name != "pure_normals" else True) & sub
                if int(zm.sum()) > 0:
                    out["zones"][z_name] = safe_three_zone_summary(zm, tri, cluster_ids, n_boot=n_boot, seed=seed + a_seed + z_off)
        if m_ste is not None and m_ber is not None:
            ps = np.asarray(m_ste, dtype=bool) & sub
            pb = np.asarray(m_ber, dtype=bool) & (~m_ac) & sub
            if int(ps.sum()) > 0 and int(pb.sum()) > 0:
                kb = ps | pb
                sc_b = pd_e[kb] if pd_e is not None else p_e[kb, 0]
                ckb = None if cluster_ids is None else np.asarray(cluster_ids)[kb]
                out["ste_vs_ber_auroc"] = patient_clustered_auroc_ci95(ps[kb].astype(np.int64), sc_b, ckb, n_boot=n_boot, seed=seed + a_seed + 10)
        return out

    return {
        "mechanism_name": name,
        "post_selection_valid_s3": bool(post_selection_valid_s3),
        "post_selection_valid_s4": bool(post_selection_valid_s4),
        "overall_escalation_rate_pct": round(100.0 * float(esc.mean()), 2),
        "acute_escalation_rate_pct": round(100.0 * float(esc[m_ac].mean()), 2) if int(m_ac.sum()) > 0 else None,
        "control_escalation_rate_pct": round(100.0 * float(esc[m_ctrl].mean()), 2) if int(m_ctrl.sum()) > 0 else None,
        "always_3l": precomputed_always_3l if precomputed_always_3l is not None else _pack_arm(p3, tri_3l_base, 3.0, None, pd3, 100),
        "stopped_3l_s3": _pack_arm(p3, tri_s3_arm, 3.0, stop, pd3, 200),
        "escalated_4l_s4": _pack_arm(p4, tri_s4_arm, 4.0, esc, pd4, 300),
        "adaptive_3_to_4l": _pack_arm(p_adap, tri_adaptive, 3.0 + float(esc.mean()), None, pd_adap, 400),
        "always_4l": precomputed_always_4l if precomputed_always_4l is not None else _pack_arm(p4, tri_4l_fixed, 4.0, None, pd4, 500),
    }


def build_exhaustive_100pct_contingency_table(
    n_usable: int,
    ordered_strata: Sequence[Tuple[str, np.ndarray]],
    tri: Dict[str, np.ndarray],
    true_acute_ste_mask: np.ndarray,
    true_any_acute_or_isch_mask: np.ndarray,
) -> Dict[str, Any]:
    """Partition 100.0% of usable records into mutually exclusive strata and compute full-cohort operational PPV & T? rate."""
    assigned = np.zeros(n_usable, dtype=bool)
    rows: List[Dict[str, Any]] = []
    for s_name, s_raw in ordered_strata:
        sm = np.asarray(s_raw, dtype=bool) & (~assigned)
        assigned |= sm
        cnt = int(sm.sum())
        n_p = int(tri["pred_alert"][sm].sum())
        n_q = int(tri["pred_indet"][sm].sum())
        n_m = int(tri["pred_safe"][sm].sum())
        rows.append({
            "stratum": s_name,
            "n": cnt,
            "cohort_share_pct": round(100.0 * cnt / max(n_usable, 1), 2),
            "t_plus_n": n_p,
            "t_plus_pct": round(100.0 * n_p / max(cnt, 1), 2) if cnt > 0 else 0.0,
            "t_q_n": n_q,
            "t_q_pct": round(100.0 * n_q / max(cnt, 1), 2) if cnt > 0 else 0.0,
            "t_minus_n": n_m,
            "t_minus_pct": round(100.0 * n_m / max(cnt, 1), 2) if cnt > 0 else 0.0,
        })
    rem = ~assigned
    if int(rem.sum()) > 0:
        cnt = int(rem.sum())
        rows.append({
            "stratum": "unclassified_remainder",
            "n": cnt,
            "cohort_share_pct": round(100.0 * cnt / max(n_usable, 1), 2),
            "t_plus_n": int(tri["pred_alert"][rem].sum()),
            "t_plus_pct": round(100.0 * float(tri["pred_alert"][rem].mean()), 2),
            "t_q_n": int(tri["pred_indet"][rem].sum()),
            "t_q_pct": round(100.0 * float(tri["pred_indet"][rem].mean()), 2),
            "t_minus_n": int(tri["pred_safe"][rem].sum()),
            "t_minus_pct": round(100.0 * float(tri["pred_safe"][rem].mean()), 2),
        })

    tot_alert = int(tri["pred_alert"].sum())
    tot_indet = int(tri["pred_indet"].sum())
    tot_safe = int(tri["pred_safe"].sum())
    tp_ste = int((tri["pred_alert"] & np.asarray(true_acute_ste_mask, dtype=bool)).sum())
    tp_any = int((tri["pred_alert"] & np.asarray(true_any_acute_or_isch_mask, dtype=bool)).sum())
    fn_ste = int((tri["pred_safe"] & np.asarray(true_acute_ste_mask, dtype=bool)).sum())

    return {
        "n_usable_total": int(n_usable),
        "sum_of_strata_verified": int(sum(r["n"] for r in rows)),
        "exact_100pct_partition": bool(sum(r["n"] for r in rows) == n_usable),
        "full_cohort_t_plus_n": tot_alert,
        "full_cohort_t_plus_rate_pct": round(100.0 * tot_alert / max(n_usable, 1), 2),
        "full_cohort_t_q_referral_n": tot_indet,
        "full_cohort_t_q_referral_rate_pct": round(100.0 * tot_indet / max(n_usable, 1), 2),
        "full_cohort_t_minus_n": tot_safe,
        "full_cohort_t_minus_rate_pct": round(100.0 * tot_safe / max(n_usable, 1), 2),
        "operational_full_cohort_ppv_acute_ste_pct": round(100.0 * tp_ste / max(tot_alert, 1), 2) if tot_alert > 0 else None,
        "operational_full_cohort_ppv_any_acute_or_isch_pct": round(100.0 * tp_any / max(tot_alert, 1), 2) if tot_alert > 0 else None,
        "operational_full_cohort_npv_acute_ste_pct": round(100.0 * (tot_safe - fn_ste) / max(tot_safe, 1), 3) if tot_safe > 0 else None,
        "strata": rows,
    }


def compute_calibration_and_reliability_curve(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """Compute TRIPOD+AI calibration metrics (`Brier`, `ECE`, `slope`, `intercept`, `AUPRC`) + reliability curve bins."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if int(y.sum()) == 0 or int((1 - y).sum()) == 0:
        return {}
    cal = calc_probability_calibration(y, p)
    cal["auroc"] = round(float(calc_auroc(y, p)), 4)
    cal["auprc"] = round(float(calc_auprc(y, p)), 4)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rel_bins = []
    for b in range(n_bins):
        m = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        if m.any():
            rel_bins.append({
                "bin_lo": round(float(edges[b]), 2),
                "bin_hi": round(float(edges[b + 1]), 2),
                "n": int(m.sum()),
                "mean_pred": round(float(p[m].mean()), 4),
                "obs_rate": round(float(y[m].mean()), 4),
            })
    cal["reliability_bins"] = rel_bins
    return cal


def compute_demographics_and_fairness(
    age_arr: np.ndarray,
    sex_arr: np.ndarray,
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    p_eff: np.ndarray,
    tri: Dict[str, np.ndarray],
    cluster_ids: Optional[np.ndarray] = None,
    m_ber: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute TRIPOD+AI baseline demographics & Sex/Age subgroup fairness (`Female` vs. `Male`; `<50`, `50-69`, `>=70` yr)."""
    age = np.asarray(age_arr, dtype=np.float64)
    sex = np.asarray(sex_arr, dtype=np.int64)  # 1 = Female, 0 = Male, -1 = Missing
    valid_age = np.isfinite(age) & (age > 0.0)
    valid_sex = (sex == 0) | (sex == 1)

    _, n_pat = _encode_clusters(cluster_ids, len(age))
    demo = {
        "n_ecgs": len(age),
        "n_unique_patients": int(n_pat),
        "age_available_n": int(valid_age.sum()),
        "age_missing_pct": round(100.0 * float((~valid_age).mean()), 2),
        "age_median": round(float(np.median(age[valid_age])), 1) if valid_age.any() else None,
        "age_iqr": [round(float(np.quantile(age[valid_age], 0.25)), 1), round(float(np.quantile(age[valid_age], 0.75)), 1)] if valid_age.any() else None,
        "sex_available_n": int(valid_sex.sum()),
        "sex_missing_pct": round(100.0 * float((~valid_sex).mean()), 2),
        "female_n": int((sex == 1).sum()),
        "female_pct_of_known": round(100.0 * float((sex[valid_sex] == 1).mean()), 1) if valid_sex.any() else None,
        "acute_n": int(m_ac.sum()),
        "acute_prevalence_pct": round(100.0 * float(m_ac.mean()), 2),
    }

    subgroups = {
        "female": sex == 1,
        "male": sex == 0,
        "age_lt_50": valid_age & (age < 50.0),
        "age_50_to_69": valid_age & (age >= 50.0) & (age < 70.0),
        "age_ge_70": valid_age & (age >= 70.0),
        "young_male_lt_50": (sex == 0) & valid_age & (age < 50.0),
    }
    fairness: Dict[str, Any] = {}
    for sg_name, sg_m in subgroups.items():
        pos = m_ac & sg_m
        ctrl = m_ctrl & (~m_ac) & sg_m
        keep = pos | ctrl
        entry: Dict[str, Any] = {
            "n_total": int(sg_m.sum()),
            "n_acute": int(pos.sum()),
            "n_controls": int(ctrl.sum()),
        }
        if int(pos.sum()) > 0 and int(ctrl.sum()) > 0:
            entry["acute_h0_auroc"] = round(float(calc_auroc(pos[keep].astype(np.int64), p_eff[keep, 0])), 4)
        if int(pos.sum()) > 0:
            entry["acute_zones"] = safe_three_zone_summary(pos, tri, cluster_ids, n_boot=500, seed=7100)
        if int(ctrl.sum()) > 0:
            entry["control_zones"] = safe_three_zone_summary(ctrl, tri, cluster_ids, n_boot=500, seed=7200)
        if m_ber is not None:
            bm = np.asarray(m_ber, dtype=bool) & (~m_ac) & sg_m
            if int(bm.sum()) > 0:
                entry["ber_zones"] = safe_three_zone_summary(bm, tri, cluster_ids, n_boot=500, seed=7300)
        fairness[sg_name] = entry

    return {"demographics": demo, "subgroup_fairness": fairness}


def compute_decision_curve_and_workload(
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    probs_acute: np.ndarray,
    tri_map: Dict[str, Dict[str, np.ndarray]],
    thresholds: Sequence[float] = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30),
    workload_prevalences: Sequence[float] = (0.02, 0.05, 0.15),
) -> Dict[str, Any]:
    """Compute Vickers-Elkin Decision Curve Analysis (DCA) net benefit & per-1,000 symptomatic encounter workload."""
    keep = np.asarray(m_ac, dtype=bool) | (np.asarray(m_ctrl, dtype=bool) & (~np.asarray(m_ac, dtype=bool)))
    y = np.asarray(m_ac, dtype=bool)[keep].astype(np.float64)
    p = np.asarray(probs_acute, dtype=np.float64)[keep]
    n = float(len(y))
    if n == 0 or y.sum() == 0:
        return {}
    prev = float(y.mean())

    dca_rows = []
    for pt in thresholds:
        w = float(pt) / max(1.0 - float(pt), 1e-9)
        pred = p >= float(pt)
        tp = float(np.sum(pred & (y == 1.0)))
        fp = float(np.sum(pred & (y == 0.0)))
        nb_model = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        dca_rows.append({
            "threshold_prob": round(float(pt), 3),
            "net_benefit_model": round(nb_model, 5),
            "net_benefit_refer_all": round(nb_all, 5),
            "net_benefit_refer_none": 0.0,
        })

    workload: Dict[str, Any] = {}
    pos_m = np.asarray(m_ac, dtype=bool)
    neg_m = np.asarray(m_ctrl, dtype=bool) & (~pos_m)
    for arm_name, tri in tri_map.items():
        sens_p = float(tri["pred_alert"][pos_m].mean())
        ind_p = float(tri["pred_indet"][pos_m].mean())
        fnr_p = float(tri["pred_safe"][pos_m].mean())
        fa_n = float(tri["pred_alert"][neg_m].mean())
        ind_n = float(tri["pred_indet"][neg_m].mean())
        tn_n = float(tri["pred_safe"][neg_m].mean())
        per_prev = {}
        for pr in workload_prevalences:
            n_mi = 1000.0 * float(pr)
            n_non = 1000.0 * (1.0 - float(pr))
            t_plus_tp = n_mi * sens_p
            t_plus_fp = n_non * fa_n
            t_q_mi = n_mi * ind_p
            t_q_non = n_non * ind_n
            t_minus_fn = n_mi * fnr_p
            t_minus_tn = n_non * tn_n
            per_prev[f"prevalence_{round(pr * 100)}pct"] = {
                "true_mi_per_1000": round(n_mi, 1),
                "urgent_t_plus_total": round(t_plus_tp + t_plus_fp, 1),
                "urgent_t_plus_true_mi": round(t_plus_tp, 1),
                "urgent_t_plus_false_alert": round(t_plus_fp, 1),
                "urgent_t_plus_ppv_pct": round(100.0 * t_plus_tp / max(t_plus_tp + t_plus_fp, 1e-9), 1),
                "indet_t_q_12lead_referrals_total": round(t_q_mi + t_q_non, 1),
                "indet_t_q_borderline_mi_captured": round(t_q_mi, 1),
                "non_alert_t_minus_total": round(t_minus_fn + t_minus_tn, 1),
                "non_alert_t_minus_missed_mi": round(t_minus_fn, 2),
                "non_alert_t_minus_npv_pct": round(100.0 * t_minus_tn / max(t_minus_fn + t_minus_tn, 1e-9), 3),
            }
        workload[arm_name] = per_prev

    return {"dca_curve": dca_rows, "per_1000_symptomatic_encounters": workload}

