"""Per-channel SQI quality gates, selective reacquisition, pericarditis-safe logit combiner, Stage-2 BER brake, and clinical triage."""

from __future__ import annotations

import copy
import math
from enum import Enum, IntEnum
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from ..signal.dsp import (
    SQI_MID,
    SQI_PER_LEAD_FLOOR,
    _sigmoid_np,
    beat_consistency_sqi_3seg,
    beat_consistency_sqi_10s,
)
from .conformal import calc_auroc

SQI_STRIP_BASE_FLOOR = 0.55


class TriageZone(IntEnum):
    """Mutually exclusive 3-zone clinical triage decision."""

    SAFE = 0
    INDETERMINATE = 1
    ALERT = 2


class TriageReason(IntEnum):
    """Explicit primary reason code explaining a TriageZone assignment."""

    OK = 0
    SQI_FAILED = 1
    ACUTE_ALERT = 2
    BER_VETO_INDET = 3
    PERICARDITIS_URGENT = 4
    PERICARDITIS_CONFORMAL_BLOCKED = 5
    UNCERTAIN_SCORE = 6
    ACUTE_ALERT_WITH_PERICARDITIS = 7
    BER_VETO_WITH_PERICARDITIS = 8


class VetoMode(str, Enum):
    """Explicit Stage-2 BER differential veto operating mode."""

    NONE = "none"
    CONDITIONAL_BER_VETO = "conditional_ber_veto"
    LEGACY_STAGE2 = "legacy_stage2"


def resolve_veto_mode(ucfg: Dict[str, Any], p_ste_diff: Optional[np.ndarray]) -> VetoMode:
    """Resolve the active Stage-2 BER veto mode from unified conformal config and differential scores."""
    if p_ste_diff is None:
        return VetoMode.NONE
    if "p_veto_ste_diff_2d" in ucfg:
        return VetoMode.CONDITIONAL_BER_VETO
    if "p_alert_ste_diff_2d" in ucfg:
        return VetoMode.LEGACY_STAGE2
    return VetoMode.NONE


def strip_sqi_floor_for_k(k_active: int, base_floor: float = SQI_STRIP_BASE_FLOOR) -> float:
    """Return K-scaled aggregate strip SQI floor strictly exceeding `(K - 1) / K` to block single-lead flatlines."""
    k = max(int(k_active), 1)
    if k == 1:
        return float(base_floor)
    return float(max(base_floor, (k - 1.0) / float(k) + 0.05))


def evaluate_quality_gate(
    lead_sqis: np.ndarray,
    has_lead4: Optional[np.ndarray] = None,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
    base_strip_floor: float = SQI_STRIP_BASE_FLOOR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate mandatory per-channel AND K-scaled aggregate Beat-SQI gate over `(N, C)` per-lead SQIs.

    Returns:
      - `gate_pass`:     `(N,)` bool — True iff EVERY active channel `>= min_lead_floor` AND active mean `>= strip_floor(K)`
      - `active_mean`:   `(N,)` float32 — mean Beat-SQI over active channels
      - `active_min`:    `(N,)` float32 — minimum Beat-SQI over active channels
      - `bad_lead_mask`: `(N, C)` bool — True for active channels falling below `min_lead_floor`
    """
    sq = np.asarray(lead_sqis, dtype=np.float32)
    if sq.ndim == 1:
        sq = sq[:, None]
    n, n_ch = sq.shape
    if n_ch == 4 and has_lead4 is not None:
        hl4 = np.asarray(has_lead4, dtype=bool).reshape(n)
    elif n_ch == 4:
        raise ValueError(
            "evaluate_quality_gate requires explicit `has_lead4` when given 4-column SQI arrays "
            "(slice `sq[:, :3]` for 3-lead mode or pass `has_lead4` explicitly)."
        )
    else:
        hl4 = np.zeros(n, dtype=bool)

    active_mask = np.ones((n, n_ch), dtype=bool)
    if n_ch == 4:
        active_mask[:, 3] = hl4

    k_active = active_mask.sum(axis=1).astype(np.int64)
    active_sum = np.where(active_mask, sq, 0.0).sum(axis=1)
    active_mean = (active_sum / np.maximum(k_active, 1)).astype(np.float32)
    active_min = np.where(active_mask, sq, np.inf).min(axis=1).astype(np.float32)
    bad_lead_mask = active_mask & (sq < float(min_lead_floor))

    strip_floors = np.array([strip_sqi_floor_for_k(int(k), base_floor=base_strip_floor) for k in k_active], dtype=np.float32)
    gate_pass = (active_min >= float(min_lead_floor)) & (active_mean >= strip_floors)
    return gate_pass, active_mean, active_min, bad_lead_mask


def select_leads_for_reacquisition(
    lead_sqis_1d: Sequence[float] | np.ndarray,
    has_lead4: Optional[bool] = None,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
    base_strip_floor: float = SQI_STRIP_BASE_FLOOR,
) -> Dict[str, Any]:
    """Identify degraded channels for selective single-lead re-capture while caching verified clean channels."""
    sq = np.asarray(lead_sqis_1d, dtype=np.float32).reshape(1, -1)
    n_ch = sq.shape[1]
    hl4_arr = None if has_lead4 is None else np.array([bool(has_lead4)], dtype=bool)
    passed, mean_sqi, min_sqi, bad_mask = evaluate_quality_gate(
        sq, has_lead4=hl4_arr, min_lead_floor=min_lead_floor, base_strip_floor=base_strip_floor
    )
    active_count = 4 if (n_ch == 4 and (has_lead4 is None or bool(has_lead4))) else min(n_ch, 3)
    bad_indices = [int(k) for k in range(active_count) if bool(bad_mask[0, k])]
    if (not bool(passed[0])) and len(bad_indices) == 0:
        # Strip mean fell below K-scaled floor despite every channel >= min_lead_floor -> reacquire lowest-SQI channel
        worst = int(np.argmin(sq[0, :active_count]))
        bad_indices = [worst]
    cached_clean = [int(k) for k in range(active_count) if k not in bad_indices]
    return {
        "passed": bool(passed[0]),
        "active_channels": int(active_count),
        "strip_mean_sqi": float(mean_sqi[0]),
        "min_lead_sqi": float(min_sqi[0]),
        "strip_floor_required": strip_sqi_floor_for_k(active_count, base_floor=base_strip_floor),
        "cached_clean_leads": cached_clean,
        "reacquire_leads": bad_indices,
    }


def compute_per_lead_sqis_np(x_arr: np.ndarray) -> np.ndarray:
    """Compute Orphanidou Beat-Consistency SQI per channel `(N, C)` without prematurely collapsing to strip mean."""
    x = np.asarray(x_arr, dtype=np.float32)
    n_tot, n_ch, t_len = x.shape
    lead_fn = beat_consistency_sqi_3seg if t_len <= 1000 else beat_consistency_sqi_10s
    out = np.empty((n_tot, n_ch), dtype=np.float32)
    for i in range(n_tot):
        for c in range(n_ch):
            out[i, c] = float(lead_fn(x[i, c]))
    return out


def compute_dev_select_metrics(
    y_true_6: np.ndarray,
    probs_6: np.ndarray,
    m_true_6: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute DEV-SELECT discrimination metrics, honoring label-validity masks when provided."""
    y = np.asarray(y_true_6, dtype=np.float32)
    p = np.asarray(probs_6, dtype=np.float32)
    m = np.ones_like(y, dtype=np.float32) if m_true_6 is None else np.asarray(m_true_6, dtype=np.float32)
    n_h = int(y.shape[1])
    aucs: list[float] = []
    for h in range(n_h):
        keep_h = m[:, h] > 0.5
        if int(keep_h.sum()) < 2:
            aucs.append(float("nan"))
        else:
            aucs.append(calc_auroc((y[keep_h, h] == 1.0).astype(np.int64), p[keep_h, h]))

    v0 = m[:, 0] > 0.5
    m_ste = v0 & (y[:, 0] == 1.0)
    m_ber = v0 & (m[:, 4] > 0.5) & (y[:, 4] == 1.0) & (y[:, 0] == 0.0)
    m_peric = v0 & (m[:, 5] > 0.5) & (y[:, 5] == 1.0) & (y[:, 0] == 0.0)
    m_old = v0 & (m[:, 1] > 0.5) & (m[:, 2] > 0.5) & (y[:, 2] == 1.0) & (y[:, 0] == 0.0) & (y[:, 1] == 0.0)

    def _pair_auc(pos_m: np.ndarray, neg_m: np.ndarray) -> float:
        keep = pos_m | neg_m
        if int(pos_m.sum()) == 0 or int(neg_m.sum()) == 0:
            return float("nan")
        return calc_auroc(pos_m[keep].astype(np.int64), p[keep, 0])

    ste_vs_ber = _pair_auc(m_ste, m_ber)
    ste_vs_peric = _pair_auc(m_ste, m_peric)
    ste_vs_scar = _pair_auc(m_ste, m_old)

    def _safe(v: float, fb: float) -> float:
        return fb if np.isnan(v) else float(v)

    a0 = _safe(aucs[0], 0.5)
    a1 = _safe(aucs[1], 0.5)
    composite = (
        0.28 * a0
        + 0.25 * a1
        + 0.08 * _safe(aucs[2], a0)
        + 0.05 * _safe(aucs[3], a0)
        + 0.09 * _safe(aucs[4], a0)
        + 0.06 * _safe(aucs[5], a0)
        + 0.12 * _safe(ste_vs_ber, a0)
        + 0.07 * _safe(ste_vs_scar, a0)
    )
    out = {
        "composite": float(composite),
        "acute_ste": float(aucs[0]),
        "active_isch": float(aucs[1]),
        "prior_scar": float(aucs[2]),
        "conduction_mimic": float(aucs[3]),
        "benign_early_repol": float(aucs[4]),
        "acute_pericarditis": float(aucs[5]),
        "ste_vs_ber": float(ste_vs_ber),
        "ste_vs_pericarditis": float(ste_vs_peric),
        "ste_vs_scar": float(ste_vs_scar),
    }
    if n_h >= 7:
        out["lvh_hypertrophy"] = float(aucs[6])
    return out


def apply_logit_combiner(
    mean_logits_6: np.ndarray,
    combiner_cfg: Optional[Dict[str, Any]],
    has_verified_baseline: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply V3 safety-constrained 6-head logit combiner + BER-ONLY superlinear survival brake.

    Clinical Safety Invariants:
      1. `Head 5 (acute_pericarditis)` is STRICTLY FORBIDDEN from damping `Head 0` (`w_head0[5]` forced `>= 0.0`,
         never enters the superlinear survival brake).
      2. `Head 2 (prior_scar)` is STRICTLY FORBIDDEN from damping `Head 0` unless `has_verified_baseline` is True
         (protecting early acute Q-wave STEMI presentations).
      3. Superlinear survival damping `gamma * log(1 - sigmoid(l_4))` acts EXCLUSIVELY via `Head 4 (benign_early_repol)`.
    """
    lg = np.asarray(mean_logits_6, dtype=np.float64)
    n_h = int(lg.shape[1]) if lg.ndim == 2 else 6
    if len(lg) == 0:
        return np.zeros((0, n_h), dtype=np.float32)

    out_lg = lg.copy()
    if combiner_cfg is not None:
        w_h0 = combiner_cfg.get("w_head0")
        b_h0 = float(combiner_cfg.get("b_head0", 0.0))
        if isinstance(w_h0, (list, tuple, np.ndarray)) and len(w_h0) == n_h:
            w0 = np.asarray(w_h0, dtype=np.float64).copy()
            # Safety clamp: Pericarditis (idx 5) NEVER negatively damps Head 0!
            w0[5] = max(w0[5], 0.0)
            if has_verified_baseline is None:
                # Single-snapshot mode: Old Scar (idx 2) NEVER negatively damps Head 0!
                w0[2] = max(w0[2], 0.0)
                out_lg[:, 0] = lg @ w0 + b_h0
            else:
                hb = np.asarray(has_verified_baseline, dtype=bool).reshape(-1)
                w0_no_base = w0.copy()
                w0_no_base[2] = max(w0_no_base[2], 0.0)
                out_lg[:, 0] = np.where(hb, lg @ w0 + b_h0, lg @ w0_no_base + b_h0)

        w_h1 = combiner_cfg.get("w_head1")
        b_h1 = float(combiner_cfg.get("b_head1", 0.0))
        if isinstance(w_h1, (list, tuple, np.ndarray)) and len(w_h1) == n_h:
            w1 = np.asarray(w_h1, dtype=np.float64).copy()
            w1[5] = max(w1[5], 0.0)  # Pericarditis NEVER damps Active Ischemia either
            out_lg[:, 1] = lg @ w1 + b_h1

        # Superlinear survival brake STRICTLY driven by Head 4 (`benign_early_repol`), NEVER Head 5 (`acute_pericarditis`)
        g0 = max(float(combiner_cfg.get("gamma_ste_ber", 0.0)), 0.0)
        g1 = max(float(combiner_cfg.get("gamma_isch_ber", 0.0)), 0.0)
        if g0 > 0.0 or g1 > 0.0:
            l4 = np.clip(lg[:, 4], -25.0, 25.0)
            log_1m_p4 = -np.logaddexp(0.0, l4)
            if g0 > 0.0:
                out_lg[:, 0] = out_lg[:, 0] + g0 * log_1m_p4
            if g1 > 0.0:
                out_lg[:, 1] = out_lg[:, 1] + g1 * log_1m_p4

    return _sigmoid_np(out_lg).astype(np.float32)


def _head_combiner_bounds(head_idx: int, n_h: int) -> list[Tuple[float, float]]:
    """Clinical safety bounds: uncorroborated scar and acute pericarditis never damp Head 0 or Head 1."""
    bounds: list[Tuple[float, float]] = [(-0.4, 1.5)] * n_h + [(-4.0, 4.0)]
    bounds[head_idx] = (0.5, 1.6)
    if head_idx == 0:
        bounds[1] = (-0.1, 0.8)
        bounds[2] = (0.0, 0.0)
        bounds[3] = (-0.5, 0.0)
        bounds[4] = (-1.0, 0.0)  # ONLY BER may damp Head 0
        bounds[5] = (0.0, 0.0)   # Pericarditis strictly non-inhibitory!
        if n_h >= 7:
            bounds[6] = (-0.5, 0.0)  # LVH strain mimic may damp false Head-0 STE independently of CD
    elif head_idx == 1:
        bounds[0] = (0.0, 0.8)
        bounds[2] = (0.0, 0.0)
        bounds[4] = (-0.8, 0.0)
        bounds[5] = (0.0, 0.0)
        if n_h >= 7:
            bounds[6] = (-0.4, 0.4)
    return bounds


def fit_multihead_logit_combiner_on_dev_select(
    raw_logits_dev_select: np.ndarray,
    y_dev_select: np.ndarray,
    m_dev_select: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit safety-constrained 6-head logit combiner strictly on `DEV-SELECT` (frozen prior to `CONFORMAL-CAL`)."""
    lg = np.asarray(raw_logits_dev_select, dtype=np.float64)
    n_h = int(lg.shape[1]) if lg.ndim == 2 else 6
    p_base = _sigmoid_np(lg).astype(np.float32)
    base_m = compute_dev_select_metrics(y_dev_select, p_base, m_dev_select)

    default_cfg: Dict[str, Any] = {
        "fitted_partition": "DEV-SELECT (frozen prior to CONFORMAL-CAL)",
        "w_head0": [1.0] + [0.0] * (n_h - 1),
        "b_head0": 0.0,
        "w_head1": [0.0, 1.0] + [0.0] * (n_h - 2),
        "b_head1": 0.0,
        "gamma_ste_ber": 0.0,
        "gamma_isch_ber": 0.0,
        "accepted_head0": False,
        "accepted_head1": False,
        "accepted_ber_gate": False,
        "safety_invariants": {
            "pericarditis_damping_forbidden": True,
            "uncorroborated_scar_damping_forbidden": True,
            "survival_brake_head": "head4_benign_early_repol_only",
        },
        "dev_select_before": {k: None if np.isnan(v) else round(v, 4) for k, v in base_m.items()},
        "dev_select_after": {k: None if np.isnan(v) else round(v, 4) for k, v in base_m.items()},
    }
    if len(lg) < 20:
        return default_cfg

    mask = np.ones_like(y_dev_select, dtype=np.float64) if m_dev_select is None else np.asarray(m_dev_select, dtype=np.float64)

    def _fit_head_logistic(head_idx: int, c_reg: float, hard_neg_boost: np.ndarray) -> Tuple[np.ndarray, float]:
        keep = mask[:, head_idx] > 0.0
        X = lg[keep]
        y = y_dev_select[keep, head_idx].astype(np.float64)
        if len(y) < 10 or y.sum() < 2 or (len(y) - y.sum()) < 2:
            w_id = np.zeros(n_h, dtype=np.float64)
            w_id[head_idx] = 1.0
            return w_id, 0.0
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        pw = float(np.clip(math.sqrt(max(n_neg, 1.0) / max(n_pos, 1.0)), 1.0, 6.0))
        sw = np.where(y == 1.0, pw, hard_neg_boost[keep])
        sw = sw / max(float(sw.mean()), 1e-6)
        w_id = np.zeros(n_h, dtype=np.float64)
        w_id[head_idx] = 1.0

        def _loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = theta[:n_h], theta[n_h]
            z = np.clip(X @ w + b, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            bce = np.mean(sw * (np.logaddexp(0.0, z) - y * z))
            dw_diff = w - w_id
            reg = 0.5 * c_reg * float(np.dot(dw_diff, dw_diff)) + 0.01 * c_reg * (b * b)
            err = sw * (p - y) / float(len(y))
            gw = X.T @ err + c_reg * dw_diff
            gb = float(np.sum(err)) + 0.02 * c_reg * b
            return float(bce + reg), np.concatenate([gw, [gb]])

        bounds = _head_combiner_bounds(head_idx, n_h)

        x0 = np.concatenate([w_id, [0.0]])
        res = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        return res.x[:n_h], float(res.x[n_h])

    is_ber = (y_dev_select[:, 4] == 1.0) & (y_dev_select[:, 0] == 0.0)
    is_cond = (y_dev_select[:, 3] == 1.0) & (y_dev_select[:, 0] == 0.0) & (y_dev_select[:, 1] == 0.0)
    is_lvh = (
        (y_dev_select[:, 6] == 1.0) & (y_dev_select[:, 0] == 0.0) & (y_dev_select[:, 1] == 0.0)
        if n_h >= 7
        else np.zeros(len(y_dev_select), dtype=bool)
    )
    hn_h0 = 1.0 + 3.0 * is_ber.astype(np.float64) + 1.0 * is_cond.astype(np.float64) + 1.0 * is_lvh.astype(np.float64)
    hn_h1 = 1.0 + 3.0 * is_ber.astype(np.float64)

    best_cfg = copy.deepcopy(default_cfg)
    best_m = base_m
    best_score = base_m["composite"]

    for c_reg in (2.0, 0.8, 0.3, 0.1, 0.03):
        w0, b0 = _fit_head_logistic(0, c_reg, hn_h0)
        cand_cfg = copy.deepcopy(best_cfg)
        cand_cfg["w_head0"] = [round(float(v), 5) for v in w0]
        cand_cfg["b_head0"] = round(float(b0), 5)
        cm = compute_dev_select_metrics(y_dev_select, apply_logit_combiner(lg, cand_cfg), m_dev_select)
        no_deg = (
            (np.isnan(base_m["acute_ste"]) or cm["acute_ste"] >= base_m["acute_ste"] - 0.0005)
            and (np.isnan(base_m["ste_vs_ber"]) or cm["ste_vs_ber"] >= base_m["ste_vs_ber"] - 0.0005)
        )
        if no_deg and cm["composite"] > best_score + 1e-4:
            best_score, best_m, best_cfg = cm["composite"], cm, cand_cfg
            best_cfg["accepted_head0"] = True

    for c_reg in (2.0, 0.8, 0.3, 0.1, 0.03):
        w1, b1 = _fit_head_logistic(1, c_reg, hn_h1)
        cand_cfg = copy.deepcopy(best_cfg)
        cand_cfg["w_head1"] = [round(float(v), 5) for v in w1]
        cand_cfg["b_head1"] = round(float(b1), 5)
        cm = compute_dev_select_metrics(y_dev_select, apply_logit_combiner(lg, cand_cfg), m_dev_select)
        no_deg = np.isnan(base_m["active_isch"]) or cm["active_isch"] >= base_m["active_isch"] - 0.0003
        if no_deg and cm["composite"] > best_score + 1e-4:
            best_score, best_m, best_cfg = cm["composite"], cm, cand_cfg
            best_cfg["accepted_head1"] = True

    # BER-only superlinear survival brake sweep strictly on DEV-SELECT
    def _gate_obj(m: Dict[str, float]) -> float:
        a0 = 0.5 if np.isnan(m["acute_ste"]) else m["acute_ste"]
        a1 = 0.5 if np.isnan(m["active_isch"]) else m["active_isch"]
        sb = a0 if np.isnan(m["ste_vs_ber"]) else m["ste_vs_ber"]
        ss = a0 if np.isnan(m["ste_vs_scar"]) else m["ste_vs_scar"]
        return 0.34 * a0 + 0.30 * a1 + 0.24 * sb + 0.12 * ss

    best_gate_obj = _gate_obj(best_m)
    lin_base_cfg = copy.deepcopy(best_cfg)
    lin_base_m = copy.deepcopy(best_m)

    for g0 in (0.0, 0.10, 0.15, 0.25, 0.35, 0.50, 0.70, 0.90):
        for g1 in (0.0, 0.10, 0.20, 0.35):
            if g0 == 0.0 and g1 == 0.0:
                continue
            cand_cfg = copy.deepcopy(lin_base_cfg)
            cand_cfg["gamma_ste_ber"] = float(g0)
            cand_cfg["gamma_isch_ber"] = float(g1)
            cm = compute_dev_select_metrics(y_dev_select, apply_logit_combiner(lg, cand_cfg), m_dev_select)
            if np.isnan(cm["acute_ste"]) or np.isnan(cm["active_isch"]):
                continue
            no_deg = (
                cm["acute_ste"] >= lin_base_m["acute_ste"] - 0.0012
                and cm["active_isch"] >= lin_base_m["active_isch"] - 0.0005
                and (np.isnan(lin_base_m["ste_vs_scar"]) or cm["ste_vs_scar"] >= lin_base_m["ste_vs_scar"] - 0.0010)
            )
            sc = _gate_obj(cm)
            if no_deg and sc > best_gate_obj + 1e-4:
                best_gate_obj, best_m, best_cfg = sc, cm, cand_cfg
                best_cfg["accepted_ber_gate"] = True

    best_cfg["dev_select_after"] = {k: None if np.isnan(v) else round(v, 4) for k, v in best_m.items()}
    return best_cfg


def compute_stage2_differential_probs(
    mean_logits_6: np.ndarray,
    stage2_cfg: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Compute Stage-2 Conditional Acute-STE-vs-BER Differential probability (`T+` Alert veto ONLY; NEVER `T-`).

    Clinical Safety Invariants (hard-enforced in code, impossible to bypass via config):
      1. One-sided Softplus BER brake `-gamma_ber * log(1 + exp(l_4 - tau_4))`:
           - When `l_4 << tau_4` (Pure Normals and True Acute STEMIs), inhibition is ~0 (zero shift!).
           - When `l_4 > tau_4` (Benign Early Repolarization mimics), strongly demotes false `T+` alerts into
             `T?` (`possible_ber_mimic_indet`) while NEVER clearing any patient to `T-` ("Safe Clearance").
      2. `w_ste >= 0.3`, `w_isch >= 0.0`, `gamma_ber >= 0.0`.
      3. `Head 2 (prior_scar)`, `Head 3 (bbb_lvh_paced)`, and `Head 5 (acute_pericarditis)` have STRICTLY ZERO weight
         (cannot damp or veto `T+` or `T-` for early Q-wave STEMI, `STE + RBBB`, or Acute Pericarditis).
    """
    lg = np.asarray(mean_logits_6, dtype=np.float64)
    if len(lg) == 0:
        return np.zeros((0,), dtype=np.float32)
    l0 = np.clip(lg[:, 0], -25.0, 25.0)
    if not stage2_cfg or not stage2_cfg.get("enabled", True):
        return _sigmoid_np(l0).astype(np.float32)

    w_ste = max(float(stage2_cfg.get("w_ste", 1.0)), 0.3)
    w_isch = max(float(stage2_cfg.get("w_isch", 0.0)), 0.0)
    gamma_ber = max(float(stage2_cfg.get("gamma_ber", 0.0)), 0.0)
    tau_ber = float(stage2_cfg.get("tau_ber", -2.5))
    bias = float(stage2_cfg.get("bias", 0.0))

    l1 = np.clip(lg[:, 1], -25.0, 25.0)
    l4 = np.clip(lg[:, 4], -25.0, 25.0)
    use_lin_isch = bool(stage2_cfg.get("linear_isch", False)) or (stage2_cfg.get("mode") == "conditional_ber_veto")
    isch_term = l1 if use_lin_isch else np.logaddexp(0.0, l1)
    sp_ber = np.logaddexp(0.0, l4 - tau_ber)

    z = w_ste * l0 + w_isch * isch_term - gamma_ber * sp_ber + bias
    return _sigmoid_np(z).astype(np.float32)


def compute_stage2_scar_diagnostic_probs(
    mean_logits_6: np.ndarray,
    stage2_cfg: Optional[Dict[str, Any]],
) -> np.ndarray:
    """Compute diagnostic-only Acute-vs-Old-Scar contrast probability (reporting ONLY; NEVER gates `T-` or `T+`)."""
    lg = np.asarray(mean_logits_6, dtype=np.float64)
    if len(lg) == 0:
        return np.zeros((0,), dtype=np.float32)
    n_h = int(lg.shape[1]) if lg.ndim == 2 else 6
    sc = (stage2_cfg or {}).get("scar_diagnostic_only")
    if not isinstance(sc, dict) or not isinstance(sc.get("w"), (list, tuple)) or len(sc["w"]) != n_h:
        return _sigmoid_np(lg[:, 0]).astype(np.float32)
    w = np.asarray(sc["w"], dtype=np.float64)
    b = float(sc.get("b", 0.0))
    return _sigmoid_np(lg @ w + b).astype(np.float32)


def fit_stage2_differential_head_on_dev_select(
    raw_logits_dev_select: np.ndarray,
    y_dev_select: np.ndarray,
    m_dev_select: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit Strictly Conditional Stage-2 BER Veto Head on `DEV-SELECT` `(STE vs. BER)` (frozen prior to `CONFORMAL-CAL`).

    Why Strictly Conditional Veto (`alert_ste = alert_ste_raw & (p_ste_diff >= p_veto_ste_diff_2d)`):
      - Removes all tug-of-war with 15,000+ flat normals, unlocking the full `~0.88-0.91` `STE vs. BER` separation
        already embedded in `v3`'s frozen `(Head 0 STE, Head 1 Isch, Head 4 BER)` logits.
      - Because it runs ONLY as an AND-veto on encounters that already fired `alert_ste_raw`, it is mathematically
        impossible to create a single new false `T+` alert on Pure Normals, Old Scar, BBB/LVH, or Pericarditis,
        and leaves Stage-1 `T-` Safe Clearance 100% bit-for-bit untouched.
      - Conformal calibration of `p_veto_ste_diff_2d` on `CONFORMAL-CAL` true acute `T+` alerts at `alpha_veto = 0.05`
        preserves `>= 95%` of true STEMI `T+` alerts with finite-sample exchangeability guarantees.
    """
    lg = np.asarray(raw_logits_dev_select, dtype=np.float64)
    y = np.asarray(y_dev_select, dtype=np.float64)
    m = np.ones_like(y) if m_dev_select is None else np.asarray(m_dev_select, dtype=np.float64)

    base_p0 = _sigmoid_np(lg[:, 0])
    m0 = m[:, 0] > 0.5
    pos0 = (y[:, 0] == 1.0) & m0
    neg0 = (y[:, 0] == 0.0) & m0
    ber_neg = (y[:, 4] == 1.0) & (y[:, 0] == 0.0) & (y[:, 5] == 0.0)
    scar_neg = (y[:, 2] == 1.0) & (y[:, 0] == 0.0) & (y[:, 1] == 0.0)

    def _safe_auc(p_vec: np.ndarray, p_m: np.ndarray, n_m: np.ndarray) -> float:
        if int(p_m.sum()) < 2 or int(n_m.sum()) < 2:
            return float("nan")
        k = p_m | n_m
        return float(calc_auroc(p_m[k].astype(np.int64), p_vec[k]))

    base_all_auc = _safe_auc(base_p0, pos0, neg0)
    base_ber_auc = _safe_auc(base_p0, pos0, ber_neg)
    base_scar_auc = _safe_auc(base_p0, pos0, scar_neg)

    best_cfg: Dict[str, Any] = {
        "enabled": False,
        "mode": "conditional_ber_veto",
        "linear_isch": True,
        "fitted_partition": "DEV-SELECT (STE vs. BER only; frozen prior to CONFORMAL-CAL)",
        "triage_scope": "stage2_conditional_T_plus_veto_only_T_minus_untouched",
        "w_ste": 1.0,
        "w_isch": 0.0,
        "gamma_ber": 0.0,
        "tau_ber": -3.5,
        "bias": 0.0,
        "safety_invariants": {
            "t_minus_safe_clearance_untouched": True,
            "strictly_monotonic_t_plus_veto": True,
            "pericarditis_weight_strictly_zero": True,
            "old_scar_weight_strictly_zero": True,
            "conduction_weight_strictly_zero": True,
            "one_sided_ber_softplus_only": True,
        },
        "dev_select_before": {
            "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
            "ste_vs_ber_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
        },
        "dev_select_after": {
            "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
            "ste_vs_ber_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
            "ste_vs_ber_cv_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
        },
    }

    n_pos_ber = int(pos0.sum())
    n_neg_ber = int(ber_neg.sum())
    if n_pos_ber >= 5 and n_neg_ber >= 5:
        keep_idx = np.flatnonzero(pos0 | ber_neg)
        l0_k = np.clip(lg[keep_idx, 0], -25.0, 25.0)
        l1_k = np.clip(lg[keep_idx, 1], -25.0, 25.0)
        l4_k = np.clip(lg[keep_idx, 4], -25.0, 25.0)
        p0_k = base_p0[keep_idx]
        y_k = pos0[keep_idx].astype(np.float64)
        tail_w_k = np.where(p0_k >= 0.20, 3.0, 1.0)

        def _fit_subset(X_sub: np.ndarray, y_sub: np.ndarray, tw_sub: np.ndarray, c_reg: float) -> np.ndarray:
            p_m = y_sub == 1.0
            n_m = ~p_m
            w_p = max(float(tw_sub[p_m].sum()), 1e-6)
            w_n = max(float(tw_sub[n_m].sum()), 1e-6)
            sw_sub = np.where(p_m, 0.5 * len(y_sub) * tw_sub / w_p, 0.5 * len(y_sub) * tw_sub / w_n)

            def _loss_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                w = theta[:3]
                b = theta[3]
                z = np.clip(X_sub @ w + b, -25.0, 25.0)
                p = 1.0 / (1.0 + np.exp(-z))
                bce = float(np.mean(sw_sub * (np.logaddexp(0.0, z) - y_sub * z)))
                w_ref = np.array([0.8, 0.0, 0.0], dtype=np.float64)
                dw = w - w_ref
                reg = 0.5 * c_reg * float(np.dot(dw, dw)) + 0.01 * c_reg * (b * b)
                err = sw_sub * (p - y_sub) / float(len(y_sub))
                gw = X_sub.T @ err + c_reg * dw
                gb = float(np.sum(err)) + 0.02 * c_reg * b
                return bce + reg, np.array([gw[0], gw[1], gw[2], gb], dtype=np.float64)

            bounds = [(0.3, 4.0), (0.0, 4.0), (0.0, 8.0), (-6.0, 6.0)]
            res = minimize(
                _loss_grad,
                np.array([0.8, 0.5, 2.0, 0.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
            )
            return res.x

        def _tail_ber_rej_at_95(scores: np.ndarray) -> float:
            hi_pos = (y_k == 1.0) & (p0_k >= 0.25)
            hi_ber = (y_k == 0.0) & (p0_k >= 0.25)
            if int(hi_pos.sum()) < 5 or int(hi_ber.sum()) < 3:
                thr = float(np.quantile(scores[y_k == 1.0], 0.05))
                return float(np.mean(scores[y_k == 0.0] < thr))
            thr = float(np.quantile(scores[hi_pos], 0.05))
            return float(np.mean(scores[hi_ber] < thr))

        # Deterministic stratified K-fold CV on DEV-SELECT `(STE | BER)` with true one-sided `tau_ber in [-3.0, -1.0]`
        n_splits = min(5, n_pos_ber, n_neg_ber)
        rng_cv = np.random.default_rng(202631)
        pos_loc = np.flatnonzero(y_k == 1.0)
        neg_loc = np.flatnonzero(y_k == 0.0)
        rng_cv.shuffle(pos_loc)
        rng_cv.shuffle(neg_loc)
        fold_id = np.zeros(len(y_k), dtype=np.int64)
        for fi in range(n_splits):
            fold_id[pos_loc[fi::n_splits]] = fi
            fold_id[neg_loc[fi::n_splits]] = fi

        base_rej = _tail_ber_rej_at_95(p0_k)
        best_obj = 0.55 * (float(base_ber_auc) if not np.isnan(base_ber_auc) else 0.5) + 0.45 * base_rej
        best_cv_auc = float(base_ber_auc) if not np.isnan(base_ber_auc) else 0.5
        best_hyper: Optional[Tuple[float, float]] = None

        for tau_ber in (-3.0, -2.5, -2.0, -1.5, -1.0):
            sp4_k = np.logaddexp(0.0, l4_k - tau_ber)
            X_k = np.stack([l0_k, l1_k, -sp4_k], axis=1)
            for c_reg in (0.35, 0.12, 0.04, 0.015):
                if n_splits >= 3:
                    oof_scores = np.zeros(len(y_k), dtype=np.float64)
                    for fi in range(n_splits):
                        tr_m = fold_id != fi
                        va_m = fold_id == fi
                        th = _fit_subset(X_k[tr_m], y_k[tr_m], tail_w_k[tr_m], c_reg)
                        oof_scores[va_m] = _sigmoid_np(X_k[va_m] @ th[:3] + th[3])
                    cv_auc = float(calc_auroc(y_k.astype(np.int64), oof_scores))
                    cv_rej = _tail_ber_rej_at_95(oof_scores)
                else:
                    th = _fit_subset(X_k, y_k, tail_w_k, c_reg)
                    sc_all = _sigmoid_np(X_k @ th[:3] + th[3])
                    cv_auc = float(calc_auroc(y_k.astype(np.int64), sc_all))
                    cv_rej = _tail_ber_rej_at_95(sc_all)
                obj = 0.55 * cv_auc + 0.45 * cv_rej
                if not np.isnan(cv_auc) and obj > best_obj + 1e-4:
                    best_obj = obj
                    best_cv_auc = cv_auc
                    best_hyper = (float(tau_ber), float(c_reg))

        if best_hyper is not None:
            tau_star, creg_star = best_hyper
            sp4_star = np.logaddexp(0.0, l4_k - tau_star)
            X_star = np.stack([l0_k, l1_k, -sp4_star], axis=1)
            th_star = _fit_subset(X_star, y_k, tail_w_k, creg_star)
            cand = {
                "enabled": True,
                "mode": "conditional_ber_veto",
                "linear_isch": True,
                "w_ste": round(float(th_star[0]), 5),
                "w_isch": round(float(th_star[1]), 5),
                "gamma_ber": round(float(th_star[2]), 5),
                "tau_ber": float(tau_star),
                "bias": round(float(th_star[3]), 5),
                "c_reg": float(creg_star),
            }
            p_cand = compute_stage2_differential_probs(lg, cand)
            c_ber = _safe_auc(p_cand, pos0, ber_neg)
            if not np.isnan(c_ber) and c_ber > (base_ber_auc + 0.005 if not np.isnan(base_ber_auc) else 0.5):
                best_cfg.update(cand)
                best_cfg["dev_select_after"] = {
                    # Stage-1 global STE-vs-ALL AUROC is preserved untouched because Stage-2 is strictly a conditional T+ veto
                    "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
                    "ste_vs_ber_auroc": round(c_ber, 4),
                    "ste_vs_ber_cv_auroc": round(best_cv_auc, 4),
                }

    # Diagnostic-only Acute STE vs. Isolated Old Scar contrast (strictly reporting ONLY — never gates T- or T+!)
    if int(pos0.sum()) >= 5 and int(scar_neg.sum()) >= 5:
        n_h = int(lg.shape[1])
        k_sc = pos0 | scar_neg
        X_sc = np.clip(lg[k_sc], -25.0, 25.0)
        y_sc = pos0[k_sc].astype(np.float64)
        n_p, n_n = max(float(y_sc.sum()), 1.0), max(float(len(y_sc) - y_sc.sum()), 1.0)
        sw_sc = np.where(y_sc == 1.0, 0.5 * len(y_sc) / n_p, 0.5 * len(y_sc) / n_n)

        def _sc_loss_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = th[:n_h], th[n_h]
            z = np.clip(X_sc @ w + b, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.mean(sw_sc * (np.logaddexp(0.0, z) - y_sc * z))) + 0.05 * float(np.dot(w, w))
            err = sw_sc * (p - y_sc) / float(len(y_sc))
            return loss, np.concatenate([X_sc.T @ err + 0.10 * w, [float(np.sum(err))]])

        r_sc = minimize(_sc_loss_grad, np.zeros(n_h + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        p_sc_after = _sigmoid_np(lg @ r_sc.x[:n_h] + float(r_sc.x[n_h]))
        after_scar_auc = _safe_auc(p_sc_after, pos0, scar_neg)
        best_cfg["scar_diagnostic_only"] = {
            "triage_enabled": False,
            "w": [round(float(v), 5) for v in r_sc.x[:n_h]],
            "b": round(float(r_sc.x[n_h]), 5),
            "dev_select_before_auroc": None if np.isnan(base_scar_auc) else round(base_scar_auc, 4),
            "dev_select_after_auroc": None if np.isnan(after_scar_auc) else round(after_scar_auc, 4),
        }

    return best_cfg


def apply_clinical_triage(
    p6: np.ndarray,
    lead_sqis: np.ndarray,
    conformal_cfg: Dict[str, Any],
    has_lead4: Optional[np.ndarray] = None,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
    tau_pericarditis: float = 0.50,
    p_ste_diff: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Execute V3 clinical 3-zone triage with per-channel SQI gate, Two-Stage BER Differential `T+`, and pericarditis safety.

    Stage-1 / Stage-2 Decoupling Invariant:
      - `pred_safe` (`T-` Safe Clearance) uses PURE un-damped `p6[:, 0]` & `p6[:, 1]` AND is STRICTLY False
        whenever `urgent_pericarditis` is True — BER can NEVER clear any patient to `T-`.
      - When `p_ste_diff` AND `p_alert_ste_diff_2d` are provided, Stage-2 `T+` Urgent STEMI Alert uses `p_ste_diff`
        (demoting high-`p_ber` mimics out of false `T+` into `T?` with `possible_ber_mimic_indet = True`).

    Returns dict of boolean arrays `(N,)`:
      - `gate_pass`:               Passed per-channel AND K-scaled strip Beat-SQI gate
      - `pred_alert`:              `T+` High-confidence Acute STE / Active Ischemia alert
      - `pred_safe`:               `T-` Low-risk Safe Clearance (STRICTLY False if `urgent_pericarditis` is True!)
      - `pred_indet`:              `T?` Indeterminate / Abstain (includes SQI-failed strips & BER-rescued mimics)
      - `urgent_pericarditis`:     Dedicated Acute Pericarditis / Myopericarditis clinical-evaluation flag (never `T-`!)
      - `possible_ber_mimic_indet`: Non-safe encounters held back from `T+` by Stage-2 BER Differential Head (`T?`)
    """
    p = np.asarray(p6, dtype=np.float64)
    gate_pass, active_mean, _, _ = evaluate_quality_gate(
        lead_sqis, has_lead4=has_lead4, min_lead_floor=min_lead_floor
    )

    ucfg = conformal_cfg["unified_acute_triage"]
    pa_ste = {int(k): float(v) for k, v in ucfg["p_alert_ste_2d"].items()}
    pa_isch = {int(k): float(v) for k, v in ucfg["p_alert_isch_2d"].items()}
    ps_ste = {int(k): float(v) for k, v in ucfg["p_safe_ste_2d"].items()}
    ps_isch = {int(k): float(v) for k, v in ucfg["p_safe_isch_2d"].items()}

    mod = gate_pass & (active_mean < SQI_MID)
    high = gate_pass & (active_mean >= SQI_MID)

    alert_ste_raw = (mod & (p[:, 0] >= pa_ste[0])) | (high & (p[:, 0] >= pa_ste[1]))
    alert_isch = (mod & (p[:, 1] >= pa_isch[0])) | (high & (p[:, 1] >= pa_isch[1]))

    veto_mode = resolve_veto_mode(ucfg, p_ste_diff)
    if veto_mode is VetoMode.CONDITIONAL_BER_VETO:
        pd_arr = np.asarray(p_ste_diff, dtype=np.float64).reshape(-1)
        pv_diff = {int(k): float(v) for k, v in ucfg["p_veto_ste_diff_2d"].items()}
        veto_pass = (mod & (pd_arr >= pv_diff[0])) | (high & (pd_arr >= pv_diff[1]))
        # Strictly monotonic conditional veto: can ONLY hold back `alert_ste_raw` -> `T?`, NEVER add a new `T+`!
        alert_ste = alert_ste_raw & veto_pass
    elif veto_mode is VetoMode.LEGACY_STAGE2:
        pd_arr = np.asarray(p_ste_diff, dtype=np.float64).reshape(-1)
        pa_diff = {int(k): float(v) for k, v in ucfg["p_alert_ste_diff_2d"].items()}
        alert_ste = (mod & (pd_arr >= pa_diff[0])) | (high & (pd_arr >= pa_diff[1]))
    else:
        alert_ste = alert_ste_raw

    pred_alert_raw = alert_ste | alert_isch

    # Stage 1 (`T-` Safe Clearance): STRICTLY driven by PURE un-damped `p[:, 0]` & `p[:, 1]` (never `p_ste_diff`!)
    safe_ste = (mod & (p[:, 0] <= ps_ste[0])) | (high & (p[:, 0] <= ps_ste[1]))
    safe_isch = (mod & (p[:, 1] <= ps_isch[0])) | (high & (p[:, 1] <= ps_isch[1]))
    raw_safe = gate_pass & (~pred_alert_raw) & (~alert_ste_raw) & safe_ste & safe_isch

    # Hard Safety Invariant: Acute Pericarditis / Myopericarditis NEVER clears to T- ("Safe Clearance").
    urgent_peric = (
        gate_pass & (p[:, 5] >= float(tau_pericarditis))
        if p.shape[1] >= 6
        else np.zeros(len(p), dtype=bool)
    )
    pred_safe_raw = raw_safe & (~urgent_peric)

    # Single source of truth: mutually exclusive TriageZone state-code array
    zone = np.full(len(p), TriageZone.INDETERMINATE, dtype=np.int8)
    zone[pred_alert_raw] = TriageZone.ALERT
    zone[pred_safe_raw] = TriageZone.SAFE

    pred_alert = zone == TriageZone.ALERT
    pred_safe = zone == TriageZone.SAFE
    pred_indet = zone == TriageZone.INDETERMINATE
    if veto_mode is VetoMode.LEGACY_STAGE2:
        safe_ste = safe_ste & (~pred_alert)
    possible_ber_indet = (
        gate_pass & pred_indet & alert_ste_raw & (~alert_ste)
        if veto_mode is not VetoMode.NONE
        else np.zeros(len(p), dtype=bool)
    )

    reason = np.full(len(p), TriageReason.UNCERTAIN_SCORE, dtype=np.int8)
    reason[possible_ber_indet & (~urgent_peric)] = TriageReason.BER_VETO_INDET
    reason[urgent_peric & pred_indet & (~possible_ber_indet)] = TriageReason.PERICARDITIS_URGENT
    reason[possible_ber_indet & urgent_peric] = TriageReason.BER_VETO_WITH_PERICARDITIS
    reason[pred_safe] = TriageReason.OK
    reason[pred_alert & (~urgent_peric)] = TriageReason.ACUTE_ALERT
    reason[pred_alert & urgent_peric] = TriageReason.ACUTE_ALERT_WITH_PERICARDITIS
    reason[~gate_pass] = TriageReason.SQI_FAILED

    return {
        "zone": zone,
        "reason": reason,
        "gate_pass": gate_pass,
        "pred_alert": pred_alert,
        "pred_safe": pred_safe,
        "pred_indet": pred_indet,
        "urgent_pericarditis": urgent_peric,
        "possible_ber_mimic_indet": possible_ber_indet,
        "safe_ste": safe_ste,
        "safe_isch": safe_isch,
    }


def fit_stage2_ber_veto_on_dev_select(
    raw_logits_dev_select: np.ndarray,
    y_dev_select: np.ndarray,
    m_dev_select: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit Tail-Focused Strictly Conditional Stage-2 BER Veto Head on `DEV-SELECT` `(STE vs. BER)`.

    Design:
      - Constrains `tau_ber in (-3.0, -2.5, -2.0, -1.5, -1.0)` (true one-sided high-`l4` BER brake, avoiding linear
        `tau_ber = -6.0` penalization of normal-low-`l4` true STEMIs) AND upweights the high-`l0` tail (`p0 >= 0.20`)
        where the conditional veto actually fires.
      - Selects hyperparameters via 5-fold stratified CV maximizing `0.55 * full_STE_vs_BER_AUROC + 0.45 *
        BER_rejection_at_95pct_high_l0_STEMI_retention`.
      - Enforces exact zero weight on `Head 2 (Old Scar)`, `Head 3 (BBB/LVH)`, and `Head 5 (Pericarditis)`.
    """
    lg = np.asarray(raw_logits_dev_select, dtype=np.float64)
    y = np.asarray(y_dev_select, dtype=np.float64)
    m = np.ones_like(y) if m_dev_select is None else np.asarray(m_dev_select, dtype=np.float64)

    base_p0 = _sigmoid_np(lg[:, 0])
    m0 = m[:, 0] > 0.5
    pos0 = (y[:, 0] == 1.0) & m0
    neg0 = (y[:, 0] == 0.0) & m0
    ber_neg = (y[:, 4] == 1.0) & (y[:, 0] == 0.0) & (y[:, 5] == 0.0)
    scar_neg = (y[:, 2] == 1.0) & (y[:, 0] == 0.0) & (y[:, 1] == 0.0)

    def _safe_auc(p_vec: np.ndarray, p_m: np.ndarray, n_m: np.ndarray) -> float:
        if int(p_m.sum()) < 2 or int(n_m.sum()) < 2:
            return float("nan")
        k = p_m | n_m
        return float(calc_auroc(p_m[k].astype(np.int64), p_vec[k]))

    base_all_auc = _safe_auc(base_p0, pos0, neg0)
    base_ber_auc = _safe_auc(base_p0, pos0, ber_neg)
    base_scar_auc = _safe_auc(base_p0, pos0, scar_neg)

    best_cfg: Dict[str, Any] = {
        "enabled": False,
        "mode": "conditional_ber_veto",
        "linear_isch": True,
        "fitted_partition": "DEV-SELECT (tail-focused STE vs. BER; frozen prior to CONFORMAL-CAL)",
        "triage_scope": "stage2_conditional_T_plus_veto_only_T_minus_untouched",
        "w_ste": 1.0,
        "w_isch": 0.0,
        "gamma_ber": 0.0,
        "tau_ber": -2.0,
        "bias": 0.0,
        "safety_invariants": {
            "t_minus_safe_clearance_untouched": True,
            "strictly_monotonic_t_plus_veto": True,
            "pericarditis_weight_strictly_zero": True,
            "old_scar_weight_strictly_zero": True,
            "conduction_weight_strictly_zero": True,
            "one_sided_ber_softplus_only": True,
        },
        "dev_select_before": {
            "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
            "ste_vs_ber_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
        },
        "dev_select_after": {
            "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
            "ste_vs_ber_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
            "ste_vs_ber_cv_auroc": None if np.isnan(base_ber_auc) else round(base_ber_auc, 4),
        },
    }

    n_pos_ber = int(pos0.sum())
    n_neg_ber = int(ber_neg.sum())
    if n_pos_ber >= 5 and n_neg_ber >= 5:
        keep_idx = np.flatnonzero(pos0 | ber_neg)
        l0_k = np.clip(lg[keep_idx, 0], -25.0, 25.0)
        l1_k = np.clip(lg[keep_idx, 1], -25.0, 25.0)
        l4_k = np.clip(lg[keep_idx, 4], -25.0, 25.0)
        p0_k = base_p0[keep_idx]
        y_k = pos0[keep_idx].astype(np.float64)
        tail_w_k = np.where(p0_k >= 0.20, 3.0, 1.0)

        def _fit_subset(X_sub: np.ndarray, y_sub: np.ndarray, tw_sub: np.ndarray, c_reg: float) -> np.ndarray:
            p_m = y_sub == 1.0
            n_m = ~p_m
            w_p = max(float(tw_sub[p_m].sum()), 1e-6)
            w_n = max(float(tw_sub[n_m].sum()), 1e-6)
            sw_sub = np.where(p_m, 0.5 * len(y_sub) * tw_sub / w_p, 0.5 * len(y_sub) * tw_sub / w_n)

            def _loss_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
                w = theta[:3]
                b = theta[3]
                z = np.clip(X_sub @ w + b, -25.0, 25.0)
                p = 1.0 / (1.0 + np.exp(-z))
                bce = float(np.mean(sw_sub * (np.logaddexp(0.0, z) - y_sub * z)))
                w_ref = np.array([0.8, 0.0, 0.0], dtype=np.float64)
                dw = w - w_ref
                reg = 0.5 * c_reg * float(np.dot(dw, dw)) + 0.01 * c_reg * (b * b)
                err = sw_sub * (p - y_sub) / float(len(y_sub))
                gw = X_sub.T @ err + c_reg * dw
                gb = float(np.sum(err)) + 0.02 * c_reg * b
                return bce + reg, np.array([gw[0], gw[1], gw[2], gb], dtype=np.float64)

            bounds = [(0.3, 4.0), (0.0, 4.0), (0.0, 8.0), (-6.0, 6.0)]
            res = minimize(
                _loss_grad,
                np.array([0.8, 0.5, 2.0, 0.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
            )
            return res.x

        def _tail_ber_rej_at_95(scores: np.ndarray) -> float:
            hi_pos = (y_k == 1.0) & (p0_k >= 0.25)
            hi_ber = (y_k == 0.0) & (p0_k >= 0.25)
            if int(hi_pos.sum()) < 5 or int(hi_ber.sum()) < 3:
                thr = float(np.quantile(scores[y_k == 1.0], 0.05))
                return float(np.mean(scores[y_k == 0.0] < thr))
            thr = float(np.quantile(scores[hi_pos], 0.05))
            return float(np.mean(scores[hi_ber] < thr))

        n_splits = min(5, n_pos_ber, n_neg_ber)
        rng_cv = np.random.default_rng(202641)
        pos_loc = np.flatnonzero(y_k == 1.0)
        neg_loc = np.flatnonzero(y_k == 0.0)
        rng_cv.shuffle(pos_loc)
        rng_cv.shuffle(neg_loc)
        fold_id = np.zeros(len(y_k), dtype=np.int64)
        for fi in range(n_splits):
            fold_id[pos_loc[fi::n_splits]] = fi
            fold_id[neg_loc[fi::n_splits]] = fi

        base_rej = _tail_ber_rej_at_95(p0_k)
        best_obj = 0.55 * (float(base_ber_auc) if not np.isnan(base_ber_auc) else 0.5) + 0.45 * base_rej
        best_cv_auc = float(base_ber_auc) if not np.isnan(base_ber_auc) else 0.5
        best_hyper: Optional[Tuple[float, float]] = None

        for tau_ber in (-3.0, -2.5, -2.0, -1.5, -1.0):
            sp4_k = np.logaddexp(0.0, l4_k - tau_ber)
            X_k = np.stack([l0_k, l1_k, -sp4_k], axis=1)
            for c_reg in (0.35, 0.12, 0.04, 0.015):
                if n_splits >= 3:
                    oof_scores = np.zeros(len(y_k), dtype=np.float64)
                    for fi in range(n_splits):
                        tr_m = fold_id != fi
                        va_m = fold_id == fi
                        th = _fit_subset(X_k[tr_m], y_k[tr_m], tail_w_k[tr_m], c_reg)
                        oof_scores[va_m] = _sigmoid_np(X_k[va_m] @ th[:3] + th[3])
                    cv_auc = float(calc_auroc(y_k.astype(np.int64), oof_scores))
                    cv_rej = _tail_ber_rej_at_95(oof_scores)
                else:
                    th = _fit_subset(X_k, y_k, tail_w_k, c_reg)
                    sc_all = _sigmoid_np(X_k @ th[:3] + th[3])
                    cv_auc = float(calc_auroc(y_k.astype(np.int64), sc_all))
                    cv_rej = _tail_ber_rej_at_95(sc_all)
                obj = 0.55 * cv_auc + 0.45 * cv_rej
                if not np.isnan(cv_auc) and obj > best_obj + 1e-4:
                    best_obj = obj
                    best_cv_auc = cv_auc
                    best_hyper = (float(tau_ber), float(c_reg))

        if best_hyper is not None:
            tau_star, creg_star = best_hyper
            sp4_star = np.logaddexp(0.0, l4_k - tau_star)
            X_star = np.stack([l0_k, l1_k, -sp4_star], axis=1)
            th_star = _fit_subset(X_star, y_k, tail_w_k, creg_star)
            cand = {
                "enabled": True,
                "mode": "conditional_ber_veto",
                "linear_isch": True,
                "w_ste": round(float(th_star[0]), 5),
                "w_isch": round(float(th_star[1]), 5),
                "gamma_ber": round(float(th_star[2]), 5),
                "tau_ber": float(tau_star),
                "bias": round(float(th_star[3]), 5),
                "c_reg": float(creg_star),
            }
            p_cand = compute_stage2_differential_probs(lg, cand)
            c_ber = _safe_auc(p_cand, pos0, ber_neg)
            if not np.isnan(c_ber) and c_ber > (base_ber_auc + 0.005 if not np.isnan(base_ber_auc) else 0.5):
                best_cfg.update(cand)
                best_cfg["dev_select_after"] = {
                    "ste_vs_all_auroc": None if np.isnan(base_all_auc) else round(base_all_auc, 4),
                    "ste_vs_ber_auroc": round(c_ber, 4),
                    "ste_vs_ber_cv_auroc": round(best_cv_auc, 4),
                }

    # Diagnostic-only Acute STE vs. Isolated Old Scar contrast (strictly reporting ONLY — never gates T- or T+!)
    if int(pos0.sum()) >= 5 and int(scar_neg.sum()) >= 5:
        n_h = int(lg.shape[1])
        k_sc = pos0 | scar_neg
        X_sc = np.clip(lg[k_sc], -25.0, 25.0)
        y_sc = pos0[k_sc].astype(np.float64)
        n_p, n_n = max(float(y_sc.sum()), 1.0), max(float(len(y_sc) - y_sc.sum()), 1.0)
        sw_sc = np.where(y_sc == 1.0, 0.5 * len(y_sc) / n_p, 0.5 * len(y_sc) / n_n)

        def _sc_loss_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
            w, b = th[:n_h], th[n_h]
            z = np.clip(X_sc @ w + b, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.mean(sw_sc * (np.logaddexp(0.0, z) - y_sc * z))) + 0.05 * float(np.dot(w, w))
            err = sw_sc * (p - y_sc) / float(len(y_sc))
            return loss, np.concatenate([X_sc.T @ err + 0.10 * w, [float(np.sum(err))]])

        r_sc = minimize(_sc_loss_grad, np.zeros(n_h + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        p_sc_after = _sigmoid_np(lg @ r_sc.x[:n_h] + float(r_sc.x[n_h]))
        after_scar_auc = _safe_auc(p_sc_after, pos0, scar_neg)
        best_cfg["scar_diagnostic_only"] = {
            "triage_enabled": False,
            "w": [round(float(v), 5) for v in r_sc.x[:n_h]],
            "b": round(float(r_sc.x[n_h]), 5),
            "dev_select_before_auroc": None if np.isnan(base_scar_auc) else round(base_scar_auc, 4),
            "dev_select_after_auroc": None if np.isnan(after_scar_auc) else round(after_scar_auc, 4),
        }

    return best_cfg


def apply_conformal_triage_peric_aware(
    p6: np.ndarray,
    lead_sqis: np.ndarray,
    conformal_cfg: Dict[str, Any],
    has_lead4: Optional[np.ndarray] = None,
    p_ste_diff: Optional[np.ndarray] = None,
    use_conformal_peric_safe_gate: bool = True,
    fallback_tau_peric: float = 0.50,
    min_lead_floor: float = SQI_PER_LEAD_FLOOR,
) -> Dict[str, np.ndarray]:
    """Execute 3-zone clinical triage honoring the calibrated 2D Head-5 Acute Pericarditis `p_safe_2d` gate."""
    base = apply_clinical_triage(
        p6,
        lead_sqis,
        conformal_cfg,
        has_lead4=has_lead4,
        min_lead_floor=min_lead_floor,
        tau_pericarditis=fallback_tau_peric,
        p_ste_diff=p_ste_diff,
    )
    out = dict(base)
    out["peric_conformal_blocked"] = np.zeros(len(p6), dtype=bool)
    if not use_conformal_peric_safe_gate or p6.shape[1] < 6:
        return out

    h5_cfg = conformal_cfg.get("head5_acute_pericarditis") or conformal_cfg.get("heads", {}).get("head5_acute_pericarditis")
    if not h5_cfg or "p_safe_2d" not in h5_cfg:
        return out

    ps_p = {int(k): float(v) for k, v in h5_cfg["p_safe_2d"].items()}
    gate_pass, active_mean, _, _ = evaluate_quality_gate(
        lead_sqis, has_lead4=has_lead4, min_lead_floor=min_lead_floor
    )
    mod = gate_pass & (active_mean < SQI_MID)
    high = gate_pass & (active_mean >= SQI_MID)
    peric_unsafe = (mod & (p6[:, 5] > ps_p[0])) | (high & (p6[:, 5] > ps_p[1]))

    blocked = base["pred_safe"] & peric_unsafe
    zone = np.where(blocked, TriageZone.INDETERMINATE, base["zone"]).astype(np.int8)
    reason = np.where(blocked, TriageReason.PERICARDITIS_CONFORMAL_BLOCKED, base["reason"]).astype(np.int8)

    out["zone"] = zone
    out["reason"] = reason
    out["pred_alert"] = zone == TriageZone.ALERT
    out["pred_safe"] = zone == TriageZone.SAFE
    out["pred_indet"] = zone == TriageZone.INDETERMINATE
    out["peric_conformal_blocked"] = blocked
    return out

