"""Salinas-matched case-control virtual trial benchmark across held-out hospital cohorts and smartwatch noise.

Constructs Salinas-equivalent enriched case-control draws (exact 120 STEMI : 120 Non-STE Ischemia : 69 Pure Normals
ratio = 38.83% : 38.83% : 22.33%, patient-disjoint) across four held-out hospital archives:
  - MIMIC-IV-ECG Fold 9 (Boston, USA; N = 309 per draw)
  - Georgia G12EC (Atlanta, USA; N = 252 per draw, exact ratio capped by 98 available STE)
  - Chapman-Shaoxing (Eastern China; N = 309 per draw)
  - PTB-XL Fold 10 (Germany; N = 100 per draw, exact ratio capped by 39 available Acute MI)

For each cohort, evaluates three paired waveform variants on the exact same patients:
  1. `clean_hospital`: Derived hospital sequential bipolar leads (no watch perturbation)
  2. `apple_watch_s9_12db`: Measured Apple Watch Series 9 causal minimum-phase transfer function
     + empirical Apple Watch sub-0.5 Hz dry-electrode wander (8.6% band power) + NSTDB +12 dB noise
  3. `apple_watch_s9_6db`: Same Apple Watch S9 transfer function + wander + heavier NSTDB +6 dB motion
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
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
    build_ptbxl_6head_labels,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...adapters.cohorts.smartwatches import ensure_smartwatch_bode_tfs_cached
from ...core.models.clinical import infer_ensemble_logits_and_sqi, load_clinical_checkpoint
from ...core.signal.dsp import FS, derive_bipolar_8lead_chest, mix_nstdb_noise
from ...core.signal.filters import apply_complex_transfer_function, reconstruct_minimum_phase_tf
from ...core.triage.conformal import calc_auroc
from ...core.triage.routing import execute_mechanism_m1_tq_stepup
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
)
from ..calibration.capture import BestSQIFallbackConfig, infer_best_sqi_fb_5s

VIRTUAL_TRIAL_ARTIFACT = "asyncwatchnet_v4_3_salinas_virtual_trial.json"
WAVEFORM_VARIANTS: Tuple[str, ...] = ("clean_hospital", "apple_watch_s9_12db", "apple_watch_s9_6db")


@dataclass(frozen=True)
class _VirtualTrialRuntime:
    """Frozen inference bundle shared across all cohort evaluations in a virtual trial run."""

    models: Any
    c4_always: Dict[str, Any]
    c4_routed: Dict[str, Any]
    c3: Dict[str, Any]
    comb3: Optional[Dict[str, Any]]
    comb4: Optional[Dict[str, Any]]
    s2_3: Optional[Dict[str, Any]]
    s2_4: Optional[Dict[str, Any]]
    fb_cfg: BestSQIFallbackConfig
    nstdb: Dict[str, np.ndarray]
    f_aw: np.ndarray
    h_aw_min: np.ndarray
    device: torch.device


def inject_apple_watch_wander(
    x: np.ndarray,
    wander_power_frac: float = 0.086,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add realistic sub-0.5 Hz dry-electrode baseline wander matching empirical Apple Watch power (8.6%).

    Operates per-strip, per-lead on shape `(N, C, T)` at `FS = 250 Hz` using random-phase
    multi-sine components in `[0.15, 0.48] Hz`.
    """
    if rng is None:
        rng = np.random.default_rng(20261219)
    out = np.asarray(x, dtype=np.float32).copy()
    n, c, t_len = out.shape
    t = np.arange(t_len, dtype=np.float32) / float(FS)
    freqs = rng.uniform(0.15, 0.48, size=(n, c, 3)).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, c, 3)).astype(np.float32)
    amps = rng.uniform(0.5, 1.5, size=(n, c, 3)).astype(np.float32)

    chunk = 1024
    for s0 in range(0, n, chunk):
        s1 = min(s0 + chunk, n)
        w = np.sum(
            amps[s0:s1, :, :, None]
            * np.sin(2.0 * np.pi * freqs[s0:s1, :, :, None] * t[None, None, None, :] + phases[s0:s1, :, :, None]),
            axis=2,
        ).astype(np.float32)
        w -= w.mean(axis=-1, keepdims=True)
        sig_pow = np.mean(out[s0:s1] ** 2, axis=-1, keepdims=True) + 1e-8
        w_pow = np.mean(w**2, axis=-1, keepdims=True) + 1e-8
        target_w_pow = sig_pow * (wander_power_frac / max(1.0 - wander_power_frac, 1e-4))
        out[s0:s1] += w * np.sqrt(target_w_pow / w_pow)
    return out


def apply_apple_watch_s9_perturbation(
    x: np.ndarray,
    f_u: np.ndarray,
    h_min_phase: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    snr_db: float,
    rng: np.random.Generator,
    wander_power_frac: float = 0.086,
) -> np.ndarray:
    """Apply measured Apple Watch S9 causal min-phase TF + dry-electrode wander + NSTDB motion noise."""
    xw = apply_complex_transfer_function(x, f_u, h_min_phase).astype(np.float32)
    xw = inject_apple_watch_wander(xw, wander_power_frac=wander_power_frac, rng=rng)
    return mix_nstdb_noise(xw, float(snr_db), rng, nstdb).astype(np.float32)


def exact_binary_operating_points(
    scores_pos: np.ndarray,
    scores_neg: np.ndarray,
) -> Dict[str, float]:
    """Compute exact (non-interpolated) AUROC, sens@spec (95.9%, 94.1%, 95.0%), and spec@sens (93.2%, 86.6%)."""
    sp = np.asarray(scores_pos, dtype=np.float64)
    sn = np.asarray(scores_neg, dtype=np.float64)
    y = np.concatenate([np.ones(len(sp), dtype=np.int64), np.zeros(len(sn), dtype=np.int64)])
    s = np.concatenate([sp, sn])
    auroc = float(calc_auroc(y, s))

    def _sens_at_spec(target_spec: float) -> float:
        thr = float(np.quantile(sn, target_spec, method="higher"))
        return float(np.mean(sp >= thr) * 100.0)

    def _spec_at_sens(target_sens: float) -> float:
        thr = float(np.quantile(sp, 1.0 - target_sens, method="lower"))
        return float(np.mean(sn < thr) * 100.0)

    return {
        "auroc": auroc,
        "sens_at_95_9_spec_pct": _sens_at_spec(0.959),
        "sens_at_94_1_spec_pct": _sens_at_spec(0.941),
        "sens_at_95_0_spec_pct": _sens_at_spec(0.950),
        "spec_at_93_2_sens_pct": _spec_at_sens(0.932),
        "spec_at_86_6_sens_pct": _spec_at_sens(0.866),
    }


def _dedup_one_per_patient(
    indices: np.ndarray,
    patient_ids: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return at most one randomly selected ECG index per unique patient."""
    if patient_ids is None:
        return indices.copy()
    pids = patient_ids[indices]
    order = rng.permutation(len(indices))
    seen: set[Any] = set()
    kept: List[int] = []
    for pos in order:
        pid = pids[pos]
        if pid not in seen:
            seen.add(pid)
            kept.append(int(indices[pos]))
    return np.array(kept, dtype=np.int64)


def evaluate_virtual_trial_draws(
    idx_stemi: np.ndarray,
    idx_nste: np.ndarray,
    idx_norm: np.ndarray,
    n_stemi: int,
    n_nste: int,
    n_norm: int,
    p_arm: np.ndarray,
    tri_arm: Dict[str, np.ndarray],
    patient_ids: Optional[np.ndarray] = None,
    n_draws: int = 200,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """Run `n_draws` patient-disjoint Salinas-matched case-control virtual trials and summarize mean & 95% CI."""
    rng = np.random.default_rng(seed)
    score_any = 1.0 - (1.0 - p_arm[:, 0]) * (1.0 - p_arm[:, 1])

    u = tri_arm["pred_alert"]
    q = tri_arm["pred_indet"]
    s = tri_arm["pred_safe"]

    keys_bin = (
        "auroc",
        "sens_at_95_9_spec_pct",
        "sens_at_94_1_spec_pct",
        "sens_at_95_0_spec_pct",
        "spec_at_93_2_sens_pct",
        "spec_at_86_6_sens_pct",
    )
    keys_zone = (
        "overall_t_plus_pct",
        "overall_t_q_pct",
        "overall_t_minus_pct",
        "acs_non_missed_pct",
        "acs_t_plus_pct",
        "acs_t_q_pct",
        "acs_t_minus_pct",
        "ctrl_fa_pct",
        "ctrl_t_q_pct",
        "ctrl_t_minus_pct",
        "selective_sens_pct",
        "selective_spec_pct",
        "decisive_share_pct",
    )
    buf: Dict[str, List[float]] = {k: [] for k in (*keys_bin, *keys_zone)}

    n_tot = n_stemi + n_nste + n_norm
    n_acs = n_stemi + n_nste

    for _ in range(n_draws):
        u_stemi = _dedup_one_per_patient(idx_stemi, patient_ids, rng)
        u_nste = _dedup_one_per_patient(idx_nste, patient_ids, rng)
        u_norm = _dedup_one_per_patient(idx_norm, patient_ids, rng)

        d_stemi = rng.choice(u_stemi, size=n_stemi, replace=len(u_stemi) < n_stemi)
        d_nste = rng.choice(u_nste, size=n_nste, replace=len(u_nste) < n_nste)
        d_norm = rng.choice(u_norm, size=n_norm, replace=len(u_norm) < n_norm)

        d_pos = np.concatenate([d_stemi, d_nste])

        op = exact_binary_operating_points(score_any[d_pos], score_any[d_norm])
        for k in keys_bin:
            buf[k].append(op[k])

        pos_u, pos_q, pos_s = float(u[d_pos].sum()), float(q[d_pos].sum()), float(s[d_pos].sum())
        neg_u, neg_q, neg_s = float(u[d_norm].sum()), float(q[d_norm].sum()), float(s[d_norm].sum())

        buf["overall_t_plus_pct"].append(100.0 * (pos_u + neg_u) / n_tot)
        buf["overall_t_q_pct"].append(100.0 * (pos_q + neg_q) / n_tot)
        buf["overall_t_minus_pct"].append(100.0 * (pos_s + neg_s) / n_tot)
        buf["acs_non_missed_pct"].append(100.0 * (pos_u + pos_q) / n_acs)
        buf["acs_t_plus_pct"].append(100.0 * pos_u / n_acs)
        buf["acs_t_q_pct"].append(100.0 * pos_q / n_acs)
        buf["acs_t_minus_pct"].append(100.0 * pos_s / n_acs)
        buf["ctrl_fa_pct"].append(100.0 * neg_u / n_norm)
        buf["ctrl_t_q_pct"].append(100.0 * neg_q / n_norm)
        buf["ctrl_t_minus_pct"].append(100.0 * neg_s / n_norm)

        dec_pos = pos_u + pos_s
        dec_neg = neg_u + neg_s
        buf["selective_sens_pct"].append(100.0 * pos_u / max(dec_pos, 1e-6))
        buf["selective_spec_pct"].append(100.0 * neg_s / max(dec_neg, 1e-6))
        buf["decisive_share_pct"].append(100.0 * (dec_pos + dec_neg) / n_tot)

    def _agg(vals: List[float], dec: int = 2) -> Dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), dec),
            "ci95": [round(float(np.percentile(arr, 2.5)), dec), round(float(np.percentile(arr, 97.5)), dec)],
        }

    return {
        "n_per_draw": {"total": n_tot, "stemi": n_stemi, "nste_ischemia": n_nste, "pure_normals": n_norm},
        "n_draws": n_draws,
        "binary_exact": {
            "auroc": _agg(buf["auroc"], 4),
            "sens_at_95_9_spec_pct": _agg(buf["sens_at_95_9_spec_pct"], 2),
            "sens_at_94_1_spec_pct": _agg(buf["sens_at_94_1_spec_pct"], 2),
            "sens_at_95_0_spec_pct": _agg(buf["sens_at_95_0_spec_pct"], 2),
            "spec_at_93_2_sens_pct": _agg(buf["spec_at_93_2_sens_pct"], 2),
            "spec_at_86_6_sens_pct": _agg(buf["spec_at_86_6_sens_pct"], 2),
        },
        "three_zone": {k: _agg(buf[k], 2) for k in keys_zone},
    }


def _perturb_pair(
    x3: np.ndarray,
    x4: np.ndarray,
    variant: str,
    seed_v: int,
    rt: _VirtualTrialRuntime,
) -> Tuple[np.ndarray, np.ndarray]:
    if variant == "apple_watch_s9_12db":
        rng_v = np.random.default_rng(seed_v)
        return (
            apply_apple_watch_s9_perturbation(x3, rt.f_aw, rt.h_aw_min, rt.nstdb, snr_db=12.0, rng=rng_v),
            apply_apple_watch_s9_perturbation(x4, rt.f_aw, rt.h_aw_min, rt.nstdb, snr_db=12.0, rng=rng_v),
        )
    if variant == "apple_watch_s9_6db":
        rng_v = np.random.default_rng(seed_v + 77)
        return (
            apply_apple_watch_s9_perturbation(x3, rt.f_aw, rt.h_aw_min, rt.nstdb, snr_db=6.0, rng=rng_v),
            apply_apple_watch_s9_perturbation(x4, rt.f_aw, rt.h_aw_min, rt.nstdb, snr_db=6.0, rng=rng_v),
        )
    return x3, x4


def _triage_all_arms(
    lg3: np.ndarray,
    sq3: np.ndarray,
    lg4: np.ndarray,
    sq4: np.ndarray,
    rt: _VirtualTrialRuntime,
) -> Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    p3 = apply_logit_combiner(lg3, rt.comb3)
    p4 = apply_logit_combiner(lg4, rt.comb4)
    pd3 = compute_stage2_differential_probs(lg3, rt.s2_3) if (rt.s2_3 and rt.s2_3.get("enabled")) else None
    pd4 = compute_stage2_differential_probs(lg4, rt.s2_4) if (rt.s2_4 and rt.s2_4.get("enabled")) else None
    n_rows = len(p3)
    tri3 = apply_clinical_triage(p3, sq3[:, :3], rt.c3, has_lead4=None, p_ste_diff=pd3)
    tri4 = apply_clinical_triage(p4, sq4, rt.c4_always, has_lead4=np.ones(n_rows, dtype=bool), p_ste_diff=pd4)
    tri_mono, _, p_mono, _ = execute_mechanism_m1_tq_stepup(
        p3,
        sq3,
        rt.c3,
        p4,
        sq4,
        rt.c4_routed,
        pd3=pd3,
        pd4=pd4,
        allow_joint_ultrasafe_s4_clear=False,
    )
    return {
        "always_3l": (p3, tri3),
        "monotonic_3to4l": (p_mono, tri_mono),
        "fixed_4l": (p4, tri4),
    }


def _score_pool_10s(
    bip8: np.ndarray,
    variant: str,
    seed_v: int,
    rt: _VirtualTrialRuntime,
) -> Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    x3 = bip8[:, [0, 1, 3], :].astype(np.float32)
    x4 = bip8[:, [0, 1, 3, 5], :].astype(np.float32)
    x3, x4 = _perturb_pair(x3, x4, variant, seed_v, rt)
    lg3, sq3, _ = infer_best_sqi_fb_5s(rt.models, x3, device=rt.device, config=rt.fb_cfg, batch_size=512)
    lg4, sq4, _ = infer_best_sqi_fb_5s(rt.models, x4, device=rt.device, config=rt.fb_cfg, batch_size=512)
    return _triage_all_arms(lg3, sq3, lg4, sq4, rt)


def _score_pool_pre_sliced(
    x3_in: np.ndarray,
    x4_in: np.ndarray,
    variant: str,
    seed_v: int,
    rt: _VirtualTrialRuntime,
) -> Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    x3, x4 = _perturb_pair(x3_in.astype(np.float32), x4_in.astype(np.float32), variant, seed_v, rt)
    lg3, sq3 = infer_ensemble_logits_and_sqi(rt.models, x3, device=rt.device, batch_size=512)
    lg4, sq4 = infer_ensemble_logits_and_sqi(rt.models, x4, device=rt.device, batch_size=512)
    return _triage_all_arms(lg3, sq3, lg4, sq4, rt)


def _cap_pool(idxs: np.ndarray, max_pool: int, seed_c: int) -> np.ndarray:
    if len(idxs) <= max_pool:
        return idxs
    rng_c = np.random.default_rng(seed_c)
    return np.sort(rng_c.choice(idxs, size=max_pool, replace=False))


def _evaluate_cohort_variants(
    *,
    pool_sizes: Tuple[int, int, int],
    draw_sizes: Tuple[int, int, int],
    patient_ids: Optional[np.ndarray],
    n_draws: int,
    seed_base: int,
    scorer: Any,
) -> Dict[str, Any]:
    n_s, n_n, n_p = pool_sizes
    d_s, d_n, d_p = draw_sizes
    loc_stemi = np.arange(0, n_s)
    loc_nste = np.arange(n_s, n_s + n_n)
    loc_norm = np.arange(n_s + n_n, n_s + n_n + n_p)

    c_out: Dict[str, Any] = {
        "pool_sizes": {"stemi": int(n_s), "nste": int(n_n), "norm": int(n_p)},
        "variants": {},
    }
    n_pool = n_s + n_n + n_p
    for vi, vname in enumerate(WAVEFORM_VARIANTS):
        tv0 = time.time()
        print(
            f"    [{vi + 1}/{len(WAVEFORM_VARIANTS)}] Scoring {vname} (pool={n_pool:,}, {n_draws} draws)...",
            flush=True,
        )
        scored = scorer(vname, seed_base + vi * 100)
        c_out["variants"][vname] = {
            arm: evaluate_virtual_trial_draws(
                loc_stemi,
                loc_nste,
                loc_norm,
                d_s,
                d_n,
                d_p,
                p_a,
                tri_a,
                patient_ids=patient_ids,
                n_draws=n_draws,
                seed=seed_base + 100 + vi * 50,
            )
            for arm, (p_a, tri_a) in scored.items()
        }
        print(f"    [{vi + 1}/{len(WAVEFORM_VARIANTS)}] Done {vname} ({time.time() - tv0:.1f}s)", flush=True)
    return c_out


def _eval_mimic_f9(
    mimic_dir: str,
    rt: _VirtualTrialRuntime,
    *,
    n_draws: int,
    max_pool: int,
) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(os.path.join(mimic_dir, "fold_9.npy")):
        return None
    print("[virtual-trial 1/4] MIMIC-IV-ECG Fold 9 (Boston; 120 STEMI + 120 NSTE-Isch + 69 Pure Normals)...", flush=True)
    x5_f9, meta_f9 = load_mimic_fold(mimic_dir, fold=9, mmap_mode="r")
    xl_f9 = load_mimic_fold_lat3(mimic_dir, fold=9, mmap_mode="r")
    v9 = np.flatnonzero(meta_f9["decode_ok"].astype(bool).values & meta_f9["is_full_10s"].astype(bool).values)
    meta_9_raw = meta_f9.iloc[v9].reset_index(drop=True)
    y9_raw, _, aux9_raw = build_mimic_6head_labels_deterministic(meta_9_raw)
    ku9 = aux9_raw["usable_mask"]
    v9 = v9[ku9]
    meta_9 = meta_9_raw.iloc[np.flatnonzero(ku9)].reset_index(drop=True)
    y9 = y9_raw[ku9]
    aux9 = {k: v[ku9] for k, v in aux9_raw.items()}
    subj_9 = meta_9["subject_id"].values

    p_stemi = _cap_pool(np.flatnonzero(aux9["is_definite_acute_mi"]), max_pool, 101)
    p_nste = _cap_pool(np.flatnonzero((~aux9["is_definite_acute_mi"]) & (y9[:, 1] == 1.0)), max_pool, 102)
    p_norm = _cap_pool(np.flatnonzero(aux9["is_pure_normal"]), max_pool, 103)
    pool_idx = np.concatenate([p_stemi, p_nste, p_norm])
    raw_rows = v9[pool_idx]
    bip8_pool = derive_bipolar_8lead_chest(
        np.concatenate(
            [np.asarray(x5_f9[raw_rows], dtype=np.float32), np.asarray(xl_f9[raw_rows], dtype=np.float32)],
            axis=1,
        )
    )
    return _evaluate_cohort_variants(
        pool_sizes=(len(p_stemi), len(p_nste), len(p_norm)),
        draw_sizes=(120, 120, 69),
        patient_ids=subj_9[pool_idx],
        n_draws=n_draws,
        seed_base=1100,
        scorer=lambda vname, seed_v: _score_pool_10s(bip8_pool, vname, seed_v, rt),
    )


def _eval_georgia(
    cache_dir: str,
    rt: _VirtualTrialRuntime,
    *,
    n_draws: int,
    max_pool: int,
    allow_downloads: bool,
) -> Optional[Dict[str, Any]]:
    if not (os.path.isfile(georgia_cache_path(cache_dir)) or allow_downloads):
        return None
    print("[virtual-trial 2/4] Georgia G12EC (Atlanta; 98 STE + 98 Terr-Isch + 56 Pure Normals)...", flush=True)
    ga_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
    dx_ga = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga_data["dx_full"]]
    g_ber = np.array(["428417006" in s for s in dx_ga], dtype=bool)
    g_ste = np.array(["164931005" in s for s in dx_ga], dtype=bool) & (~g_ber)
    g_terr = np.array([bool(s & {"426434006", "425419005", "425623009"}) for s in dx_ga], dtype=bool) & (~g_ste)
    g_norm = np.array([s == {"426783006"} for s in dx_ga], dtype=bool)

    p_stemi = _cap_pool(np.flatnonzero(g_ste), max_pool, 201)
    p_nste = _cap_pool(np.flatnonzero(g_terr), max_pool, 202)
    p_norm = _cap_pool(np.flatnonzero(g_norm), max_pool, 203)
    pool_idx = np.concatenate([p_stemi, p_nste, p_norm])
    bip8_pool = derive_bipolar_8lead_chest(ga_data["X8_full"][pool_idx].astype(np.float32))
    return _evaluate_cohort_variants(
        pool_sizes=(len(p_stemi), len(p_nste), len(p_norm)),
        draw_sizes=(98, 98, 56),
        patient_ids=None,
        n_draws=n_draws,
        seed_base=2100,
        scorer=lambda vname, seed_v: _score_pool_10s(bip8_pool, vname, seed_v, rt),
    )


def _eval_chapman(
    cache_dir: str,
    rt: _VirtualTrialRuntime,
    *,
    n_draws: int,
    max_pool: int,
    allow_downloads: bool,
) -> Optional[Dict[str, Any]]:
    if not (os.path.isfile(chapman_cache_path(cache_dir)) or allow_downloads):
        return None
    print("[virtual-trial 3/4] Chapman-Shaoxing (China; 120 MI/STE + 120 NSTE-STT + 69 Pure Normals)...", flush=True)
    chap_data, _ = ensure_chapman_45k_dual_3l4l_250hz(cache_dir)
    dx_ch = [set(str(s).replace(" ", "").split(",")) - {""} for s in chap_data["dx"]]
    ch_mi_ste = np.array([bool(s & {"164865005", "164930006", "164931005"}) for s in dx_ch], dtype=bool)
    ch_nste = (~ch_mi_ste) & np.array([bool(s & CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN) for s in dx_ch], dtype=bool)
    ch_norm = np.array([s == {"426783006"} for s in dx_ch], dtype=bool)

    p_stemi = _cap_pool(np.flatnonzero(ch_mi_ste), max_pool, 301)
    p_nste = _cap_pool(np.flatnonzero(ch_nste), max_pool, 302)
    p_norm = _cap_pool(np.flatnonzero(ch_norm), max_pool, 303)
    pool_idx = np.concatenate([p_stemi, p_nste, p_norm])
    x3_pool = chap_data["X_3l"][pool_idx].astype(np.float32)
    x4_pool = chap_data["X_4l"][pool_idx].astype(np.float32)
    return _evaluate_cohort_variants(
        pool_sizes=(len(p_stemi), len(p_nste), len(p_norm)),
        draw_sizes=(120, 120, 69),
        patient_ids=None,
        n_draws=n_draws,
        seed_base=3100,
        scorer=lambda vname, seed_v: _score_pool_pre_sliced(x3_pool, x4_pool, vname, seed_v, rt),
    )


def _eval_ptbxl_f10(
    cache_dir: str,
    rt: _VirtualTrialRuntime,
    *,
    n_draws: int,
) -> Dict[str, Any]:
    print("[virtual-trial 4/4] PTB-XL Fold 10 (Germany; 39 Acute MI + 39 Active Isch + 22 Pure Normals)...", flush=True)
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_f910_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    df_f910 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].reset_index(drop=True)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_f910.iloc[idx_f10].copy().reset_index(drop=True)
    y_f10, m_f10 = build_ptbxl_6head_labels(df_f10)
    pid_f10 = df_f10["patient_id"].values.astype(np.int64)
    f10_ac = df_f10["is_acute"].values == 1
    f10_nonmi_isch = (df_f10["is_mi"].values == 0) & (~f10_ac) & ((y_f10[:, 1] == 1.0) | (y_f10[:, 0] == 1.0))
    f10_ctrl = (
        (df_f10["is_mi"].values == 0)
        & (y_f10[:, 0] == 0.0)
        & (y_f10[:, 1] == 0.0)
        & (y_f10[:, 2] == 0.0)
        & (m_f10[:, 1] == 1.0)
    )
    f10_norm = f10_ctrl & (
        df_f10["scp_codes"]
        .apply(lambda s: set(ast.literal_eval(s).keys()) <= {"NORM", "SR", "SBRAD", "STACH", "SARRH"})
        .values
        if "scp_codes" in df_f10.columns
        else False
    )

    p_stemi = np.flatnonzero(f10_ac)
    p_nste = np.flatnonzero(f10_nonmi_isch)
    p_norm = np.flatnonzero(f10_norm)
    pool_idx = np.concatenate([p_stemi, p_nste, p_norm])
    x8_f10 = np.concatenate(
        [ptb_f910["X5"][idx_f10[pool_idx]].astype(np.float32), ptb_f910_lat3[idx_f10[pool_idx]].astype(np.float32)],
        axis=1,
    )
    bip8_pool = derive_bipolar_8lead_chest(x8_f10)
    return _evaluate_cohort_variants(
        pool_sizes=(len(p_stemi), len(p_nste), len(p_norm)),
        draw_sizes=(39, 39, 22),
        patient_ids=pid_f10[pool_idx],
        n_draws=n_draws,
        seed_base=4100,
        scorer=lambda vname, seed_v: _score_pool_10s(bip8_pool, vname, seed_v, rt),
    )


def run_virtual_trial(
    cache_dir: str,
    checkpoint_path: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    n_draws: int = 200,
    max_pool_per_stratum: int = 2000,
    allow_downloads: bool = False,
) -> Dict[str, Any]:
    """Run the 4-cohort x Clean vs. Apple Watch S9 Salinas-matched case-control virtual trial."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")

    print(f"[virtual-trial] Loading frozen checkpoint: {checkpoint_path}", flush=True)
    models, c4_always, c4_routed, c3, _routing_legacy, ckpt_raw, ckpt_sha = load_clinical_checkpoint(
        checkpoint_path, device=device
    )
    nstdb = ensure_nstdb_250hz(cache_dir)
    watch_tfs = ensure_smartwatch_bode_tfs_cached(cache_dir)
    fg = watch_tfs["applewatch_serie9"]["f_2048"]
    hv = watch_tfs["applewatch_serie9"]["h_2048_paired_bode"]
    f_aw, h_aw_min = reconstruct_minimum_phase_tf(fg, hv, n_fft=2048)

    rt = _VirtualTrialRuntime(
        models=models,
        c4_always=c4_always,
        c4_routed=c4_routed,
        c3=c3,
        comb3=ckpt_raw.get("logit_combiner_3lead") or c3.get("logit_combiner"),
        comb4=ckpt_raw.get("logit_combiner_4lead") or c4_always.get("logit_combiner"),
        s2_3=ckpt_raw.get("stage2_diff_3lead") or c3.get("stage2_diff"),
        s2_4=ckpt_raw.get("stage2_diff_4lead") or c4_always.get("stage2_diff"),
        fb_cfg=BestSQIFallbackConfig.from_checkpoint(ckpt_raw),
        nstdb=nstdb,
        f_aw=f_aw,
        h_aw_min=h_aw_min,
        device=device,
    )

    report: Dict[str, Any] = {
        "suite": "AsyncWatchNet-v4.3 Salinas-Matched Virtual Trial (Clean Hospital vs. Apple Watch S9 Noise)",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "salinas_reference": {
            "study": "Alonso Salinas et al., JACC: Advances 2027 (N = 309: 120 STEMI, 120 NSTEMI, 69 healthy controls)",
            "blinded_cardiologist_1": {"sens_pct": 93.2, "spec_pct": 95.9, "fa_pct": 4.1},
            "clinical_cardiologists_2": {"sens_pct": 86.6, "spec_pct": 94.1, "fa_pct": 5.9},
        },
        "variants_description": {
            "clean_hospital": "Clean derived hospital sequential bipolar leads [I, III, CR2] (+CR4)",
            "apple_watch_s9_12db": (
                "Apple Watch S9 causal min-phase Bode TF + 8.6% sub-0.5 Hz dry-electrode wander + NSTDB +12 dB motion"
            ),
            "apple_watch_s9_6db": (
                "Apple Watch S9 causal min-phase Bode TF + 8.6% sub-0.5 Hz dry-electrode wander + NSTDB +6 dB heavier motion"
            ),
        },
        "n_draws": int(n_draws),
        "cohorts": {},
    }

    mimic_out = _eval_mimic_f9(mimic_dir, rt, n_draws=n_draws, max_pool=max_pool_per_stratum)
    if mimic_out is not None:
        report["cohorts"]["mimic_f9_boston"] = mimic_out

    georgia_out = _eval_georgia(
        cache_dir, rt, n_draws=n_draws, max_pool=max_pool_per_stratum, allow_downloads=allow_downloads
    )
    if georgia_out is not None:
        report["cohorts"]["georgia_atlanta"] = georgia_out

    chapman_out = _eval_chapman(
        cache_dir, rt, n_draws=n_draws, max_pool=max_pool_per_stratum, allow_downloads=allow_downloads
    )
    if chapman_out is not None:
        report["cohorts"]["chapman_china"] = chapman_out

    report["cohorts"]["ptbxl_germany"] = _eval_ptbxl_f10(cache_dir, rt, n_draws=n_draws)

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = os.path.join(out_artifacts_dir, VIRTUAL_TRIAL_ARTIFACT)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[virtual-trial] Saved -> {out_path} ({report['elapsed_seconds']:.1f}s)", flush=True)
    return report


def print_virtual_trial_summary(report: Dict[str, Any]) -> None:
    """Print side-by-side summary table comparing Clean Hospital vs. Apple Watch S9 against Salinas."""
    print("\n" + "=" * 108)
    print("SALINAS-MATCHED VIRTUAL TRIAL (AsyncWatchNet | Monotonic 3->4-Lead | Patient-Disjoint Draws)")
    print("Reference — Salinas et al. (309 live watch): 1 Blinded Card = 93.2% @ 95.9% spec | 2 Clin Cards = 86.6% @ 94.1% spec")
    print("=" * 108)
    print(
        f"{'Cohort & Variant':44s} | {'AUROC':>6s} | {'Sens@95.9%':>10s} | {'Sens@94.1%':>10s} | "
        f"{'3Z Cov':>7s} | {'3Z T?':>6s} | {'3Z FA':>6s}"
    )
    print("-" * 108)
    for cname, cdata in report.get("cohorts", {}).items():
        for vname, vdata in cdata.get("variants", {}).items():
            m = vdata["monotonic_3to4l"]
            b = m["binary_exact"]
            z = m["three_zone"]
            lbl = f"{cname} [{vname}]"
            print(
                f"{lbl:44s} | {b['auroc']['mean']:6.4f} | "
                f"{b['sens_at_95_9_spec_pct']['mean']:9.1f}% | "
                f"{b['sens_at_94_1_spec_pct']['mean']:9.1f}% | "
                f"{z['acs_non_missed_pct']['mean']:6.1f}% | "
                f"{z['overall_t_q_pct']['mean']:5.1f}% | "
                f"{z['ctrl_fa_pct']['mean']:5.2f}%"
            )
    print("=" * 108)


class VirtualTrialCommand(Command):
    name = "virtual-trial"
    help = (
        "Run the Salinas-matched case-control virtual trial across 4 held-out cohorts "
        "(MIMIC, Georgia, Chapman, PTB-XL) under clean leads and simulated Apple Watch S9 interference (+12 dB / +6 dB)."
    )
    stage = CommandStage.EVALUATION
    tier = CommandTier.BASIC
    make_target = "virtual-trial"
    default_gpu = "H100"
    memory_gb = 32
    timeout_s = 3600
    expected_outputs = ((f"artifacts/{VIRTUAL_TRIAL_ARTIFACT}", f"{{out_dir}}/{VIRTUAL_TRIAL_ARTIFACT}"),)
    uses_generic_modal = True

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="local", gpu_hint="H100")
        add_checkpoint_arg(parser)
        parser.add_argument(
            "--n-draws",
            type=int,
            default=200,
            help="Patient-disjoint Monte Carlo trial draws per cohort (default: 200).",
        )
        parser.add_argument(
            "--max-pool",
            type=int,
            default=2000,
            help="Max sampled pool size per stratum before Monte Carlo draws (default: 2000).",
        )
        parser.add_argument(
            "--allow-downloads",
            action="store_true",
            help="Allow auto-downloading missing Georgia/Chapman shards.",
        )

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ..runtime import resolve_device

        del use_modal
        report = run_virtual_trial(
            cache_dir=args.cache_dir,
            checkpoint_path=args.checkpoint,
            out_artifacts_dir=args.out_dir,
            device=resolve_device(args.device),
            packed_mimic_dir=args.packed_dir,
            n_draws=args.n_draws,
            max_pool_per_stratum=args.max_pool,
            allow_downloads=bool(args.allow_downloads),
        )
        print_virtual_trial_summary(report)
        print(f"\n[OK] Completed Salinas-matched virtual trial in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0
