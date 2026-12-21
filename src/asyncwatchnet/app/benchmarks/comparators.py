"""Matched External Comparator Baselines, 1L..12L Stopping-Point Pareto, & Single-Factor Ablation Runners."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import pickle
import time
from typing import Any, Callable, ClassVar, Dict, Optional, Tuple

import numpy as np

# =============================================================================
# Comparator Baselines, 1L..12L Stopping-Point Pareto, & Single-Factor Ablations
# =============================================================================
import torch
import torch.nn as nn

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_runtime_args
from ...adapters.cohorts import assign_patient_3way_subsplit
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz, georgia_cache_path
from ...adapters.cohorts.mimic.ingest import load_mimic_fold, load_mimic_fold_lat3
from ...adapters.cohorts.mimic.parser import build_mimic_6head_labels_deterministic
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels_clean,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
    ensure_ptbxl_train_f1_f8_250hz,
    ensure_ptbxl_train_f1_f8_lat3_250hz,
)
from ...core.metrics.statistics import safe_three_zone_summary
from ...core.models.baselines import (
    PARETO_LEAD_CONFIGS,
    AblatedAsyncWatchNet,
    Han2021AsyncCrossLeadBaseline,
    KLeadSequentialNet,
    LightX3ECGSequentialBaseline,
    SEResNet18PerLeadBaseline,
    Simultaneous12LeadHospitalCeiling,
    SyncWatchNetControl,
)
from ...core.models.clinical import HEAD_LOSS_WEIGHTS
from ...core.signal.dsp import (
    FS,
    FULL_LEN,
    SEG_LEN_4LEAD,
    derive_bipolar_8lead_chest,
    inject_controlled_interlead_hr_shift,
    mix_nstdb_noise,
    reconstruct_simultaneous_12lead_from_bip8,
    slice_disjoint_klead_windows_np,
    x8_to_bipolar8_fp16,
)
from ...core.signal.filters import (
    build_causal_iir_kernel_bank,
    build_linear_phase_lpf_kernel,
)
from ...core.triage.conformal import _calibrate_single_arm_from_arrays, calc_auroc
from ...core.triage.safety import (
    apply_conformal_triage_peric_aware,
    apply_logit_combiner,
    compute_per_lead_sqis_np,
    compute_stage2_differential_probs,
    fit_multihead_logit_combiner_on_dev_select,
    fit_stage2_ber_veto_on_dev_select,
)
from ..calibration.capture import select_best_sqi_windows_gpu
from ..runtime import _build_balanced_epoch_indices, compute_head_pos_weights
from ..training.augmentation import (
    _augment_klead_batch_on_device,
    augment_clinical_batch_on_device,
    masked_domain_weighted_clinical_loss,
    precompute_best_sqi_starts_pool_gpu,
)
from ..training.clinical import CheckpointStatus

logger = logging.getLogger(__name__)


def _load_experiment_pools_and_vault(
    cache_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    mimic_pool_cap: int = 0,
    mimic_dev_select_cap: int = 15000,
    ptbxl_domain_weight: float = 4.0,
    need_best_starts: bool = True,
) -> Dict[str, Any]:
    """Load `v4.3` deterministic-clean `TRAIN`, `DEV-SELECT`, `CONFORMAL-CAL`, `DEV-EVAL`, and Sealed Test Vault."""
    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    nstdb = ensure_nstdb_250hz(cache_dir)
    df_ptb = ensure_ptbxl_metadata(cache_dir)

    x5_ptb_tr = ensure_ptbxl_train_f1_f8_250hz(cache_dir, df_ptb)
    xl_ptb_tr = ensure_ptbxl_train_f1_f8_lat3_250hz(cache_dir, df_ptb)
    df_ptb_tr = df_ptb[df_ptb["strat_fold"] <= 8].copy().reset_index(drop=True)
    Y_ptb_tr, M_ptb_tr = build_ptbxl_6head_labels_clean(df_ptb_tr)

    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_f910_lat = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    df_f910 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].copy()

    idx_f9 = np.where(ptb_f910["fold"] == 9)[0]
    df_f9 = df_f910.iloc[idx_f9].copy().reset_index(drop=True)
    bip8_f9 = derive_bipolar_8lead_chest(
        np.concatenate([ptb_f910["X5"][idx_f9].astype(np.float32), ptb_f910_lat[idx_f9].astype(np.float32)], axis=1)
    )
    Y_f9, M_f9 = build_ptbxl_6head_labels_clean(df_f9)
    sub_f9 = np.array([assign_patient_3way_subsplit(int(pid), "ptbxl") for pid in df_f9["patient_id"].values])

    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_f910.iloc[idx_f10].copy().reset_index(drop=True)
    bip8_f10 = derive_bipolar_8lead_chest(
        np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_f910_lat[idx_f10].astype(np.float32)], axis=1)
    )
    Y_f10, M_f10 = build_ptbxl_6head_labels_clean(df_f10)

    avail_train_folds = [k for k in range(8) if os.path.isfile(os.path.join(mimic_dir, f"fold_{k}.npy"))]
    has_mimic = len(avail_train_folds) > 0
    per_fold_cap = max(mimic_pool_cap // max(len(avail_train_folds), 1), 1) if mimic_pool_cap > 0 else 0
    fold_plans = []
    tot_mimic_tr = 0
    if has_mimic:
        for fk in avail_train_folds:
            _, m_fk = load_mimic_fold(mimic_dir, fold=fk, mmap_mode="r")
            v_idx = np.flatnonzero(m_fk["decode_ok"].astype(bool).values & m_fk["is_full_10s"].astype(bool).values)
            if v_idx.size == 0:
                continue
            if per_fold_cap > 0 and len(v_idx) > per_fold_cap:
                rng_c = np.random.default_rng(7100 + fk)
                v_idx = np.sort(rng_c.choice(v_idx, size=per_fold_cap, replace=False))
            Ym, Mm, auxm = build_mimic_6head_labels_deterministic(m_fk.iloc[v_idx].reset_index(drop=True))
            ku = auxm["usable_mask"]
            v_idx, Ym, Mm = v_idx[ku], Ym[ku], Mm[ku]
            fold_plans.append((fk, v_idx, Ym, Mm))
            tot_mimic_tr += len(v_idx)

    n_ptb_tr = len(x5_ptb_tr)
    n_tot_tr = n_ptb_tr + tot_mimic_tr
    pool_gb = (n_tot_tr * 8 * FULL_LEN * 2) / (1024**3)
    print(f"[exp-data] Streaming {n_tot_tr:,} 8-lead 250 Hz bipolar strips ({pool_gb:.2f} GB float16)...", flush=True)
    x_pool_t = torch.empty((n_tot_tr, 8, FULL_LEN), dtype=torch.float16)
    Y_tr = np.empty((n_tot_tr, 6), dtype=np.float32)
    M_tr = np.empty((n_tot_tr, 6), dtype=np.float32)
    sw_tr = np.ones(n_tot_tr, dtype=np.float32)

    x_pool_t[:n_ptb_tr] = torch.from_numpy(x8_to_bipolar8_fp16(x5_ptb_tr, xl_ptb_tr))
    Y_tr[:n_ptb_tr], M_tr[:n_ptb_tr] = Y_ptb_tr, M_ptb_tr
    sw_tr[:n_ptb_tr] = float(ptbxl_domain_weight)
    del x5_ptb_tr, xl_ptb_tr

    cur = n_ptb_tr
    for fk, v_idx, Ym, Mm in fold_plans:
        x5_k, _ = load_mimic_fold(mimic_dir, fold=fk, mmap_mode="r")
        xl_k = load_mimic_fold_lat3(mimic_dir, fold=fk, mmap_mode="r")
        for si in range(0, len(v_idx), 8192):
            ei = min(si + 8192, len(v_idx))
            r_sl = v_idx[si:ei]
            x_pool_t[cur + si : cur + ei] = torch.from_numpy(x8_to_bipolar8_fp16(x5_k[r_sl], xl_k[r_sl]))
        Y_tr[cur : cur + len(v_idx)] = Ym
        M_tr[cur : cur + len(v_idx)] = Mm
        cur += len(v_idx)
        del x5_k, xl_k

    # Place pool on GPU once across the entire suite when VRAM permits (B200 / H200 / A100-80GB / H100)
    pool_on_gpu = False
    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device)
        if free_b >= int((pool_gb + 12.0) * (1024**3)):
            x_pool_t = x_pool_t.to(device, non_blocking=True)
            pool_on_gpu = True
        else:
            x_pool_t = x_pool_t.pin_memory()

    best_starts_t = (
        precompute_best_sqi_starts_pool_gpu(x_pool_t, device=device, win_len=SEG_LEN_4LEAD, stride=250)
        if need_best_starts
        else None
    )

    # Fold 8 Dev/Cal/Eval splits (pre-materialize capped `dev_select` once for fast per-epoch validation)
    f8_splits: Dict[str, Dict[str, Any]] = {}
    if has_mimic and os.path.isfile(os.path.join(mimic_dir, "fold_8.npy")):
        x5_8, meta_8 = load_mimic_fold(mimic_dir, fold=8, mmap_mode="r")
        xl_8 = load_mimic_fold_lat3(mimic_dir, fold=8, mmap_mode="r")
        v8 = np.flatnonzero(meta_8["decode_ok"].astype(bool).values & meta_8["is_full_10s"].astype(bool).values)
        m8_v = meta_8.iloc[v8].reset_index(drop=True)
        smap = {int(s): assign_patient_3way_subsplit(int(s), "mimic_f8") for s in m8_v["subject_id"].astype(int).unique()}
        sub_8 = m8_v["subject_id"].astype(int).map(smap).values
        for sp in ("dev_select", "conformal_cal", "dev_eval"):
            loc = np.flatnonzero(sub_8 == sp)
            if sp == "dev_select" and mimic_dev_select_cap > 0 and len(loc) > mimic_dev_select_cap:
                rng_s = np.random.default_rng(9400 + len(sp))
                loc = np.sort(rng_s.choice(loc, size=mimic_dev_select_cap, replace=False))
            rr = v8[loc]
            sm = m8_v.iloc[loc].reset_index(drop=True)
            Yf, Mf, auxf = build_mimic_6head_labels_deterministic(sm)
            ku = auxf["usable_mask"]
            rr_u, Y_u, M_u = rr[ku], Yf[ku], Mf[ku]
            entry: Dict[str, Any] = {
                "raw_rows": rr_u,
                "Y": Y_u,
                "M": M_u,
                "aux": {k: v[ku] for k, v in auxf.items()},
                "meta": sm.iloc[np.flatnonzero(ku)].reset_index(drop=True),
            }
            if sp == "dev_select" and len(rr_u) > 0:
                b8_sel = np.empty((len(rr_u), 8, FULL_LEN), dtype=np.float32)
                for si in range(0, len(rr_u), 4096):
                    ei = min(si + 4096, len(rr_u))
                    r_sl = rr_u[si:ei]
                    b8_sel[si:ei] = derive_bipolar_8lead_chest(
                        np.concatenate([np.asarray(x5_8[r_sl], dtype=np.float32), np.asarray(xl_8[r_sl], dtype=np.float32)], axis=1)
                    )
                entry["bip8_preloaded"] = b8_sel
            f8_splits[sp] = entry
        f8_splits["_arrays"] = (x5_8, xl_8)

    return {
        "cache_dir": cache_dir,
        "mimic_dir": mimic_dir,
        "nstdb": nstdb,
        "has_mimic": has_mimic,
        "x_pool_t": x_pool_t,
        "pool_on_gpu": pool_on_gpu,
        "best_starts_t": best_starts_t,
        "Y_tr": Y_tr,
        "M_tr": M_tr,
        "sw_tr": sw_tr,
        "n_ptb_tr": n_ptb_tr,
        "bip8_f9": bip8_f9,
        "Y_f9": Y_f9,
        "M_f9": M_f9,
        "sub_f9": sub_f9,
        "f8_splits": f8_splits,
        "df_f10": df_f10,
        "bip8_f10": bip8_f10,
        "Y_f10": Y_f10,
        "M_f10": M_f10,
    }


_EXP_RESUME_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError)


def _save_experiment_partial_checkpoint(
    ckpt_path: str,
    *,
    completed_epoch: int,
    model: nn.Module,
    ema_model: nn.Module,
    opt: torch.optim.Optimizer,
    best_score: float,
    best_sd: Dict[str, torch.Tensor],
    ep_rng: Optional[np.random.Generator] = None,
) -> None:
    tmp_ck = f"{ckpt_path}.tmp.{os.getpid()}"
    ema_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    torch.save(
        {
            "status": CheckpointStatus.RUNNING.value,
            "completed_epoch": int(completed_epoch),
            "finished": False,
            "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ema_state_dict": ema_sd,
            "ema_sd": ema_sd,
            "optimizer_sd": opt.state_dict(),
            "ep_rng_state": copy.deepcopy(ep_rng.bit_generator.state) if ep_rng is not None else None,
            "best_score": float(best_score),
            "best_sd": best_sd,
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_path)


def _load_experiment_partial_resume(
    ckpt_path: str,
    model_fn: Callable[[], nn.Module],
    model: nn.Module,
    ema_model: nn.Module,
    opt: torch.optim.Optimizer,
    lr: float,
    ep_rng: Optional[np.random.Generator] = None,
) -> Tuple[int, float, Dict[str, torch.Tensor]]:
    """Load an unfinished per-epoch experiment checkpoint all-or-nothing."""
    default_best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    if not os.path.isfile(ckpt_path):
        return 1, -1.0, default_best_sd
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        is_finished = isinstance(ck, dict) and (
            bool(ck.get("finished", False)) or ck.get("status") == CheckpointStatus.COMPLETED.value
        )
        if not isinstance(ck, dict) or is_finished or ck.get("model_sd") is None:
            return 1, -1.0, default_best_sd

        model_sd = ck["model_sd"]
        ema_sd = ck.get("ema_state_dict") or ck.get("ema_sd") or model_sd
        best_sd_cand = ck.get("best_sd")
        optimizer_sd = ck.get("optimizer_sd")
        ep_rng_state = ck.get("ep_rng_state")
        completed_epoch = int(ck.get("completed_epoch", 0))
        best_score = float(ck.get("best_score", -1.0))

        # Validate on local probe instances before mutating live state.
        probe_model = model_fn()
        probe_model.load_state_dict(model_sd)
        probe_ema = model_fn()
        probe_ema.load_state_dict(ema_sd)
        if best_sd_cand is not None:
            probe_best = model_fn()
            probe_best.load_state_dict(best_sd_cand)
        if optimizer_sd is not None:
            probe_opt = torch.optim.AdamW(probe_model.parameters(), lr=lr, weight_decay=3e-4)
            probe_opt.load_state_dict(copy.deepcopy(optimizer_sd))
        if ep_rng_state is not None:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = copy.deepcopy(ep_rng_state)

        model.load_state_dict(model_sd)
        ema_model.load_state_dict(ema_sd)
        if optimizer_sd is not None:
            opt.load_state_dict(optimizer_sd)
        if ep_rng is not None and ep_rng_state is not None:
            ep_rng.bit_generator.state = copy.deepcopy(ep_rng_state)
        return completed_epoch + 1, best_score, (best_sd_cand if best_sd_cand is not None else default_best_sd)
    except _EXP_RESUME_ERRORS as exc:
        logger.warning(
            "Corrupt or unreadable partial experiment checkpoint '%s' (%s); resetting to scratch.",
            ckpt_path,
            exc,
        )
        return 1, -1.0, default_best_sd


def _evaluate_experiment_cohorts(
    ema_model: nn.Module,
    infer_bip8_fn: Callable[[nn.Module, np.ndarray, torch.device], Tuple[np.ndarray, np.ndarray]],
    data_bundle: Dict[str, Any],
    device: torch.device,
    comb: Any,
    s2_cfg: Any,
    eval_triage_fn: Callable[[np.ndarray, np.ndarray, Optional[np.ndarray]], Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    eval_cohorts: Dict[str, Any] = {}
    has_s2 = bool(s2_cfg and s2_cfg.get("enabled"))

    df10 = data_bundle["df_f10"]
    Y10, M10 = data_bundle["Y_f10"], data_bundle["M_f10"]
    ac10 = df10["is_acute"].values == 1
    ct10 = (df10["is_mi"].values == 0) & (Y10[:, 0] == 0.0) & (Y10[:, 1] == 0.0) & (Y10[:, 2] == 0.0) & (M10[:, 1] == 1.0)
    lg10, sq10 = infer_bip8_fn(ema_model, data_bundle["bip8_f10"], device)
    p10 = apply_logit_combiner(lg10, comb)
    pd10 = compute_stage2_differential_probs(lg10, s2_cfg) if has_s2 else None
    tri10 = eval_triage_fn(p10, sq10, pd10)
    k10 = ac10 | ct10
    eval_cohorts["ptbxl_f10"] = {
        "acute_h0_auroc": round(float(calc_auroc(ac10[k10].astype(np.int64), p10[k10, 0])), 4),
        "acute_zones": safe_three_zone_summary(ac10, tri10, cluster_ids=df10["patient_id"].values, n_boot=500),
        "control_zones": safe_three_zone_summary(ct10, tri10, cluster_ids=df10["patient_id"].values, n_boot=500),
    }

    ga_npz = georgia_cache_path(data_bundle["cache_dir"])
    if os.path.isfile(ga_npz):
        ga_d, _ = ensure_georgia_10k_8lead_250hz(data_bundle["cache_dir"])
        b8_ga = derive_bipolar_8lead_chest(ga_d["X8_full"].astype(np.float32))
        dx_g = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga_d["dx_full"]]
        g_ber = np.array(["428417006" in s for s in dx_g], dtype=bool)
        g_ste = np.array(["164931005" in s for s in dx_g], dtype=bool) & (~g_ber)
        g_excl = np.array(
            [
                bool(
                    s
                    & {
                        "164865005", "413444003", "426434006", "425419005", "425623009", "164931005",
                        "164917005", "429622005", "164930006", "59931005", "164934002", "428750005",
                    }
                )
                for s in dx_g
            ],
            dtype=bool,
        )
        g_ct = ~g_excl
        lgg, sqg = infer_bip8_fn(ema_model, b8_ga, device)
        pg = apply_logit_combiner(lgg, comb)
        pdg = compute_stage2_differential_probs(lgg, s2_cfg) if has_s2 else None
        trig = eval_triage_fn(pg, sqg, pdg)
        kg = g_ste | g_ct
        kb = g_ste | (g_ber & g_ct)
        eval_cohorts["georgia_10k"] = {
            "acute_h0_auroc": round(float(calc_auroc(g_ste[kg].astype(np.int64), pg[kg, 0])), 4),
            "ste_vs_ber_auroc": round(float(calc_auroc(g_ste[kb].astype(np.int64), (pdg if pdg is not None else pg[:, 0])[kb])), 4),
            "acute_zones": safe_three_zone_summary(g_ste, trig, n_boot=500),
            "control_zones": safe_three_zone_summary(g_ct, trig, n_boot=500),
            "ber_zones": safe_three_zone_summary(g_ber & g_ct, trig, n_boot=500),
        }

    f9_path = os.path.join(data_bundle["mimic_dir"], "fold_9.npy")
    if os.path.isfile(f9_path):
        x5_9, meta_9_all = load_mimic_fold(data_bundle["mimic_dir"], fold=9, mmap_mode="r")
        xl_9 = load_mimic_fold_lat3(data_bundle["mimic_dir"], fold=9, mmap_mode="r")
        v9 = np.flatnonzero(meta_9_all["decode_ok"].astype(bool).values & meta_9_all["is_full_10s"].astype(bool).values)
        m9_r = meta_9_all.iloc[v9].reset_index(drop=True)
        Y9r, _, aux9r = build_mimic_6head_labels_deterministic(m9_r)
        ku9 = aux9r["usable_mask"]
        v9 = v9[ku9]
        Y9 = Y9r[ku9]
        aux9 = {k: v[ku9] for k, v in aux9r.items()}
        subj9 = m9_r.iloc[np.flatnonzero(ku9)]["subject_id"].values
        lg9 = np.empty((len(v9), 6), np.float32)
        sq9 = np.empty((len(v9), 4), np.float32)
        for si in range(0, len(v9), 4096):
            ei = min(si + 4096, len(v9))
            r_sl = v9[si:ei]
            b8 = derive_bipolar_8lead_chest(
                np.concatenate([np.asarray(x5_9[r_sl], dtype=np.float32), np.asarray(xl_9[r_sl], dtype=np.float32)], axis=1)
            )
            lg9[si:ei], sq9[si:ei] = infer_bip8_fn(ema_model, b8, device)
        p9 = apply_logit_combiner(lg9, comb)
        pd9 = compute_stage2_differential_probs(lg9, s2_cfg) if has_s2 else None
        tri9 = eval_triage_fn(p9, sq9, pd9)
        ac9, ct9 = aux9["is_definite_acute_mi"], aux9["is_control"]
        ber9, per9 = (Y9[:, 4] == 1.0) & ct9, (Y9[:, 5] == 1.0) & ct9
        k9 = ac9 | ct9
        kb9 = (Y9[:, 0] == 1.0) | ber9
        eval_cohorts["mimic_f9_full"] = {
            "acute_h0_auroc": round(float(calc_auroc(ac9[k9].astype(np.int64), p9[k9, 0])), 4),
            "ste_vs_ber_auroc": round(float(calc_auroc((Y9[kb9, 0] == 1.0).astype(np.int64), (pd9 if pd9 is not None else p9[:, 0])[kb9])), 4),
            "acute_zones": safe_three_zone_summary(ac9, tri9, cluster_ids=subj9, n_boot=500),
            "control_zones": safe_three_zone_summary(ct9, tri9, cluster_ids=subj9, n_boot=500),
            "ber_zones": safe_three_zone_summary(ber9, tri9, cluster_ids=subj9, n_boot=500),
            "pericarditis_zones": safe_three_zone_summary(per9, tri9, cluster_ids=subj9, n_boot=500),
        }

    return eval_cohorts


def _compute_dev_select_composite(lg_s: np.ndarray, Y_s: np.ndarray, M_s: np.ndarray) -> Tuple[float, float, float]:
    ps = 1.0 / (1.0 + np.exp(-np.clip(lg_s, -25.0, 25.0)))
    m0 = M_s[:, 0] > 0.5
    auc_h0 = calc_auroc(Y_s[m0, 0].astype(np.int64), ps[m0, 0]) if int(Y_s[m0, 0].sum()) > 0 else 0.5
    ber_m = ((Y_s[:, 0] == 1.0) & (M_s[:, 0] > 0.5)) | ((Y_s[:, 4] == 1.0) & (Y_s[:, 0] == 0.0))
    auc_ber = calc_auroc((Y_s[ber_m, 0] == 1.0).astype(np.int64), ps[ber_m, 0]) if int((Y_s[ber_m, 4] == 1.0).sum()) > 0 else auc_h0
    return auc_h0, auc_ber, 0.70 * auc_h0 + 0.30 * auc_ber


def _run_experiment_train_epoch(
    *,
    ep: int,
    epochs: int,
    base_lr: float,
    model: nn.Module,
    ema_model: nn.Module,
    opt: torch.optim.Optimizer,
    ep_idx: torch.Tensor,
    batch_size: int,
    pool_on_gpu: bool,
    x_pool_t: torch.Tensor,
    Y_tr_t: torch.Tensor,
    M_tr_t: torch.Tensor,
    sw_tr_t: torch.Tensor,
    pos_w_t: torch.Tensor,
    head_w_t: torch.Tensor,
    nst_em_t: torch.Tensor,
    nst_ma_t: torch.Tensor,
    nst_bw_t: torch.Tensor,
    hpf_bank: Any,
    lpf_bank: Any,
    best_starts_t: Optional[torch.Tensor],
    device: torch.device,
    dev_gen: torch.Generator,
    use_bf16: bool,
    use_4ch_v4_augment: bool,
    klead_augment_channels: Optional[Tuple[int, ...]],
    batch_prep_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
    hpf_prob: float,
    dry_wander_prob: float,
) -> None:
    model.train()
    prog = float(ep - 1) / float(max(epochs - 1, 1))
    lr_mult = (float(ep) / 2.0) if ep <= 2 else (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog)))
    for pg in opt.param_groups:
        pg["lr"] = base_lr * lr_mult

    ep_idx_t = ep_idx.to(device if pool_on_gpu else torch.device("cpu"))
    decay = 0.90 if ep <= 2 else 0.988
    for b_st in range(0, len(ep_idx), batch_size):
        idx_b = ep_idx_t[b_st : min(b_st + batch_size, len(ep_idx))]
        if use_4ch_v4_augment:
            xb_in, hlb = augment_clinical_batch_on_device(
                x_pool_t, idx_b, nst_em_t, nst_ma_t, nst_bw_t, hpf_bank, lpf_bank,
                device, dev_gen, seg_len=SEG_LEN_4LEAD,
                lead4_prob=0.60,
                hpf_prob=hpf_prob, best_starts_t=best_starts_t, best_sqi_prob=0.70,
                lead_gain_lo=0.72, lead_gain_hi=1.42, dry_wander_prob=dry_wander_prob,
            )
        elif klead_augment_channels is not None:
            raw8_b = x_pool_t.index_select(0, idx_b).to(device, dtype=torch.float32, non_blocking=True)
            xb_in = _augment_klead_batch_on_device(
                raw8_b, klead_augment_channels, nst_em_t, nst_ma_t, nst_bw_t, hpf_bank,
                device, dev_gen, seg_len=SEG_LEN_4LEAD, hpf_prob=hpf_prob, dry_wander_prob=dry_wander_prob,
            )
            hlb = None
        else:
            raw8_b = x_pool_t.index_select(0, idx_b).to(device, dtype=torch.float32, non_blocking=True)
            xb_in, hlb = batch_prep_fn(raw8_b, idx_b)

        idx_d = idx_b.to(device) if not pool_on_gpu else idx_b
        yb = Y_tr_t.index_select(0, idx_d)
        mb = M_tr_t.index_select(0, idx_d)
        wb = sw_tr_t.index_select(0, idx_d)

        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb_in) if hlb is None else model(xb_in, hlb)
                loss = masked_domain_weighted_clinical_loss(logits, yb, mb, wb, pos_w_t, head_w_t)
        else:
            logits = model(xb_in) if hlb is None else model(xb_in, hlb)
            loss = masked_domain_weighted_clinical_loss(logits, yb, mb, wb, pos_w_t, head_w_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        with torch.no_grad():
            for p_ema, p_m in zip(ema_model.parameters(), model.parameters(), strict=True):
                p_ema.data.mul_(decay).add_(p_m.data, alpha=1.0 - decay)
            for b_ema, b_m in zip(ema_model.buffers(), model.buffers(), strict=True):
                b_ema.data.copy_(b_m.data)


def _try_load_finished_experiment_variant(
    ckpt_path: str,
    variant_name: str,
    model_fn: Callable[[], nn.Module],
    device: torch.device,
) -> Optional[Tuple[nn.Module, Dict[str, Any]]]:
    if not os.path.isfile(ckpt_path):
        return None
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        is_completed = isinstance(ck, dict) and (
            bool(ck.get("finished", False)) or ck.get("status") == CheckpointStatus.COMPLETED.value
        )
        if is_completed and ck.get("ema_state_dict") is not None and ck.get("summary") is not None:
            m = model_fn().to(device)
            m.load_state_dict(ck["ema_state_dict"])
            m.eval()
            print(f"[resume] Loaded finished variant '{variant_name}' from {ckpt_path}", flush=True)
            return m, ck["summary"]
    except _EXP_RESUME_ERRORS as exc:
        logger.warning(
            "Corrupt or unreadable finished experiment checkpoint '%s' (%s); ignoring.",
            ckpt_path,
            exc,
        )
        return None
    return None


def _collect_split_bip8_logits(
    ema_model: nn.Module,
    infer_bip8_fn: Callable[[nn.Module, np.ndarray, torch.device], Tuple[np.ndarray, np.ndarray]],
    data_bundle: Dict[str, Any],
    device: torch.device,
    sp_name: str,
    snr_db: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nstdb = data_bundle["nstdb"]
    pm = data_bundle["sub_f9"] == sp_name
    b_ptb = data_bundle["bip8_f9"][pm]
    Yp, Mp = [data_bundle["Y_f9"][pm]], [data_bundle["M_f9"][pm]]
    f8s = data_bundle["f8_splits"].get(sp_name)
    rr = f8s["raw_rows"] if f8s is not None else np.zeros(0, dtype=np.int64)
    if f8s is not None:
        Yp.append(f8s["Y"])
        Mp.append(f8s["M"])
    n_tot = len(b_ptb) + len(rr)
    lg = np.empty((n_tot, 6), dtype=np.float32)
    sq = np.empty((n_tot, 4), dtype=np.float32)

    def _chunk(b8_c: np.ndarray, st: int, ed: int) -> None:
        bc = mix_nstdb_noise(b8_c, snr_db, rng, nstdb) if (snr_db is not None and rng is not None) else b8_c
        l_c, s_c = infer_bip8_fn(ema_model, bc, device)
        lg[st:ed], sq[st:ed] = l_c, s_c

    if len(b_ptb) > 0:
        _chunk(b_ptb, 0, len(b_ptb))
    if len(rr) > 0:
        if f8s is not None and "bip8_preloaded" in f8s:
            b8_pre = f8s["bip8_preloaded"]
            for si in range(0, len(b8_pre), 4096):
                ei = min(si + 4096, len(b8_pre))
                _chunk(b8_pre[si:ei], len(b_ptb) + si, len(b_ptb) + ei)
        else:
            x5_8, xl_8 = data_bundle["f8_splits"]["_arrays"]
            for si in range(0, len(rr), 4096):
                ei = min(si + 4096, len(rr))
                r_sl = rr[si:ei]
                b8 = derive_bipolar_8lead_chest(
                    np.concatenate([np.asarray(x5_8[r_sl], dtype=np.float32), np.asarray(xl_8[r_sl], dtype=np.float32)], axis=1)
                )
                _chunk(b8, len(b_ptb) + si, len(b_ptb) + ei)
    return lg, sq, np.concatenate(Yp, axis=0), np.concatenate(Mp, axis=0)


def _train_single_6head_variant(
    variant_name: str,
    model_fn: Callable[[], nn.Module],
    batch_prep_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
    infer_bip8_fn: Callable[[nn.Module, np.ndarray, torch.device], Tuple[np.ndarray, np.ndarray]],
    data_bundle: Dict[str, Any],
    out_weights_dir: str,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 512,
    epoch_budget: int = 0,
    hpf_prob: float = 0.60,
    dry_wander_prob: float = 0.70,
    use_4ch_v4_augment: bool = True,
    klead_augment_channels: Optional[Tuple[int, ...]] = None,
    eval_has_lead4: bool = True,
    reuse_trained_model: Optional[nn.Module] = None,
    seed: int = 431,
    resume: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train or resume a single 6-head comparator/Pareto/ablation variant, calibrate on `CONFORMAL-CAL`, and evaluate."""
    os.makedirs(out_weights_dir, exist_ok=True)
    ckpt_path = os.path.join(out_weights_dir, f"v43_exp_{variant_name}.pt")
    if resume and reuse_trained_model is None:
        loaded = _try_load_finished_experiment_variant(ckpt_path, variant_name, model_fn, device)
        if loaded is not None:
            return loaded

    torch.manual_seed(seed)
    np.random.seed(seed)
    if reuse_trained_model is not None:
        ema_model = copy.deepcopy(reuse_trained_model).to(device)
        ema_model.eval()
        model = ema_model
    else:
        model = model_fn().to(device)
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    x_pool_t: torch.Tensor = data_bundle["x_pool_t"]
    pool_on_gpu: bool = bool(data_bundle["pool_on_gpu"])
    best_starts_t: Optional[torch.Tensor] = data_bundle["best_starts_t"]
    Y_tr: np.ndarray = data_bundle["Y_tr"]
    M_tr: np.ndarray = data_bundle["M_tr"]
    sw_tr: np.ndarray = data_bundle["sw_tr"]
    n_ptb_tr: int = data_bundle["n_ptb_tr"]
    nstdb = data_bundle["nstdb"]

    Y_tr_t = torch.from_numpy(Y_tr).to(device)
    M_tr_t = torch.from_numpy(M_tr).to(device)
    sw_tr_t = torch.from_numpy(sw_tr).to(device)

    ptb_idx = np.arange(0, n_ptb_tr, dtype=np.int64)
    if len(Y_tr) > n_ptb_tr:
        ym = Y_tr[n_ptb_tr:]
        m_pos = n_ptb_tr + np.flatnonzero((ym[:, 0] == 1.0) | (ym[:, 1] == 1.0))
        m_h45 = n_ptb_tr + np.flatnonzero((ym[:, 0] == 0.0) & (ym[:, 1] == 0.0) & ((ym[:, 4] == 1.0) | (ym[:, 5] == 1.0)))
        m_neg = n_ptb_tr + np.flatnonzero((ym[:, 0] == 0.0) & (ym[:, 1] == 0.0) & (ym[:, 4] == 0.0) & (ym[:, 5] == 0.0))
    else:
        m_pos = np.zeros(0, dtype=np.int64)
        m_h45 = np.zeros(0, dtype=np.int64)
        m_neg = np.zeros(0, dtype=np.int64)

    preview_idx = _build_balanced_epoch_indices(ptb_idx, m_pos, m_h45, m_neg, epoch_budget, np.random.default_rng(11)).numpy()
    pos_w_t = compute_head_pos_weights(Y_tr[preview_idx], M_tr[preview_idx], device)
    head_w_t = torch.tensor(HEAD_LOSS_WEIGHTS, dtype=torch.float32, device=device)

    nst_em_t = torch.from_numpy(np.ascontiguousarray(nstdb["em"], dtype=np.float32)).to(device)
    nst_ma_t = torch.from_numpy(np.ascontiguousarray(nstdb["ma"], dtype=np.float32)).to(device)
    nst_bw_t = torch.from_numpy(np.ascontiguousarray(nstdb["bw"], dtype=np.float32)).to(device)
    hpf_bank = build_causal_iir_kernel_bank(SEG_LEN_4LEAD, (0.30, 0.50, 0.67, 0.80), FS, device)
    lpf_bank = [build_linear_phase_lpf_kernel(fc, 41).to(device) for fc in (25.0, 30.0, 35.0)]

    lr_scale = math.sqrt(max(batch_size, 128) / 512.0)
    base_lr = 1.0e-3 * lr_scale
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=3e-4)
    rng_dev = device if device.type == "cuda" else torch.device("cpu")
    dev_gen = torch.Generator(device=rng_dev).manual_seed(seed * 1009 + 17)
    ep_rng = np.random.default_rng(seed + 40000)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def _collect_split_bip8(sp_name: str, snr_db: Optional[float] = None, rng: Optional[np.random.Generator] = None):
        return _collect_split_bip8_logits(ema_model, infer_bip8_fn, data_bundle, device, sp_name, snr_db=snr_db, rng=rng)

    start_ep = 1
    best_score = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    if resume and reuse_trained_model is None:
        start_ep, best_score, best_sd = _load_experiment_partial_resume(
            ckpt_path, model_fn, model, ema_model, opt, lr=base_lr, ep_rng=ep_rng
        )
    t_train0 = time.time()

    run_epochs = 0 if reuse_trained_model is not None else epochs
    for ep in range(start_ep, run_epochs + 1):
        ep_idx = _build_balanced_epoch_indices(ptb_idx, m_pos, m_h45, m_neg, epoch_budget, ep_rng)
        _run_experiment_train_epoch(
            ep=ep,
            epochs=epochs,
            base_lr=base_lr,
            model=model,
            ema_model=ema_model,
            opt=opt,
            ep_idx=ep_idx,
            batch_size=batch_size,
            pool_on_gpu=pool_on_gpu,
            x_pool_t=x_pool_t,
            Y_tr_t=Y_tr_t,
            M_tr_t=M_tr_t,
            sw_tr_t=sw_tr_t,
            pos_w_t=pos_w_t,
            head_w_t=head_w_t,
            nst_em_t=nst_em_t,
            nst_ma_t=nst_ma_t,
            nst_bw_t=nst_bw_t,
            hpf_bank=hpf_bank,
            lpf_bank=lpf_bank,
            best_starts_t=best_starts_t,
            device=device,
            dev_gen=dev_gen,
            use_bf16=use_bf16,
            use_4ch_v4_augment=use_4ch_v4_augment,
            klead_augment_channels=klead_augment_channels,
            batch_prep_fn=batch_prep_fn,
            hpf_prob=hpf_prob,
            dry_wander_prob=dry_wander_prob,
        )

        # DEV-SELECT validation
        lg_s, _, Y_s, M_s = _collect_split_bip8("dev_select")
        auc_h0, auc_ber, comp = _compute_dev_select_composite(lg_s, Y_s, M_s)
        print(f"  [{variant_name}] ep {ep:02d}/{epochs:02d} | DEV-SELECT H0={auc_h0:.4f}, STE-vs-BER={auc_ber:.4f}, score={comp:.4f}", flush=True)
        if comp > best_score:
            best_score = comp
            best_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        _save_experiment_partial_checkpoint(
            ckpt_path,
            completed_epoch=ep,
            model=model,
            ema_model=ema_model,
            opt=opt,
            best_score=best_score,
            best_sd=best_sd,
            ep_rng=ep_rng,
        )

    ema_model.load_state_dict(best_sd)
    ema_model.eval()

    # Fit Stage-2 BER Veto on DEV-SELECT & Split-Conformal on CONFORMAL-CAL
    lg_sel, _, Y_sel, M_sel = _collect_split_bip8("dev_select")
    if reuse_trained_model is not None:
        _, _, best_score = _compute_dev_select_composite(lg_sel, Y_sel, M_sel)
    comb = fit_multihead_logit_combiner_on_dev_select(lg_sel, Y_sel, M_sel)
    s2_cfg = fit_stage2_ber_veto_on_dev_select(lg_sel, Y_sel, M_sel)

    rng_c = np.random.default_rng(202699)
    p_cal_l, sq_cal_l = [], []
    pd_cal_l = [] if (s2_cfg and s2_cfg.get("enabled")) else None
    Yc_ref, Mc_ref = None, None
    for snr in ((None, 12.0, 6.0, 0.0) if data_bundle["has_mimic"] else (None, 6.0)):
        lg_c, sq_c, Yc, Mc = _collect_split_bip8("conformal_cal", snr_db=snr, rng=rng_c)
        Yc_ref, Mc_ref = Yc, Mc
        p_cal_l.append(apply_logit_combiner(lg_c, comb))
        sq_cal_l.append(sq_c if eval_has_lead4 else sq_c[:, :3])
        if pd_cal_l is not None:
            pd_cal_l.append(compute_stage2_differential_probs(lg_c, s2_cfg))

    conf = _calibrate_single_arm_from_arrays(
        p_cal_l, sq_cal_l, Yc_ref, Mc_ref,
        mode=f"exp_{variant_name}", has_lead4_val=bool(eval_has_lead4), combiner_cfg=comb,
        row_subset_masks=None, alpha_head=0.05,
        alpha_union_ste=0.012 if eval_has_lead4 else 0.008,
        alpha_union_isch=0.015 if eval_has_lead4 else 0.012,
        p_ste_diff_list=pd_cal_l, stage2_diff_cfg=s2_cfg, alpha_veto=0.05,
    )

    def _eval_triage(p_arr: np.ndarray, sq_arr: np.ndarray, pd_arr: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        if eval_has_lead4:
            return apply_conformal_triage_peric_aware(p_arr, sq_arr, conf, has_lead4=np.ones(len(p_arr), dtype=bool), p_ste_diff=pd_arr)
        return apply_conformal_triage_peric_aware(p_arr, sq_arr[:, :3], conf, has_lead4=None, p_ste_diff=pd_arr)

    # Evaluate on PTB-XL Fold 10 (+ Georgia & MIMIC Fold 9 when available)
    eval_cohorts = _evaluate_experiment_cohorts(
        ema_model, infer_bip8_fn, data_bundle, device, comb, s2_cfg, _eval_triage
    )

    summary = {
        "variant": variant_name,
        "trainable_params": int(n_params),
        "best_dev_select_composite": round(float(best_score), 4),
        "train_elapsed_seconds": round(time.time() - t_train0, 2),
        "cohorts": eval_cohorts,
        "combiner": comb,
        "stage2_ber_veto": s2_cfg,
        "conformal": conf,
    }
    tmp_ck = f"{ckpt_path}.tmp.{os.getpid()}"
    torch.save(
        {
            "status": CheckpointStatus.COMPLETED.value,
            "completed_epoch": int(run_epochs),
            "finished": True,
            "ema_state_dict": best_sd,
            "best_score": float(best_score),
            "best_sd": best_sd,
            "ep_rng_state": copy.deepcopy(ep_rng.bit_generator.state),
            "summary": summary,
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_path)
    return ema_model, summary


@torch.no_grad()
def _infer_generic_4ch_best_sqi(model: nn.Module, bip8_arr: np.ndarray, device: torch.device, has_l4: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    x4_10 = bip8_arr[:, [0, 1, 3, 5], :]
    xw, sq = select_best_sqi_windows_gpu(x4_10, SEG_LEN_4LEAD, device=device, batch_size=256)
    hl = np.full(len(xw), 1.0 if has_l4 else 0.0, dtype=np.float32)
    out = []
    for i in range(0, len(xw), 256):
        xb = torch.from_numpy(xw[i : i + 256]).to(device)
        hb = torch.from_numpy(hl[i : i + 256]).to(device)
        xb[:, 3, :] = xb[:, 3, :] * hb.unsqueeze(-1)
        out.append(model(xb, hb).float().cpu().numpy())
    return np.concatenate(out, axis=0), sq


def run_lead_pareto_suite(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    epochs: int = 16,
    batch_size: int = 512,
    mimic_pool_cap: int = 0,
    subset: Optional[str] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run the `1L -> 2L -> 3L (Salinas) -> 4L -> 5L -> 6L -> 8L -> Simultaneous 12L` Stopping-Point Pareto Suite."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    bundle = _load_experiment_pools_and_vault(
        cache_dir, device, packed_mimic_dir=packed_mimic_dir, mimic_pool_cap=mimic_pool_cap, need_best_starts=False
    )
    wanted = None if not subset else {s.strip() for s in subset.split(",") if s.strip()}

    results: Dict[str, Any] = {}
    # Estimated real-world patient acquisition time (~20 s/position incl. dry-electrode settling) & workflow completion
    # calibrated to wECGdb emergency STEMI 3-lead completion (9/21 = 42.9% -> ~24.6% drop-off per sequential transition)
    for cfg_name, ch_idx in PARETO_LEAD_CONFIGS.items():
        if wanted and cfg_name not in wanted:
            continue
        k = len(ch_idx)

        def _prep_k(raw8: torch.Tensor, _idx: torch.Tensor, ch_t=ch_idx, k_n=k):
            # Staggered sequential 2.50 s windows across 10.0 s strip
            max_st = FULL_LEN - SEG_LEN_4LEAD
            slices = []
            for ci, c_id in enumerate(ch_t):
                st = 0 if k_n == 1 else round(ci * max_st / float(k_n - 1))
                slices.append(raw8[:, c_id, st : st + SEG_LEN_4LEAD])
            return torch.stack(slices, dim=1), None

        @torch.no_grad()
        def _infer_k(m: nn.Module, b8: np.ndarray, dev: torch.device, ch_t=ch_idx):
            xk = slice_disjoint_klead_windows_np(b8[:, list(ch_t), :], SEG_LEN_4LEAD)
            sq_k = compute_per_lead_sqis_np(xk)
            # Pad/collapse SQI to 4 columns for uniform 2D Mondrian bin compatibility
            sq4 = np.repeat(sq_k.mean(axis=1, keepdims=True), 4, axis=1)
            sq4[:, 0] = sq_k.min(axis=1)
            out = [m(torch.from_numpy(xk[i : i + 256]).to(dev)).float().cpu().numpy() for i in range(0, len(xk), 256)]
            return np.concatenate(out, axis=0), sq4

        _, summ = _train_single_6head_variant(
            f"pareto_{cfg_name}",
            lambda k_n=k: KLeadSequentialNet(n_leads=k_n, n_heads=6),
            _prep_k,
            _infer_k,
            bundle, out_weights_dir, device, epochs=epochs, batch_size=batch_size,
            use_4ch_v4_augment=False, klead_augment_channels=ch_idx, resume=resume,
        )
        summ["n_sequential_scans"] = k
        summ["est_acquisition_time_sec"] = round(20.0 * k, 1)
        summ["est_emergency_stemi_completion_prob"] = round(0.754 ** max(k, 0), 3)
        results[cfg_name] = summ

    if not wanted or "12L_simultaneous_hospital_ceiling" in wanted:
        def _prep_12(raw8: torch.Tensor, _idx: torch.Tensor):
            return reconstruct_simultaneous_12lead_from_bip8(raw8), None

        @torch.no_grad()
        def _infer_12(m: nn.Module, b8: np.ndarray, dev: torch.device):
            sq4 = np.full((len(b8), 4), 0.92, dtype=np.float32)
            out = []
            for i in range(0, len(b8), 256):
                xb8 = torch.from_numpy(b8[i : i + 256]).to(dev)
                x12 = reconstruct_simultaneous_12lead_from_bip8(xb8)
                out.append(m(x12).float().cpu().numpy())
            return np.concatenate(out, axis=0), sq4

        _, summ12 = _train_single_6head_variant(
            "pareto_12L_simultaneous_hospital_ceiling",
            lambda: Simultaneous12LeadHospitalCeiling(n_heads=6),
            _prep_12,
            _infer_12,
            bundle, out_weights_dir, device, epochs=epochs, batch_size=max(batch_size // 2, 128),
            hpf_prob=0.0, dry_wander_prob=0.0, use_4ch_v4_augment=False, resume=resume,
        )
        summ12["n_sequential_scans"] = 0
        summ12["acquisition_mode"] = "Simultaneous 10.0 s 12-lead hospital cart ceiling"
        results["12L_simultaneous_hospital_ceiling"] = summ12

    rep = {
        "suite": "AsyncWatchNet-v4.3 Sequential Lead-Count Stopping-Point Pareto (1L..8L Sequential vs. Simultaneous 12L Ceiling)",
        "elapsed_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    jname = "asyncwatchnet_v4_3_lead_pareto.json"
    jpath = os.path.join(out_artifacts_dir, jname)
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    rep["json_artifact"] = jname
    return rep


def run_external_baselines_suite(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    epochs: int = 16,
    batch_size: int = 512,
    mimic_pool_cap: int = 0,
    subset: Optional[str] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run external comparator baselines (`Han 2021`, `LightX3ECG-Seq`, `SEResNet18-PerLead`, `SyncWatchNet-v4.3`) on `v4.3` splits."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    bundle = _load_experiment_pools_and_vault(
        cache_dir, device, packed_mimic_dir=packed_mimic_dir, mimic_pool_cap=mimic_pool_cap, need_best_starts=True
    )
    wanted = None if not subset else {s.strip() for s in subset.split(",") if s.strip()}

    def _prep_4l(raw8: torch.Tensor, _idx: torch.Tensor):
        # 60% 4L / 40% 3L dual-mode curriculum matching v4.3
        hl4 = (torch.rand(raw8.shape[0], device=raw8.device) < 0.60).float()
        x4 = torch.stack([raw8[:, 0, :624], raw8[:, 1, 624:1248], raw8[:, 3, 1248:1872], raw8[:, 5, 1872:2496]], dim=1)
        return x4, hl4

    dual_families = [
        ("han2021_crosslead_attn", lambda: Han2021AsyncCrossLeadBaseline(max_leads=4, n_heads=6)),
        ("lightx3ecg_seq", lambda: LightX3ECGSequentialBaseline(max_leads=4, n_heads=6)),
        ("seresnet18_perlead", lambda: SEResNet18PerLeadBaseline(max_leads=4, n_heads=6)),
    ]
    results: Dict[str, Any] = {}
    for fam_name, bfn in dual_families:
        n4, n3 = f"{fam_name}_4l", f"{fam_name}_3l"
        want4 = (not wanted) or (n4 in wanted) or (fam_name in wanted)
        want3 = (not wanted) or (n3 in wanted) or (fam_name in wanted)
        if not want4 and not want3:
            continue
        trained_dual_m: Optional[nn.Module] = None
        if want4:
            trained_dual_m, summ4 = _train_single_6head_variant(
                f"base_{n4}", bfn, _prep_4l,
                lambda m, b8, dev: _infer_generic_4ch_best_sqi(m, b8, dev, has_l4=True),
                bundle, out_weights_dir, device, epochs=epochs, batch_size=batch_size,
                eval_has_lead4=True, resume=resume,
            )
            results[n4] = summ4
        if want3:
            # Reuse the already-trained dual-mode (60% 4L / 40% 3L) network for 3L calibration & evaluation!
            _, summ3 = _train_single_6head_variant(
                f"base_{n3}", bfn, _prep_4l,
                lambda m, b8, dev: _infer_generic_4ch_best_sqi(m, b8, dev, has_l4=False),
                bundle, out_weights_dir, device, epochs=epochs, batch_size=batch_size,
                eval_has_lead4=False, reuse_trained_model=trained_dual_m, resume=resume,
            )
            results[n3] = summ3

    # Matched Synchronous 4-Lead Control (`SyncWatchNet-v4.3`): trained on SIMULTANEOUS 2.50 s windows `[0:624]`,
    # evaluated BOTH synchronously `[0:624]` and sequentially `[0:624, 624:1248, 1248:1872, 1872:2496]`!
    if not wanted or "syncwatchnet_v43" in wanted:
        def _prep_sync(raw8: torch.Tensor, _idx: torch.Tensor):
            # Simultaneous 2.50 s window across all 4 channels (preventing augment_clinical_batch_on_device stagger by passing hlb=ones_flag)
            st = int(torch.randint(0, FULL_LEN - SEG_LEN_4LEAD + 1, (1,)).item())
            x_sync = raw8[:, [0, 1, 3, 5], st : st + SEG_LEN_4LEAD]
            return x_sync, torch.ones(raw8.shape[0], device=raw8.device)

        @torch.no_grad()
        def _infer_sync_eval(m: nn.Module, b8: np.ndarray, dev: torch.device, sequential: bool = False):
            x4_10 = b8[:, [0, 1, 3, 5], :]
            if sequential:
                xw = np.stack([x4_10[:, 0, :624], x4_10[:, 1, 624:1248], x4_10[:, 2, 1248:1872], x4_10[:, 3, 1872:2496]], axis=1)
            else:
                xw = x4_10[:, :, :624]
            sq = compute_per_lead_sqis_np(xw)
            out = [m(torch.from_numpy(xw[i : i + 256]).to(dev)).float().cpu().numpy() for i in range(0, len(xw), 256)]
            return np.concatenate(out, axis=0), sq

        sync_model, summ_sync = _train_single_6head_variant(
            "base_syncwatchnet_v43_simultaneous",
            lambda: SyncWatchNetControl(n_heads=6),
            _prep_sync,
            lambda m, b8, dev: _infer_sync_eval(m, b8, dev, sequential=False),
            bundle, out_weights_dir, device, epochs=epochs, batch_size=batch_size,
            use_4ch_v4_augment=False, resume=resume,
        )
        # Evaluate the SAME trained synchronous model under disjoint sequential windows on PTB-XL Fold 10!
        df10 = bundle["df_f10"]
        Y10, M10 = bundle["Y_f10"], bundle["M_f10"]
        ac10 = df10["is_acute"].values == 1
        ct10 = (df10["is_mi"].values == 0) & (Y10[:, 0] == 0.0) & (Y10[:, 1] == 0.0) & (Y10[:, 2] == 0.0) & (M10[:, 1] == 1.0)
        lg_seq, _ = _infer_sync_eval(sync_model, bundle["bip8_f10"], device, sequential=True)
        lg_syn, _ = _infer_sync_eval(sync_model, bundle["bip8_f10"], device, sequential=False)
        k10 = ac10 | ct10
        p_syn = 1.0 / (1.0 + np.exp(-np.clip(lg_syn, -25.0, 25.0)))
        p_seq = 1.0 / (1.0 + np.exp(-np.clip(lg_seq, -25.0, 25.0)))
        summ_sync["ptbxl_f10_sync_vs_sequential_collapse"] = {
            "simultaneous_4l_h0_auroc": round(float(calc_auroc(ac10[k10].astype(np.int64), p_syn[k10, 0])), 4),
            "disjoint_sequential_4l_h0_auroc": round(float(calc_auroc(ac10[k10].astype(np.int64), p_seq[k10, 0])), 4),
        }
        results["syncwatchnet_v43"] = summ_sync

    rep = {
        "suite": "AsyncWatchNet-v4.3 Matched External Comparator Baselines (6-Head Acute Triage)",
        "elapsed_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    jname = "asyncwatchnet_v4_3_external_baselines.json"
    with open(os.path.join(out_artifacts_dir, jname), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    rep["json_artifact"] = jname
    return rep


def run_single_factor_ablations_suite(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    epochs: int = 16,
    batch_size: int = 512,
    mimic_pool_cap: int = 0,
    subset: Optional[str] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run clean single-factor `v4.3` component ablations (Streams A-D, Beat-CNN WCT/RR-warp + `|dHR|`, FIR/HPF/wander)."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    bundle = _load_experiment_pools_and_vault(
        cache_dir, device, packed_mimic_dir=packed_mimic_dir, mimic_pool_cap=mimic_pool_cap, need_best_starts=True
    )
    wanted = None if not subset else {s.strip() for s in subset.split(",") if s.strip()}

    def _prep_4l(raw8: torch.Tensor, _idx: torch.Tensor):
        hl4 = (torch.rand(raw8.shape[0], device=raw8.device) < 0.60).float()
        x4 = torch.stack([raw8[:, 0, :624], raw8[:, 1, 624:1248], raw8[:, 3, 1248:1872], raw8[:, 5, 1872:2496]], dim=1)
        return x4, hl4

    ablation_specs = [
        # Group 1: Stream Attribution + Right-Handed VCG Sign Check
        ("stream_A_only", lambda: AblatedAsyncWatchNet(active_slabs=("A",)), 0.60, 0.70),
        ("stream_AB", lambda: AblatedAsyncWatchNet(active_slabs=("A", "B")), 0.60, 0.70),
        ("stream_ABC_no_handcrafted_D", lambda: AblatedAsyncWatchNet(active_slabs=("A", "B", "C")), 0.60, 0.70),
        ("stream_ABD_no_beatcnn_C", lambda: AblatedAsyncWatchNet(active_slabs=("A", "B", "D")), 0.60, 0.70),
        ("stream_ABCD_right_handed_vcg_z", lambda: AblatedAsyncWatchNet(active_slabs=("A", "B", "C", "D"), right_handed_vcg_z=True), 0.60, 0.70),
        # Group 2: Dual-Domain Beat-CNN Representation & High-|dHR| Drift
        ("beat_virtual_wct_8ch_only", lambda: AblatedAsyncWatchNet(beat_channel_mode="virtual_wct_8ch_only"), 0.60, 0.70),
        ("beat_virtual_wct_8ch_rr_warped", lambda: AblatedAsyncWatchNet(beat_channel_mode="virtual_wct_8ch_rr_warped"), 0.60, 0.70),
        ("beat_raw_bipolar_4ch_only", lambda: AblatedAsyncWatchNet(beat_channel_mode="raw_bipolar_4ch_only"), 0.60, 0.70),
        ("beat_dual_domain_10ch_full", lambda: AblatedAsyncWatchNet(beat_channel_mode="dual_10ch"), 0.60, 0.70),
        # Group 3: Hardware Harmonization & Domain Randomization
        ("harm_no_fir_no_watch_aug", lambda: AblatedAsyncWatchNet(apply_frontend_fir=False), 0.0, 0.0),
        ("harm_fir_42hz_only", lambda: AblatedAsyncWatchNet(apply_frontend_fir=True), 0.0, 0.0),
        ("harm_fir_plus_causal_hpf_no_dry_wander", lambda: AblatedAsyncWatchNet(apply_frontend_fir=True), 0.60, 0.0),
    ]

    results: Dict[str, Any] = {}
    df10 = bundle["df_f10"]
    Y10, M10 = bundle["Y_f10"], bundle["M_f10"]
    ac10 = df10["is_acute"].values == 1
    ct10 = (df10["is_mi"].values == 0) & (Y10[:, 0] == 0.0) & (Y10[:, 1] == 0.0) & (Y10[:, 2] == 0.0) & (M10[:, 1] == 1.0)
    k10 = ac10 | ct10

    for aname, afn, hp_p, dw_p in ablation_specs:
        if wanted and aname not in wanted:
            continue
        mod, summ = _train_single_6head_variant(
            f"abl_{aname}", afn, _prep_4l,
            lambda m, b8, dev: _infer_generic_4ch_best_sqi(m, b8, dev, has_l4=True),
            bundle, out_weights_dir, device, epochs=epochs, batch_size=batch_size,
            hpf_prob=hp_p, dry_wander_prob=dw_p, resume=resume,
        )
        # For Group 2 Beat-CNN variants, additionally evaluate synthetic inter-lead HR shifts `dHR in {0, +15, +30, -20} bpm`!
        if aname.startswith("beat_"):
            hr_sweep = {}
            for dhr in (0.0, 10.0, 20.0, 30.0, -20.0):
                b8_shift = bundle["bip8_f10"].copy()
                x4_sh = inject_controlled_interlead_hr_shift(b8_shift[:, [0, 1, 3, 5], :], delta_hr_bpm=dhr)
                b8_shift[:, 3, :], b8_shift[:, 5, :] = x4_sh[:, 2, :], x4_sh[:, 3, :]
                lg_sh, _ = _infer_generic_4ch_best_sqi(mod, b8_shift, device, has_l4=True)
                p_sh = 1.0 / (1.0 + np.exp(-np.clip(lg_sh, -25.0, 25.0)))
                hr_sweep[f"dHR_{int(dhr):+d}bpm"] = round(float(calc_auroc(ac10[k10].astype(np.int64), p_sh[k10, 0])), 4)
            summ["ptbxl_f10_synthetic_interlead_hr_drift_auroc"] = hr_sweep
        results[aname] = summ

    rep = {
        "suite": "AsyncWatchNet-v4.3 Clean Single-Factor Component Ablations (Streams A-D, Beat-CNN/WCT Drift, & Harmonization)",
        "elapsed_seconds": round(time.time() - t0, 2),
        "results": results,
    }
    jname = "asyncwatchnet_v4_3_single_factor_ablations.json"
    with open(os.path.join(out_artifacts_dir, jname), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)
    rep["json_artifact"] = jname
    return rep


class _ExperimentCommand(Command, abstract=True):
    """Shared base for multi-variant GPU experiment suites."""

    stage = CommandStage.BENCHMARKS
    tier = CommandTier.ADVANCED
    default_gpu = "B200"
    memory_gb = 80
    timeout_s = 21600
    uses_generic_modal = True
    runner: ClassVar[Callable[..., dict]]

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", gpu_hint="B200/A100")
        parser.add_argument("--out-weights-dir", default="weights.v43_experiments", help="Output directory for experiment checkpoints.")
        parser.add_argument("--epochs", type=int, default=16, help="Training epochs per variant (default: 16).")
        parser.add_argument("--batch-size", type=int, default=512, help="Mini-batch size (default: 512).")
        parser.add_argument("--mimic-pool-cap", type=int, default=0, help="MIMIC Folds 0-7 cap (0 = full clean pool).")
        parser.add_argument("--subset", default=None, help="Optional comma-separated subset of variant names to run.")
        parser.add_argument("--no-resume", action="store_true", help="Ignore existing completed variant checkpoints.")

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ..runtime import resolve_device

        del use_modal
        report = self.runner(
            cache_dir=args.cache_dir,
            out_weights_dir=args.out_weights_dir,
            out_artifacts_dir=args.out_dir,
            device=resolve_device(args.device),
            packed_mimic_dir=args.packed_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            mimic_pool_cap=args.mimic_pool_cap,
            subset=args.subset,
            resume=not args.no_resume,
        )
        print(
            f"\n[OK] Completed {self.name} ({len(report.get('results', {}))} variants) "
            f"in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}/{report.get('json_artifact')}"
        )
        return 0


class ParetoCommand(_ExperimentCommand):
    name = "pareto"
    help = "Train and compare 1-lead through 8-lead sequential watch models against a simultaneous 12-lead hospital ceiling to measure the lead-count trade-off."
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_3_lead_pareto.json", "{out_dir}/asyncwatchnet_v4_3_lead_pareto.json"),
    )
    runner = staticmethod(run_lead_pareto_suite)


class BaselinesCommand(_ExperimentCommand):
    name = "baselines"
    help = "Train and evaluate published comparator architectures (Han 2021, LightX3ECG, SEResNet18, SyncWatchNet) on the exact same splits."
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_3_external_baselines.json", "{out_dir}/asyncwatchnet_v4_3_external_baselines.json"),
    )
    runner = staticmethod(run_external_baselines_suite)


class AblationsCommand(_ExperimentCommand):
    name = "ablations"
    help = "Remove one architectural or signal-processing component at a time (feature streams, beat alignment, 42 Hz filter) to measure each piece's contribution."
    expected_outputs = (
        ("artifacts/asyncwatchnet_v4_3_single_factor_ablations.json", "{out_dir}/asyncwatchnet_v4_3_single_factor_ablations.json"),
    )
    runner = staticmethod(run_single_factor_ablations_suite)

