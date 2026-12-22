"""Clinical 6-head training, calibration, and DEV-EVAL reporting pipeline for AsyncWatchNet-v4.x."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import html as html_lib
import json
import logging
import math
import os
import pickle
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.signal import butter, lfilter

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_runtime_args
from ...adapters.cohorts import PatientSplitGuard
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
from ...core.models.clinical import (
    HEAD_LOSS_WEIGHTS,
    HEAD_LOSS_WEIGHTS_7,
    HEAD_NAMES,
    HEAD_NAMES_7,
    AsyncWatchNetClinical,
    audit_slab_energy,
    infer_ensemble,
    infer_ensemble_logits_and_sqi,
    maybe_compile_model,
)
from ...core.signal.beats import (
    BEAT_ANCHOR,
    BEAT_LEN,
    TOTAL_PHYS_DIM,
    extract_base_beats_and_features_gpu,
    extract_beats_and_features_gpu,
)
from ...core.signal.dsp import (
    FS,
    FULL_LEN,
    SEG_LEN,
    SEG_LEN_4LEAD,
    derive_bipolar_8lead_chest,
    mix_nstdb_noise,
    slice_sequential_4lead_windows,
    slice_sequential_windows,
    x8_to_bipolar8_fp16,
)
from ...core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    WATCH_HPF_CUTOFFS_HZ,
    apply_linear_phase_fir_gpu,
    build_aug_lpf_kernel_bank,
    build_causal_iir_kernel_bank,
    build_linear_phase_lpf_kernel,
)
from ...core.triage.conformal import (
    DEFAULT_ALPHA_HEAD,
    DEFAULT_ALPHA_UNION_ISCH_3L,
    DEFAULT_ALPHA_UNION_ISCH_4L,
    DEFAULT_ALPHA_UNION_STE_3L,
    DEFAULT_ALPHA_UNION_STE_4L,
    DEFAULT_ALPHA_VETO,
    DEFAULT_SQI_FALLBACK_THR,
    DEFAULT_SQI_MEAN_THR_3L,
    DEFAULT_SQI_MEAN_THR_4L,
    _calibrate_single_arm_from_arrays,
    calc_auroc,
    calibrate_regime_a_conformal,
)
from ...core.triage.routing import fit_routing_policy_on_dev_select, route_3l_to_4l_regime_a
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_dev_select_metrics,
    compute_stage2_differential_probs,
    fit_multihead_logit_combiner_on_dev_select,
    fit_stage2_ber_veto_on_dev_select,
)
from ...ports.cohort import SplitGuard
from ..runtime import (
    FONT,
    _build_balanced_epoch_indices,
    _set_optimizer_lr_scale,
    _update_ema_model,
    compute_head_pos_weights,
    detect_and_configure_runtime,
)
from .augmentation import (
    augment_clinical_batch_on_device,
    masked_domain_weighted_clinical_loss,
    precompute_best_sqi_starts_pool_gpu,
)


def _render_deveval_svg(out_svg: str, rows: List[Dict[str, Any]], fa_dict: Dict[str, Any]) -> None:
    """Render clean 2-panel SVG summarizing AsyncWatchNet-v3 (`3L` vs `4L` vs `Regime-A Adaptive`) on DEV-EVAL."""
    w, h = 1220, max(560, 210 + 42 * len(rows))
    esc = html_lib.escape
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT};">',
        '<text x="28" y="34" font-size="16.5" font-weight="700" fill="#111827">AsyncWatchNet-v3 (800 ms QRS-Onset + 6-Head BER/Pericarditis + Regime-A Conformal) — Untouched DEV-EVAL</text>',
        '<text x="28" y="54" font-size="11.5" fill="#4b5563">All 8 Clinical-Safety &amp; Signal-Processing Bugs Fixed | Test Vault Strictly SEALED</text>',
    ]
    ax1_x, ax_y, ax1_w = 400, 92, 345
    ax2_x, ax2_w = 810, 345
    ax_h = max(len(rows) * 38, 160)

    svg.append(f'<text x="{ax1_x}" y="80" font-size="12.5" font-weight="700" fill="#111827">A. Discrimination (AUROC)</text>')
    svg.append(f'<text x="{ax2_x}" y="80" font-size="12.5" font-weight="700" fill="#111827">B. Conformal Coverage (%)</text>')
    svg.append(f'<rect x="{ax1_x}" y="{ax_y}" width="{ax1_w}" height="{ax_h}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg.append(f'<rect x="{ax2_x}" y="{ax_y}" width="{ax2_w}" height="{ax_h}" fill="#f9fafb" stroke="#d1d5db"/>')

    row_slot = ax_h / max(len(rows), 1)
    for idx, r in enumerate(rows):
        ry = ax_y + idx * row_slot + 5
        bh = max((row_slot - 10) / 2.0 - 1.0, 6.0)
        svg.append(f'<text x="{ax1_x - 10}" y="{ry + (row_slot - 10) * 0.58:.1f}" font-size="9.5" text-anchor="end" fill="#111827">{esc(str(r["Phenotype"]))} (n={int(r["n_pos"]):,})</text>')
        for bi, (val, col) in enumerate(((r["v3_3L_AUROC"], "#38bdf8"), (r["v3_4L_AUROC"], "#0f172a"))):
            v = float(val) if not np.isnan(val) else 0.5
            wa = ax1_w * min(max((v - 0.5) / 0.5, 0.0), 1.0)
            svg.append(f'<rect x="{ax1_x}" y="{ry + bi * (bh + 1.0):.1f}" width="{wa:.1f}" height="{bh:.1f}" fill="{col}"/>')
        for bi, (val, col) in enumerate(((r["v3_3L_Coverage%"], "#86efac"), (r["v3_4L_Coverage%"], "#14532d"))):
            v = float(val) if not np.isnan(val) else 50.0
            wc = ax2_w * min(max((v - 50.0) / 50.0, 0.0), 1.0)
            svg.append(f'<rect x="{ax2_x}" y="{ry + bi * (bh + 1.0):.1f}" width="{wc:.1f}" height="{bh:.1f}" fill="{col}"/>')

    leg_y = ax_y + ax_h + 32
    if fa_dict:
        fa_txt = " | ".join(
            f"{k}: 3L={v['v3_3L_fa_pct']}% -> 4L={v['v3_4L_fa_pct']}%"
            for k, v in fa_dict.items()
        )
        svg.append(f'<text x="28" y="{leg_y + 18}" font-size="9.6" fill="#374151">False Acute Alerts (T+): {esc(fa_txt)}</text>')
    svg.append("</svg>\n")
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def _eval_deveval_row(
    label: str,
    pos_m: np.ndarray,
    neg_m: np.ndarray,
    p3: np.ndarray,
    sq3: np.ndarray,
    c3: Dict[str, Any],
    p4: np.ndarray,
    sq4: np.ndarray,
    c4: Dict[str, Any],
    head_mode: str,
) -> Dict[str, Any]:
    clean_neg = neg_m & (~pos_m)
    n_pos, n_neg = int(pos_m.sum()), int(clean_neg.sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "Phenotype": label, "n_pos": n_pos,
            "v3_3L_AUROC": float("nan"), "v3_4L_AUROC": float("nan"), "Delta_4L_vs_3L": float("nan"),
            "v3_3L_Coverage%": float("nan"), "v3_4L_Coverage%": float("nan"),
            "v3_3L_Alert%": float("nan"), "v3_4L_Alert%": float("nan"),
        }
    keep = pos_m | clean_neg
    y_sub = pos_m[keep].astype(np.int64)

    def _score(p6: np.ndarray, lsqi: np.ndarray, cfg: Dict[str, Any], hl4_flag: bool) -> Tuple[float, float, float]:
        if head_mode == "unified":
            ucfg = cfg["unified_acute_triage"]
            pa0 = max(float(ucfg["p_alert_ste_2d"][1]), 1e-4)
            pa1 = max(float(ucfg["p_alert_isch_2d"][1]), 1e-4)
            sc = np.maximum(p6[keep, 0] / pa0, p6[keep, 1] / pa1)
        elif head_mode == "head0":
            sc = p6[keep, 0]
        elif head_mode == "head1":
            sc = p6[keep, 1]
        elif head_mode == "head2":
            sc = p6[keep, 2]
        elif head_mode == "head4":
            sc = p6[keep, 4]
        else:
            sc = p6[keep, 5]
        auc = round(calc_auroc(y_sub, sc), 4)
        hl4_arr = np.full(int(keep.sum()), hl4_flag, dtype=bool) if lsqi.shape[1] == 4 else None
        tri = apply_clinical_triage(p6[keep], lsqi[keep], cfg, has_lead4=hl4_arr)
        tp = int((tri["pred_alert"] & (y_sub == 1)).sum())
        fn = int((tri["pred_safe"] & (y_sub == 1)).sum())
        cov = round(100.0 * (1.0 - fn / max(n_pos, 1)), 1)
        al = round(100.0 * tp / max(n_pos, 1), 1)
        return auc, cov, al

    a3, c3_p, al3 = _score(p3, sq3, c3, False)
    a4, c4_p, al4 = _score(p4, sq4, c4, True)
    return {
        "Phenotype": label,
        "n_pos": n_pos,
        "v3_3L_AUROC": a3,
        "v3_4L_AUROC": a4,
        "Delta_4L_vs_3L": round(a4 - a3, 4),
        "v3_3L_Coverage%": c3_p,
        "v3_4L_Coverage%": c4_p,
        "v3_3L_Alert%": al3,
        "v3_4L_Alert%": al4,
    }


logger = logging.getLogger(__name__)


class CheckpointStatus(str, Enum):
    """Lifecycle status of a resumable training checkpoint."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"


_RESUME_LOAD_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError)
_TOWER_PARAM_PREFIXES = ("t0.", "t1.", "t2.", "t3.", "p0.", "p1.", "p2.", "p3.", "trunk.", "reciprocal.")


def _build_clinical_optimizer(
    raw_model: AsyncWatchNetClinical,
    base_lrs: Sequence[float],
    lr_scale: float = 1.0,
) -> torch.optim.AdamW:
    tower_params = [p for n, p in raw_model.named_parameters() if n.startswith(_TOWER_PARAM_PREFIXES)]
    fusion_params = [p for n, p in raw_model.named_parameters() if not n.startswith(_TOWER_PARAM_PREFIXES)]
    return torch.optim.AdamW(
        [
            {"params": tower_params, "lr": float(base_lrs[0]) * float(lr_scale)},
            {"params": fusion_params, "lr": float(base_lrs[1]) * float(lr_scale)},
        ],
        weight_decay=3e-4,
    )


def _save_member_partial_checkpoint(
    resume_file: str,
    *,
    completed_epoch: int,
    finished: bool,
    best_score: float,
    best_epoch: int,
    best_sd: Dict[str, torch.Tensor],
    raw_model: AsyncWatchNetClinical,
    ema_model: AsyncWatchNetClinical,
    optimizer: torch.optim.Optimizer,
    ep_rng: np.random.Generator,
    lr_scale: float,
    epochs_since_improve: int,
    epochs_since_lr_drop: int,
) -> None:
    tmp_r = f"{resume_file}.tmp.{os.getpid()}"
    status = CheckpointStatus.COMPLETED if finished else CheckpointStatus.RUNNING
    torch.save(
        {
            "status": status.value,
            "completed_epoch": int(completed_epoch),
            "finished": bool(finished),
            "best_score": float(best_score),
            "best_epoch": int(best_epoch),
            "best_sd": best_sd,
            "model_sd": {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()},
            "ema_sd": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
            "optimizer_sd": optimizer.state_dict(),
            "ep_rng_state": copy.deepcopy(ep_rng.bit_generator.state),
            "lr_scale": float(lr_scale),
            "epochs_since_improve": int(epochs_since_improve),
            "epochs_since_lr_drop": int(epochs_since_lr_drop),
        },
        tmp_r,
    )
    os.replace(tmp_r, resume_file)


def _load_member_resume_state(
    resume_file: str,
    raw_model: AsyncWatchNetClinical,
    ema_model: AsyncWatchNetClinical,
    optimizer: torch.optim.Optimizer,
    ep_rng: np.random.Generator,
    base_lrs: Sequence[float],
    slab_ab_drop_prob: float = 0.15,
) -> Dict[str, Any]:
    """Load partial/finished member checkpoint all-or-nothing; on any error, leave live objects untouched."""
    default_best_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    defaults: Dict[str, Any] = {
        "status": CheckpointStatus.PENDING,
        "resumed": False,
        "already_finished": False,
        "best_sd": default_best_sd,
        "best_score": -1.0,
        "best_epoch": 0,
        "stopped_epoch": 0,
        "start_ep": 1,
        "lr_scale": 1.0,
        "epochs_since_improve": 0,
        "epochs_since_lr_drop": 0,
    }
    if not os.path.exists(resume_file):
        return defaults

    try:
        st = torch.load(resume_file, map_location="cpu", weights_only=False)
        if not isinstance(st, dict):
            raise ValueError("Resume checkpoint payload must be a dict")

        is_completed = bool(st.get("finished", False)) or st.get("status") == CheckpointStatus.COMPLETED.value
        n_heads_live = int(getattr(raw_model, "n_heads", 6))
        if is_completed and st.get("best_sd") is not None:
            best_sd = st["best_sd"]
            probe_best = AsyncWatchNetClinical(n_heads=n_heads_live, slab_ab_drop_prob=slab_ab_drop_prob)
            probe_best.load_state_dict(best_sd)
            best_score = float(st.get("best_score", -1.0))
            best_epoch = int(st.get("best_epoch", 0))
            stopped_epoch = int(st.get("completed_epoch", best_epoch))
            return {
                **defaults,
                "status": CheckpointStatus.COMPLETED,
                "resumed": True,
                "already_finished": True,
                "best_sd": best_sd,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "stopped_epoch": stopped_epoch,
            }

        if st.get("model_sd") is None:
            return defaults

        model_sd = st["model_sd"]
        ema_sd = st.get("ema_sd", model_sd)
        best_sd_cand = st.get("best_sd")
        optimizer_sd = st.get("optimizer_sd")
        ep_rng_state = st.get("ep_rng_state")
        best_score = float(st.get("best_score", -1.0))
        best_epoch = int(st.get("best_epoch", 0))
        completed_epoch = int(st.get("completed_epoch", 0))
        start_ep = completed_epoch + 1
        lr_scale = float(st.get("lr_scale", 1.0))
        epochs_since_improve = int(st.get("epochs_since_improve", 0))
        epochs_since_lr_drop = int(st.get("epochs_since_lr_drop", 0))

        # Validate every component on local scratch objects BEFORE mutating live state.
        probe_raw = AsyncWatchNetClinical(n_heads=n_heads_live, slab_ab_drop_prob=slab_ab_drop_prob)
        probe_raw.load_state_dict(model_sd)
        probe_ema = AsyncWatchNetClinical(n_heads=n_heads_live, slab_ab_drop_prob=slab_ab_drop_prob)
        probe_ema.load_state_dict(ema_sd)
        if best_sd_cand is not None:
            probe_best = AsyncWatchNetClinical(n_heads=n_heads_live, slab_ab_drop_prob=slab_ab_drop_prob)
            probe_best.load_state_dict(best_sd_cand)
        if optimizer_sd is not None:
            probe_opt = _build_clinical_optimizer(probe_raw, base_lrs, lr_scale=lr_scale)
            probe_opt.load_state_dict(copy.deepcopy(optimizer_sd))
        if ep_rng_state is not None:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = copy.deepcopy(ep_rng_state)

        # Validation succeeded: commit atomically to live model/EMA/optimizer/RNG.
        raw_model.load_state_dict(model_sd)
        ema_model.load_state_dict(ema_sd)
        if optimizer_sd is not None:
            optimizer.load_state_dict(optimizer_sd)
        if ep_rng_state is not None:
            ep_rng.bit_generator.state = copy.deepcopy(ep_rng_state)

        return {
            "status": CheckpointStatus.RUNNING,
            "resumed": True,
            "already_finished": False,
            "best_sd": best_sd_cand if best_sd_cand is not None else default_best_sd,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stopped_epoch": completed_epoch,
            "start_ep": start_ep,
            "lr_scale": lr_scale,
            "epochs_since_improve": epochs_since_improve,
            "epochs_since_lr_drop": epochs_since_lr_drop,
        }
    except _RESUME_LOAD_ERRORS as exc:
        logger.warning(
            "Corrupt or unreadable clinical resume checkpoint '%s' (%s); resetting member state to scratch.",
            resume_file,
            exc,
        )
        return defaults


def _build_stopband_energy_matrix(
    kernel_size: int,
    cutoff_hz: float = TRUNK_LPF_CUTOFF_HZ,
    fs: float = FS,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Exact PSD Toeplitz matrix S where h^T S h is continuous-frequency stopband energy in [cutoff_hz, fs/2]."""
    idx = np.arange(kernel_size, dtype=np.float64)
    diff = idx[:, None] - idx[None, :]
    pass_frac = float(2.0 * cutoff_hz / fs)
    s_np = np.eye(kernel_size, dtype=np.float64) - pass_frac * np.sinc(pass_frac * diff)
    s_np = 0.5 * (s_np + s_np.T)
    return torch.tensor(s_np, dtype=torch.float32, device=device)


def _stem_stopband_penalty(
    model: torch.nn.Module,
    stopband_by_k: Dict[int, torch.Tensor],
) -> torch.Tensor:
    """Scale-invariant mean >42 Hz stopband energy fraction across stem b1 (k=5) and b2 (k=11) kernels."""
    terms: List[torch.Tensor] = []
    for tower_name in ("t0", "t1", "t2", "t3"):
        tower = getattr(model, tower_name, None)
        if not isinstance(tower, torch.nn.Sequential) or len(tower) == 0:
            continue
        stem = tower[0]
        for branch_name in ("b1", "b2"):
            conv = getattr(stem, branch_name, None)
            if not isinstance(conv, torch.nn.Conv1d):
                continue
            s_mat = stopband_by_k.get(int(conv.weight.shape[-1]))
            if s_mat is None:
                continue
            w = conv.weight.float().reshape(-1, conv.weight.shape[-1])
            s_dev = s_mat.to(device=w.device, dtype=torch.float32)
            stop_e = torch.clamp(((w @ s_dev) * w).sum(dim=-1), min=0.0)
            tot_e = (w * w).sum(dim=-1) + 1e-8
            terms.append((stop_e / tot_e).mean())
    if not terms:
        param = next(model.parameters(), None)
        dev = param.device if param is not None else torch.device("cpu")
        return torch.zeros((), dtype=torch.float32, device=dev)
    return torch.stack(terms).mean()


def _refresh_ema_bn_stats(
    ema_model: torch.nn.Module,
    *,
    ep_idx_t: torch.Tensor,
    eff_bsz: int,
    x_pool_t: torch.Tensor,
    nst_em_t: torch.Tensor,
    nst_ma_t: torch.Tensor,
    nst_bw_t: torch.Tensor,
    hpf_bank_3l: Any,
    hpf_bank_4l: Any,
    lpf_bank: Any,
    frontend_lpf_kern: torch.Tensor,
    device: torch.device,
    dev_gen: torch.Generator,
    best_starts_t: Optional[torch.Tensor],
    best_sqi_train_prob: float,
    hpf_prob: float,
    lead_gain_range: Tuple[float, float],
    dry_wander_prob: float,
    use_bf16: bool,
    n_batches: int = 16,
) -> None:
    """Recompute exact cumulative EMA BatchNorm stats on augmented 4L/3L batches (Dropout & Slab-dropout OFF)."""
    bn_modules = [m for m in ema_model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bn_modules or len(ep_idx_t) < eff_bsz or eff_bsz < 2:
        return
    saved_state = [
        (
            bn,
            bn.momentum,
            bn.running_mean.detach().clone() if bn.running_mean is not None else None,
            bn.running_var.detach().clone() if bn.running_var is not None else None,
            bn.num_batches_tracked.detach().clone() if bn.num_batches_tracked is not None else None,
        )
        for bn in bn_modules
    ]
    ema_model.eval()
    for bn in bn_modules:
        bn.train()
        bn.momentum = None
        bn.reset_running_stats()
    completed = False
    try:
        max_batches = min(n_batches, len(ep_idx_t) // eff_bsz)
        with torch.no_grad():
            for b_i in range(max_batches):
                b_st = b_i * eff_bsz
                idx_b = ep_idx_t[b_st : b_st + eff_bsz]
                is_pure_4l = (b_i % 8) not in (2, 5, 7)
                if is_pure_4l:
                    bank, seg_len, lead4_prob = hpf_bank_4l, SEG_LEN_4LEAD, 1.0
                else:
                    bank, seg_len, lead4_prob = hpf_bank_3l, SEG_LEN, 0.0
                xb, hlb = augment_clinical_batch_on_device(
                    x_pool_t, idx_b, nst_em_t, nst_ma_t, nst_bw_t, bank, lpf_bank,
                    device, dev_gen, seg_len=seg_len, lead4_prob=lead4_prob, hpf_prob=hpf_prob,
                    best_starts_t=best_starts_t, best_sqi_prob=best_sqi_train_prob,
                    lead_gain_lo=lead_gain_range[0], lead_gain_hi=lead_gain_range[1],
                    dry_wander_prob=dry_wander_prob,
                )
                xb_harm = apply_linear_phase_fir_gpu(xb, frontend_lpf_kern)
                xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
                xb_harm[:, 3, :] = xb_harm[:, 3, :] * hlb.unsqueeze(-1)
                b10, lsqi, phi = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _ = ema_model(xb, hlb, b10, lsqi, phi, all_lead4_mode=is_pure_4l)
                else:
                    _ = ema_model(xb, hlb, b10, lsqi, phi, all_lead4_mode=is_pure_4l)
        completed = True
    finally:
        for bn, orig_mom, orig_mean, orig_var, orig_num in saved_state:
            bn.momentum = orig_mom
            if not completed:
                if bn.running_mean is not None and orig_mean is not None:
                    bn.running_mean.copy_(orig_mean)
                if bn.running_var is not None and orig_var is not None:
                    bn.running_var.copy_(orig_var)
                if bn.num_batches_tracked is not None and orig_num is not None:
                    bn.num_batches_tracked.copy_(orig_num)
            bn.eval()
        ema_model.eval()


def _train_single_clinical_member(
    *,
    member_num: int,
    n_members: int,
    seed: int,
    resume_file: str,
    resume: bool,
    output_tag: str,
    device: torch.device,
    runtime_cfg: Dict[str, Any],
    eff_bsz: int,
    infer_bsz: int,
    lr_batch_scale: float,
    eff_ema_decay: float,
    use_bf16: bool,
    min_epochs: int,
    max_epochs: int,
    lr_patience: int,
    stop_patience: int,
    min_delta: float,
    slab_ab_drop_prob: float,
    x_pool_t: torch.Tensor,
    pool_on_gpu: bool,
    best_starts_t: Optional[torch.Tensor],
    Y_tr_t: torch.Tensor,
    M_tr_t: torch.Tensor,
    sw_tr_t: torch.Tensor,
    ptb_pool_idx: np.ndarray,
    mimic_pos_idx: np.ndarray,
    mimic_h45_idx: np.ndarray,
    mimic_other_neg_idx: np.ndarray,
    epoch_sample_budget: int,
    pos_weights_t: torch.Tensor,
    head_weights_t: torch.Tensor,
    nst_em_t: torch.Tensor,
    nst_ma_t: torch.Tensor,
    nst_bw_t: torch.Tensor,
    hpf_bank_3l: Any,
    hpf_bank_4l: Any,
    lpf_bank: Any,
    frontend_lpf_kern: torch.Tensor,
    x_sel_4l: np.ndarray,
    x_sel_3l: np.ndarray,
    Y_sel: np.ndarray,
    hpf_prob: float,
    best_sqi_train_prob: float,
    lead_gain_range: Tuple[float, float],
    dry_wander_prob: float,
    loss_kwargs: Dict[str, float],
    M_sel: Optional[np.ndarray] = None,
    stem_stopband_weight: float = 0.02,
    n_heads: int = 6,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> Tuple[Dict[str, torch.Tensor], AsyncWatchNetClinical, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    raw_model = AsyncWatchNetClinical(n_heads=n_heads, slab_ab_drop_prob=slab_ab_drop_prob).to(device)
    base_lrs = [1.0e-3 * lr_batch_scale, 1.15e-3 * lr_batch_scale]
    optimizer = _build_clinical_optimizer(raw_model, base_lrs)
    ema_model = copy.deepcopy(raw_model).to(device)
    ema_model.eval()
    ep_rng = np.random.default_rng(seed + 40000)

    if resume:
        rstate = _load_member_resume_state(
            resume_file,
            raw_model,
            ema_model,
            optimizer,
            ep_rng,
            base_lrs=base_lrs,
            slab_ab_drop_prob=slab_ab_drop_prob,
        )
    else:
        rstate = {
            "status": CheckpointStatus.PENDING,
            "resumed": False,
            "already_finished": False,
            "best_sd": {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()},
            "best_score": -1.0,
            "best_epoch": 0,
            "stopped_epoch": 0,
            "start_ep": 1,
            "lr_scale": 1.0,
            "epochs_since_improve": 0,
            "epochs_since_lr_drop": 0,
        }

    best_sd = rstate["best_sd"]
    best_score = float(rstate["best_score"])
    best_epoch = int(rstate["best_epoch"])
    stopped_ep = int(rstate["stopped_epoch"])

    if not rstate["already_finished"] and rstate.get("resumed", False) and int(rstate["start_ep"]) > max_epochs:
        rstate["already_finished"] = True
        stopped_ep = int(rstate["stopped_epoch"])
        _save_member_partial_checkpoint(
            resume_file,
            completed_epoch=stopped_ep,
            finished=True,
            best_score=best_score,
            best_epoch=best_epoch,
            best_sd=best_sd,
            raw_model=raw_model,
            ema_model=ema_model,
            optimizer=optimizer,
            ep_rng=ep_rng,
            lr_scale=float(rstate["lr_scale"]),
            epochs_since_improve=int(rstate["epochs_since_improve"]),
            epochs_since_lr_drop=int(rstate["epochs_since_lr_drop"]),
        )
        if on_checkpoint_saved is not None:
            on_checkpoint_saved()

    if not rstate["already_finished"]:
        start_ep = int(rstate["start_ep"])
        lr_scale = float(rstate["lr_scale"])
        epochs_since_improve = int(rstate["epochs_since_improve"])
        epochs_since_lr_drop = int(rstate["epochs_since_lr_drop"])
        train_callable = maybe_compile_model(raw_model, device, eff_bsz, runtime_cfg)
        start_msg = f"Resuming from epoch {start_ep}" if start_ep > 1 else "Starting from scratch"
        print(
            f"\n[train Member {member_num}/{n_members} | rng_seed={seed}] {start_msg} "
            f"(epoch {start_ep}/{max_epochs}"
            f"{' + torch.compile' if runtime_cfg.get('torch_compile_active') else ''})...",
            flush=True,
        )
        rng_dev = device if device.type == "cuda" else torch.device("cpu")
        dev_gen = torch.Generator(device=rng_dev).manual_seed(seed * 10009 + start_ep * 37)
        stopband_by_k = (
            {
                5: _build_stopband_energy_matrix(5, device=device),
                11: _build_stopband_energy_matrix(11, device=device),
            }
            if stem_stopband_weight > 0.0
            else {}
        )
        stopped_ep = max_epochs
        warmup_eps = 3

        for ep in range(start_ep, max_epochs + 1):
            t_ep = time.time()
            raw_model.train()
            if ep <= warmup_eps and max_epochs >= warmup_eps + 1:
                warm_f = float(ep) / float(warmup_eps)
            else:
                prog = float(ep - warmup_eps) / float(max(max_epochs - warmup_eps, 1))
                warm_f = 0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * prog))
            cur_lrs = _set_optimizer_lr_scale(optimizer, base_lrs, warm_f * lr_scale)

            ep_idx = _build_balanced_epoch_indices(
                ptb_pool_idx, mimic_pos_idx, mimic_h45_idx, mimic_other_neg_idx, epoch_sample_budget, ep_rng
            )
            ep_idx_t = ep_idx.to(device if pool_on_gpu else torch.device("cpu"))
            running_loss = 0.0
            n_batches = 0

            for b_idx_num, b_st in enumerate(range(0, len(ep_idx), eff_bsz)):
                b_ed = min(b_st + eff_bsz, len(ep_idx))
                idx_b = ep_idx_t[b_st:b_ed]
                mod10 = b_idx_num % 20
                if mod10 in (3, 7, 11, 15, 19):
                    is_pure_4l, bank, seg_len, lead4_prob = False, hpf_bank_3l, SEG_LEN, 0.0
                elif mod10 in (5, 13, 17):
                    is_pure_4l, bank, seg_len, lead4_prob = False, hpf_bank_4l, SEG_LEN_4LEAD, 0.0
                else:
                    is_pure_4l, bank, seg_len, lead4_prob = True, hpf_bank_4l, SEG_LEN_4LEAD, 1.0

                xb, hlb = augment_clinical_batch_on_device(
                    x_pool_t, idx_b, nst_em_t, nst_ma_t, nst_bw_t, bank, lpf_bank,
                    device, dev_gen, seg_len=seg_len, lead4_prob=lead4_prob, hpf_prob=hpf_prob,
                    best_starts_t=best_starts_t, best_sqi_prob=best_sqi_train_prob,
                    lead_gain_lo=lead_gain_range[0], lead_gain_hi=lead_gain_range[1],
                    dry_wander_prob=dry_wander_prob,
                )
                xb_harm = apply_linear_phase_fir_gpu(xb, frontend_lpf_kern)
                xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
                xb_harm[:, 3, :] = xb_harm[:, 3, :] * hlb.unsqueeze(-1)
                b10, lsqi, phi = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)
                idx_dev = idx_b.to(device) if not pool_on_gpu else idx_b
                yb = Y_tr_t.index_select(0, idx_dev)
                mb = M_tr_t.index_select(0, idx_dev)
                wb = sw_tr_t.index_select(0, idx_dev)

                optimizer.zero_grad(set_to_none=True)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = train_callable(xb, hlb, b10, lsqi, phi, all_lead4_mode=is_pure_4l)
                else:
                    logits = train_callable(xb, hlb, b10, lsqi, phi, all_lead4_mode=is_pure_4l)

                loss = masked_domain_weighted_clinical_loss(
                    logits, yb, mb, wb, pos_weights_t, head_weights_t, **loss_kwargs
                )
                if stem_stopband_weight > 0.0:
                    loss = loss + float(stem_stopband_weight) * _stem_stopband_penalty(raw_model, stopband_by_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                optimizer.step()
                _update_ema_model(ema_model, raw_model, decay=0.90 if ep <= 2 else eff_ema_decay)

                running_loss += float(loss.detach().item())
                n_batches += 1

            if ep >= 3:
                _refresh_ema_bn_stats(
                    ema_model,
                    ep_idx_t=ep_idx_t,
                    eff_bsz=eff_bsz,
                    x_pool_t=x_pool_t,
                    nst_em_t=nst_em_t,
                    nst_ma_t=nst_ma_t,
                    nst_bw_t=nst_bw_t,
                    hpf_bank_3l=hpf_bank_3l,
                    hpf_bank_4l=hpf_bank_4l,
                    lpf_bank=lpf_bank,
                    frontend_lpf_kern=frontend_lpf_kern,
                    device=device,
                    dev_gen=dev_gen,
                    best_starts_t=best_starts_t,
                    best_sqi_train_prob=best_sqi_train_prob,
                    hpf_prob=hpf_prob,
                    lead_gain_range=lead_gain_range,
                    dry_wander_prob=dry_wander_prob,
                    use_bf16=use_bf16,
                )
            eval_cand = ema_model if ep >= 3 else raw_model
            p_sel_4 = infer_ensemble([eval_cand], x_sel_4l, device=device, batch_size=infer_bsz)
            p_sel_3 = infer_ensemble([eval_cand], x_sel_3l, device=device, batch_size=infer_bsz)
            m4 = compute_dev_select_metrics(Y_sel, p_sel_4, M_sel)
            m3 = compute_dev_select_metrics(Y_sel, p_sel_3, M_sel)
            sel_score = 0.60 * m4["composite"] + 0.40 * m3["composite"]

            marker = ""
            if math.isfinite(sel_score) and sel_score >= (best_score + min_delta):
                best_score = sel_score
                best_epoch = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in eval_cand.state_dict().items()}
                epochs_since_improve = 0
                epochs_since_lr_drop = 0
                marker = " *best(dev-select)*"
            else:
                epochs_since_improve += 1
                epochs_since_lr_drop += 1

            lr_note = ""
            should_stop = ep >= min_epochs and epochs_since_improve >= stop_patience
            if (not should_stop) and ep >= 5 and epochs_since_lr_drop >= lr_patience and lr_scale > 0.05:
                lr_scale *= 0.5
                epochs_since_lr_drop = 0
                if best_epoch > 0 and math.isfinite(best_score):
                    raw_model.load_state_dict(best_sd)
                    ema_model.load_state_dict(best_sd)
                    lr_note = f" [plateau -> rollback ep {best_epoch} + LR x0.5 ({lr_scale:.3f})]"
                else:
                    lr_note = f" [plateau -> LR x0.5 ({lr_scale:.3f}), skip rollback: no finite best]"
                optimizer = _build_clinical_optimizer(raw_model, base_lrs, lr_scale=lr_scale)

            print(
                f"  Ep {ep:02d}/{max_epochs:02d} ({time.time() - t_ep:4.1f}s, lr={cur_lrs[1]:.1e}) | loss={running_loss / max(n_batches, 1):.4f} | "
                f"4L[STE={m4['acute_ste']:.4f} Isch={m4['active_isch']:.4f} BER={m4['ste_vs_ber']:.4f} Peric={m4['acute_pericarditis']:.4f}] | "
                f"3L[STE={m3['acute_ste']:.4f} BER={m3['ste_vs_ber']:.4f}]{marker}{lr_note}",
                flush=True,
            )

            stopped_ep = ep
            is_done = should_stop or (ep == max_epochs)
            _save_member_partial_checkpoint(
                resume_file,
                completed_epoch=ep,
                finished=is_done,
                best_score=best_score,
                best_epoch=best_epoch,
                best_sd=best_sd,
                raw_model=raw_model,
                ema_model=ema_model,
                optimizer=optimizer,
                ep_rng=ep_rng,
                lr_scale=lr_scale,
                epochs_since_improve=epochs_since_improve,
                epochs_since_lr_drop=epochs_since_lr_drop,
            )
            if on_checkpoint_saved is not None:
                on_checkpoint_saved()
            if should_stop:
                break

    history = {
        "rng_seed": seed,
        "stopped_epoch": stopped_ep,
        "best_epoch": best_epoch,
        "best_dev_select_dual_score": round(best_score, 4),
    }
    best_m = AsyncWatchNetClinical(n_heads=n_heads).to(device)
    best_m.load_state_dict(best_sd)
    best_m.eval()
    return best_sd, best_m, history


def _load_mimic_train_and_f8_parts(
    mimic_dir: str,
    split_guard: SplitGuard,
    *,
    mimic_pool_cap: int,
    mimic_dev_select_cap: int,
    mimic_eval_cal_cap: int,
    best_sqi_mode: bool,
    device: torch.device,
    infer_bsz: int,
    split_confounder_head: bool = False,
) -> Tuple[List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]], int, Dict[str, Dict[str, Any]], Any, Any]:
    if best_sqi_mode:
        from ..calibration.capture import select_best_sqi_windows_gpu

    avail_train_folds = [k for k in range(8) if os.path.exists(os.path.join(mimic_dir, f"fold_{k}.npy"))]
    per_fold_cap = max(mimic_pool_cap // max(len(avail_train_folds), 1), 1) if mimic_pool_cap > 0 else 0

    fold_plans: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    mimic_train_subjects: set = set()
    total_mimic_train = 0
    n_head_lbl = "7-Head (CD/LVH Split)" if split_confounder_head else "6-Head"
    print(f"[data] Pre-scanning MIMIC-IV-ECG 8-Lead Folds {avail_train_folds} ({n_head_lbl}; Fold 9 SEALED)...", flush=True)
    for fk in avail_train_folds:
        _, meta_fk = load_mimic_fold(mimic_dir, fold=fk, mmap_mode="r")
        valid_idx = np.flatnonzero(meta_fk["decode_ok"].astype(bool).values & meta_fk["is_full_10s"].astype(bool).values)
        if valid_idx.size == 0:
            continue
        if per_fold_cap > 0 and len(valid_idx) > per_fold_cap:
            rng_f = np.random.default_rng(4000 + fk)
            valid_idx = np.sort(rng_f.choice(valid_idx, size=per_fold_cap, replace=False))
        sub_m = meta_fk.iloc[valid_idx].reset_index(drop=True)
        Y_fk, M_fk, aux_fk = build_mimic_6head_labels_deterministic(sub_m, split_confounder_head=split_confounder_head)
        keep_u = aux_fk["usable_mask"]
        valid_idx = valid_idx[keep_u]
        sub_m = sub_m.iloc[np.flatnonzero(keep_u)].reset_index(drop=True)
        Y_fk, M_fk = Y_fk[keep_u], M_fk[keep_u]
        mimic_train_subjects.update(sub_m["subject_id"].astype(int).unique().tolist())
        fold_plans.append((fk, valid_idx, Y_fk, M_fk))
        total_mimic_train += len(valid_idx)

    x5_f8, meta_f8 = load_mimic_fold(mimic_dir, fold=8, mmap_mode="r")
    xl_f8 = load_mimic_fold_lat3(mimic_dir, fold=8, mmap_mode="r")
    valid_f8 = np.flatnonzero(meta_f8["decode_ok"].astype(bool).values & meta_f8["is_full_10s"].astype(bool).values)
    meta_f8_valid = meta_f8.iloc[valid_f8].reset_index(drop=True)
    unique_f8_sids = meta_f8_valid["subject_id"].astype(int).unique()
    sid_to_sub = {int(s): split_guard.assign_subsplit(int(s), "mimic_f8") for s in unique_f8_sids}
    f8_sub_col = meta_f8_valid["subject_id"].astype(int).map(sid_to_sub).values

    split_guard.assert_disjoint(
        {
            "train_f0_7": mimic_train_subjects,
            "f8_dev_select": set(meta_f8_valid.loc[f8_sub_col == "dev_select", "subject_id"].astype(int).unique()),
            "f8_conformal_cal": set(meta_f8_valid.loc[f8_sub_col == "conformal_cal", "subject_id"].astype(int).unique()),
            "f8_dev_eval": set(meta_f8_valid.loc[f8_sub_col == "dev_eval", "subject_id"].astype(int).unique()),
        },
        dataset_name="MIMIC-IV-ECG (Dev/Cal; Fold 9 Sealed)",
    )

    f8_parts: Dict[str, Dict[str, Any]] = {}
    for sp_name, cap_lim in (("dev_select", mimic_dev_select_cap), ("conformal_cal", mimic_eval_cal_cap), ("dev_eval", mimic_eval_cal_cap)):
        sp_loc = np.flatnonzero(f8_sub_col == sp_name)
        if cap_lim > 0 and len(sp_loc) > cap_lim:
            rng_s = np.random.default_rng(9400 + len(sp_name))
            sp_loc = np.sort(rng_s.choice(sp_loc, size=cap_lim, replace=False))
        raw_rows = valid_f8[sp_loc]
        sp_meta = meta_f8_valid.iloc[sp_loc].reset_index(drop=True)
        Y_sp, M_sp, aux_sp = build_mimic_6head_labels_deterministic(sp_meta, split_confounder_head=split_confounder_head)
        keep_sp = aux_sp["usable_mask"]
        raw_rows = raw_rows[keep_sp]
        sp_meta = sp_meta.iloc[np.flatnonzero(keep_sp)].reset_index(drop=True)
        Y_sp, M_sp = Y_sp[keep_sp], M_sp[keep_sp]
        aux_sp = {k: v[keep_sp] for k, v in aux_sp.items()}
        x3_sp = np.empty((len(raw_rows), 3, SEG_LEN_4LEAD if best_sqi_mode else SEG_LEN), dtype=np.float32)
        x4_sp = np.empty((len(raw_rows), 4, SEG_LEN_4LEAD), dtype=np.float32)
        for st_i in range(0, len(raw_rows), 4096):
            ed_i = min(st_i + 4096, len(raw_rows))
            r_sl = raw_rows[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f8[r_sl], dtype=np.float32), np.asarray(xl_f8[r_sl], dtype=np.float32)], axis=1)
            bip8_b = derive_bipolar_8lead_chest(x8_b)
            if best_sqi_mode and sp_name == "dev_select":
                x3_sp[st_i:ed_i], _ = select_best_sqi_windows_gpu(bip8_b[:, [0, 1, 3], :], SEG_LEN_4LEAD, device=device, batch_size=infer_bsz)
                x4_sp[st_i:ed_i], _ = select_best_sqi_windows_gpu(bip8_b[:, [0, 1, 3, 5], :], SEG_LEN_4LEAD, device=device, batch_size=infer_bsz)
            elif not best_sqi_mode:
                x3_sp[st_i:ed_i] = slice_sequential_windows(bip8_b[:, [0, 1, 3], :])
                x4_sp[st_i:ed_i] = slice_sequential_4lead_windows(bip8_b[:, [0, 1, 3, 5], :])
            else:
                x4_sp[st_i:ed_i] = slice_sequential_4lead_windows(bip8_b[:, [0, 1, 3, 5], :])
        f8_parts[sp_name] = {"x3": x3_sp, "x4": x4_sp, "raw_rows": raw_rows, "Y": Y_sp, "M": M_sp, "meta": sp_meta, "aux": aux_sp}
        print(
            f"  Fold 8 [{sp_name:13s}]: {len(sp_meta):,} ECGs ({sp_meta['subject_id'].nunique():,} pts | "
            f"AcuteSTE={int((Y_sp[:,0]==1).sum()):,}, BER={int((Y_sp[:,4]==1).sum()):,}, Peric={int((Y_sp[:,5]==1).sum()):,})",
            flush=True,
        )
    return fold_plans, total_mimic_train, f8_parts, x5_f8, xl_f8


def _extract_polarity_guard_train_beats(
    x_pool_t: torch.Tensor,
    n_total_train: int,
    frontend_lpf_kern: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    rng_pg = np.random.default_rng(4201)
    n_pg_tr = min(60000, n_total_train)
    pg_idx = np.sort(rng_pg.choice(n_total_train, size=n_pg_tr, replace=False)) if n_total_train > n_pg_tr else np.arange(n_total_train)
    b3_tr_l, sq3_tr_l = [], []
    st_mid = (FULL_LEN - SEG_LEN_4LEAD) // 2
    for st_p in range(0, len(pg_idx), 2048):
        sl_p = torch.from_numpy(pg_idx[st_p : st_p + 2048]).to(x_pool_t.device)
        xb8_p = x_pool_t.index_select(0, sl_p).to(device=device, dtype=torch.float32)
        x4_p = xb8_p[:, [0, 1, 3, 5], st_mid : st_mid + SEG_LEN_4LEAD]
        x4_p = x4_p - x4_p.mean(dim=-1, keepdim=True)
        x4_p = apply_linear_phase_fir_gpu(x4_p, frontend_lpf_kern)
        x4_p = x4_p - x4_p.mean(dim=-1, keepdim=True)
        b10_p, lsqi_p, _ = extract_base_beats_and_features_gpu(x4_p, has_lead4=torch.ones(len(x4_p), device=device))
        b3_tr_l.append(b10_p[:, [0, 2, 8], :].float().cpu().numpy())
        sq3_tr_l.append(lsqi_p[:, :3].float().cpu().numpy())
    return np.concatenate(b3_tr_l, axis=0), np.concatenate(sq3_tr_l, axis=0)


def _build_training_pool_tensors(
    *,
    x5_ptb_tr: np.ndarray,
    xl_ptb_tr: np.ndarray,
    Y_ptb_tr: np.ndarray,
    M_ptb_tr: np.ndarray,
    ptbxl_domain_weight: float,
    fold_plans: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    total_mimic_train: int,
    mimic_dir: str,
    best_sqi_mode: bool,
    device: torch.device,
) -> Dict[str, Any]:
    n_ptb_tr = len(x5_ptb_tr)
    n_total_train = n_ptb_tr + total_mimic_train
    pool_gb = (n_total_train * 8 * FULL_LEN * 2) / (1024**3)
    print(f"[data] Streaming {n_total_train:,} 8-lead 250 Hz bipolar strips ({pool_gb:.2f} GB float16)...", flush=True)

    n_h = int(Y_ptb_tr.shape[1])
    x_pool_t = torch.empty((n_total_train, 8, FULL_LEN), dtype=torch.float16)
    Y_tr = np.empty((n_total_train, n_h), dtype=np.float32)
    M_tr = np.empty((n_total_train, n_h), dtype=np.float32)
    sw_tr = np.ones(n_total_train, dtype=np.float32)

    x_pool_t[:n_ptb_tr] = torch.from_numpy(x8_to_bipolar8_fp16(x5_ptb_tr, xl_ptb_tr))
    Y_tr[:n_ptb_tr] = Y_ptb_tr
    M_tr[:n_ptb_tr] = M_ptb_tr
    sw_tr[:n_ptb_tr] = float(ptbxl_domain_weight)

    cursor = n_ptb_tr
    for fk, valid_idx, Y_fk, M_fk in fold_plans:
        x5_fk, _ = load_mimic_fold(mimic_dir, fold=fk, mmap_mode="r")
        xl_fk = load_mimic_fold_lat3(mimic_dir, fold=fk, mmap_mode="r")
        try:
            n_fk = len(valid_idx)
            for st_i in range(0, n_fk, 8192):
                ed_i = min(st_i + 8192, n_fk)
                r_sl = valid_idx[st_i:ed_i]
                x_pool_t[cursor + st_i : cursor + ed_i] = torch.from_numpy(x8_to_bipolar8_fp16(x5_fk[r_sl], xl_fk[r_sl]))
            Y_tr[cursor : cursor + n_fk] = Y_fk
            M_tr[cursor : cursor + n_fk] = M_fk
            cursor += n_fk
        finally:
            _close_memmap(x5_fk)
            _close_memmap(xl_fk)
            del x5_fk, xl_fk

    pool_on_gpu = False
    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device)
        if free_b >= int((pool_gb + 12.0) * (1024**3)):
            x_pool_t = x_pool_t.to(device, non_blocking=True)
            pool_on_gpu = True
        else:
            x_pool_t = x_pool_t.pin_memory()

    best_starts_t: Optional[torch.Tensor] = (
        precompute_best_sqi_starts_pool_gpu(x_pool_t, device=device, win_len=SEG_LEN_4LEAD, stride=250)
        if best_sqi_mode
        else None
    )
    ptb_pool_idx = np.arange(0, n_ptb_tr, dtype=np.int64)
    if total_mimic_train > 0:
        ym_sub = Y_tr[n_ptb_tr:]
        mimic_pos_idx = n_ptb_tr + np.flatnonzero((ym_sub[:, 0] == 1.0) | (ym_sub[:, 1] == 1.0))
        mimic_h45_idx = n_ptb_tr + np.flatnonzero(
            (ym_sub[:, 0] == 0.0) & (ym_sub[:, 1] == 0.0) & ((ym_sub[:, 4] == 1.0) | (ym_sub[:, 5] == 1.0))
        )
        mimic_other_neg_idx = n_ptb_tr + np.flatnonzero(
            (ym_sub[:, 0] == 0.0) & (ym_sub[:, 1] == 0.0) & (ym_sub[:, 4] == 0.0) & (ym_sub[:, 5] == 0.0)
        )
    else:
        mimic_pos_idx = np.zeros(0, dtype=np.int64)
        mimic_h45_idx = np.zeros(0, dtype=np.int64)
        mimic_other_neg_idx = np.zeros(0, dtype=np.int64)

    return {
        "n_total_train": n_total_train,
        "pool_gb": pool_gb,
        "x_pool_t": x_pool_t,
        "pool_on_gpu": pool_on_gpu,
        "best_starts_t": best_starts_t,
        "Y_tr": Y_tr,
        "M_tr": M_tr,
        "sw_tr": sw_tr,
        "ptb_pool_idx": ptb_pool_idx,
        "mimic_pos_idx": mimic_pos_idx,
        "mimic_h45_idx": mimic_h45_idx,
        "mimic_other_neg_idx": mimic_other_neg_idx,
    }


def _calibrate_clinical_conformal_arms(
    *,
    best_sqi_mode: bool,
    trained_models: List[AsyncWatchNetClinical],
    stream_best_sqi_fn: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ptb_cal_m: np.ndarray,
    f8_cal_part: Dict[str, Any],
    x_ptb_f9_3l: np.ndarray,
    x_ptb_f9_4l: np.ndarray,
    Y_cal: np.ndarray,
    M_cal: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    device: torch.device,
    infer_bsz: int,
    combiner_3l: Any,
    combiner_4l: Any,
    stage2_diff_3l: Any,
    stage2_diff_4l: Any,
    routing_policy_a: Dict[str, Any],
    alpha_union_ste_3l: float,
    alpha_union_isch_3l: float,
    alpha_union_ste_4l: float,
    alpha_union_isch_4l: float,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    if not best_sqi_mode:
        x_cal_4l = np.concatenate([x_ptb_f9_4l[ptb_cal_m], f8_cal_part["x4"]], axis=0)
        x_cal_3l = np.concatenate([x_ptb_f9_3l[ptb_cal_m], f8_cal_part["x3"]], axis=0)
        return calibrate_regime_a_conformal(
            trained_models, x_cal_3l, x_cal_4l, Y_cal, M_cal, nstdb, device,
            combiner_3l=combiner_3l, combiner_4l=combiner_4l, routing_policy_dev_select=routing_policy_a, batch_size=infer_bsz,
            stage2_diff_3l=stage2_diff_3l, stage2_diff_4l=stage2_diff_4l,
        )

    rng_c = np.random.default_rng(202642)
    p3_l, sq3_l, p4_l, sq4_l, esc_l = [], [], [], [], []
    pd3_l = [] if (stage2_diff_3l and stage2_diff_3l.get("enabled")) else None
    pd4_l = [] if (stage2_diff_4l and stage2_diff_4l.get("enabled")) else None
    for snr in (None, 12.0, 6.0, 0.0):
        lg3_c, sq3_c, lg4_c, sq4_c = stream_best_sqi_fn(
            ptb_cal_m, f8_cal_part["raw_rows"], snr_db=snr, rng_loc=rng_c
        )
        p3_c = apply_logit_combiner(lg3_c, combiner_3l)
        p4_c = apply_logit_combiner(lg4_c, combiner_4l)
        esc_l.append(route_3l_to_4l_regime_a(p3_c, sq3_c[:, :3], routing_policy_a))
        p3_l.append(p3_c)
        sq3_l.append(sq3_c[:, :3])
        p4_l.append(p4_c)
        sq4_l.append(sq4_c)
        if pd3_l is not None:
            pd3_l.append(compute_stage2_differential_probs(lg3_c, stage2_diff_3l))
        if pd4_l is not None:
            pd4_l.append(compute_stage2_differential_probs(lg4_c, stage2_diff_4l))

    conformal_3l = _calibrate_single_arm_from_arrays(
        p3_l, sq3_l, Y_cal, M_cal, mode="3lead", has_lead4_val=False, combiner_cfg=combiner_3l,
        row_subset_masks=None, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_3l, alpha_union_isch=alpha_union_isch_3l,
        p_ste_diff_list=pd3_l, stage2_diff_cfg=stage2_diff_3l, alpha_veto=DEFAULT_ALPHA_VETO,
    )
    conformal_4l_always = _calibrate_single_arm_from_arrays(
        p4_l, sq4_l, Y_cal, M_cal, mode="4lead_always", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=None, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_4l, alpha_union_isch=alpha_union_isch_4l,
        p_ste_diff_list=pd4_l, stage2_diff_cfg=stage2_diff_4l, alpha_veto=DEFAULT_ALPHA_VETO,
    )
    conformal_4l_routed = _calibrate_single_arm_from_arrays(
        p4_l, sq4_l, Y_cal, M_cal, mode="4lead_regime_a_routed", has_lead4_val=True, combiner_cfg=combiner_4l,
        row_subset_masks=esc_l, alpha_head=DEFAULT_ALPHA_HEAD, alpha_union_ste=alpha_union_ste_4l, alpha_union_isch=alpha_union_isch_4l,
        p_ste_diff_list=pd4_l, stage2_diff_cfg=stage2_diff_4l, alpha_veto=DEFAULT_ALPHA_VETO,
    )
    return conformal_3l, conformal_4l_always, conformal_4l_routed


def _train_and_save_polarity_guard(
    *,
    b3_pg_tr: np.ndarray,
    sq3_pg_tr: np.ndarray,
    x_ptb_f9_4l: np.ndarray,
    ptb_cal_m: np.ndarray,
    ptb_evl_m: np.ndarray,
    f8_parts: Dict[str, Dict[str, Any]],
    df_ptb_f9: Any,
    out_weights_dir: str,
    output_tag: str,
    device: torch.device,
    infer_bsz: int,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    from ...core.models.polarity_guard import (
        _extract_beats3_and_sqi3_from_x4,
        save_polarity_guard_checkpoint,
        train_standalone_polarity_guard,
    )

    print("\n[guard] Training strictly decoupled standalone LeadPolarityGuardNet (0 coupling to clinical ensemble)...", flush=True)
    x_cal_pg = np.concatenate([x_ptb_f9_4l[ptb_cal_m], f8_parts["conformal_cal"]["x4"]], axis=0)
    x_ev_pg = np.concatenate([x_ptb_f9_4l[ptb_evl_m], f8_parts["dev_eval"]["x4"]], axis=0)
    b3_cal, sq3_cal = _extract_beats3_and_sqi3_from_x4(x_cal_pg, device=device, batch_size=infer_bsz)
    b3_ev, sq3_ev = _extract_beats3_and_sqi3_from_x4(x_ev_pg, device=device, batch_size=infer_bsz)
    ev_ac_pg = np.concatenate([
        df_ptb_f9.loc[ptb_evl_m, "is_acute"].values == 1,
        f8_parts["dev_eval"]["aux"]["is_definite_acute_mi"],
    ], axis=0)

    pg_model, summary = train_standalone_polarity_guard(
        b3_pg_tr, sq3_pg_tr, b3_cal, sq3_cal, b3_ev, sq3_ev,
        device=device, eval_acute_mask=ev_ac_pg, target_specificity=0.995, epochs=12, batch_size=512,
    )
    pg_ckpt_path = os.path.join(out_weights_dir, "asyncwatchnet_polarity_guard.pt")
    pg_sha = save_polarity_guard_checkpoint(pg_model, summary, pg_ckpt_path)
    summary["checkpoint_filename"] = "asyncwatchnet_polarity_guard.pt"
    summary["checkpoint_sha256"] = pg_sha
    dm = summary["deveval_metrics"]
    print(
        f"  [polarity-guard] Saved {pg_ckpt_path} (sha256={pg_sha[:12]}...) in {summary['elapsed_seconds']}s | "
        f"Lead-I Inv AUROC={dm['lead_i_inversion_auroc']:.4f} (Sens={dm['lead_i_inversion_sens_pct']:.1f}% @ FP={dm['lead_i_false_warn_pct']:.2f}%) | "
        f"ChestSwap AUROC={dm['chest_hand_swap_auroc']:.4f} (Sens={dm['chest_hand_swap_sens_pct']:.1f}%) | "
        f"Acute STEMI False-Warn={dm['acute_stemi_false_warn_pct']:.2f}%",
        flush=True,
    )
    if on_checkpoint_saved is not None:
        on_checkpoint_saved()
    return summary


def _summarize_deveval_false_alarms(
    tri_m3: Dict[str, np.ndarray],
    tri_m4: Dict[str, np.ndarray],
    named_masks: Sequence[Tuple[str, np.ndarray]],
) -> Dict[str, Any]:
    fa_dict: Dict[str, Any] = {}
    for k_fa, mask_fa in named_masks:
        if int(mask_fa.sum()) > 0:
            fa_dict[k_fa] = {
                "n": int(mask_fa.sum()),
                "v4_3L_fa_pct": round(100.0 * float(tri_m3["pred_alert"][mask_fa].mean()), 2),
                "v4_4L_fa_pct": round(100.0 * float(tri_m4["pred_alert"][mask_fa].mean()), 2),
                "v4_4L_safe_pct": round(100.0 * float(tri_m4["pred_safe"][mask_fa].mean()), 2),
            }
    return fa_dict


def _close_memmap(arr: Any) -> None:
    """Close an underlying numpy.memmap file descriptor if present (prevents Modal volume reload conflicts)."""
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        with contextlib.suppress(OSError):
            mm.close()


def _train_clinical_from_scratch(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Train 2-member Dual-Mode `AsyncWatchNet` 100% from scratch with Test Vault strictly sealed."""
    open_mmaps: List[Any] = []
    try:
        return _train_clinical_from_scratch_impl(
            cache_dir=cache_dir,
            out_weights_dir=out_weights_dir,
            out_artifacts_dir=out_artifacts_dir,
            device=device,
            _open_mmaps=open_mmaps,
            **kwargs,
        )
    finally:
        for arr in open_mmaps:
            _close_memmap(arr)


def _train_clinical_from_scratch_impl(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    rng_seeds: Sequence[int] = (401, 402),
    min_epochs: int = 12,
    max_epochs: int = 24,
    lr_patience: int = 3,
    stop_patience: int = 6,
    min_delta: float = 0.0004,
    batch_size: int = 0,
    compile_mode: str = "auto",
    mimic_pool_cap: int = 0,
    epoch_sample_budget: int = 0,
    mimic_dev_select_cap: int = 15000,
    mimic_eval_cal_cap: int = 0,
    ptbxl_domain_weight: float = 4.0,
    ber_hard_neg_weight: float = 4.5,
    peric_hard_neg_weight: float = 3.0,
    old_scar_hard_neg_weight: float = 2.0,
    conduction_hard_neg_weight: float = 1.75,
    conduction_pos_boost: float = 2.2,
    ste_ber_contrast_weight: float = 0.22,
    ste_scar_contrast_weight: float = 0.12,
    logit_l2_weight: float = 1.5e-4,
    slab_ab_drop_prob: float = 0.15,
    stem_stopband_weight: float = 0.02,
    resume: bool = True,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
    best_sqi_mode: bool = False,
    best_sqi_train_prob: float = 0.70,
    sqi_fallback_thr: float = 0.60,
    sqi_fallback_mean_thr_4l: float = 0.82,
    sqi_fallback_mean_thr_3l: float = 0.75,
    hpf_prob: float = 0.50,
    alpha_union_ste_3l: float = 0.015,
    alpha_union_isch_3l: float = 0.018,
    alpha_union_ste_4l: float = 0.015,
    alpha_union_isch_4l: float = 0.018,
    lead_gain_range: Tuple[float, float] = (0.88, 1.12),
    dry_wander_prob: float = 0.0,
    train_polarity_guard: bool = False,
    split_confounder_head: bool = False,
    version_str: Optional[str] = None,
    output_tag: str = "v4",
    *,
    _open_mmaps: List[Any],
) -> Dict[str, Any]:
    """Train 2-member Dual-Mode `AsyncWatchNet` 100% from scratch with Test Vault strictly sealed."""
    t0 = time.time()
    n_heads = 7 if split_confounder_head else 6
    active_head_names = HEAD_NAMES_7 if split_confounder_head else HEAD_NAMES
    active_head_loss_weights = HEAD_LOSS_WEIGHTS_7 if split_confounder_head else HEAD_LOSS_WEIGHTS
    split_guard: SplitGuard = PatientSplitGuard()
    os.makedirs(out_weights_dir, exist_ok=True)
    os.makedirs(out_artifacts_dir, exist_ok=True)
    if best_sqi_mode:
        from ..calibration.capture import BestSQIFallbackConfig, infer_best_sqi_fb_5s, select_best_sqi_windows_gpu

    runtime_cfg = detect_and_configure_runtime(device, requested_batch_size=batch_size, compile_mode=compile_mode)
    eff_bsz = int(runtime_cfg["effective_batch_size"])
    infer_bsz = int(runtime_cfg["infer_batch_size"])
    lr_batch_scale = float(runtime_cfg["lr_batch_scale"])
    eff_ema_decay = float(0.994 ** (float(eff_bsz) / 512.0))
    use_bf16 = bool(runtime_cfg["use_bf16"])

    mimic_dir = packed_mimic_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    nstdb = ensure_nstdb_250hz(cache_dir)
    nst_em_t = torch.from_numpy(np.ascontiguousarray(nstdb["em"], dtype=np.float32)).to(device)
    nst_ma_t = torch.from_numpy(np.ascontiguousarray(nstdb["ma"], dtype=np.float32)).to(device)
    nst_bw_t = torch.from_numpy(np.ascontiguousarray(nstdb["bw"], dtype=np.float32)).to(device)
    hpf_cutoffs = (0.30, 0.50, 0.67, 0.80) if best_sqi_mode else WATCH_HPF_CUTOFFS_HZ
    hpf_bank_4l = build_causal_iir_kernel_bank(SEG_LEN_4LEAD, hpf_cutoffs, FS, device)
    hpf_bank_3l = build_causal_iir_kernel_bank(SEG_LEN, hpf_cutoffs, FS, device)
    lpf_bank = [k.to(device) for k in build_aug_lpf_kernel_bank((25.0, 30.0, 35.0), num_taps=41)]
    frontend_lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)

    # 1. PTB-XL Folds 1-8 (TRAIN) & Fold 9 (3-way subsplit) — Fold 10 SEALED!
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    df_ptb_tr = df_ptb[df_ptb["strat_fold"] <= 8].copy().reset_index(drop=True)
    x5_ptb_tr = ensure_ptbxl_train_f1_f8_250hz(cache_dir, df_ptb)
    xl_ptb_tr = ensure_ptbxl_train_f1_f8_lat3_250hz(cache_dir, df_ptb)
    Y_ptb_tr, M_ptb_tr = build_ptbxl_6head_labels_clean(df_ptb_tr, split_confounder_head=split_confounder_head)

    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_f910_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    df_ptb_f910 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].copy()
    idx_f9 = np.where(ptb_f910["fold"] == 9)[0]
    df_ptb_f9 = df_ptb_f910.iloc[idx_f9].copy().reset_index(drop=True)
    x8_ptb_f9 = np.concatenate(
        [ptb_f910["X5"][idx_f9].astype(np.float32), ptb_f910_lat3[idx_f9].astype(np.float32)], axis=1
    )
    bip8_ptb_f9 = derive_bipolar_8lead_chest(x8_ptb_f9)
    x_ptb_f9_3l = slice_sequential_windows(bip8_ptb_f9[:, [0, 1, 3], :])
    x_ptb_f9_4l = slice_sequential_4lead_windows(bip8_ptb_f9[:, [0, 1, 3, 5], :])
    Y_ptb_f9, M_ptb_f9 = build_ptbxl_6head_labels_clean(df_ptb_f9, split_confounder_head=split_confounder_head)

    ptb_f9_sub = np.array([split_guard.assign_subsplit(int(pid), "ptbxl") for pid in df_ptb_f9["patient_id"].values])
    ptb_sel_m = ptb_f9_sub == "dev_select"
    ptb_cal_m = ptb_f9_sub == "conformal_cal"
    ptb_evl_m = ptb_f9_sub == "dev_eval"

    split_guard.assert_disjoint(
        {
            "train_f1_8": set(df_ptb_tr["patient_id"].astype(int).unique()),
            "f9_dev_select": set(df_ptb_f9.loc[ptb_sel_m, "patient_id"].astype(int).unique()),
            "f9_conformal_cal": set(df_ptb_f9.loc[ptb_cal_m, "patient_id"].astype(int).unique()),
            "f9_dev_eval": set(df_ptb_f9.loc[ptb_evl_m, "patient_id"].astype(int).unique()),
            "vault_f10_meta_only": set(df_ptb[df_ptb["strat_fold"] == 10]["patient_id"].astype(int).unique()),
        },
        dataset_name="PTB-XL (Cleaned 6-Head; Fold 10 Sealed)",
    )

    # 2. MIMIC Folds 0-7 (TRAIN) & Fold 8 (3-way subsplit) — Fold 9 SEALED!
    fold_plans, total_mimic_train, f8_parts, x5_f8, xl_f8 = _load_mimic_train_and_f8_parts(
        mimic_dir,
        split_guard,
        mimic_pool_cap=mimic_pool_cap,
        mimic_dev_select_cap=mimic_dev_select_cap,
        mimic_eval_cal_cap=mimic_eval_cal_cap,
        best_sqi_mode=best_sqi_mode,
        device=device,
        infer_bsz=infer_bsz,
        split_confounder_head=split_confounder_head,
    )
    _open_mmaps.extend([x5_f8, xl_f8])

    # 3. Single contiguous 8-lead bipolar fp16 training buffer (~24.6 GB -> fits directly in B200/H200/A100-80GB VRAM!)
    pool = _build_training_pool_tensors(
        x5_ptb_tr=x5_ptb_tr,
        xl_ptb_tr=xl_ptb_tr,
        Y_ptb_tr=Y_ptb_tr,
        M_ptb_tr=M_ptb_tr,
        ptbxl_domain_weight=ptbxl_domain_weight,
        fold_plans=fold_plans,
        total_mimic_train=total_mimic_train,
        mimic_dir=mimic_dir,
        best_sqi_mode=best_sqi_mode,
        device=device,
    )
    del x5_ptb_tr, xl_ptb_tr
    n_total_train = int(pool["n_total_train"])
    pool_gb = float(pool["pool_gb"])
    x_pool_t = pool["x_pool_t"]
    pool_on_gpu = bool(pool["pool_on_gpu"])
    best_starts_t = pool["best_starts_t"]
    Y_tr, M_tr, sw_tr = pool["Y_tr"], pool["M_tr"], pool["sw_tr"]
    ptb_pool_idx = pool["ptb_pool_idx"]
    mimic_pos_idx = pool["mimic_pos_idx"]
    mimic_h45_idx = pool["mimic_h45_idx"]
    mimic_other_neg_idx = pool["mimic_other_neg_idx"]

    Y_tr_t = torch.from_numpy(Y_tr).to(device)
    M_tr_t = torch.from_numpy(M_tr).to(device)
    sw_tr_t = torch.from_numpy(sw_tr).to(device)

    sample_preview_idx = _build_balanced_epoch_indices(
        ptb_pool_idx, mimic_pos_idx, mimic_h45_idx, mimic_other_neg_idx, epoch_sample_budget, np.random.default_rng(11)
    ).numpy()
    pos_weights_t = compute_head_pos_weights(Y_tr[sample_preview_idx], M_tr[sample_preview_idx], device)
    head_weights_t = torch.tensor(active_head_loss_weights, dtype=torch.float32, device=device)

    if best_sqi_mode:
        x_ptb_sel_3l, _ = select_best_sqi_windows_gpu(bip8_ptb_f9[ptb_sel_m][:, [0, 1, 3], :], SEG_LEN_4LEAD, device=device, batch_size=infer_bsz)
        x_ptb_sel_4l, _ = select_best_sqi_windows_gpu(bip8_ptb_f9[ptb_sel_m][:, [0, 1, 3, 5], :], SEG_LEN_4LEAD, device=device, batch_size=infer_bsz)
        x_sel_4l = np.concatenate([x_ptb_sel_4l, f8_parts["dev_select"]["x4"]], axis=0)
        x_sel_3l = np.concatenate([x_ptb_sel_3l, f8_parts["dev_select"]["x3"]], axis=0)
    else:
        x_sel_4l = np.concatenate([x_ptb_f9_4l[ptb_sel_m], f8_parts["dev_select"]["x4"]], axis=0)
        x_sel_3l = np.concatenate([x_ptb_f9_3l[ptb_sel_m], f8_parts["dev_select"]["x3"]], axis=0)
    Y_sel = np.concatenate([Y_ptb_f9[ptb_sel_m], f8_parts["dev_select"]["Y"]], axis=0)
    M_sel = np.concatenate([M_ptb_f9[ptb_sel_m], f8_parts["dev_select"]["M"]], axis=0)

    # 4. Train 2-Member Dual-Mode AsyncWatchNetClinical Ensemble
    tag_prefix = f"{output_tag}_" if output_tag else ""
    partial_dir = os.path.join(out_weights_dir, f".partial_{output_tag}" if output_tag else ".partial_clinical")
    os.makedirs(partial_dir, exist_ok=True)
    trained_sds: List[Dict[str, torch.Tensor]] = []
    trained_models: List[AsyncWatchNetClinical] = []
    seed_histories: List[Dict[str, Any]] = []
    pool_loc = f"on {device}" if pool_on_gpu else "pinned CPU"
    print(
        f"\n[train] AsyncWatchNet ({output_tag or 'clinical'}; {'Best-SQI Trained + ' if best_sqi_mode else ''}42 Hz FIR + RMS Slab-C + 150-D Biophysical+3D-VCG): "
        f"{len(rng_seeds)} members | GPU='{runtime_cfg['gpu_name']}' (batch_size={eff_bsz}, compile={runtime_cfg['use_torch_compile']}, max_epochs={max_epochs}) | "
        f"POOL={n_total_train:,} ({pool_gb:.2f} GB {pool_loc}) | Vault=SEALED",
        flush=True,
    )

    loss_kwargs = {
        "ber_hard_neg_weight": ber_hard_neg_weight,
        "peric_hard_neg_weight": peric_hard_neg_weight,
        "old_scar_hard_neg_weight": old_scar_hard_neg_weight,
        "conduction_hard_neg_weight": conduction_hard_neg_weight,
        "conduction_pos_boost": conduction_pos_boost,
        "ste_ber_contrast_weight": ste_ber_contrast_weight,
        "ste_scar_contrast_weight": ste_scar_contrast_weight,
        "logit_l2_weight": logit_l2_weight,
    }
    for s_idx, seed in enumerate(rng_seeds):
        member_num = s_idx + 1
        resume_file = os.path.join(partial_dir, f"{tag_prefix}member{member_num}_seed{seed}_n{n_total_train}.pt")
        best_sd, best_m, hist = _train_single_clinical_member(
            member_num=member_num,
            n_members=len(rng_seeds),
            seed=seed,
            resume_file=resume_file,
            resume=resume,
            output_tag=output_tag,
            device=device,
            runtime_cfg=runtime_cfg,
            eff_bsz=eff_bsz,
            infer_bsz=infer_bsz,
            lr_batch_scale=lr_batch_scale,
            eff_ema_decay=eff_ema_decay,
            use_bf16=use_bf16,
            min_epochs=min_epochs,
            max_epochs=max_epochs,
            lr_patience=lr_patience,
            stop_patience=stop_patience,
            min_delta=min_delta,
            slab_ab_drop_prob=slab_ab_drop_prob,
            x_pool_t=x_pool_t,
            pool_on_gpu=pool_on_gpu,
            best_starts_t=best_starts_t,
            Y_tr_t=Y_tr_t,
            M_tr_t=M_tr_t,
            sw_tr_t=sw_tr_t,
            ptb_pool_idx=ptb_pool_idx,
            mimic_pos_idx=mimic_pos_idx,
            mimic_h45_idx=mimic_h45_idx,
            mimic_other_neg_idx=mimic_other_neg_idx,
            epoch_sample_budget=epoch_sample_budget,
            pos_weights_t=pos_weights_t,
            head_weights_t=head_weights_t,
            nst_em_t=nst_em_t,
            nst_ma_t=nst_ma_t,
            nst_bw_t=nst_bw_t,
            hpf_bank_3l=hpf_bank_3l,
            hpf_bank_4l=hpf_bank_4l,
            lpf_bank=lpf_bank,
            frontend_lpf_kern=frontend_lpf_kern,
            x_sel_4l=x_sel_4l,
            x_sel_3l=x_sel_3l,
            Y_sel=Y_sel,
            M_sel=M_sel,
            hpf_prob=hpf_prob,
            best_sqi_train_prob=best_sqi_train_prob,
            lead_gain_range=lead_gain_range,
            dry_wander_prob=dry_wander_prob,
            loss_kwargs=loss_kwargs,
            stem_stopband_weight=stem_stopband_weight,
            n_heads=n_heads,
            on_checkpoint_saved=on_checkpoint_saved,
        )
        seed_histories.append(hist)
        trained_sds.append(best_sd)
        trained_models.append(best_m)

    b3_pg_tr: Optional[np.ndarray] = None
    sq3_pg_tr: Optional[np.ndarray] = None
    if train_polarity_guard:
        b3_pg_tr, sq3_pg_tr = _extract_polarity_guard_train_beats(x_pool_t, n_total_train, frontend_lpf_kern, device)

    del x_pool_t, Y_tr_t, M_tr_t, sw_tr_t
    if best_starts_t is not None:
        del best_starts_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _stream_best_sqi_split(
        ptb_mask: np.ndarray,
        f8_rows: np.ndarray,
        snr_db: Optional[float] = None,
        rng_loc: Optional[np.random.Generator] = None,
        apply_causal_hpf_05: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_p, n_f = int(ptb_mask.sum()), len(f8_rows)
        n_all = n_p + n_f
        l3_a = np.empty((n_all, n_heads), dtype=np.float32)
        s3_a = np.empty((n_all, 4), dtype=np.float32)
        l4_a = np.empty((n_all, n_heads), dtype=np.float32)
        s4_a = np.empty((n_all, 4), dtype=np.float32)
        b_hp_s, a_hp_s = butter(2, 0.5 / (0.5 * FS), btype="high")

        def _proc(bip8_c: np.ndarray, o_st: int, o_ed: int) -> None:
            x3_10 = bip8_c[:, [0, 1, 3], :]
            x4_10 = bip8_c[:, [0, 1, 3, 5], :]
            if snr_db is not None and rng_loc is not None:
                x3_10 = mix_nstdb_noise(x3_10, snr_db, rng_loc, nstdb)
                x4_10 = mix_nstdb_noise(x4_10, snr_db, rng_loc, nstdb)
            if apply_causal_hpf_05:
                x3_10 = lfilter(b_hp_s, a_hp_s, x3_10, axis=-1).astype(np.float32)
                x4_10 = lfilter(b_hp_s, a_hp_s, x4_10, axis=-1).astype(np.float32)
            fb_cfg = BestSQIFallbackConfig(
                sqi_min_thr=sqi_fallback_thr,
                sqi_mean_thr_4l=sqi_fallback_mean_thr_4l,
                sqi_mean_thr_3l=sqi_fallback_mean_thr_3l,
            )
            lg3_c, sq3_c, _ = infer_best_sqi_fb_5s(trained_models, x3_10, device=device, config=fb_cfg, batch_size=infer_bsz)
            lg4_c, sq4_c, _ = infer_best_sqi_fb_5s(trained_models, x4_10, device=device, config=fb_cfg, batch_size=infer_bsz)
            l3_a[o_st:o_ed], s3_a[o_st:o_ed] = lg3_c, sq3_c
            l4_a[o_st:o_ed], s4_a[o_st:o_ed] = lg4_c, sq4_c

        if n_p > 0:
            _proc(bip8_ptb_f9[ptb_mask], 0, n_p)
        for st_i in range(0, n_f, 4096):
            ed_i = min(st_i + 4096, n_f)
            r_sl = f8_rows[st_i:ed_i]
            x8_b = np.concatenate([np.asarray(x5_f8[r_sl], dtype=np.float32), np.asarray(xl_f8[r_sl], dtype=np.float32)], axis=1)
            _proc(derive_bipolar_8lead_chest(x8_b), n_p + st_i, n_p + ed_i)
        return l3_a, s3_a, l4_a, s4_a

    # 5. Fit Safety-Constrained 6-Head Combiners + Tail-Focused Conditional BER Veto + Regime-A Routing on `DEV-SELECT`
    if best_sqi_mode:
        lg_sel_3l, _, lg_sel_4l, _ = _stream_best_sqi_split(ptb_sel_m, f8_parts["dev_select"]["raw_rows"])
    else:
        lg_sel_4l, _ = infer_ensemble_logits_and_sqi(trained_models, x_sel_4l, device=device, batch_size=infer_bsz)
        lg_sel_3l, _ = infer_ensemble_logits_and_sqi(trained_models, x_sel_3l, device=device, batch_size=infer_bsz)
    combiner_4l = fit_multihead_logit_combiner_on_dev_select(lg_sel_4l, Y_sel, M_sel)
    combiner_3l = fit_multihead_logit_combiner_on_dev_select(lg_sel_3l, Y_sel, M_sel)
    stage2_diff_4l = fit_stage2_ber_veto_on_dev_select(lg_sel_4l, Y_sel, M_sel)
    stage2_diff_3l = fit_stage2_ber_veto_on_dev_select(lg_sel_3l, Y_sel, M_sel)
    p_sel_3l_comb = apply_logit_combiner(lg_sel_3l, combiner_3l)
    routing_policy_a = fit_routing_policy_on_dev_select(p_sel_3l_comb, Y_sel, M_sel)

    # 6. Post-Selection-Valid Regime-A Calibration on Untouched `CONFORMAL-CAL`
    Y_cal = np.concatenate([Y_ptb_f9[ptb_cal_m], f8_parts["conformal_cal"]["Y"]], axis=0)
    M_cal = np.concatenate([M_ptb_f9[ptb_cal_m], f8_parts["conformal_cal"]["M"]], axis=0)
    print(
        f"[conformal] Calibrating 3L (alpha_ste={alpha_union_ste_3l}), Always-4L & Routed-4L "
        f"(alpha_ste={alpha_union_ste_4l}) on CONFORMAL-CAL (n={len(Y_cal):,})...",
        flush=True,
    )
    conformal_3l, conformal_4l_always, conformal_4l_routed = _calibrate_clinical_conformal_arms(
        best_sqi_mode=best_sqi_mode,
        trained_models=trained_models,
        stream_best_sqi_fn=_stream_best_sqi_split,
        ptb_cal_m=ptb_cal_m,
        f8_cal_part=f8_parts["conformal_cal"],
        x_ptb_f9_3l=x_ptb_f9_3l,
        x_ptb_f9_4l=x_ptb_f9_4l,
        Y_cal=Y_cal,
        M_cal=M_cal,
        nstdb=nstdb,
        device=device,
        infer_bsz=infer_bsz,
        combiner_3l=combiner_3l,
        combiner_4l=combiner_4l,
        stage2_diff_3l=stage2_diff_3l,
        stage2_diff_4l=stage2_diff_4l,
        routing_policy_a=routing_policy_a,
        alpha_union_ste_3l=alpha_union_ste_3l,
        alpha_union_isch_3l=alpha_union_isch_3l,
        alpha_union_ste_4l=alpha_union_ste_4l,
        alpha_union_isch_4l=alpha_union_isch_4l,
    )

    slab_energy = audit_slab_energy(trained_models, f8_parts["dev_eval"]["x4"], device=device, max_n=512)

    # 7. Save Checkpoint
    ckpt_name = f"asyncwatchnet_{tag_prefix}clinical.pt"
    ckpt_path = os.path.join(out_weights_dir, ckpt_name)
    resolved_version = version_str or ("4.1.0-best-sqi-trained" if best_sqi_mode else "4.0.0-hospital-invariant-3dvcg")
    ckpt_payload = {
        "architecture": "AsyncWatchNetClinical",
        "version": resolved_version,
        "capture_mode": "best_sqi_2.5s_fb_5s" if best_sqi_mode else "fixed_2.5s",
        "dry_wander_prob": float(dry_wander_prob),
        "lead_gain_range": [float(lead_gain_range[0]), float(lead_gain_range[1])],
        "sqi_fallback_thr": float(sqi_fallback_thr),
        "sqi_fallback_mean_thr_4l": float(sqi_fallback_mean_thr_4l),
        "sqi_fallback_mean_thr_3l": float(sqi_fallback_mean_thr_3l),
        "beat_len": BEAT_LEN,
        "beat_anchor": BEAT_ANCHOR,
        "phys_dim": TOTAL_PHYS_DIM,
        "trunk_lpf_cutoff_hz": TRUNK_LPF_CUTOFF_HZ,
        "stem_short_bn_eps": float(trained_models[0].stem_short_bn_eps) if trained_models else 3e-3,
        "deep_se_floor": float(trained_models[0].deep_se_floor) if trained_models else 0.25,
        "stem_stopband_weight": float(stem_stopband_weight),
        "head_names": list(active_head_names),
        "runtime_cfg": runtime_cfg,
        "state_dicts": trained_sds,
        "seed_histories": seed_histories,
        "slab_energy_audit": slab_energy,
        "logit_combiner_4lead": combiner_4l,
        "logit_combiner_3lead": combiner_3l,
        "stage2_diff_4lead": stage2_diff_4l,
        "stage2_diff_3lead": stage2_diff_3l,
        "routing_policy_regime_a": routing_policy_a,
        "conformal_2d_3lead": conformal_3l,
        "conformal_2d_4lead_always": conformal_4l_always,
        "conformal_2d_4lead_routed": conformal_4l_routed,
    }
    tmp_ck = f"{ckpt_path}.tmp.{os.getpid()}"
    torch.save(ckpt_payload, tmp_ck)
    os.replace(tmp_ck, ckpt_path)
    with open(ckpt_path, "rb") as f:
        v4_sha256 = hashlib.sha256(f.read()).hexdigest()
    if on_checkpoint_saved is not None:
        on_checkpoint_saved()

    # 7b. Optional Completely Decoupled Standalone LeadPolarityGuardNet (Zero coupling to AsyncWatchNetClinical!)
    polarity_guard_summary: Optional[Dict[str, Any]] = None
    if train_polarity_guard and b3_pg_tr is not None and sq3_pg_tr is not None:
        polarity_guard_summary = _train_and_save_polarity_guard(
            b3_pg_tr=b3_pg_tr,
            sq3_pg_tr=sq3_pg_tr,
            x_ptb_f9_4l=x_ptb_f9_4l,
            ptb_cal_m=ptb_cal_m,
            ptb_evl_m=ptb_evl_m,
            f8_parts=f8_parts,
            df_ptb_f9=df_ptb_f9,
            out_weights_dir=out_weights_dir,
            output_tag=output_tag,
            device=device,
            infer_bsz=infer_bsz,
            on_checkpoint_saved=on_checkpoint_saved,
        )

    # 8. Untouched `DEV-EVAL` Evaluation (PTB-XL F9 + MIMIC F8, Test Vault SEALED)
    Y_ptb_ev, M_ptb_ev = Y_ptb_f9[ptb_evl_m], M_ptb_f9[ptb_evl_m]
    df_ptb_ev = df_ptb_f9.loc[ptb_evl_m].reset_index(drop=True)
    ev_m = f8_parts["dev_eval"]
    Y_m_ev = ev_m["Y"]

    if best_sqi_mode:
        n_ptb_ev = int(ptb_evl_m.sum())
        lg_ev3_all, sq_ev3_all, lg_ev4_all, sq_ev4_all = _stream_best_sqi_split(ptb_evl_m, ev_m["raw_rows"])
        lg_ptb3, sq_ptb3, lg_ptb4, sq_ptb4 = lg_ev3_all[:n_ptb_ev], sq_ev3_all[:n_ptb_ev], lg_ev4_all[:n_ptb_ev], sq_ev4_all[:n_ptb_ev]
        lg_m3, sq_m3, lg_m4, sq_m4 = lg_ev3_all[n_ptb_ev:], sq_ev3_all[n_ptb_ev:], lg_ev4_all[n_ptb_ev:], sq_ev4_all[n_ptb_ev:]
        lg_m3_hp, sq_m3_hp, lg_m4_hp, sq_m4_hp = _stream_best_sqi_split(
            np.zeros(len(df_ptb_f9), dtype=bool), ev_m["raw_rows"], apply_causal_hpf_05=True
        )
    else:
        x_ptb_ev3, x_ptb_ev4 = x_ptb_f9_3l[ptb_evl_m], x_ptb_f9_4l[ptb_evl_m]
        lg_ptb3, sq_ptb3 = infer_ensemble_logits_and_sqi(trained_models, x_ptb_ev3, device=device, batch_size=infer_bsz)
        lg_ptb4, sq_ptb4 = infer_ensemble_logits_and_sqi(trained_models, x_ptb_ev4, device=device, batch_size=infer_bsz)
        x_m_ev3, x_m_ev4 = ev_m["x3"], ev_m["x4"]
        lg_m3, sq_m3 = infer_ensemble_logits_and_sqi(trained_models, x_m_ev3, device=device, batch_size=infer_bsz)
        lg_m4, sq_m4 = infer_ensemble_logits_and_sqi(trained_models, x_m_ev4, device=device, batch_size=infer_bsz)
        b_hp, a_hp = butter(2, 0.5 / (0.5 * FS), btype="high")
        x_m_ev3_hp = lfilter(b_hp, a_hp, x_m_ev3, axis=-1).astype(np.float32)
        x_m_ev4_hp = lfilter(b_hp, a_hp, x_m_ev4, axis=-1).astype(np.float32)
        lg_m3_hp, sq_m3_hp = infer_ensemble_logits_and_sqi(trained_models, x_m_ev3_hp, device=device, batch_size=infer_bsz)
        lg_m4_hp, sq_m4_hp = infer_ensemble_logits_and_sqi(trained_models, x_m_ev4_hp, device=device, batch_size=infer_bsz)

    p_ptb3 = apply_logit_combiner(lg_ptb3, combiner_3l)
    p_ptb4 = apply_logit_combiner(lg_ptb4, combiner_4l)
    p_m3 = apply_logit_combiner(lg_m3, combiner_3l)
    p_m4 = apply_logit_combiner(lg_m4, combiner_4l)
    pd_m3 = compute_stage2_differential_probs(lg_m3, stage2_diff_3l)
    pd_m4 = compute_stage2_differential_probs(lg_m4, stage2_diff_4l)
    p_m3_hp = apply_logit_combiner(lg_m3_hp, combiner_3l)
    p_m4_hp = apply_logit_combiner(lg_m4_hp, combiner_4l)

    ptb_ctrl = (Y_ptb_ev[:, 0] == 0) & (Y_ptb_ev[:, 1] == 0) & (Y_ptb_ev[:, 2] == 0) & (M_ptb_ev[:, 1] == 1)
    ptb_ac = df_ptb_ev["is_acute"].values == 1
    ptb_mi = df_ptb_ev["is_mi"].values == 1
    ptb_isc = (~ptb_mi) & (Y_ptb_ev[:, 1] == 1)
    ptb_old = ptb_mi & (~ptb_ac) & (Y_ptb_ev[:, 1] == 0) & (M_ptb_ev[:, 2] == 1)

    ev_aux = ev_m["aux"]
    m_ctrl = ev_aux["is_control"]
    m_ac = ev_aux["is_definite_acute_mi"]
    m_ste = Y_m_ev[:, 0] == 1.0
    m_nste = (Y_m_ev[:, 1] == 1) & (Y_m_ev[:, 0] == 0) & (Y_m_ev[:, 2] == 0)
    m_old = (Y_m_ev[:, 2] == 1) & (Y_m_ev[:, 1] == 0) & (Y_m_ev[:, 0] == 0)
    m_ber = (Y_m_ev[:, 4] == 1.0) & m_ctrl
    m_peric = (Y_m_ev[:, 5] == 1.0) & m_ctrl
    m_norm = ev_aux["is_pure_normal"]
    m_mimic = (Y_m_ev[:, 3] == 1.0) & m_ctrl

    deveval_rows = [
        _eval_deveval_row("PTB-XL: Acute / Subacute MI (Unified)", ptb_ac, ptb_ctrl, p_ptb3, sq_ptb3[:, :3], conformal_3l, p_ptb4, sq_ptb4, conformal_4l_always, "unified"),
        _eval_deveval_row("PTB-XL: Acute / Subacute MI (Head 0 STE)", ptb_ac, ptb_ctrl, p_ptb3, sq_ptb3[:, :3], conformal_3l, p_ptb4, sq_ptb4, conformal_4l_always, "head0"),
        _eval_deveval_row("PTB-XL: Non-MI Ischemia (ISC*)", ptb_isc, ptb_ctrl, p_ptb3, sq_ptb3[:, :3], conformal_3l, p_ptb4, sq_ptb4, conformal_4l_always, "head1"),
        _eval_deveval_row("PTB-XL: Acute MI vs Isolated Old Scar", ptb_ac, ptb_old, p_ptb3, sq_ptb3[:, :3], conformal_3l, p_ptb4, sq_ptb4, conformal_4l_always, "head0"),
        _eval_deveval_row("MIMIC F8: Acute MI / STEMI (Unified)", m_ac, m_ctrl, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "unified"),
        _eval_deveval_row("MIMIC F8: Acute MI / STEMI (Head 0 STE)", m_ac, m_ctrl, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head0"),
        _eval_deveval_row("MIMIC F8: Acute MI / STEMI (0.5 Hz Causal HPF)", m_ac, m_ctrl, p_m3_hp, sq_m3_hp[:, :3], conformal_3l, p_m4_hp, sq_m4_hp, conformal_4l_always, "head0"),
        _eval_deveval_row("MIMIC F8: STE vs Benign Early Repol (Raw H0)", m_ste, m_ber, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head0"),
        _eval_deveval_row("MIMIC F8: Acute Pericarditis Detection (Head 5)", m_peric, m_ctrl & (~m_peric), p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head5"),
        _eval_deveval_row("MIMIC F8: Active Non-STE Ischemia (Head 1)", m_nste, m_ctrl, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head1"),
        _eval_deveval_row("MIMIC F8: Isolated Old Prior Scar (Head 2)", m_old, m_ctrl, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head2"),
        _eval_deveval_row("MIMIC F8: Acute MI vs Isolated Old Scar", m_ac, m_old, p_m3, sq_m3[:, :3], conformal_3l, p_m4, sq_m4, conformal_4l_always, "head0"),
    ]

    # Stage-2 Conditional BER Veto metrics on untouched DEV-EVAL
    kb = m_ste | m_ber
    s2_ber_auc_3l = round(float(calc_auroc(m_ste[kb].astype(np.int64), pd_m3[kb])), 4) if int(m_ste.sum()) > 0 and int(m_ber.sum()) > 0 else float("nan")
    s2_ber_auc_4l = round(float(calc_auroc(m_ste[kb].astype(np.int64), pd_m4[kb])), 4) if int(m_ste.sum()) > 0 and int(m_ber.sum()) > 0 else float("nan")

    tri_m3 = apply_clinical_triage(p_m3, sq_m3[:, :3], conformal_3l, has_lead4=None, p_ste_diff=pd_m3)
    tri_m4 = apply_clinical_triage(p_m4, sq_m4, conformal_4l_always, has_lead4=np.ones(len(Y_m_ev), dtype=bool), p_ste_diff=pd_m4)
    fa_groups: List[Tuple[str, np.ndarray]] = [
        ("Pure Normal", m_norm),
        ("Benign Early Repol", m_ber),
        ("Acute Pericarditis", m_peric),
        ("Isolated Old Scar", m_old),
    ]
    if n_heads >= 7:
        m_lvh = (Y_m_ev[:, 6] == 1.0) & m_ctrl
        fa_groups.append(("BBB/Paced (CD)", m_mimic))
        fa_groups.append(("Isolated LVH", m_lvh & (~m_mimic)))
    else:
        fa_groups.append(("BBB/LVH/Paced", m_mimic))
    fa_dict = _summarize_deveval_false_alarms(tri_m3, tri_m4, tuple(fa_groups))

    svg_name = f"asyncwatchnet_{tag_prefix}3L_vs_4L_deveval.svg"
    json_name = f"asyncwatchnet_{tag_prefix}deveval_report.json"
    fa_svg = {
        k: {"v3_3L_fa_pct": v["v4_3L_fa_pct"], "v3_4L_fa_pct": v["v4_4L_fa_pct"]}
        for k, v in fa_dict.items()
    }
    _render_deveval_svg(os.path.join(out_artifacts_dir, svg_name), deveval_rows, fa_svg)

    report = {
        "suite": "AsyncWatchNet-v4 (42 Hz FIR + RMS Slab-C + 150-D Biophysical+3D-VCG + Multi-Vendor DomainRand)",
        "checkpoint_filename": ckpt_name,
        "checkpoint_sha256": v4_sha256,
        "runtime_cfg": runtime_cfg,
        "n_train_pool": int(n_total_train),
        "n_cal_strips": len(Y_cal),
        "seed_histories": seed_histories,
        "slab_energy_audit": slab_energy,
        "stage2_ste_vs_ber_deveval": {"3L": s2_ber_auc_3l, "4L": s2_ber_auc_4l},
        "logit_combiner_4lead": combiner_4l,
        "logit_combiner_3lead": combiner_3l,
        "stage2_diff_4lead": stage2_diff_4l,
        "stage2_diff_3lead": stage2_diff_3l,
        "routing_policy_regime_a": routing_policy_a,
        "conformal_2d_3lead": conformal_3l,
        "conformal_2d_4lead_always": conformal_4l_always,
        "conformal_2d_4lead_routed": conformal_4l_routed,
        "dev_eval_3L_vs_4L_ablation": deveval_rows,
        "dev_eval_false_alarms": fa_dict,
        "polarity_guard": polarity_guard_summary,
        "mimic_labeler": "mimic_parser_deterministic_v1_3723_verified",
        "test_vault_status": "SEALED (PTB-XL Fold 10, US Georgia G12EC, MIMIC Fold 9, Chapman 45k untouched)",
        "svg_artifact": svg_name,
        "json_artifact": json_name,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    json_path = os.path.join(out_artifacts_dir, json_name)
    tmp_j = f"{json_path}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_j, json_path)
    return report


def print_training_report_summary(rep: Dict[str, Any]) -> None:
    """Print crisp `AsyncWatchNet-v4` DEV-EVAL + Slab Energy summary."""
    rt = rep.get("runtime_cfg", {})
    print(
        f"\n=== AsyncWatchNet-v4 (42 Hz FIR + RMS Slab-C + 150-D Biophysical+3D-VCG) "
        f"[POOL={rep.get('n_train_pool', 0):,} | CAL={rep.get('n_cal_strips', 0):,}] ==="
    )
    print(f"  Checkpoint SHA-256 : {str(rep.get('checkpoint_sha256', ''))[:16]}... ({rep.get('checkpoint_filename', '')})")
    print(
        f"  Runtime Hardware   : {rt.get('gpu_name', 'CPU')} | batch_size={rt.get('effective_batch_size', 0)} | "
        f"torch.compile={rt.get('torch_compile_active', False)}"
    )
    for sh in rep.get("seed_histories", []):
        print(
            f"  Member (rng_seed={sh['rng_seed']}): stopped_ep={sh['stopped_epoch']}, "
            f"best_ep={sh['best_epoch']}, best_dev_select_dual={sh['best_dev_select_dual_score']:.4f}"
        )
    se = rep.get("slab_energy_audit", {})
    if se:
        print("\n--- Slab Activation & Head-0 / Head-4 Energy Audit (Verifies Slab C Un-Starved!) ---")
        for k, v in se.items():
            print(f"  {k:22s}: fused={v['fused_pct']:5.1f}% | H0_proj={v['h0_proj_pct']:5.1f}% | H4_proj={v['h4_proj_pct']:5.1f}%")
    s2b = rep.get("stage2_ste_vs_ber_deveval", {})
    if s2b:
        print(f"\n  Stage-2 Conditional BER Veto AUROC (DEV-EVAL): 3L={s2b.get('3L', float('nan')):.4f} -> 4L={s2b.get('4L', float('nan')):.4f}")
    print("\n--- Untouched `DEV-EVAL` (`v4 3-Lead` vs `v4 4-Lead +CR4`, Vault SEALED) ---")
    for r in rep.get("dev_eval_3L_vs_4L_ablation", []):
        print(
            f"  {r['Phenotype']:46s} (n={r['n_pos']:5,d}) | "
            f"AUROC: {r['v3_3L_AUROC']:.4f} -> {r['v3_4L_AUROC']:.4f} ({r['Delta_4L_vs_3L']:+.4f}) | "
            f"Cov: {r['v3_3L_Coverage%']:4.1f}% -> {r['v3_4L_Coverage%']:4.1f}% | "
            f"Alert: {r['v3_3L_Alert%']:4.1f}% -> {r['v3_4L_Alert%']:4.1f}%"
        )
    print("\n--- False Acute Alert & Safe-Clearance Audit (Untouched `DEV-EVAL`) ---")
    for k, v in rep.get("dev_eval_false_alarms", {}).items():
        print(
            f"  {k:24s} (n={v['n']:5,d}) | Alert(T+): 3L={v['v4_3L_fa_pct']:5.2f}% -> 4L={v['v4_4L_fa_pct']:5.2f}% | "
            f"Safe(T-, 4L)={v['v4_4L_safe_pct']:5.2f}%"
        )
    pg = rep.get("polarity_guard")
    if pg and pg.get("deveval_metrics"):
        dm = pg["deveval_metrics"]
        print("\n--- Decoupled Standalone LeadPolarityGuardNet (0 Coupling to AsyncWatchNet-v4) ---")
        print(
            f"  Lead-I Inversion : AUROC={dm['lead_i_inversion_auroc']:.4f} | Sens={dm['lead_i_inversion_sens_pct']:.1f}% | "
            f"FP={dm['lead_i_false_warn_pct']:.2f}% | Acute STEMI False-Warn={dm['acute_stemi_false_warn_pct']:.2f}%"
        )
        print(
            f"  Chest Anomaly    : HandSwap AUROC={dm['chest_hand_swap_auroc']:.4f} (Sens={dm['chest_hand_swap_sens_pct']:.1f}%) | "
            f"ChestInv AUROC={dm['chest_inversion_auroc']:.4f} (Sens={dm['chest_inversion_sens_pct']:.1f}%) | FP={dm['chest_false_warn_pct']:.2f}%"
        )
    print(f"\n  [LOCKED TEST VAULT] {rep.get('test_vault_status', 'SEALED')}")






def train_clinical_model(
    cache_dir: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    device: torch.device,
    packed_mimic_dir: Optional[str] = None,
    rng_seeds: Sequence[int] = (431, 432),
    min_epochs: int = 14,
    max_epochs: int = 28,
    lr_patience: int = 3,
    stop_patience: int = 6,
    batch_size: int = 0,
    compile_mode: str = "auto",
    mimic_pool_cap: int = 0,
    epoch_sample_budget: int = 0,
    ptbxl_domain_weight: float = 4.0,
    ber_hard_neg_weight: float = 4.5,
    peric_hard_neg_weight: float = 3.5,
    conduction_pos_boost: float = 2.2,
    logit_l2_weight: float = 1.5e-4,
    slab_ab_drop_prob: float = 0.15,
    best_sqi_train_prob: float = 0.70,
    hpf_prob: float = 0.60,
    dry_wander_prob: float = 0.70,
    lead_gain_range: Tuple[float, float] = (0.72, 1.42),
    train_polarity_guard: bool = True,
    split_confounder_head: bool = False,
    resume: bool = True,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Train `AsyncWatchNet` 100% FROM SCRATCH on the exhaustively verified deterministic MIMIC-IV-ECG parser.

    Uses zero warm-start (`42 Hz` linear-phase FIR, RMS `Slab C`, rolling `2.5s -> 5.0s` Best-SQI capture,
    multi-cutoff causal watch IIRs + post-HPF two-band dry-electrode wander + lead gain jitter,
    standalone decoupled `LeadPolarityGuardNet`).
    """
    return _train_clinical_from_scratch(
        cache_dir=cache_dir,
        out_weights_dir=out_weights_dir,
        out_artifacts_dir=out_artifacts_dir,
        device=device,
        packed_mimic_dir=packed_mimic_dir,
        rng_seeds=rng_seeds,
        min_epochs=min_epochs,
        max_epochs=max_epochs,
        lr_patience=lr_patience,
        stop_patience=stop_patience,
        batch_size=batch_size,
        compile_mode=compile_mode,
        mimic_pool_cap=mimic_pool_cap,
        epoch_sample_budget=epoch_sample_budget,
        ptbxl_domain_weight=ptbxl_domain_weight,
        ber_hard_neg_weight=ber_hard_neg_weight,
        peric_hard_neg_weight=peric_hard_neg_weight,
        conduction_pos_boost=conduction_pos_boost,
        logit_l2_weight=logit_l2_weight,
        slab_ab_drop_prob=slab_ab_drop_prob,
        resume=resume,
        on_checkpoint_saved=on_checkpoint_saved,
        best_sqi_mode=True,
        best_sqi_train_prob=best_sqi_train_prob,
        sqi_fallback_thr=DEFAULT_SQI_FALLBACK_THR,
        sqi_fallback_mean_thr_4l=DEFAULT_SQI_MEAN_THR_4L,
        sqi_fallback_mean_thr_3l=DEFAULT_SQI_MEAN_THR_3L,
        hpf_prob=hpf_prob,
        alpha_union_ste_3l=DEFAULT_ALPHA_UNION_STE_3L,
        alpha_union_isch_3l=DEFAULT_ALPHA_UNION_ISCH_3L,
        alpha_union_ste_4l=DEFAULT_ALPHA_UNION_STE_4L,
        alpha_union_isch_4l=DEFAULT_ALPHA_UNION_ISCH_4L,
        lead_gain_range=lead_gain_range,
        dry_wander_prob=dry_wander_prob,
        train_polarity_guard=train_polarity_guard,
        split_confounder_head=split_confounder_head,
        version_str="4.5.0-deterministic-mimic-clean-7head" if split_confounder_head else "4.5.0-deterministic-mimic-clean",
        output_tag="",
    )


class TrainCommand(Command):
    name = "train"
    help = "Train the 2-model AsyncWatchNet ensemble and LeadPolarityGuardNet from scratch, then calibrate triage thresholds on held-out calibration folds."
    stage = CommandStage.TRAINING
    tier = CommandTier.BASIC
    make_target = "train"
    default_gpu = "A100"
    memory_gb = 64
    timeout_s = 14400
    expected_outputs = (
        ("{out_weights_dir_vol}/asyncwatchnet_clinical.pt", "{out_weights_dir}/asyncwatchnet_clinical.pt"),
        ("artifacts/asyncwatchnet_deveval_report.json", "{out_dir}/asyncwatchnet_deveval_report.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="modal", gpu_hint="B200 on modal, A100 on gcp")
        parser.add_argument("--out-weights-dir", default="weights", help="Output directory for trained checkpoints.")
        parser.add_argument("--min-epochs", type=int, default=14, help="Minimum epochs before early stop (default: 14).")
        parser.add_argument("--max-epochs", type=int, default=28, help="Maximum epochs per member (default: 28).")
        parser.add_argument("--batch-size", type=int, default=0, help="Mini-batch size (0 = auto: 1024 on B200/H200).")
        parser.add_argument("--compile-mode", default="auto", help="torch.compile policy: auto, always, or eager.")
        parser.add_argument("--mimic-pool-cap", type=int, default=0, help="MIMIC Folds 0-7 cap (0 = all clean strips).")
        parser.add_argument("--epoch-budget", type=int, default=0, help="Per-epoch sample budget (0 = full pool).")
        parser.add_argument("--ptbxl-weight", type=float, default=4.0, help="Cardiologist PTB-XL sample weight.")
        parser.add_argument("--ber-hard-neg-weight", type=float, default=4.5, help="Head-4 BER hard-negative weight.")
        parser.add_argument("--peric-hard-neg-weight", type=float, default=3.5, help="Head-5 Pericarditis hard-negative weight.")
        parser.add_argument("--conduction-pos-boost", type=float, default=2.2, help="STE + RBBB/LBBB positive weight boost.")
        parser.add_argument("--logit-l2-weight", type=float, default=1.5e-4, help="Logit confidence regularization weight.")
        parser.add_argument("--slab-ab-drop-prob", type=float, default=0.15, help="Slab A+B modality dropout probability.")
        parser.add_argument("--best-sqi-train-prob", type=float, default=0.70, help="Best-SQI anchor crop probability.")
        parser.add_argument("--hpf-prob", type=float, default=0.60, help="Causal smartwatch HPF augmentation probability.")
        parser.add_argument("--dry-wander-prob", type=float, default=0.70, help="Dry-electrode contact wander probability.")
        parser.add_argument("--lead-gain-lo", type=float, default=0.72, help="Per-lead gain jitter lower bound.")
        parser.add_argument("--lead-gain-hi", type=float, default=1.42, help="Per-lead gain jitter upper bound.")
        parser.add_argument("--skip-polarity-guard", action="store_true", help="Skip training LeadPolarityGuardNet.")
        parser.add_argument(
            "--split-confounder-head",
            action="store_true",
            help="Split Head 3 into separate conduction_block (Head 3) and lvh_hypertrophy (Head 6) heads (7-head mode).",
        )
        parser.add_argument("--no-resume", action="store_true", help="Ignore partial checkpoints and train from epoch 1.")

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ...adapters.providers import run_clinical_train_on_modal
        from ..runtime import resolve_device

        shared_kwargs = {
            "out_weights_dir": args.out_weights_dir,
            "out_artifacts_dir": args.out_dir,
            "min_epochs": args.min_epochs,
            "max_epochs": args.max_epochs,
            "batch_size": args.batch_size,
            "compile_mode": args.compile_mode,
            "mimic_pool_cap": args.mimic_pool_cap,
            "epoch_sample_budget": args.epoch_budget,
            "ptbxl_domain_weight": args.ptbxl_weight,
            "ber_hard_neg_weight": args.ber_hard_neg_weight,
            "peric_hard_neg_weight": args.peric_hard_neg_weight,
            "conduction_pos_boost": args.conduction_pos_boost,
            "logit_l2_weight": args.logit_l2_weight,
            "slab_ab_drop_prob": args.slab_ab_drop_prob,
            "best_sqi_train_prob": args.best_sqi_train_prob,
            "hpf_prob": args.hpf_prob,
            "dry_wander_prob": args.dry_wander_prob,
            "train_polarity_guard": not args.skip_polarity_guard,
            "split_confounder_head": bool(args.split_confounder_head),
            "resume": not args.no_resume,
        }
        if use_modal:
            report = run_clinical_train_on_modal(
                gpu=args.gpu,
                env_file=args.env_file,
                lead_gain_lo=args.lead_gain_lo,
                lead_gain_hi=args.lead_gain_hi,
                **shared_kwargs,
            )
        else:
            report = train_clinical_model(
                cache_dir=args.cache_dir,
                device=resolve_device(args.device),
                packed_mimic_dir=args.packed_dir,
                lead_gain_range=(args.lead_gain_lo, args.lead_gain_hi),
                **shared_kwargs,
            )
        print_training_report_summary(report)
        print(
            f"\n[OK] Completed clinical model training in {time.time() - t0:.1f}s -> "
            f"weights='{os.path.abspath(args.out_weights_dir)}', artifacts='{os.path.abspath(args.out_dir)}'"
        )
        return 0

