"""Decoupled Pre-Filter Lead Polarity & Hand-Swap Guard for Asynchronous Smartwatch ECGs.

Motivation (Empirical Discovery on Real-Human `SJLIFE` `N=243`, Zenodo `16536262`):
  Auditing same-day paired clinical GE MUSE 12-lead ECGs against live Apple Watch Series 7 strips
  discovered `2 / 243` (`0.82%`) undocumented wrist-polarity inversions (e.g., `PID_286`, `r = -0.963`,
  upright `P+/QRS+/T+` on clinical Lead I vs. mirror-image `P-/QRS-/T-` on Apple Watch due to incorrect
  left/right wrist orientation settings). Feeding an inverted Lead I into `AsyncWatchNet` flips lateral
  ST-elevation into ST-depression and corrupts Einthoven/Wilson virtual `II, aVR, aVL, V2, V4` leads.

Safety & Architectural Contract:
  1. Strictly Decoupled: Zero shared weights, zero gradient coupling, and zero modification to
     `AsyncWatchNetClinical` logits or conformal bounds.
  2. Advisory Only (Never Auto-Flips): Flags suspected Lead-I wrist inversion or chest hand-swap
     (`CL2 = CR2 - I` / `-CR2`) and prompts the user to confirm watch wrist orientation and rescan.
     Silently inverting waveforms is strictly forbidden so rare true dextrocardia or extreme lateral
     axis shifts are never masked.
  3. SQI-Gated: Abstains (`INSUFFICIENT_SQI`) whenever `min(sqi_I, sqi_III, sqi_CR2) < 0.55`.
"""

from __future__ import annotations

import hashlib
import os
import time
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..signal.beats import BEAT_ANCHOR, BEAT_LEN, extract_base_beats_and_features_gpu
from ..signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_linear_phase_fir_gpu,
    build_linear_phase_lpf_kernel,
)
from ..triage.conformal import calc_auroc
from ..triage.safety import SQI_PER_LEAD_FLOOR

POLARITY_CLASS_NAMES: Tuple[str, ...] = (
    "ok",
    "lead_i_inverted",
    "chest_hand_swap_or_inverted",
)
POLARITY_PHYS_DIM = 24


class PolarityStatus(str, Enum):
    """Mutually exclusive discrete outcome of the pre-filter lead polarity guard."""

    OK = "OK"
    INSUFFICIENT_SQI = "INSUFFICIENT_SQI"
    WARN_LEAD_I_INVERTED = "WARN_LEAD_I_INVERTED"
    WARN_CHEST_HAND_SWAP_OR_INVERTED = "WARN_CHEST_HAND_SWAP_OR_INVERTED"


class RescanReason(str, Enum):
    """Explicit reason paired with each `PolarityStatus` outcome."""

    NONE = "NONE"
    LOW_SQI = "LOW_SQI"
    LEAD_I_INVERTED = "LEAD_I_INVERTED"
    CHEST_ANOMALY = "CHEST_ANOMALY"


def _validate_polarity_thresholds(thresholds: Optional[Dict[str, float]]) -> Tuple[float, float]:
    """Validate custom polarity guard thresholds strictly within `(0.5, 1.0]`."""
    cfg = thresholds or {}
    for key, val in cfg.items():
        v = float(val)
        if not (0.5 < v <= 1.0):
            raise ValueError(f"Polarity guard threshold '{key}'={val!r} must lie in (0.5, 1.0].")
    thr_l1 = float(cfg.get("lead_i_inverted", 0.85))
    thr_ch = float(cfg.get("chest_anomaly", 0.85))
    return thr_l1, thr_ch


def extract_polarity_physics_features_gpu(beats_3: torch.Tensor) -> torch.Tensor:
    """Extract 24-D Einthoven & P/QRS/T polarity physics features from `[I, III, CR2]` median beats `(B, 3, 200)`."""
    b = beats_3.float()
    a = BEAT_ANCHOR  # 50 (200 ms pre-Q_on, 600 ms post-Q_on)

    p_seg = b[:, :, a - 35 : a - 5]       # [-140 .. -20 ms] P-wave
    qrs_seg = b[:, :, a - 4 : a + 36]     # [-16 .. +144 ms] QRS complex
    t_seg = b[:, :, a + 36 : a + 110]     # [+144 .. +440 ms] T-wave
    qrst_seg = b[:, :, a - 8 : a + 112]   # [480 ms] ventricular complex

    # Per-lead signed waveform areas & R/(R+S) dominance (3 leads x 6 = 18 dims)
    rms3 = torch.sqrt((qrst_seg * qrst_seg).mean(dim=-1) + 1e-6)  # (B, 3)
    p_mean = (p_seg.mean(dim=-1) / (rms3 + 0.05)).clamp(-3.0, 3.0)
    p_pk = (p_seg.amax(dim=-1) + p_seg.amin(dim=-1)) / (rms3 + 0.05)
    p_pk = p_pk.clamp(-4.0, 4.0)

    qrs_mean = (qrs_seg.mean(dim=-1) / (rms3 + 0.05)).clamp(-4.0, 4.0)
    r_pos = qrs_seg.amax(dim=-1).clamp(min=0.0)
    s_neg = (-qrs_seg.amin(dim=-1)).clamp(min=0.0)
    rs_asym = ((r_pos - s_neg) / (r_pos + s_neg + 0.05)).clamp(-1.0, 1.0)

    t_mean = (t_seg.mean(dim=-1) / (rms3 + 0.05)).clamp(-4.0, 4.0)
    t_pk = ((t_seg.amax(dim=-1) + t_seg.amin(dim=-1)) / (rms3 + 0.05)).clamp(-4.0, 4.0)

    # Cross-lead Einthoven & precordial consistency (6 dims)
    def _cos(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        u0 = u - u.mean(dim=-1, keepdim=True)
        v0 = v - v.mean(dim=-1, keepdim=True)
        num = (u0 * v0).sum(dim=-1)
        den = torch.sqrt((u0 * u0).sum(dim=-1) * (v0 * v0).sum(dim=-1) + 1e-8)
        return (num / den).clamp(-1.0, 1.0)

    q_i, q_iii, q_cr2 = qrst_seg[:, 0, :], qrst_seg[:, 1, :], qrst_seg[:, 2, :]
    cos_i_iii = _cos(q_i, q_iii)
    cos_i_cr2 = _cos(q_i, q_cr2)
    cos_iii_cr2 = _cos(q_iii, q_cr2)

    # Virtual aVR = -(I + III / 2); normally strongly negative in QRS & T!
    # When Lead I is inverted (`-I`), `-((-I) + III/2) = I - III/2` flips positive/neutral!
    avr_qrst = -(q_i + 0.5 * q_iii)
    avr_rms = torch.sqrt((avr_qrst * avr_qrst).mean(dim=-1) + 1e-6)
    avr_qrs_net = (avr_qrst[:, 4:44].mean(dim=-1) / (avr_rms + 0.05)).clamp(-4.0, 4.0)
    avr_t_net = (avr_qrst[:, 44:118].mean(dim=-1) / (avr_rms + 0.05)).clamp(-4.0, 4.0)

    # Hand-swap ratio: `CL2 = CR2 - I` reduces `||CR2 + I||` vs `||CR2 - I||`
    d_sub = torch.sqrt(((q_cr2 - q_i) ** 2).mean(dim=-1) + 1e-6)
    d_add = torch.sqrt(((q_cr2 + q_i) ** 2).mean(dim=-1) + 1e-6)
    cr2_swap_ratio = ((d_sub - d_add) / (d_sub + d_add + 1e-6)).clamp(-1.0, 1.0)

    feats = torch.cat(
        [
            p_mean,
            p_pk,
            qrs_mean,
            rs_asym,
            t_mean,
            t_pk,
            torch.stack([cos_i_iii, cos_i_cr2, cos_iii_cr2, avr_qrs_net, avr_t_net, cr2_swap_ratio], dim=-1),
        ],
        dim=-1,
    )
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def check_lead_polarity_physics(
    beats_3_np: np.ndarray,
    lead_sqi_np: np.ndarray,
    sqi_floor: float = SQI_PER_LEAD_FLOOR,
) -> Dict[str, Any]:
    """Deterministic zero-weight high-specificity Lead-I polarity physics fallback (never mutates inputs)."""
    b = np.asarray(beats_3_np, dtype=np.float32)
    sq = np.asarray(lead_sqi_np, dtype=np.float32)
    if b.ndim == 2:
        b = b[None, :, :]
        sq = sq[None, :]
    n = b.shape[0]
    a = BEAT_ANCHOR
    min_sqi = sq[:, :3].min(axis=1)
    sqi_ok = min_sqi >= float(sqi_floor)

    # Strict triple-negative Lead I criteria (P < -15 uV, QRS net < -40 uV, T < -25 uV, S-dominant)
    l1 = b[:, 0, :]
    p1 = l1[:, a - 35 : a - 5].mean(axis=-1)
    q1_seg = l1[:, a - 4 : a + 36]
    q1_net = q1_seg.mean(axis=-1)
    r1 = np.maximum(q1_seg.max(axis=-1), 0.0)
    s1 = np.maximum(-q1_seg.min(axis=-1), 0.0)
    rs1 = r1 / (r1 + s1 + 1e-4)
    t1 = l1[:, a + 36 : a + 110].mean(axis=-1)

    l1_triple_neg = (p1 < -0.015) & (q1_net < -0.040) & (t1 < -0.025) & (rs1 < 0.30)
    warn_l1 = sqi_ok & l1_triple_neg

    statuses = [
        PolarityStatus.INSUFFICIENT_SQI
        if not bool(sqi_ok[i])
        else (PolarityStatus.WARN_LEAD_I_INVERTED if bool(warn_l1[i]) else PolarityStatus.OK)
        for i in range(n)
    ]
    rescan_reasons = [
        RescanReason.LOW_SQI
        if not bool(sqi_ok[i])
        else (RescanReason.LEAD_I_INVERTED if bool(warn_l1[i]) else RescanReason.NONE)
        for i in range(n)
    ]
    return {
        "status": statuses,
        "rescan_reason": rescan_reasons,
        "warn_lead_i_inverted": warn_l1,
        "sqi_ok": sqi_ok,
        "should_prompt_rescan": warn_l1 | (~sqi_ok),
    }


class LeadPolarityGuardNet(nn.Module):
    """Lightweight standalone (~28K params) 3-class Lead-I inversion & chest hand-swap guard."""

    def __init__(self, phys_dim: int = POLARITY_PHYS_DIM, num_classes: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(3, 24, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
        )
        self.phys_mlp = nn.Sequential(
            nn.Linear(phys_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        # Pool over full beat + P-region + QRS-region + T-region (48 * 4 = 192) + 32 phys = 224
        self.head = nn.Sequential(
            nn.Linear(48 * 4 + 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, num_classes),
        )

    def forward(self, beats_3: torch.Tensor, phys_24: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = beats_3.float()
        if phys_24 is None:
            phys_24 = extract_polarity_physics_features_gpu(b)
        # Per-lead RMS normalization for conv branch (keeps polarity signs strictly intact!)
        rms = torch.sqrt((b * b).mean(dim=-1, keepdim=True) + 1e-4).clamp(min=0.05)
        bn = (b / rms).clamp(-6.0, 6.0)
        h = self.conv(bn)  # (B, 48, 25)
        t_h = h.shape[-1]
        p_pool = h[:, :, : max(1, t_h // 4)].mean(dim=-1)
        q_pool = h[:, :, max(1, t_h // 4) : max(2, t_h // 2)].mean(dim=-1)
        t_pool = h[:, :, max(2, t_h // 2) :].mean(dim=-1)
        g_pool = h.mean(dim=-1)
        z = torch.cat([g_pool, p_pool, q_pool, t_pool, self.phys_mlp(phys_24.float())], dim=-1)
        return self.head(z)


@torch.no_grad()
def synthesize_polarity_guard_batch_gpu(
    beats_3: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    p_lead_i_inv: float = 0.25,
    p_chest_anom: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create physics-exact `(beats_3_perturbed, labels)` for Polarity Guard training/evaluation.

    Classes:
      - `0`: Unperturbed clinical `[I, III, CR2]` (includes real STEMI/BBB/LVH/RAD so sick hearts stay class 0!)
      - `1`: Lead-I wrist inversion (`I -> -I`, `III` & `CR2` untouched — exact `SJLIFE PID_286` mechanism)
      - `2`: Chest hand-swap (`CL2 = CR2 - I`) or upside-down chest contact (`-CR2`), `50/50` split
    """
    bsz = beats_3.shape[0]
    dev = beats_3.device
    gen_dev = dev if generator is None else generator.device
    u = torch.rand((bsz,), device=gen_dev, generator=generator).to(dev)
    y = torch.zeros((bsz,), dtype=torch.long, device=dev)
    is_l1_inv = u < p_lead_i_inv
    is_chest = (u >= p_lead_i_inv) & (u < (p_lead_i_inv + p_chest_anom))
    y = torch.where(is_l1_inv, torch.ones_like(y), y)
    y = torch.where(is_chest, torch.full_like(y, 2), y)

    out = beats_3.float().clone()
    # Small amplitude jitter (`0.80x..1.25x`) per lead so guard never memorizes amplitude
    gain = (0.80 + 0.45 * torch.rand((bsz, 3, 1), device=gen_dev, generator=generator)).to(dev)
    out = out * gain

    # Class 1: invert Lead I only
    out[:, 0, :] = torch.where(is_l1_inv.unsqueeze(-1), -out[:, 0, :], out[:, 0, :])

    # Class 2: 50% hand-swap `CL2 = CR2 - I`, 50% inverted chest `-CR2`
    is_swap = (torch.rand((bsz,), device=gen_dev, generator=generator) < 0.5).to(dev)
    cr2_swap = out[:, 2, :] - out[:, 0, :]
    cr2_inv = -out[:, 2, :]
    cr2_anom = torch.where(is_swap.unsqueeze(-1), cr2_swap, cr2_inv)
    out[:, 2, :] = torch.where(is_chest.unsqueeze(-1), cr2_anom, out[:, 2, :])
    return out, y


def _extract_beats3_and_sqi3_from_x4(
    x4_np: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract harmonized `[I, III, CR2]` median beats `(N, 3, 200)` and SQI `(N, 3)` without modifying inputs."""
    n = len(x4_np)
    if n == 0:
        return np.zeros((0, 3, BEAT_LEN), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    lpf = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)
    b3_list, sq3_list = [], []
    for i in range(0, n, batch_size):
        chunk = np.asarray(x4_np[i : i + batch_size], dtype=np.float32)
        if chunk.shape[1] == 3:
            pad = np.zeros((len(chunk), 1, chunk.shape[2]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=1)
            hl = torch.zeros((len(chunk),), dtype=torch.float32, device=device)
        else:
            hl = torch.ones((len(chunk),), dtype=torch.float32, device=device)
        xb = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
        xb = xb - xb.mean(dim=-1, keepdim=True)
        xb = apply_linear_phase_fir_gpu(xb, lpf)
        xb = xb - xb.mean(dim=-1, keepdim=True)
        b10, lsqi, _ = extract_base_beats_and_features_gpu(xb, has_lead4=hl)
        # beats_10 indices: 0=I, 2=III, 8=CR2
        b3_list.append(b10[:, [0, 2, 8], :].float().cpu().numpy())
        sq3_list.append(lsqi[:, :3].float().cpu().numpy())
    return np.concatenate(b3_list, axis=0), np.concatenate(sq3_list, axis=0)


def train_standalone_polarity_guard(
    beats3_train: np.ndarray,
    sqi3_train: np.ndarray,
    beats3_cal: np.ndarray,
    sqi3_cal: np.ndarray,
    beats3_eval: np.ndarray,
    sqi3_eval: np.ndarray,
    device: torch.device,
    eval_acute_mask: Optional[np.ndarray] = None,
    target_specificity: float = 0.995,
    epochs: int = 12,
    batch_size: int = 512,
    seed: int = 4201,
) -> Tuple[LeadPolarityGuardNet, Dict[str, Any]]:
    """Train & calibrate the decoupled `LeadPolarityGuardNet` at >= 99.5% specificity on real clinical beats."""
    t0 = time.time()
    tr_ok = sqi3_train.min(axis=1) >= SQI_PER_LEAD_FLOOR
    cal_ok = sqi3_cal.min(axis=1) >= SQI_PER_LEAD_FLOOR
    ev_ok = sqi3_eval.min(axis=1) >= SQI_PER_LEAD_FLOOR

    b_tr = torch.from_numpy(np.ascontiguousarray(beats3_train[tr_ok], dtype=np.float32)).to(device)
    b_cal = torch.from_numpy(np.ascontiguousarray(beats3_cal[cal_ok], dtype=np.float32)).to(device)
    b_ev = torch.from_numpy(np.ascontiguousarray(beats3_eval[ev_ok], dtype=np.float32)).to(device)

    torch.manual_seed(seed)
    gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
    gen.manual_seed(seed)

    model = LeadPolarityGuardNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)

    n_tr = len(b_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=gen.device, generator=gen).to(device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = synthesize_polarity_guard_batch_gpu(b_tr[idx], generator=gen)
            phys = extract_polarity_physics_features_gpu(xb)
            logits = model(xb, phys)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()

    @torch.no_grad()
    def _predict_probs(b_t: torch.Tensor) -> np.ndarray:
        out_p = []
        for i in range(0, len(b_t), batch_size):
            xb = b_t[i : i + batch_size]
            lg = model(xb, extract_polarity_physics_features_gpu(xb))
            out_p.append(torch.softmax(lg.float(), dim=-1).cpu().numpy())
        return np.concatenate(out_p, axis=0) if out_p else np.zeros((0, 3), dtype=np.float32)

    # Calibrate high-specificity thresholds strictly on unperturbed CONFORMAL-CAL beats (zero leakage!)
    p_cal_ok = _predict_probs(b_cal)
    thr_l1 = float(np.quantile(p_cal_ok[:, 1], min(max(target_specificity, 0.90), 0.9995))) if len(p_cal_ok) > 10 else 0.85
    thr_ch = float(np.quantile(p_cal_ok[:, 2], min(max(target_specificity, 0.90), 0.9995))) if len(p_cal_ok) > 10 else 0.85
    thr_l1 = min(max(thr_l1, 0.5001), 1.0)
    thr_ch = min(max(thr_ch, 0.5001), 1.0)

    # Untouched DEV-EVAL audit: unperturbed vs. Lead-I inverted vs. chest hand-swap/inverted
    p_ev_ok = _predict_probs(b_ev)
    b_ev_l1 = b_ev.clone()
    b_ev_l1[:, 0, :] = -b_ev_l1[:, 0, :]
    p_ev_l1 = _predict_probs(b_ev_l1)

    b_ev_swap = b_ev.clone()
    b_ev_swap[:, 2, :] = b_ev_swap[:, 2, :] - b_ev_swap[:, 0, :]
    p_ev_swap = _predict_probs(b_ev_swap)

    b_ev_cinv = b_ev.clone()
    b_ev_cinv[:, 2, :] = -b_ev_cinv[:, 2, :]
    p_ev_cinv = _predict_probs(b_ev_cinv)

    y_bin = np.concatenate([np.zeros(len(p_ev_ok), dtype=np.int64), np.ones(len(p_ev_l1), dtype=np.int64)])
    auroc_l1 = float(calc_auroc(y_bin, np.concatenate([p_ev_ok[:, 1], p_ev_l1[:, 1]]))) if len(p_ev_ok) > 1 else float("nan")
    auroc_swap = float(calc_auroc(y_bin, np.concatenate([p_ev_ok[:, 2], p_ev_swap[:, 2]]))) if len(p_ev_ok) > 1 else float("nan")
    auroc_cinv = float(calc_auroc(y_bin, np.concatenate([p_ev_ok[:, 2], p_ev_cinv[:, 2]]))) if len(p_ev_ok) > 1 else float("nan")

    acute_fp_pct = float("nan")
    if eval_acute_mask is not None:
        ac_sub = np.asarray(eval_acute_mask, dtype=bool)[ev_ok]
        if int(ac_sub.sum()) > 0:
            acute_fp_pct = round(
                100.0 * float(((p_ev_ok[ac_sub, 1] >= thr_l1) | (p_ev_ok[ac_sub, 2] >= thr_ch)).mean()),
                3,
            )

    summary = {
        "architecture": "LeadPolarityGuardNet",
        "decoupled_from_asyncwatchnet": True,
        "auto_flip_forbidden": True,
        "target_specificity": float(target_specificity),
        "thresholds": {"lead_i_inverted": round(thr_l1, 5), "chest_anomaly": round(thr_ch, 5)},
        "n_train_clean": len(b_tr),
        "n_cal_clean": len(b_cal),
        "n_eval_clean": len(b_ev),
        "deveval_metrics": {
            "lead_i_inversion_auroc": round(auroc_l1, 5),
            "lead_i_inversion_sens_pct": round(100.0 * float((p_ev_l1[:, 1] >= thr_l1).mean()), 2) if len(p_ev_l1) else float("nan"),
            "lead_i_false_warn_pct": round(100.0 * float((p_ev_ok[:, 1] >= thr_l1).mean()), 3) if len(p_ev_ok) else float("nan"),
            "chest_hand_swap_auroc": round(auroc_swap, 5),
            "chest_hand_swap_sens_pct": round(100.0 * float((p_ev_swap[:, 2] >= thr_ch).mean()), 2) if len(p_ev_swap) else float("nan"),
            "chest_inversion_auroc": round(auroc_cinv, 5),
            "chest_inversion_sens_pct": round(100.0 * float((p_ev_cinv[:, 2] >= thr_ch).mean()), 2) if len(p_ev_cinv) else float("nan"),
            "chest_false_warn_pct": round(100.0 * float((p_ev_ok[:, 2] >= thr_ch).mean()), 3) if len(p_ev_ok) else float("nan"),
            "acute_stemi_false_warn_pct": acute_fp_pct,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return model, summary


@torch.no_grad()
def run_polarity_guard_prefilter(
    x_np: np.ndarray,
    device: torch.device,
    guard_model: Optional[LeadPolarityGuardNet] = None,
    thresholds: Optional[Dict[str, float]] = None,
    sqi_floor: float = SQI_PER_LEAD_FLOOR,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Run independent pre-filter Lead-I inversion & chest hand-swap guard (strictly non-mutating!)."""
    thr_l1, thr_ch = (0.85, 0.85) if guard_model is None else _validate_polarity_thresholds(thresholds)
    b3_np, sq3_np = _extract_beats3_and_sqi3_from_x4(x_np, device=device, batch_size=batch_size)
    n = len(b3_np)
    sqi_ok = sq3_np.min(axis=1) >= float(sqi_floor) if n > 0 else np.zeros((0,), dtype=bool)

    if guard_model is None:
        phys = check_lead_polarity_physics(b3_np, sq3_np, sqi_floor=sqi_floor)
        p_ok = np.where(sqi_ok, np.where(phys["warn_lead_i_inverted"], 0.0, 1.0), np.nan).astype(np.float32)
        p_l1 = np.where(sqi_ok, phys["warn_lead_i_inverted"].astype(np.float32), np.nan).astype(np.float32)
        p_ch = np.where(sqi_ok, 0.0, np.nan).astype(np.float32)
        return {
            "mode": "physics_fallback",
            "status": phys["status"],
            "rescan_reason": phys["rescan_reason"],
            "p_ok": p_ok,
            "p_lead_i_inverted": p_l1,
            "p_chest_anomaly": p_ch,
            "warn_lead_i_inverted": phys["warn_lead_i_inverted"],
            "warn_chest_anomaly": np.zeros((n,), dtype=bool),
            "should_prompt_rescan": phys["should_prompt_rescan"],
            "sqi_ok": sqi_ok,
        }

    guard_model.eval()
    probs_l = []
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(b3_np[i : i + batch_size], dtype=np.float32)).to(device)
        lg = guard_model(xb, extract_polarity_physics_features_gpu(xb))
        probs_l.append(torch.softmax(lg.float(), dim=-1).cpu().numpy())
    probs = np.concatenate(probs_l, axis=0) if probs_l else np.zeros((0, 3), dtype=np.float32)

    warn_l1 = sqi_ok & (probs[:, 1] >= thr_l1)
    warn_ch = sqi_ok & (~warn_l1) & (probs[:, 2] >= thr_ch)

    statuses = []
    rescan_reasons = []
    for i in range(n):
        if not bool(sqi_ok[i]):
            statuses.append(PolarityStatus.INSUFFICIENT_SQI)
            rescan_reasons.append(RescanReason.LOW_SQI)
        elif bool(warn_l1[i]):
            statuses.append(PolarityStatus.WARN_LEAD_I_INVERTED)
            rescan_reasons.append(RescanReason.LEAD_I_INVERTED)
        elif bool(warn_ch[i]):
            statuses.append(PolarityStatus.WARN_CHEST_HAND_SWAP_OR_INVERTED)
            rescan_reasons.append(RescanReason.CHEST_ANOMALY)
        else:
            statuses.append(PolarityStatus.OK)
            rescan_reasons.append(RescanReason.NONE)

    p_ok = np.where(sqi_ok, probs[:, 0], np.nan).astype(np.float32)
    p_l1 = np.where(sqi_ok, probs[:, 1], np.nan).astype(np.float32)
    p_ch = np.where(sqi_ok, probs[:, 2], np.nan).astype(np.float32)

    return {
        "mode": "neural_plus_physics",
        "status": statuses,
        "rescan_reason": rescan_reasons,
        "p_ok": p_ok,
        "p_lead_i_inverted": p_l1,
        "p_chest_anomaly": p_ch,
        "warn_lead_i_inverted": warn_l1,
        "warn_chest_anomaly": warn_ch,
        "should_prompt_rescan": warn_l1 | warn_ch | (~sqi_ok),
        "sqi_ok": sqi_ok,
    }


def save_polarity_guard_checkpoint(
    model: LeadPolarityGuardNet,
    summary: Dict[str, Any],
    out_path: str,
) -> str:
    """Atomically save standalone `LeadPolarityGuardNet` weights + calibrated thresholds; returns SHA-256."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = {
        "architecture": "LeadPolarityGuardNet",
        "version": "1.0.0",
        "class_names": list(POLARITY_CLASS_NAMES),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "thresholds": dict(summary.get("thresholds", {"lead_i_inverted": 0.85, "chest_anomaly": 0.85})),
        "summary": summary,
    }
    tmp = f"{out_path}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    with open(out_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_polarity_guard_checkpoint(
    ckpt_path: str,
    device: torch.device,
) -> Tuple[LeadPolarityGuardNet, Dict[str, float], Dict[str, Any]]:
    """Load standalone `LeadPolarityGuardNet` checkpoint cleanly onto `device`."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = LeadPolarityGuardNet().to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, dict(ck.get("thresholds", {})), ck
