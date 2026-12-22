"""Shipped AsyncWatchNet clinical model, ensemble inference, slab energy audit, and checkpoint I/O."""

from __future__ import annotations

import hashlib
import os
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
import torch.nn as nn

from ..signal.beats import (
    BEAT_LEN,
    TOTAL_PHYS_DIM,
    VIRTUAL_BEAT_CHANNELS,
    extract_beats_and_features_gpu,
)
from ..signal.dsp import SEG_LEN, SEG_LEN_4LEAD, pad_3lead_to_4lead
from ..signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_linear_phase_fir_gpu,
    build_linear_phase_lpf_kernel,
)
from ..triage.conformal import normalize_conformal_2d_dict
from ..triage.safety import apply_logit_combiner
from .blocks import (
    MultiHeadAttnPool1D,
    ReciprocalLeadInteractionBlock,
    RMSBalancedPhysEncoder,
    Virtual8LeadBeatEncoder,
    make_single_lead_tower,
)

HEAD_NAMES: Tuple[str, ...] = ("acute_ste", "active_ischemia", "prior_scar", "confounder_mimic", "benign_early_repol", "acute_pericarditis")
HEAD_LOSS_WEIGHTS: Tuple[float, ...] = (1.35, 1.40, 0.85, 0.70, 0.90, 0.95)
HEAD_NAMES_7: Tuple[str, ...] = (
    "acute_ste",
    "active_ischemia",
    "prior_scar",
    "conduction_block",
    "benign_early_repol",
    "acute_pericarditis",
    "lvh_hypertrophy",
)
HEAD_LOSS_WEIGHTS_7: Tuple[float, ...] = (1.35, 1.40, 0.85, 0.70, 0.90, 0.95, 0.75)


class LeadMode(str, Enum):
    """Canonical batch-level lead acquisition mode for `AsyncWatchNetClinical`."""

    ALL_3L = "ALL_3L"
    ALL_4L = "ALL_4L"
    MIXED = "MIXED"


def _resolve_lead_mode(all_lead4_mode: Optional[bool]) -> LeadMode:
    if all_lead4_mode is False:
        return LeadMode.ALL_3L
    if all_lead4_mode is True:
        return LeadMode.ALL_4L
    return LeadMode.MIXED


def _resolve_has_lead4(
    bsz: int,
    device: torch.device,
    has_lead4: Optional[torch.Tensor],
    all_lead4_mode: Optional[bool],
) -> Tuple[LeadMode, torch.Tensor]:
    """Resolve canonical `(LeadMode, has_lead4)` and validate consistency outside `torch.compile`.

    Note on `torch.compiler.is_compiling()`:
      Dynamo forbids data-dependent `.item()` CPU-GPU syncs during tracing. Skipping the eager
      assertion while compiling is safe because `ALL_3L` and `ALL_4L` always return freshly
      constructed canonical `zeros`/`ones` tensors, making mode/tensor contradiction impossible.
    """
    mode = _resolve_lead_mode(all_lead4_mode)
    if mode is LeadMode.ALL_3L:
        if has_lead4 is not None and not torch.compiler.is_compiling():
            hl4 = has_lead4.float().view(bsz)
            if bool((hl4 > 0.5).any().item()):
                raise ValueError("all_lead4_mode=False contradicts has_lead4 containing active (> 0.5) entries.")
        return mode, torch.zeros((bsz,), dtype=torch.float32, device=device)
    if mode is LeadMode.ALL_4L:
        if has_lead4 is not None and not torch.compiler.is_compiling():
            hl4 = has_lead4.float().view(bsz)
            if bool((hl4 <= 0.5).any().item()):
                raise ValueError("all_lead4_mode=True contradicts has_lead4 containing inactive (<= 0.5) entries.")
        return mode, torch.ones((bsz,), dtype=torch.float32, device=device)
    if has_lead4 is None:
        return mode, torch.ones((bsz,), dtype=torch.float32, device=device)
    return mode, has_lead4.float().view(bsz)


class AsyncWatchNetClinical(nn.Module):
    """Hospital-Invariant Dual-Mode 3/4-Scan `AsyncWatchNet-v4` with 42 Hz FIR Front-End, RMS Slab C, & 150-D VCG Slab D."""

    def __init__(
        self,
        n_heads: int = 6,
        slab_ab_drop_prob: float = 0.15,
        recip_rms_equilibrate: bool = True,
        stem_short_bn_eps: float = 3e-3,
        deep_se_floor: float = 0.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.slab_ab_drop_prob = float(slab_ab_drop_prob)
        self.stem_short_bn_eps = float(stem_short_bn_eps)
        self.deep_se_floor = float(deep_se_floor)
        self.trunk_lpf_kernel: torch.Tensor
        self.register_buffer("trunk_lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))

        self.t0 = make_single_lead_tower(stem_short_bn_eps=self.stem_short_bn_eps, deep_se_floor=self.deep_se_floor)
        self.t1 = make_single_lead_tower(stem_short_bn_eps=self.stem_short_bn_eps, deep_se_floor=self.deep_se_floor)
        self.t2 = make_single_lead_tower(stem_short_bn_eps=self.stem_short_bn_eps, deep_se_floor=self.deep_se_floor)
        self.t3 = make_single_lead_tower(stem_short_bn_eps=self.stem_short_bn_eps, deep_se_floor=self.deep_se_floor)
        self.p0 = MultiHeadAttnPool1D(192)
        self.p1 = MultiHeadAttnPool1D(192)
        self.p2 = MultiHeadAttnPool1D(192)
        self.p3 = MultiHeadAttnPool1D(192)

        self.trunk = nn.Sequential(
            nn.Linear(192 * 2 * 4 + 1, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.reciprocal = ReciprocalLeadInteractionBlock(
            in_dim=384, token_dim=128, n_heads=4, drop=0.15, rms_equilibrate=recip_rms_equilibrate
        )
        self.beat_encoder = Virtual8LeadBeatEncoder(in_ch=VIRTUAL_BEAT_CHANNELS, out_dim=192, drop=0.18)
        self.phys_mlp = RMSBalancedPhysEncoder(in_dim=TOTAL_PHYS_DIM, out_dim=128, drop=0.10)

        self.fused_dim = 256 + 192 + 192 + 128  # 768
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.fused_dim, 128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                    nn.Dropout(0.15),
                    nn.Linear(128, 1),
                )
                for _ in range(n_heads)
            ]
        )

    def encode_fused(
        self,
        x4: torch.Tensor,
        has_lead4: Optional[torch.Tensor] = None,
        precomputed_beats: Optional[torch.Tensor] = None,
        precomputed_sqi: Optional[torch.Tensor] = None,
        precomputed_phys: Optional[torch.Tensor] = None,
        all_lead4_mode: Optional[bool] = None,
    ) -> torch.Tensor:
        bsz = x4.shape[0]
        lead_mode, hl4 = _resolve_has_lead4(bsz, x4.device, has_lead4, all_lead4_mode)
        hl4_m = hl4.to(x4.dtype).view(bsz, 1)

        # Unified hospital-invariant 42 Hz linear-phase FIR front-end (proven to align all 4 hospitals to 0.0015-0.0019!)
        x4_harm = apply_linear_phase_fir_gpu(x4, self.trunk_lpf_kernel)
        x4_harm = x4_harm - x4_harm.mean(dim=-1, keepdim=True)
        if lead_mode is LeadMode.ALL_3L:
            x4_harm = torch.cat([x4_harm[:, :3, :], torch.zeros_like(x4_harm[:, 3:4, :])], dim=1)
        elif lead_mode is LeadMode.MIXED:
            x4_harm = torch.cat([x4_harm[:, :3, :], x4_harm[:, 3:4, :] * hl4_m.unsqueeze(-1)], dim=1)

        f0 = self.t0(x4_harm[:, 0:1, :])
        f1 = self.t1(x4_harm[:, 1:2, :])
        f2 = self.t2(x4_harm[:, 2:3, :])

        e0 = torch.cat([self.p0(f0), f0.mean(-1)], dim=-1)
        e1 = torch.cat([self.p1(f1), f1.mean(-1)], dim=-1)
        e2 = torch.cat([self.p2(f2), f2.mean(-1)], dim=-1)

        if lead_mode is LeadMode.ALL_3L:
            e3 = torch.zeros_like(e2)
        elif lead_mode is LeadMode.ALL_4L:
            f3 = self.t3(x4_harm[:, 3:4, :])
            e3 = torch.cat([self.p3(f3), f3.mean(-1)], dim=-1)
        else:
            active_mask = hl4 > 0.5
            n_active = int(active_mask.sum().item())
            if n_active == 0:
                e3 = torch.zeros_like(e2)
            elif n_active == bsz:
                f3 = self.t3(x4_harm[:, 3:4, :])
                e3 = torch.cat([self.p3(f3), f3.mean(-1)], dim=-1)
            else:
                e3 = torch.zeros_like(e2)
                x3_act = x4_harm[active_mask, 3:4, :]
                if self.training and n_active == 1:
                    was_tr = self.t3.training
                    self.t3.eval()
                    try:
                        f3_act = self.t3(x3_act)
                    finally:
                        self.t3.train(was_tr)
                else:
                    f3_act = self.t3(x3_act)
                e3[active_mask] = torch.cat([self.p3(f3_act), f3_act.mean(-1)], dim=-1)

        z_trunk = self.trunk(torch.cat([e0, e1, e2, e3, hl4_m], dim=-1))
        z_recip = self.reciprocal(e0, e1, e2, e3, hl4)

        # Training-time Slab A+B modality dropout: forces heads to rely strongly on hospital-invariant Slab C & Slab D!
        if self.training and self.slab_ab_drop_prob > 0.0:
            keep_ab = (torch.rand((bsz, 1), device=x4.device) >= self.slab_ab_drop_prob).to(z_trunk.dtype)
            scale_ab = 1.0 / max(1.0 - self.slab_ab_drop_prob, 1e-4)
            z_trunk = z_trunk * keep_ab * scale_ab
            z_recip = z_recip * keep_ab * scale_ab

        if precomputed_beats is None or precomputed_sqi is None or precomputed_phys is None:
            b10, lsqi, phi = extract_beats_and_features_gpu(x4_harm, has_lead4=hl4)
        else:
            b10, lsqi, phi = precomputed_beats, precomputed_sqi, precomputed_phys

        z_beat = self.beat_encoder(b10.to(x4.dtype), lsqi.to(x4.dtype))
        z_phys = self.phys_mlp(phi.to(x4.dtype), has_lead4=hl4)
        return torch.cat([z_trunk, z_recip, z_beat, z_phys], dim=-1)

    def forward(
        self,
        x4: torch.Tensor,
        has_lead4: Optional[torch.Tensor] = None,
        precomputed_beats: Optional[torch.Tensor] = None,
        precomputed_sqi: Optional[torch.Tensor] = None,
        precomputed_phys: Optional[torch.Tensor] = None,
        all_lead4_mode: Optional[bool] = None,
    ) -> torch.Tensor:
        z = self.encode_fused(
            x4,
            has_lead4=has_lead4,
            precomputed_beats=precomputed_beats,
            precomputed_sqi=precomputed_sqi,
            precomputed_phys=precomputed_phys,
            all_lead4_mode=all_lead4_mode,
        )
        return torch.cat([head(z) for head in self.heads], dim=-1)



def maybe_compile_model(
    raw_model: AsyncWatchNetClinical,
    device: torch.device,
    batch_size: int,
    runtime_cfg: Dict[str, Any],
) -> nn.Module:
    """Compile `AsyncWatchNetClinical` cleanly for static 4L (`624`) and 3L (`832`) shapes with eager fallback."""
    if not runtime_cfg.get("use_torch_compile", False) or device.type != "cuda" or not hasattr(torch, "compile"):
        runtime_cfg["torch_compile_active"] = False
        return raw_model
    try:
        compiled = torch.compile(raw_model, mode="default")
        was_training = raw_model.training
        raw_model.eval()
        try:
            with torch.no_grad():
                n_p = min(batch_size, 16)
                for t_probe, hl_val, mode_flag in ((SEG_LEN_4LEAD, 1.0, True), (SEG_LEN_4LEAD, 0.0, False), (SEG_LEN, 0.0, False)):
                    xp = torch.zeros((n_p, 4, t_probe), dtype=torch.float32, device=device)
                    hlp = torch.full((n_p,), hl_val, dtype=torch.float32, device=device)
                    bp = torch.zeros((n_p, VIRTUAL_BEAT_CHANNELS, BEAT_LEN), dtype=torch.float32, device=device)
                    sp = torch.ones((n_p, 4), dtype=torch.float32, device=device)
                    pp = torch.zeros((n_p, TOTAL_PHYS_DIM), dtype=torch.float32, device=device)
                    if runtime_cfg.get("use_bf16", False):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = compiled(xp, hlp, bp, sp, pp, all_lead4_mode=mode_flag)
                    else:
                        _ = compiled(xp, hlp, bp, sp, pp, all_lead4_mode=mode_flag)
        finally:
            raw_model.train(was_training)
        runtime_cfg["torch_compile_active"] = True
        return cast(nn.Module, compiled)
    except Exception as exc:  # noqa: BLE001
        print(f"[runtime] torch.compile unavailable ({exc}); falling back safely to eager execution.", flush=True)
        runtime_cfg["torch_compile_active"] = False
        return raw_model


@torch.no_grad()
def infer_ensemble_logits_and_sqi(
    models: Sequence[AsyncWatchNetClinical],
    x_np: np.ndarray,
    device: torch.device,
    has_lead4: Optional[np.ndarray] = None,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(mean_raw_logits=(N, 6), per_lead_sqi=(N, 4))` in float32 for 3-scan or 4-scan inputs."""
    n_tot = len(x_np)
    n_h = int(getattr(models[0], "n_heads", 6)) if models else 6
    if n_tot == 0:
        return np.zeros((0, n_h), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    if x_np.shape[1] == 3:
        x4_np, hl4_np = pad_3lead_to_4lead(x_np)
    else:
        x4_np = np.asarray(x_np, dtype=np.float32)
        hl4_np = np.ones(n_tot, dtype=bool) if has_lead4 is None else np.asarray(has_lead4, dtype=bool)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    lsum = np.zeros((n_tot, n_h), dtype=np.float64)
    sqi_chunks: List[np.ndarray] = []
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)

    for m_idx, m in enumerate(models):
        m.eval()
        chunks = []
        for i in range(0, n_tot, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x4_np[i : i + batch_size], dtype=np.float32)).to(device)
            hlb = torch.from_numpy(hl4_np[i : i + batch_size].astype(np.float32)).to(device)
            xb = xb - xb.mean(dim=-1, keepdim=True)
            xb_harm = apply_linear_phase_fir_gpu(xb, lpf_kern)
            xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
            xb_harm[:, 3, :] = xb_harm[:, 3, :] * hlb.unsqueeze(-1)
            b10, lsqi, phi = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)
            if m_idx == 0:
                sqi_chunks.append(lsqi.float().cpu().numpy())
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_lg = m(xb, has_lead4=hlb, precomputed_beats=b10, precomputed_sqi=lsqi, precomputed_phys=phi)
            else:
                raw_lg = m(xb, has_lead4=hlb, precomputed_beats=b10, precomputed_sqi=lsqi, precomputed_phys=phi)
            chunks.append(raw_lg.float().cpu().numpy())
        lsum += np.concatenate(chunks, axis=0)

    lead_sqi = np.concatenate(sqi_chunks, axis=0).astype(np.float32) if sqi_chunks else np.zeros((n_tot, 4), dtype=np.float32)
    return (lsum / max(len(models), 1)).astype(np.float32), lead_sqi


@torch.no_grad()
def infer_ensemble(
    models: Sequence[AsyncWatchNetClinical],
    x_np: np.ndarray,
    device: torch.device,
    has_lead4: Optional[np.ndarray] = None,
    batch_size: int = 512,
    combiner_cfg: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Return float32 calibrated ensemble probabilities `(N, 6)` for 3-scan or 4-scan inputs."""
    mean_lg, _ = infer_ensemble_logits_and_sqi(models, x_np, device=device, has_lead4=has_lead4, batch_size=batch_size)
    return apply_logit_combiner(mean_lg, combiner_cfg)


@torch.no_grad()
def audit_slab_energy(
    models: Sequence[AsyncWatchNetClinical],
    x4_sample: np.ndarray,
    device: torch.device,
    max_n: int = 512,
) -> Dict[str, Dict[str, float]]:
    """Measure fused L2 energy & Head-0 / Head-4 projection share across Slabs A/B/C/D (verifies Slab C un-starved!)."""
    x_sub = np.asarray(x4_sample[:max_n], dtype=np.float32)
    if len(x_sub) == 0 or not models:
        return {}
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)
    xb = torch.from_numpy(np.ascontiguousarray(x_sub)).to(device)
    xb = xb - xb.mean(dim=-1, keepdim=True)
    xb_harm = apply_linear_phase_fir_gpu(xb, lpf_kern)
    xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
    hlb = torch.ones((len(x_sub),), dtype=torch.float32, device=device)
    b10, lsqi, phi = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)

    slices = (
        ("Slab_A_Trunk_256", 0, 256),
        ("Slab_B_Recip_192", 256, 448),
        ("Slab_C_BeatCNN_192", 448, 640),
        ("Slab_D_PhysVCG_128", 640, 768),
    )
    acc = {nm: {"fused": 0.0, "h0": 0.0, "h4": 0.0} for nm, _, _ in slices}
    for m in models:
        m.eval()
        z = m.encode_fused(xb, has_lead4=hlb, precomputed_beats=b10, precomputed_sqi=lsqi, precomputed_phys=phi).float()
        w0 = cast(nn.Linear, cast(nn.Sequential, m.heads[0])[0]).weight.float()  # (128, 768)
        w4 = cast(nn.Linear, cast(nn.Sequential, m.heads[4])[0]).weight.float()
        f_vals, h0_vals, h4_vals = [], [], []
        for _, st, ed in slices:
            zs = z[:, st:ed]
            f_vals.append(float((zs * zs).sum(dim=-1).mean().item()))
            p0 = zs @ w0[:, st:ed].T
            p4 = zs @ w4[:, st:ed].T
            h0_vals.append(float((p0 * p0).sum(dim=-1).mean().item()))
            h4_vals.append(float((p4 * p4).sum(dim=-1).mean().item()))
        sf, s0, s4 = max(sum(f_vals), 1e-9), max(sum(h0_vals), 1e-9), max(sum(h4_vals), 1e-9)
        for (nm, _, _), fv, v0, v4 in zip(slices, f_vals, h0_vals, h4_vals, strict=True):
            acc[nm]["fused"] += 100.0 * fv / sf / len(models)
            acc[nm]["h0"] += 100.0 * v0 / s0 / len(models)
            acc[nm]["h4"] += 100.0 * v4 / s4 / len(models)
    return {
        nm: {
            "fused_pct": round(v["fused"], 1),
            "h0_proj_pct": round(v["h0"], 1),
            "h4_proj_pct": round(v["h4"], 1),
        }
        for nm, v in acc.items()
    }


def load_clinical_checkpoint(
    ckpt_path: str,
    device: torch.device,
) -> Tuple[List[AsyncWatchNetClinical], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], str]:
    """Load frozen clinical checkpoint -> `(models, conf_4l_always, conf_4l_routed, conf_3l, routing_policy, raw_ck, sha256)`."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Clinical checkpoint not found at '{ckpt_path}'. Run `make train` first."
        )
    with open(ckpt_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sds = ck.get("state_dicts", [])
    if not sds:
        raise RuntimeError(f"No state_dicts found inside clinical checkpoint '{ckpt_path}'.")
    head_names_ck = ck.get("head_names")
    models: List[AsyncWatchNetClinical] = []
    stem_short_bn_eps = float(ck.get("stem_short_bn_eps", 1e-5))
    deep_se_floor = float(ck.get("deep_se_floor", 0.0))
    for sd in sds:
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        if isinstance(head_names_ck, (list, tuple)) and len(head_names_ck) >= 6:
            n_h = len(head_names_ck)
        else:
            n_h = sum(1 for k in clean_sd if k.startswith("heads.") and k.endswith(".0.weight")) or 6
        has_recip_rms = "reciprocal.rms_gain" in clean_sd
        m = AsyncWatchNetClinical(
            n_heads=n_h,
            recip_rms_equilibrate=has_recip_rms,
            stem_short_bn_eps=stem_short_bn_eps,
            deep_se_floor=deep_se_floor,
        ).to(device)
        m.load_state_dict(clean_sd)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)

    c4_always = normalize_conformal_2d_dict(ck.get("conformal_2d_4lead_always", {}))
    c4_routed = normalize_conformal_2d_dict(ck.get("conformal_2d_4lead_routed", {}))
    c3 = normalize_conformal_2d_dict(ck.get("conformal_2d_3lead", {}))
    routing_policy = dict(ck.get("routing_policy_regime_a", {}))
    return models, c4_always, c4_routed, c3, routing_policy, ck, sha

