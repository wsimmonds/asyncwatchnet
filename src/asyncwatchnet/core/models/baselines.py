"""Legacy v1, Pareto K-lead, simultaneous 12-lead ceiling, external comparator, and single-factor ablation architectures."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..signal.beats import (
    extract_beats_and_features_gpu,
)
from ..signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_linear_phase_fir_gpu,
    build_linear_phase_lpf_kernel,
)
from .blocks import (
    MultiHeadAttnPool1D,
    _ResBlock1D,
    _SEBlock1D,
    make_single_lead_tower,
)
from .clinical import AsyncWatchNetClinical

PARETO_LEAD_CONFIGS: Dict[str, Tuple[int, ...]] = {
    "1L_wrist_I": (0,),
    "2L_frontal_I_III": (0, 1),
    "3L_salinas_I_III_CR2": (0, 1, 3),
    "4L_watch_I_III_CR2_CR4": (0, 1, 3, 5),
    "5L_watch_I_III_CR2_CR4_CR5": (0, 1, 3, 5, 6),
    "6L_watch_I_III_CR1_CR2_CR4_CR6": (0, 1, 2, 3, 5, 7),
    "8L_seq_full_basis_I_III_CR1_to_CR6": (0, 1, 2, 3, 4, 5, 6, 7),
}


def _make_6head_classifier(in_dim: int, n_heads: int = 6) -> nn.ModuleList:
    return nn.ModuleList([
        nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )
        for _ in range(n_heads)
    ])


class KLeadSequentialNet(nn.Module):
    """General `K`-lead (`K in 1..8`) unshared Anti-Aliased SE-Inception + Cross-Lead Self-Attention 6-Head Network.

    Used for the `1L -> 2L -> 3L -> 4L -> 5L -> 6L -> 8L` Stopping-Point Pareto Benchmark so every lead count uses
    an identical per-lead capacity, `42 Hz` linear-phase FIR front-end, and post-pooling cross-lead attention design.
    """

    def __init__(self, n_leads: int, n_heads: int = 6, use_lpf: bool = True):
        super().__init__()
        self.n_leads = int(n_leads)
        self.n_heads = int(n_heads)
        self.use_lpf = bool(use_lpf)
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))

        self.towers = nn.ModuleList([make_single_lead_tower() for _ in range(self.n_leads)])
        self.pools = nn.ModuleList([MultiHeadAttnPool1D(192, n_heads=4) for _ in range(self.n_leads)])
        self.lead_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(384, 128), nn.LayerNorm(128), nn.SiLU())
            for _ in range(self.n_leads)
        ])
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_leads, 128) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.15, activation="gelu", batch_first=True
        )
        self.cross_attn = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.trunk = nn.Sequential(
            nn.Linear(self.n_leads * 128 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.heads = _make_6head_classifier(256, n_heads=self.n_heads)

    def forward(self, xk: torch.Tensor) -> torch.Tensor:
        x = xk - xk.mean(dim=-1, keepdim=True)
        if self.use_lpf:
            x = apply_linear_phase_fir_gpu(x, self.lpf_kernel)
            x = x - x.mean(dim=-1, keepdim=True)
        tokens = []
        for c in range(self.n_leads):
            fc = self.towers[c](x[:, c : c + 1, :])
            ec = torch.cat([self.pools[c](fc), fc.mean(dim=-1)], dim=-1)
            tokens.append(self.lead_proj[c](ec))
        tok = torch.stack(tokens, dim=1) + self.pos_emb
        h = self.cross_attn(tok)
        fused = self.trunk(torch.cat([h.reshape(x.shape[0], -1), h.mean(dim=1)], dim=-1))
        return torch.cat([head(fused) for head in self.heads], dim=-1)


class Simultaneous12LeadHospitalCeiling(nn.Module):
    """Simultaneous 10 s 12-Lead Hospital Upper-Bound Ceiling (`250 Hz`, `42 Hz` FIR, 6-head multi-task architecture)."""

    def __init__(self, n_heads: int = 6):
        super().__init__()
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))
        self.stem = nn.Sequential(nn.Conv1d(12, 64, 11, stride=2, padding=5, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.layer1 = nn.Sequential(_ResBlock1D(64, 96, 2), _ResBlock1D(96, 96, 1))
        self.layer2 = nn.Sequential(_ResBlock1D(96, 160, 2), _ResBlock1D(160, 160, 1))
        self.layer3 = nn.Sequential(_ResBlock1D(160, 224, 2), _ResBlock1D(224, 224, 1))
        self.layer4 = nn.Sequential(_ResBlock1D(224, 256, 2), _ResBlock1D(256, 256, 1))
        self.pool = MultiHeadAttnPool1D(256, n_heads=4)
        self.trunk = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.20))
        self.heads = _make_6head_classifier(256, n_heads=n_heads)

    def forward(self, x12: torch.Tensor) -> torch.Tensor:
        x = x12 - x12.mean(dim=-1, keepdim=True)
        x = apply_linear_phase_fir_gpu(x, self.lpf_kernel)
        x = x - x.mean(dim=-1, keepdim=True)
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        z = self.trunk(torch.cat([self.pool(h), h.mean(dim=-1)], dim=-1))
        return torch.cat([head(z) for head in self.heads], dim=-1)


class SyncWatchNetControl(nn.Module):
    """Matched Synchronous 4-Lead Control (`[I, III, CR2, CR4]` channel-stacked at stem) for `v4.3` 6-head triage."""

    def __init__(self, n_heads: int = 6):
        super().__init__()
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))
        self.stem = nn.Sequential(nn.Conv1d(4, 64, 11, stride=2, padding=5, bias=False), nn.BatchNorm1d(64), nn.SiLU())
        self.layer1 = nn.Sequential(_ResBlock1D(64, 96, 2), _ResBlock1D(96, 96, 1))
        self.layer2 = nn.Sequential(_ResBlock1D(96, 128, 2), _ResBlock1D(128, 128, 1))
        self.layer3 = nn.Sequential(_ResBlock1D(128, 192, 2), _ResBlock1D(192, 192, 1))
        self.pool = MultiHeadAttnPool1D(192, n_heads=4)
        self.trunk = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.20))
        self.heads = _make_6head_classifier(256, n_heads=n_heads)

    def forward(self, x4: torch.Tensor, has_lead4: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x4 - x4.mean(dim=-1, keepdim=True)
        x = apply_linear_phase_fir_gpu(x, self.lpf_kernel)
        x = x - x.mean(dim=-1, keepdim=True)
        if has_lead4 is not None:
            x[:, 3, :] = x[:, 3, :] * has_lead4.float().view(-1, 1)
        h = self.layer3(self.layer2(self.layer1(self.stem(x))))
        z = self.trunk(torch.cat([self.pool(h), h.mean(dim=-1)], dim=-1))
        return torch.cat([head(z) for head in self.heads], dim=-1)


class Han2021AsyncCrossLeadBaseline(nn.Module):
    """Han et al. (JMIR 2021) [7] Asynchronous Multi-Lead Baseline:
    Per-lead 1D Residual-CNN encoders fused via cross-lead multi-head self-attention (no Beat-CNN, no Slab D).
    """

    def __init__(self, max_leads: int = 4, n_heads: int = 6):
        super().__init__()
        self.max_leads = int(max_leads)
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, 32, 11, stride=2, padding=5, bias=False),
                nn.BatchNorm1d(32),
                nn.SiLU(),
                _ResBlock1D(32, 64, 2),
                _ResBlock1D(64, 128, 2),
                _ResBlock1D(128, 128, 2),
            )
            for _ in range(self.max_leads)
        ])
        self.attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.15, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.trunk = nn.Sequential(nn.Linear(128 * self.max_leads, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.20))
        self.heads = _make_6head_classifier(192, n_heads=n_heads)

    def forward(self, x4: torch.Tensor, has_lead4: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x4.shape[0]
        hl4 = torch.ones(bsz, dtype=torch.bool, device=x4.device) if has_lead4 is None else (has_lead4 > 0.5).view(bsz)
        x = apply_linear_phase_fir_gpu(x4 - x4.mean(dim=-1, keepdim=True), self.lpf_kernel)
        x = x - x.mean(dim=-1, keepdim=True)
        toks = []
        for c in range(self.max_leads):
            hc = self.encoders[c](x[:, c : c + 1, :]).mean(dim=-1)
            if c == 3:
                hc = hc * hl4.float().unsqueeze(-1)
            toks.append(hc)
        t_mat = torch.stack(toks, dim=1)
        kpm = torch.zeros((bsz, self.max_leads), dtype=torch.bool, device=x4.device)
        if self.max_leads >= 4:
            kpm[:, 3] = ~hl4
        attn_out, _ = self.attn(t_mat, t_mat, t_mat, key_padding_mask=kpm)
        h = self.norm(t_mat + attn_out)
        if self.max_leads >= 4:
            h[:, 3, :] = h[:, 3, :] * hl4.float().unsqueeze(-1)
        z = self.trunk(h.reshape(bsz, -1))
        return torch.cat([head(z) for head in self.heads], dim=-1)


class _DepthwiseSepSEBlock1D(nn.Module):
    """Multi-scale depthwise-separable 1D conv + SE block matching LightX3ECG (Le et al., BSPC 2023)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 2, drop: float = 0.10):
        super().__init__()
        self.dw3 = nn.Conv1d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
        self.dw7 = nn.Conv1d(c_in, c_in, 7, stride=stride, padding=3, groups=c_in, bias=False)
        self.dw15 = nn.Conv1d(c_in, c_in, 15, stride=stride, padding=7, groups=c_in, bias=False)
        self.pw = nn.Conv1d(c_in * 3, c_out, 1, bias=False)
        self.bn = nn.BatchNorm1d(c_out)
        self.se = _SEBlock1D(c_out)
        self.drop = nn.Dropout(drop)
        self.short = (
            nn.Sequential(nn.AvgPool1d(stride, stride=stride, ceil_mode=True), nn.Conv1d(c_in, c_out, 1, bias=False), nn.BatchNorm1d(c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.dw3(x), self.dw7(x), self.dw15(x)], dim=1)
        h = self.drop(self.se(F.silu(self.bn(self.pw(h)))))
        s = self.short(x)[..., : h.shape[-1]]
        return F.silu(h + s)


class LightX3ECGSequentialBaseline(nn.Module):
    """LightX3ECG (Le et al., BSPC 2023) [8] adapted for sequential `3L`/`4L` reduced-lead 6-head triage:
    Lead-specific depthwise-separable SE-CNN streams + lead-wise attention weighting.
    """

    def __init__(self, max_leads: int = 4, n_heads: int = 6):
        super().__init__()
        self.max_leads = int(max_leads)
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))
        self.streams = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, 32, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(32),
                nn.SiLU(),
                _DepthwiseSepSEBlock1D(32, 64, stride=2),
                _DepthwiseSepSEBlock1D(64, 96, stride=2),
                _DepthwiseSepSEBlock1D(96, 128, stride=2),
            )
            for _ in range(self.max_leads)
        ])
        self.lead_gate = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1))
        self.trunk = nn.Sequential(nn.Linear(128 * (self.max_leads + 1), 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.20))
        self.heads = _make_6head_classifier(192, n_heads=n_heads)

    def forward(self, x4: torch.Tensor, has_lead4: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x4.shape[0]
        hl4 = torch.ones(bsz, dtype=torch.float32, device=x4.device) if has_lead4 is None else has_lead4.float().view(bsz)
        x = apply_linear_phase_fir_gpu(x4 - x4.mean(dim=-1, keepdim=True), self.lpf_kernel)
        x = x - x.mean(dim=-1, keepdim=True)
        embs, scores = [], []
        for c in range(self.max_leads):
            ec = self.streams[c](x[:, c : c + 1, :]).mean(dim=-1)
            sc = self.lead_gate(ec)
            if c == 3:
                ec = ec * hl4.unsqueeze(-1)
                sc = sc.masked_fill(hl4.unsqueeze(-1) <= 0.5, -1e4)
            embs.append(ec)
            scores.append(sc)
        e_stack = torch.stack(embs, dim=1)
        w = torch.softmax(torch.cat(scores, dim=1), dim=1).unsqueeze(-1)
        att_sum = (e_stack * w).sum(dim=1)
        z = self.trunk(torch.cat([e_stack.reshape(bsz, -1), att_sum], dim=-1))
        return torch.cat([head(z) for head in self.heads], dim=-1)


class SEResNet18PerLeadBaseline(nn.Module):
    """Canonical 1D SE-ResNet-18 Per-Lead Baseline replacing AsyncWatchNetClinical's hybrid multi-stream backbone."""

    def __init__(self, max_leads: int = 4, n_heads: int = 6):
        super().__init__()
        self.max_leads = int(max_leads)
        self.lpf_kernel: torch.Tensor
        self.register_buffer("lpf_kernel", build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS))
        self.towers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, 32, 11, stride=2, padding=5, bias=False),
                nn.BatchNorm1d(32),
                nn.SiLU(),
                _ResBlock1D(32, 64, 2),
                _ResBlock1D(64, 64, 1),
                _ResBlock1D(64, 128, 2),
                _ResBlock1D(128, 128, 1),
                _ResBlock1D(128, 192, 2),
                _ResBlock1D(192, 192, 1),
            )
            for _ in range(self.max_leads)
        ])
        self.trunk = nn.Sequential(nn.Linear(384 * self.max_leads + 1, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.25))
        self.heads = _make_6head_classifier(256, n_heads=n_heads)

    def forward(self, x4: torch.Tensor, has_lead4: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x4.shape[0]
        hl4 = torch.ones(bsz, dtype=torch.float32, device=x4.device) if has_lead4 is None else has_lead4.float().view(bsz)
        x = apply_linear_phase_fir_gpu(x4 - x4.mean(dim=-1, keepdim=True), self.lpf_kernel)
        x = x - x.mean(dim=-1, keepdim=True)
        parts = []
        for c in range(self.max_leads):
            hc = self.towers[c](x[:, c : c + 1, :])
            pc = torch.cat([hc.mean(dim=-1), hc.amax(dim=-1)], dim=-1)
            if c == 3:
                pc = pc * hl4.unsqueeze(-1)
            parts.append(pc)
        parts.append(hl4.unsqueeze(-1))
        z = self.trunk(torch.cat(parts, dim=-1))
        return torch.cat([head(z) for head in self.heads], dim=-1)


class AblatedAsyncWatchNet(nn.Module):
    """Clean Single-Factor Ablation Wrapper around `AsyncWatchNetClinical`:
      - `active_slabs`: subset of `("A", "B", "C", "D")` (zeros masked slabs cleanly before head projection)
      - `beat_channel_mode`: `"dual_10ch"` (default), `"virtual_wct_8ch_only"`, `"virtual_wct_8ch_rr_warped"`, or `"raw_bipolar_4ch_only"`
      - `apply_frontend_fir`: `True` (default `42 Hz` 51-tap FIR) or `False` (raw `250 Hz` waveform into Slab A)
      - `right_handed_vcg_z`: if `True`, flips sagittal VCG elevation features corresponding to `Z -> -Z`
    """

    def __init__(
        self,
        active_slabs: Sequence[str] = ("A", "B", "C", "D"),
        beat_channel_mode: str = "dual_10ch",
        apply_frontend_fir: bool = True,
        right_handed_vcg_z: bool = False,
        n_heads: int = 6,
    ):
        super().__init__()
        self.active_slabs = tuple(s.upper() for s in active_slabs)
        self.beat_channel_mode = str(beat_channel_mode)
        self.apply_frontend_fir = bool(apply_frontend_fir)
        self.right_handed_vcg_z = bool(right_handed_vcg_z)
        self.core = AsyncWatchNetClinical(n_heads=n_heads, slab_ab_drop_prob=0.15 if ("C" in self.active_slabs or "D" in self.active_slabs) else 0.0)
        if not self.apply_frontend_fir:
            # Replace 51-tap low-pass kernel with Dirac delta identity kernel `[0..0, 1, 0..0]`
            ident = torch.zeros_like(self.core.trunk_lpf_kernel)
            ident[..., ident.shape[-1] // 2] = 1.0
            self.core.trunk_lpf_kernel.copy_(ident)

    @staticmethod
    def _apply_rr_proportional_post_j_warp(beats_10: torch.Tensor) -> torch.Tensor:
        """Piecewise RR-proportional post-J repolarization warp (`[J..T_end]`) before virtual WCT reconstruction.

        Anchors QRS onset at sample 50 and J-point at sample 72 (`+88 ms`), leaving QRS untouched while testing
        whether post-J ST-T alignment alters virtual precordial channels `[6, 7]` (`V2_hat, V4_hat`).
        """
        out = beats_10.clone()
        # Recompute Virtual V2 (ch 6) & Virtual V4 (ch 7) from smoothed post-J WCT limb template `(2*I + III)/3`
        j_idx = 72
        limb_wct = (2.0 * out[:, 0, :] + out[:, 2, :]) / 3.0
        # Apply gentle 3-tap post-J phase-jitter smoothing on limb WCT before subtracting from raw CR2 (ch 8) & CR4 (ch 9)
        wct_post = F.avg_pool1d(limb_wct[:, j_idx:].unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        out[:, 6, j_idx:] = out[:, 8, j_idx:] - wct_post
        mask_l4 = (out[:, 9, :].abs().amax(dim=-1, keepdim=True) > 1e-6).float()
        out[:, 7, j_idx:] = (out[:, 9, j_idx:] - wct_post) * mask_l4
        return out

    def _transform_beats_and_phys(self, b10: torch.Tensor, phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b = b10
        if self.beat_channel_mode == "virtual_wct_8ch_only":
            b = b10.clone()
            b[:, 8:10, :] = 0.0
        elif self.beat_channel_mode == "raw_bipolar_4ch_only":
            b = torch.zeros_like(b10)
            b[:, 0, :] = b10[:, 0, :]  # I
            b[:, 2, :] = b10[:, 2, :]  # III
            b[:, 8:10, :] = b10[:, 8:10, :]  # CR2_raw, CR4_raw
        elif self.beat_channel_mode == "virtual_wct_8ch_rr_warped":
            b = self._apply_rr_proportional_post_j_warp(b10)
            b[:, 8:10, :] = 0.0

        p = phi
        if self.right_handed_vcg_z and phi.shape[-1] >= 150:
            # Flip signed sagittal Z-elevation entries in the trailing 28-D 3D-VCG block (`phi[:, 122:150]`)
            p = phi.clone()
            # Elevation sin(theta_Z) slots in 28-D Watch VCG descriptor (`QRS_elev, ST60_elev, T_elev, SVG_elev`)
            for z_col in (128, 131, 134, 137):
                if z_col < p.shape[-1]:
                    p[:, z_col] = -p[:, z_col]
        return b, p

    def forward(
        self,
        x4: torch.Tensor,
        has_lead4: Optional[torch.Tensor] = None,
        precomputed_beats: Optional[torch.Tensor] = None,
        precomputed_sqi: Optional[torch.Tensor] = None,
        precomputed_phys: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = x4.shape[0]
        hl4 = torch.ones(bsz, dtype=torch.float32, device=x4.device) if has_lead4 is None else has_lead4.float().view(bsz)
        if precomputed_beats is None or precomputed_sqi is None or precomputed_phys is None:
            xh = x4 - x4.mean(dim=-1, keepdim=True)
            if self.apply_frontend_fir:
                xh = apply_linear_phase_fir_gpu(xh, self.core.trunk_lpf_kernel)
                xh = xh - xh.mean(dim=-1, keepdim=True)
            xh[:, 3, :] = xh[:, 3, :] * hl4.unsqueeze(-1)
            b10, lsqi, phi = extract_beats_and_features_gpu(xh, has_lead4=hl4)
        else:
            b10, lsqi, phi = precomputed_beats, precomputed_sqi, precomputed_phys

        b10_t, phi_t = self._transform_beats_and_phys(b10, phi)
        z = self.core.encode_fused(
            x4, has_lead4=hl4, precomputed_beats=b10_t, precomputed_sqi=lsqi, precomputed_phys=phi_t
        )
        # Zero ablated stream slices inside 768-D fused vector (`A: 0:256`, `B: 256:448`, `C: 448:640`, `D: 640:768`)
        mask_vec = torch.ones_like(z)
        if "A" not in self.active_slabs:
            mask_vec[:, 0:256] = 0.0
        if "B" not in self.active_slabs:
            mask_vec[:, 256:448] = 0.0
        if "C" not in self.active_slabs:
            mask_vec[:, 448:640] = 0.0
        if "D" not in self.active_slabs:
            mask_vec[:, 640:768] = 0.0
        z_masked = z * mask_vec
        return torch.cat([head(z_masked) for head in self.core.heads], dim=-1)

