"""Reusable 1D ECG neural building blocks (Inception, anti-aliased towers, attention pooling, reciprocal lead interaction)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..signal.beats import BASE_PHYS_DIM, HL4_PHYS_IDX, VIRTUAL_BEAT_CHANNELS


class InceptionBlock1D(nn.Module):
    """Multi-scale parallel 1D Inception block (kernels 5, 11, 25, 49) with Squeeze-and-Excitation."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, drop: float = 0.10):
        super().__init__()
        b = c_out // 4
        self.bot = nn.Conv1d(c_in, b, 1, bias=False) if c_in > 1 else nn.Identity()
        cb = b if c_in > 1 else c_in
        self.b1 = nn.Conv1d(cb, b, 5, stride=stride, padding=2, bias=False)
        self.b2 = nn.Conv1d(cb, b, 11, stride=stride, padding=5, bias=False)
        self.b3 = nn.Conv1d(cb, b, 25, stride=stride, padding=12, bias=False)
        self.b4 = nn.Conv1d(cb, b, 49, stride=stride, padding=24, bias=False)
        self.bn = nn.BatchNorm1d(c_out)
        self.se1 = nn.Linear(c_out, max(c_out // 8, 8))
        self.se2 = nn.Linear(max(c_out // 8, 8), c_out)
        self.drop = nn.Dropout(drop)
        self.short = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bot(x)
        h = torch.cat([self.b1(z), self.b2(z), self.b3(z), self.b4(z)], dim=1)
        h = F.silu(self.bn(h))
        w = torch.sigmoid(self.se2(F.silu(self.se1(h.mean(-1))))).unsqueeze(-1)
        h = self.drop(h * w)
        return F.silu(h + self.short(x))


class MultiHeadAttnPool1D(nn.Module):
    """Spike-resistant, shift-invariant multi-head temporal attention pooling."""

    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.att = nn.Sequential(
            nn.Conv1d(dim, dim // 2, 1),
            nn.Tanh(),
            nn.Conv1d(dim // 2, n_heads, 1),
        )
        self.proj = nn.Linear(dim * n_heads, dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.att(h), dim=-1)
        pooled = torch.einsum("bht,bct->bhc", w, h).reshape(h.size(0), -1)
        return self.proj(pooled)


class _SEBlock1D(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(ch, max(ch // r, 8))
        self.fc2 = nn.Linear(max(ch // r, 8), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean(dim=-1))))).unsqueeze(-1)


class _ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, drop: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = _SEBlock1D(c_out)
        self.drop = nn.Dropout(drop)
        self.short = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.bn1(self.conv1(x))))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.short(x))


class InceptionBlock1DAntiAliased(nn.Module):
    """Multi-scale 1D Inception block with anti-aliased `AvgPool1d(2)` skip connections."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, drop: float = 0.10):
        super().__init__()
        self.stride = int(stride)
        b = c_out // 4
        self.bot = nn.Conv1d(c_in, b, 1, bias=False) if c_in > 1 else nn.Identity()
        cb = b if c_in > 1 else c_in
        self.b1 = nn.Conv1d(cb, b, 5, stride=stride, padding=2, bias=False)
        self.b2 = nn.Conv1d(cb, b, 11, stride=stride, padding=5, bias=False)
        self.b3 = nn.Conv1d(cb, b, 25, stride=stride, padding=12, bias=False)
        self.b4 = nn.Conv1d(cb, b, 49, stride=stride, padding=24, bias=False)
        self.bn = nn.BatchNorm1d(c_out)
        self.se1 = nn.Linear(c_out, max(c_out // 8, 8))
        self.se2 = nn.Linear(max(c_out // 8, 8), c_out)
        self.drop = nn.Dropout(drop)
        self.short = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=1, bias=False),
                nn.BatchNorm1d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bot(x)
        h = torch.cat([self.b1(z), self.b2(z), self.b3(z), self.b4(z)], dim=1)
        h = F.silu(self.bn(h))
        w = torch.sigmoid(self.se2(F.silu(self.se1(h.mean(-1))))).unsqueeze(-1)
        h = self.drop(h * w)
        xs = x
        if self.stride > 1:
            xs = F.avg_pool1d(xs, kernel_size=self.stride, stride=self.stride, ceil_mode=True)
        if len(self.short) > 0:
            xs = self.short(xs)
        if xs.shape[-1] != h.shape[-1]:
            xs = xs[..., : h.shape[-1]]
        return F.silu(h + xs)


def make_single_lead_tower() -> nn.Sequential:
    """Single-lead tower keeping 4x `stride=2` stages (`832 -> 52` frames = `64 ms/frame`)."""
    return nn.Sequential(
        InceptionBlock1DAntiAliased(1, 48, stride=2, drop=0.05),
        InceptionBlock1DAntiAliased(48, 64, stride=2, drop=0.08),
        InceptionBlock1DAntiAliased(64, 96, stride=2, drop=0.10),
        InceptionBlock1DAntiAliased(96, 128, stride=2, drop=0.10),
        InceptionBlock1DAntiAliased(128, 192, stride=1, drop=0.12),
        InceptionBlock1DAntiAliased(192, 192, stride=1, drop=0.12),
    )


class ReciprocalLeadInteractionBlock(nn.Module):
    """Dual-mode 3/4-lead cross-attention with exact `key_padding_mask` + all 6 nonlinear pairwise interactions."""

    def __init__(
        self,
        in_dim: int = 384,
        token_dim: int = 128,
        n_heads: int = 4,
        drop: float = 0.15,
        rms_equilibrate: bool = True,
    ):
        super().__init__()
        self.rms_equilibrate = bool(rms_equilibrate)
        self.proj = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(in_dim, token_dim), nn.LayerNorm(token_dim), nn.SiLU())
                for _ in range(4)
            ]
        )
        self.lead_pos = nn.Parameter(torch.zeros(1, 4, token_dim))
        nn.init.normal_(self.lead_pos, std=0.02)
        self.attn = nn.MultiheadAttention(token_dim, n_heads, dropout=drop, batch_first=True)
        self.norm1 = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(token_dim * 2, token_dim),
            nn.Dropout(drop),
        )
        self.norm2 = nn.LayerNorm(token_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(token_dim * 16, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        if self.rms_equilibrate:
            self.rms_gain = nn.Parameter(torch.ones(192))

    def forward(
        self,
        e0: torch.Tensor,
        e1: torch.Tensor,
        e2: torch.Tensor,
        e3: torch.Tensor,
        has_lead4: torch.Tensor,
    ) -> torch.Tensor:
        hl4 = has_lead4.to(e0.dtype).view(-1, 1)
        u0 = self.proj[0](e0)
        u1 = self.proj[1](e1)
        u2 = self.proj[2](e2)
        u3 = self.proj[3](e3) * hl4
        tokens = torch.stack([u0, u1, u2, u3], dim=1) + self.lead_pos

        pad_mask = torch.zeros((e0.shape[0], 4), dtype=torch.bool, device=e0.device)
        pad_mask[:, 3] = has_lead4 <= 0.5
        att_out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=pad_mask, need_weights=False)
        h = self.norm1(tokens + att_out)
        h = self.norm2(h + self.ffn(h))

        h0, h1, h2 = h[:, 0, :], h[:, 1, :], h[:, 2, :]
        h3 = h[:, 3, :] * hl4

        abs_01 = (h0 - h1).abs()
        abs_21 = (h2 - h1).abs()
        abs_20 = (h2 - h0).abs()
        abs_30 = (h3 - h0).abs() * hl4
        abs_31 = (h3 - h1).abs() * hl4
        abs_32 = (h3 - h2).abs() * hl4

        prod_01 = h0 * h1
        prod_21 = h2 * h1
        prod_20 = h2 * h0
        prod_30 = (h3 * h0) * hl4
        prod_31 = (h3 * h1) * hl4
        prod_32 = (h3 * h2) * hl4

        cat_h = torch.cat(
            [
                h0, h1, h2, h3,
                abs_01, abs_21, abs_20, abs_30, abs_31, abs_32,
                prod_01, prod_21, prod_20, prod_30, prod_31, prod_32,
            ],
            dim=-1,
        )
        if not self.rms_equilibrate:
            return self.out_proj(cat_h)
        # Apply RMS equilibration before Dropout so dropped zeros do not skew the norm.
        out = self.out_proj[2](self.out_proj[1](self.out_proj[0](cat_h)))
        rms = torch.sqrt((out * out).mean(dim=-1, keepdim=True) + 1e-5)
        return self.out_proj[3]((out / rms) * self.rms_gain.to(out.dtype))




class RMSBalancedPhysEncoder(nn.Module):
    """Un-starved `Slab D` biophysical encoder (`BatchNorm1d` input standardization + RMS energy equilibration)."""

    def __init__(self, in_dim: int = BASE_PHYS_DIM, out_dim: int = 112, drop: float = 0.10):
        super().__init__()
        self.in_bn = nn.BatchNorm1d(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(160, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.rms_gain = nn.Parameter(torch.ones(out_dim))

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        # BatchNorm1d requires batch_size > 1 during training; skip BN stat update cleanly on singleton batches
        if self.training and phi.shape[0] > 1:
            x = self.in_bn(phi.float()).to(phi.dtype)
        else:
            x = F.batch_norm(
                phi.float(),
                self.in_bn.running_mean,
                self.in_bn.running_var,
                self.in_bn.weight,
                self.in_bn.bias,
                training=False,
                eps=self.in_bn.eps,
            ).to(phi.dtype)
        # Bypass BatchNorm1d on binary `hl4` indicator (index 106 = log1p(hl4*3)) so pure ALL_3L/ALL_4L
        # training batches can never collapse running_var[106] to subnormal ~5.6e-45.
        if phi.shape[-1] > HL4_PHYS_IDX:
            hl4_centered = phi[:, HL4_PHYS_IDX : HL4_PHYS_IDX + 1] - (0.5 * math.log1p(3.0))
            x = torch.cat([x[:, :HL4_PHYS_IDX], hl4_centered.to(x.dtype), x[:, HL4_PHYS_IDX + 1 :]], dim=-1)
        h = self.net(x)
        rms = torch.sqrt((h * h).mean(dim=-1, keepdim=True) + 1e-5)
        return (h / rms) * self.rms_gain.to(h.dtype)


class Virtual8LeadBeatEncoder(nn.Module):
    """Un-starved `Slab C` 800 ms QRS-onset median-beat CNN with explicit RMS energy equilibration."""

    def __init__(self, in_ch: int = VIRTUAL_BEAT_CHANNELS, out_dim: int = 192, drop: float = 0.18):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 48, kernel_size=7, padding=3),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.skip1 = nn.Sequential(nn.AvgPool1d(2, stride=2), nn.Conv1d(48, 64, kernel_size=1))

        self.block2 = nn.Sequential(
            nn.Conv1d(64, 96, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.skip2 = nn.Sequential(nn.AvgPool1d(2, stride=2), nn.Conv1d(64, 96, kernel_size=1))

        self.proj = nn.Sequential(
            nn.Linear(96 * 5 + 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.rms_gain = nn.Parameter(torch.ones(out_dim))

    def forward(self, beats_10: torch.Tensor, lead_sqi: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(beats_10)
        h1 = F.silu(self.block1(h0) + self.skip1(h0))
        h2 = F.silu(self.block2(h1) + self.skip2(h1))

        t_out = h2.shape[-1]
        qrs_j = h2[:, :, min(10, t_out - 2) : min(20, t_out)]
        st_t = h2[:, :, min(16, t_out - 2) : min(47, t_out)]
        pooled = torch.cat(
            [
                h2.mean(dim=-1),
                qrs_j.mean(dim=-1),
                qrs_j.amax(dim=-1),
                st_t.mean(dim=-1),
                st_t.amax(dim=-1),
                lead_sqi.to(h2.dtype),
            ],
            dim=-1,
        )
        h = self.proj(pooled)
        rms = torch.sqrt((h * h).mean(dim=-1, keepdim=True) + 1e-5)
        return (h / rms) * self.rms_gain.to(h.dtype)

