"""Neural network architectures and deterministic checkpoint loaders."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .progress import ProgressBar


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


def _make_single_lead_tower() -> nn.Sequential:
    return nn.Sequential(
        InceptionBlock1D(1, 48, stride=2, drop=0.05),
        InceptionBlock1D(48, 64, stride=2, drop=0.08),
        InceptionBlock1D(64, 96, stride=2, drop=0.10),
        InceptionBlock1D(96, 128, stride=2, drop=0.10),
        InceptionBlock1D(128, 192, stride=2, drop=0.12),
        InceptionBlock1D(192, 192, stride=1, drop=0.12),
    )


def _make_synchronous_backbone() -> nn.Sequential:
    return nn.Sequential(
        InceptionBlock1D(3, 48, stride=2, drop=0.05),
        InceptionBlock1D(48, 64, stride=2, drop=0.08),
        InceptionBlock1D(64, 96, stride=2, drop=0.10),
        InceptionBlock1D(96, 128, stride=2, drop=0.10),
        InceptionBlock1D(128, 192, stride=2, drop=0.12),
        InceptionBlock1D(192, 192, stride=1, drop=0.12),
    )


class AsyncWatchNet(nn.Module):
    """Primary shift-invariant 3-lead model: lead-specific Inception towers fused strictly post-attention pooling."""

    def __init__(self):
        super().__init__()
        self.t0 = _make_single_lead_tower()
        self.t1 = _make_single_lead_tower()
        self.t2 = _make_single_lead_tower()
        self.p0 = MultiHeadAttnPool1D(192)
        self.p1 = MultiHeadAttnPool1D(192)
        self.p2 = MultiHeadAttnPool1D(192)
        self.head = nn.Sequential(
            nn.Linear(192 * 2 * 3, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.t0(x[:, 0:1, :])
        f1 = self.t1(x[:, 1:2, :])
        f2 = self.t2(x[:, 2:3, :])
        cat = torch.cat(
            [self.p0(f0), f0.mean(-1), self.p1(f1), f1.mean(-1), self.p2(f2), f2.mean(-1)],
            dim=-1,
        )
        return self.head(cat).squeeze(-1)


class AsyncWatchNetUnipolar(nn.Module):
    """Shift-invariant 3-lead model trained on unipolar hospital (I, III, V2) strips with moment pooling."""

    def __init__(self):
        super().__init__()
        self.t0 = _make_single_lead_tower()
        self.t1 = _make_single_lead_tower()
        self.t2 = _make_single_lead_tower()
        self.head = nn.Sequential(
            nn.Linear(192 * 3 * 3, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _pool(f: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(f.float().var(-1, unbiased=True) + 1e-6).clamp(max=10.0).to(f.dtype)
        return torch.cat([f.mean(-1), f.amax(-1), std], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat(
            [self._pool(self.t0(x[:, 0:1, :])), self._pool(self.t1(x[:, 1:2, :])), self._pool(self.t2(x[:, 2:3, :]))],
            dim=-1,
        )
        return self.head(cat).squeeze(-1)


class SyncWatchNet(nn.Module):
    """Matched-backbone 250 Hz synchronous control for bipolar (I, III, CR2) 3.33 s windows."""

    def __init__(self):
        super().__init__()
        self.backbone = _make_synchronous_backbone()
        self.pool = MultiHeadAttnPool1D(192, n_heads=4)
        self.head = nn.Sequential(
            nn.Linear(192 * 2, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return self.head(torch.cat([self.pool(f), f.mean(-1)], dim=-1)).squeeze(-1)


class SyncWatchNetUnipolar(nn.Module):
    """Matched-backbone 250 Hz synchronous control for unipolar (I, III, V2) 10 s strips."""

    def __init__(self):
        super().__init__()
        self.backbone = _make_synchronous_backbone()
        self.head = nn.Sequential(
            nn.Linear(192 * 3, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        std = torch.sqrt(f.float().var(-1, unbiased=True) + 1e-6).clamp(max=10.0).to(f.dtype)
        pooled = torch.cat([f.mean(-1), f.amax(-1), std], dim=-1)
        return self.head(pooled).squeeze(-1)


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


class SEResNet1D(nn.Module):
    """100 Hz hospital reference classifier (12-lead, 3-lead, and 1-lead synchronous baseline)."""

    def __init__(self, in_ch: int = 12):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 48, 11, stride=2, padding=5, bias=False), nn.BatchNorm1d(48), nn.SiLU())
        self.layer1 = nn.Sequential(_ResBlock1D(48, 64, 2), _ResBlock1D(64, 64, 1))
        self.layer2 = nn.Sequential(_ResBlock1D(64, 128, 2), _ResBlock1D(128, 128, 1))
        self.layer3 = nn.Sequential(_ResBlock1D(128, 192, 2), _ResBlock1D(192, 192, 1))
        self.layer4 = nn.Sequential(_ResBlock1D(192, 256, 2), _ResBlock1D(256, 256, 1))
        self.head = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Dropout(0.25), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)).squeeze(-1)


def load_checkpoint(path: str, device: torch.device) -> Tuple[List[nn.Module], str]:
    """Load an ensemble checkpoint and auto-detect its architecture."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state_dicts = ckpt["state_dicts"] if isinstance(ckpt, dict) and "state_dicts" in ckpt else [ckpt]
    keys = set(state_dicts[0].keys())
    if any(k.startswith("p0.") for k in keys):
        cls, arch_name = AsyncWatchNet, "AsyncWatchNet"
    elif any(k.startswith("pool.") for k in keys):
        cls, arch_name = SyncWatchNet, "SyncWatchNet"
    elif any(k.startswith("backbone.") for k in keys):
        cls, arch_name = SyncWatchNetUnipolar, "SyncWatchNetUnipolar"
    else:
        cls, arch_name = AsyncWatchNetUnipolar, "AsyncWatchNetUnipolar"

    models: List[nn.Module] = []
    for sd in state_dicts:
        m = cls().to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models, arch_name


def load_sync_controls(path: str, device: torch.device) -> Tuple[List[nn.Module], List[nn.Module]]:
    """Load both unipolar (10 s) and bipolar (3.33 s) matched 250 Hz synchronous control ensembles."""
    ck = torch.load(path, map_location=device, weights_only=False)
    unipolar_models: List[nn.Module] = []
    for sd in ck["v2_state_dicts"]:
        m = SyncWatchNetUnipolar().to(device)
        m.load_state_dict(sd)
        m.eval()
        unipolar_models.append(m)
    bipolar_models: List[nn.Module] = []
    for sd in ck["cr2_state_dicts"]:
        m = SyncWatchNet().to(device)
        m.load_state_dict(sd)
        m.eval()
        bipolar_models.append(m)
    return unipolar_models, bipolar_models


@torch.no_grad()
def infer_ensemble(
    models: List[nn.Module],
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    desc: str | None = None,
) -> np.ndarray:
    """Run mean-probability inference across an ensemble with per-lead zero-mean centering in physical mV."""
    n_total = len(x_np)
    psum = np.zeros(n_total, dtype=np.float64)
    show_bar = desc is not None or (n_total * len(models) >= 8000)
    pbar = ProgressBar(total=n_total * len(models), desc=desc or "Ensemble inference", unit="ECGs") if show_bar else None
    try:
        for m in models:
            out = []
            for i in range(0, n_total, batch_size):
                xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
                xb = xb - xb.mean(dim=-1, keepdim=True)
                preds = torch.sigmoid(m(xb)).float().cpu().numpy()
                out.append(preds)
                if pbar is not None:
                    pbar.update(len(preds))
            psum += np.concatenate(out)
    finally:
        if pbar is not None:
            pbar.close()
    return (psum / len(models)).astype(np.float32)
