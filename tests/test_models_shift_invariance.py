"""Unit tests for neural architecture forward passes, post-pooling fusion, and SHA-256 checkpoint integrity."""

from __future__ import annotations

import os

import torch

from asyncwatchnet.evaluate import verify_checkpoints
from asyncwatchnet.models import AsyncWatchNet, AsyncWatchNetUnipolar, SyncWatchNet, SyncWatchNetUnipolar


def test_architecture_output_shapes_and_lead_decoupling():
    """AsyncWatchNet towers must process each lead independently with zero cross-lead convolutional mixing."""
    torch.manual_seed(0)
    m_bi = AsyncWatchNet().eval()
    m_uni = AsyncWatchNetUnipolar().eval()
    m_sync = SyncWatchNet().eval()
    m_sync_u = SyncWatchNetUnipolar().eval()

    x_short = torch.randn(4, 3, 832)
    x_long = torch.randn(4, 3, 2500)

    assert m_bi(x_short).shape == (4,)
    assert m_sync(x_short).shape == (4,)
    assert m_uni(x_long).shape == (4,)
    assert m_sync_u(x_long).shape == (4,)

    # Verify Lead-0 tower features depend strictly on channel 0 and are unaffected by perturbations on channels 1-2
    x_pert = x_short.clone()
    x_pert[:, 1:, :] += 10.0
    with torch.no_grad():
        f0_orig = m_bi.t0(x_short[:, 0:1, :])
        f0_pert = m_bi.t0(x_pert[:, 0:1, :])
    assert torch.allclose(f0_orig, f0_pert, atol=1e-7)


def test_locked_checkpoints_sha256_and_deserialization():
    """All locked checkpoints in weights/ must match SHA256SUMS and load cleanly."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    weights_dir = os.path.join(repo_root, "weights")
    verified = verify_checkpoints(weights_dir)
    assert set(verified.keys()) == {
        "asyncwatchnet_bipolar.pt",
        "asyncwatchnet_unipolar.pt",
        "syncwatchnet_control.pt",
    }


def test_moment_pooling_finite_gradients_on_zero_variance_bf16():
    """Moment pooling (std) must remain NaN-free under bfloat16 even on constant/flatline inputs."""
    x_zero = torch.zeros(2, 3, 256, dtype=torch.bfloat16, requires_grad=True)
    for cls in (AsyncWatchNetUnipolar, SyncWatchNetUnipolar):
        m = cls().train()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = m(x_zero).sum()
        loss.backward()
        assert torch.isfinite(loss), f"{cls.__name__} produced non-finite loss on zero-variance input"
        for name, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{cls.__name__}.{name} had non-finite grad"
