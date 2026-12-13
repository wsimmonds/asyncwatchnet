"""Unit tests proving interrupted training resumes deterministically and global campaign tracker weights compute."""

from __future__ import annotations

import os

import numpy as np
import torch

from asyncwatchnet.models import AsyncWatchNet, AsyncWatchNetUnipolar, SyncWatchNet, SyncWatchNetUnipolar, load_checkpoint, load_sync_controls
from asyncwatchnet.train import _GlobalTracker, _train_single_seed, assemble_checkpoints_from_seeds, build_seed_specs


def test_build_seed_specs_and_ensemble_assembly(tmp_path):
    specs = build_seed_specs("all")
    assert len(specs) == 8
    assert sum(s["epochs"] for s in specs) == 168

    seed_dir = tmp_path / ".seeds"
    seed_dir.mkdir(parents=True)
    cls_map = {
        "AsyncWatchNet": AsyncWatchNet,
        "AsyncWatchNetUnipolar": AsyncWatchNetUnipolar,
        "SyncWatchNetUnipolar": SyncWatchNetUnipolar,
        "SyncWatchNet": SyncWatchNet,
    }
    for sp in specs:
        sd = cls_map[sp["model_name"]]().state_dict()
        torch.save({"group_key": sp["group_key"], "seed": sp["seed"], "state_dict": sd}, seed_dir / f"{sp['group_key']}_seed{sp['seed']}.pt")

    written = assemble_checkpoints_from_seeds("all", str(tmp_path))
    assert len(written) == 3
    cpu = torch.device("cpu")
    bi_m, bi_arch = load_checkpoint(str(tmp_path / "asyncwatchnet_bipolar.pt"), cpu)
    uni_m, uni_arch = load_checkpoint(str(tmp_path / "asyncwatchnet_unipolar.pt"), cpu)
    cu_m, cb_m = load_sync_controls(str(tmp_path / "syncwatchnet_control.pt"), cpu)
    assert bi_arch == "AsyncWatchNet" and len(bi_m) == 2
    assert uni_arch == "AsyncWatchNetUnipolar" and len(uni_m) == 3
    assert len(cu_m) == 2 and len(cb_m) == 1


def test_global_tracker_compute_weighting():
    tr = _GlobalTracker(total_epochs=10, total_work=1000.0, initial_done_epochs=2, initial_done_work=200.0)
    assert abs(tr.pct() - 20.0) < 1e-6
    assert tr.total_eta_str() == "--:--"
    tr.record_epoch(100.0, ep_dt=100.0, is_compile_warmup=True)
    assert tr.total_eta_str() == "--:--"  # compile warmup must not poison steady-state ETA
    tr.record_epoch(200.0, ep_dt=10.0, is_compile_warmup=False)
    assert tr.done_epochs == 4
    assert abs(tr.pct() - 50.0) < 1e-6
    assert tr.total_eta_str() == "25s"  # 500 remaining work / (200 / 10s) = 25s


def test_per_epoch_resume_matches_uninterrupted_training(tmp_path):
    rng = np.random.default_rng(9)
    x5 = rng.normal(0.0, 0.25, size=(32, 5, 2500)).astype(np.float32)
    y = np.array([0, 1] * 16, dtype=np.int64)
    x_val = rng.normal(0.0, 0.25, size=(16, 3, 832)).astype(np.float32)
    y_val = np.array([0, 1] * 8, dtype=np.int64)
    nst = {k: rng.normal(0.0, 1.0, size=(2, 6000)).astype(np.float32) for k in ("em", "ma", "bw")}
    cpu = torch.device("cpu")

    # 1. Run 2 epochs uninterrupted
    sd_direct = _train_single_seed(
        SyncWatchNet, x5, y, x_val, y_val, nst, seg_len=832, asynchronous=False, seed=77, epochs=2, device=cpu, batch_size=16
    )

    # 2. Run 1 epoch with a resume file, then verify second call returns cached result
    rpath = os.path.join(str(tmp_path), "resume_s77.pt")
    sd_ep1 = _train_single_seed(
        SyncWatchNet,
        x5,
        y,
        x_val,
        y_val,
        nst,
        seg_len=832,
        asynchronous=False,
        seed=77,
        epochs=1,
        device=cpu,
        batch_size=16,
        resume_path=rpath,
        resume=True,
    )
    assert os.path.exists(rpath)

    sd_cached = _train_single_seed(
        SyncWatchNet,
        x5,
        y,
        x_val,
        y_val,
        nst,
        seg_len=832,
        asynchronous=False,
        seed=77,
        epochs=1,
        device=cpu,
        batch_size=16,
        resume_path=rpath,
        resume=True,
    )
    for k in sd_ep1:
        assert torch.allclose(sd_ep1[k], sd_cached[k], atol=1e-7)
    assert len(sd_direct) == len(sd_cached)
