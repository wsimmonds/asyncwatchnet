"""Deterministic training pipeline with torch.compile (CUDA Graphs), fused CUDA AdamW, on-device RNG, global ETA, and auto-resume."""

from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import numpy as np
import torch
import torch.nn as nn

from .conformal import calc_auroc
from .data import ensure_nstdb_250hz, ensure_ptbxl_f9_f10_250hz, ensure_ptbxl_metadata, ensure_ptbxl_train_f1_f8_250hz
from .dsp import FULL_LEN, SEG_LEN, derive_bipolar_chest_leads, slice_sequential_windows
from .models import AsyncWatchNet, AsyncWatchNetUnipolar, SyncWatchNet, SyncWatchNetUnipolar, load_checkpoint, load_sync_controls
from .progress import ProgressBar, format_duration

MODEL_REGISTRY: Dict[str, type[nn.Module]] = {
    "AsyncWatchNet": AsyncWatchNet,
    "AsyncWatchNetUnipolar": AsyncWatchNetUnipolar,
    "SyncWatchNetUnipolar": SyncWatchNetUnipolar,
    "SyncWatchNet": SyncWatchNet,
}


@dataclass
class _SeedJob:
    idx: int
    total_jobs: int
    group_key: str
    model_cls: type[nn.Module]
    seed: int
    epochs: int
    seg_len: int
    asynchronous: bool
    resume_path: str
    already_done: bool = False
    completed_ep_before: int = 0


def _epoch_work_units(model_cls: type[nn.Module], seg_len: int) -> float:
    """Relative compute units per epoch (3-tower async models do ~3x conv work of 1-tower sync controls)."""
    towers = 3.0 if model_cls in (AsyncWatchNet, AsyncWatchNetUnipolar) else 1.0
    return float(seg_len) * towers


def _state_dict_is_finite(sd: Dict[str, torch.Tensor]) -> bool:
    return all(torch.isfinite(v).all().item() for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point())


class _GlobalTracker:
    """Tracks overall training campaign progress (models, epochs, and steady-state compute-weighted Total ETA)."""

    def __init__(self, total_epochs: int, total_work: float, initial_done_epochs: int = 0, initial_done_work: float = 0.0):
        self.total_epochs = max(total_epochs, 1)
        self.total_work = max(total_work, 1.0)
        self.done_epochs = initial_done_epochs
        self.done_work = initial_done_work
        self.steady_work = 0.0
        self.steady_time = 0.0
        self.t0 = time.monotonic()

    def pct(self, partial_work: float = 0.0) -> float:
        return min(100.0 * (self.done_work + partial_work) / self.total_work, 100.0)

    def total_eta_str(self, partial_work: float = 0.0) -> str:
        done_now = self.done_work + partial_work
        rem_work = max(self.total_work - done_now, 0.0)
        if rem_work <= 0.0:
            return "00s"
        if self.steady_work > 0.0 and self.steady_time > 0.0:
            rate = self.steady_work / self.steady_time
            return format_duration(rem_work / rate)
        return "--:--"

    def record_epoch(self, work_units: float, ep_dt: float, is_compile_warmup: bool = False) -> None:
        self.done_epochs += 1
        w = float(work_units)
        self.done_work += w
        if not is_compile_warmup and ep_dt > 0.0:
            self.steady_work += w
            self.steady_time += ep_dt


def _atomic_torch_save(obj: object, dest: str) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = f"{dest}.part.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, dest)


def _checkpoint_is_valid(dest: str, is_sync_controls: bool = False) -> bool:
    if not os.path.exists(dest) or os.path.getsize(dest) == 0:
        return False
    try:
        cpu = torch.device("cpu")
        if is_sync_controls:
            u_m, b_m = load_sync_controls(dest, cpu)
            return len(u_m) > 0 and len(b_m) > 0
        ms, _ = load_checkpoint(dest, cpu)
        return len(ms) > 0
    except Exception:
        return False


def _peek_completed_epochs(resume_path: str, target_epochs: int) -> int:
    if not os.path.exists(resume_path):
        return 0
    try:
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        comp = min(max(int(st.get("completed_epoch", 0)), 0), target_epochs)
        if comp >= 2 and float(st.get("best_auc", 0.0)) <= 0.55:
            return 0
        if "model_sd" in st and not _state_dict_is_finite(st["model_sd"]):
            return 0
        return comp
    except Exception:
        return 0


def build_seed_specs(target: str) -> List[dict]:
    """Single source of truth for all model/seed training jobs across targets."""
    specs: List[dict] = []
    if target in ("all", "bipolar"):
        for s in (1600, 1653):
            specs.append(
                {
                    "group_key": "bipolar",
                    "model_name": "AsyncWatchNet",
                    "seed": s,
                    "epochs": 20,
                    "seg_len": SEG_LEN,
                    "asynchronous": True,
                    "use_bipolar": True,
                    "checkpoint_name": "asyncwatchnet_bipolar.pt",
                }
            )
    if target in ("all", "unipolar"):
        for s in (42, 1337, 2027):
            specs.append(
                {
                    "group_key": "unipolar",
                    "model_name": "AsyncWatchNetUnipolar",
                    "seed": s,
                    "epochs": 22,
                    "seg_len": FULL_LEN,
                    "asynchronous": True,
                    "use_bipolar": False,
                    "checkpoint_name": "asyncwatchnet_unipolar.pt",
                }
            )
    if target in ("all", "controls"):
        for s in (101, 202):
            specs.append(
                {
                    "group_key": "controls_uni",
                    "model_name": "SyncWatchNetUnipolar",
                    "seed": s,
                    "epochs": 20,
                    "seg_len": FULL_LEN,
                    "asynchronous": False,
                    "use_bipolar": False,
                    "checkpoint_name": "syncwatchnet_control.pt",
                }
            )
        specs.append(
            {
                "group_key": "controls_bip",
                "model_name": "SyncWatchNet",
                "seed": 303,
                "epochs": 22,
                "seg_len": SEG_LEN,
                "asynchronous": False,
                "use_bipolar": True,
                "checkpoint_name": "syncwatchnet_control.pt",
            }
        )
    return specs


def _augment_batch_on_device(
    x5_all: torch.Tensor,
    bi_t: torch.Tensor,
    nst_em: torch.Tensor,
    nst_ma: torch.Tensor,
    nst_bw: torch.Tensor,
    seg_len: int,
    asynchronous: bool,
    dev_gen: torch.Generator,
    scalar_gen: torch.Generator,
) -> torch.Tensor:
    """Zero-H2D-copy, zero-D2H-stall on-device augmentation (batch masks on device; scalar slice offsets on CPU)."""
    dev = x5_all.device
    bsz = int(bi_t.shape[0])
    xb5 = x5_all.index_select(0, bi_t)
    t_full = int(xb5.shape[-1])

    r_ch = torch.rand(bsz, device=dev, generator=dev_gen)
    chest_t = torch.where(r_ch < 0.60, 3, torch.where(r_ch < 0.80, 2, 4))
    b_ar = torch.arange(bsz, device=dev)

    if seg_len < t_full:
        if asynchronous:
            starts = torch.randint(0, t_full - seg_len, (3,), generator=scalar_gen).tolist()
            s0, s1, s2 = int(starts[0]), int(starts[1]), int(starts[2])
        else:
            s0 = s1 = s2 = int(torch.randint(0, t_full - seg_len, (1,), generator=scalar_gen).item())
        x3 = torch.stack(
            [xb5[:, 0, s0 : s0 + seg_len], xb5[:, 1, s1 : s1 + seg_len], xb5[b_ar, chest_t, s2 : s2 + seg_len]],
            dim=1,
        )
    else:
        x3 = torch.stack([xb5[:, 0, :], xb5[:, 1, :], xb5[b_ar, chest_t, :]], dim=1)
        if asynchronous:
            shifts = torch.randint(250, t_full - 250, (2,), generator=scalar_gen).tolist()
            x3[:, 1, :] = torch.roll(x3[:, 1, :], shifts=int(shifts[0]), dims=-1)
            x3[:, 2, :] = torch.roll(x3[:, 2, :], shifts=int(shifts[1]), dims=-1)

    t_len = int(x3.shape[-1])
    max_s = int(nst_em.shape[1]) - t_len - 1
    s_idx = torch.randint(0, max_s, (9,), generator=scalar_gen).tolist()
    ns0 = 0.55 * nst_em[0, s_idx[0] : s_idx[0] + t_len] + 0.30 * nst_ma[0, s_idx[1] : s_idx[1] + t_len] + 0.15 * nst_bw[0, s_idx[2] : s_idx[2] + t_len]
    ns1 = 0.55 * nst_em[1, s_idx[3] : s_idx[3] + t_len] + 0.30 * nst_ma[1, s_idx[4] : s_idx[4] + t_len] + 0.15 * nst_bw[1, s_idx[5] : s_idx[5] + t_len]
    ns2 = 0.55 * nst_em[0, s_idx[6] : s_idx[6] + t_len] + 0.30 * nst_ma[0, s_idx[7] : s_idx[7] + t_len] + 0.15 * nst_bw[0, s_idx[8] : s_idx[8] + t_len]
    noise_3 = torch.stack(
        [ns0 / (ns0.std() + 1e-6), ns1 / (ns1.std() + 1e-6), ns2 / (ns2.std() + 1e-6)],
        dim=0,
    ).unsqueeze(0)

    n_mask = (torch.rand((bsz, 1, 1), device=dev, generator=dev_gen) < 0.55).to(dtype=torch.float32)
    snrs = torch.rand((bsz, 1, 1), device=dev, generator=dev_gen) * 19.0 - 1.0
    sig_pow = (x3**2).mean(dim=(1, 2), keepdim=True) + 1e-8
    t_std = torch.sqrt(sig_pow / (10.0 ** (snrs / 10.0)))
    x3 = x3 + n_mask * t_std * noise_3

    dlen = 150 if t_len <= 1000 else 375
    dc = int(torch.randint(0, 3, (1,), generator=scalar_gen).item())
    ds = int(torch.randint(50, t_len - dlen - 10, (1,), generator=scalar_gen).item())
    d_keep = (torch.rand((bsz, 1), device=dev, generator=dev_gen) >= 0.25).to(dtype=torch.float32)
    x3[:, dc, ds : ds + dlen] = x3[:, dc, ds : ds + dlen] * d_keep

    gains = 0.85 + 0.30 * torch.rand((bsz, 3, 1), device=dev, generator=dev_gen)
    x3 = x3 * gains
    return x3 - x3.mean(dim=-1, keepdim=True)


def _train_single_seed(
    model_cls: type[nn.Module],
    x5_tr: np.ndarray | torch.Tensor,
    y_tr: np.ndarray | torch.Tensor,
    x_val: np.ndarray,
    y_val: np.ndarray,
    nstdb: Dict[str, np.ndarray],
    seg_len: int,
    asynchronous: bool,
    seed: int,
    epochs: int,
    device: torch.device,
    batch_size: Optional[int] = None,
    resume_path: Optional[str] = None,
    resume: bool = True,
    tracker: Optional[_GlobalTracker] = None,
    model_idx: int = 1,
    total_models: int = 1,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> Dict[str, torch.Tensor]:
    if batch_size is None:
        batch_size = 256 if device.type in ("cuda", "mps") else 128

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev_gen = torch.Generator(device=device)
    dev_gen.manual_seed(seed)
    scalar_gen = torch.Generator(device="cpu")
    scalar_gen.manual_seed(seed + 10_000)

    raw_model = model_cls().to(device)
    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

    y_tr_np = y_tr.cpu().numpy() if isinstance(y_tr, torch.Tensor) else y_tr
    pos_weight = torch.tensor(
        [float((y_tr_np == 0).sum()) / max(float((y_tr_np == 1).sum()), 1.0)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt_kwargs: dict = {"lr": 1.4e-3 if batch_size >= 256 else 1.2e-3, "weight_decay": 2e-4}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    opt = torch.optim.AdamW(raw_model.parameters(), **opt_kwargs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    use_fp16_mps = device.type == "mps"
    use_bf16_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("mps") if use_fp16_mps else None

    start_ep = 1
    best_auc = -1.0
    best_sd: Dict[str, torch.Tensor] = {}

    if resume and resume_path and os.path.exists(resume_path):
        try:
            st = torch.load(resume_path, map_location=device, weights_only=False)
            comp_ep = int(st.get("completed_epoch", 0))
            st_auc = float(st.get("best_auc", 0.0))
            if (comp_ep >= 2 and st_auc <= 0.55) or ("model_sd" in st and not _state_dict_is_finite(st["model_sd"])):
                raise ValueError(f"non-finite or NaN-diverged resume state (ep={comp_ep}, best_auc={st_auc:.4f})")
            if comp_ep >= epochs and st.get("best_sd"):
                print(
                    f"  [resume] Model {model_idx}/{total_models} {model_cls.__name__} (seed={seed}) "
                    f"already completed {epochs}/{epochs} epochs (best Fold-9 AUROC={st_auc:.4f})",
                    flush=True,
                )
                return st["best_sd"]
            raw_model.load_state_dict(st["model_sd"])
            opt.load_state_dict(st["opt_sd"])
            sched.load_state_dict(st["sched_sd"])
            if scaler is not None and st.get("scaler_sd") is not None:
                scaler.load_state_dict(st["scaler_sd"])
            best_auc = float(st["best_auc"])
            best_sd = st["best_sd"]
            if "dev_gen_state" in st:
                try:
                    dev_gen.set_state(st["dev_gen_state"].to(device) if device.type != "cpu" else st["dev_gen_state"].cpu())
                except Exception:
                    pass
            if "scalar_gen_state" in st:
                scalar_gen.set_state(st["scalar_gen_state"].cpu())
            if "torch_rng_state" in st:
                torch.set_rng_state(st["torch_rng_state"].cpu())
            start_ep = int(st["completed_epoch"]) + 1
            print(
                f"  [resume] Model {model_idx}/{total_models} {model_cls.__name__} (seed={seed}) "
                f"resuming at epoch {start_ep:02d}/{epochs} (best Fold-9 AUROC={best_auc:.4f})",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] Ignoring unreadable partial state {resume_path} ({exc}); starting seed={seed} fresh.", flush=True)

    train_model: nn.Module = raw_model
    is_compiled = False
    if device.type == "cuda" and os.environ.get("ASYNCWATCHNET_COMPILE", "").strip().lower() in ("1", "true", "yes"):
        try:
            train_model = torch.compile(raw_model, mode="default")
            is_compiled = True
        except Exception as exc:
            print(f"  [warn] torch.compile unavailable ({exc}); running eager CUDA.", flush=True)

    x5_dev = x5_tr if isinstance(x5_tr, torch.Tensor) else torch.from_numpy(x5_tr).to(device)
    x5_dev = torch.nan_to_num(x5_dev, nan=0.0, posinf=0.0, neginf=0.0)
    y_tr_t = (
        y_tr.to(device=device, dtype=torch.float32)
        if isinstance(y_tr, torch.Tensor)
        else torch.from_numpy(y_tr.astype(np.float32)).to(device)
    )
    nst_em = torch.from_numpy(nstdb["em"]).to(device)
    nst_ma = torch.from_numpy(nstdb["ma"]).to(device)
    nst_bw = torch.from_numpy(nstdb["bw"]).to(device)
    x_val_t = torch.from_numpy(x_val).to(device)
    x_val_t = x_val_t - x_val_t.mean(dim=-1, keepdim=True)

    n_tr = int(x5_dev.shape[0])
    if use_fp16_mps:
        prec_tag = "fp16-autocast"
    elif use_bf16_cuda:
        prec_tag = "bf16+compile+fused-AdamW" if is_compiled else "bf16+cuDNN-bench+fused-AdamW"
    else:
        prec_tag = "fp32"
    if start_ep == 1:
        print(
            f"  -> [Model {model_idx}/{total_models}] {model_cls.__name__} "
            f"(seed={seed}, {n_params:,} params, {epochs} ep, bs={batch_size}, {device.type} {prec_tag})",
            flush=True,
        )

    ep_work = _epoch_work_units(model_cls, seg_len)
    for ep in range(start_ep, epochs + 1):
        ep_t0 = time.monotonic()
        raw_model.train()
        perm_t = torch.randperm(n_tr, device=device, generator=dev_gen)
        loss_accum_t = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0
        last_loss_val: Optional[float] = None

        g_ep_num = (tracker.done_epochs + 1) if tracker is not None else ep
        g_ep_tot = tracker.total_epochs if tracker is not None else epochs
        g_pct_start = tracker.pct(0.0) if tracker is not None else (100.0 * (ep - 1) / max(epochs, 1))
        bar_desc = (
            f"[Global {g_pct_start:4.1f}% | Ep {g_ep_num:03d}/{g_ep_tot:03d} | M{model_idx}/{total_models} ep {ep:02d}/{epochs}]"
            if tracker is not None
            else f"{model_cls.__name__}[s={seed}] ep {ep:02d}/{epochs}"
        )

        with ProgressBar(total=n_tr, desc=bar_desc, unit="ECGs") as pbar:
            for start in range(0, n_tr, batch_size):
                bi_t = perm_t[start : start + batch_size]
                opt.zero_grad(set_to_none=True)
                xb = _augment_batch_on_device(
                    x5_dev,
                    bi_t,
                    nst_em,
                    nst_ma,
                    nst_bw,
                    seg_len=seg_len,
                    asynchronous=asynchronous,
                    dev_gen=dev_gen,
                    scalar_gen=scalar_gen,
                )
                yb = y_tr_t.index_select(0, bi_t)

                if is_compiled and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()

                amp_ctx = (
                    torch.autocast("mps", dtype=torch.float16)
                    if use_fp16_mps
                    else (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16_cuda else nullcontext())
                )
                with amp_ctx:
                    loss = criterion(train_model(xb), yb)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    opt.step()

                loss_accum_t += loss.detach().float()
                n_batches += 1
                is_last = (start + batch_size) >= n_tr
                if is_last or (n_batches % 8 == 0):
                    last_loss_val = float((loss_accum_t / n_batches).item())
                    if not math.isfinite(last_loss_val):
                        raise RuntimeError(
                            f"Non-finite training loss ({last_loss_val}) in {model_cls.__name__} seed={seed} ep={ep}"
                        )
                frac_ep = min((start + int(bi_t.shape[0])) / float(n_tr), 1.0)
                tot_eta_part = f" | Total ETA {tracker.total_eta_str(frac_ep * ep_work)}" if tracker is not None else ""
                loss_part = f"loss={last_loss_val:.4f}" if last_loss_val is not None else "warming..."
                pbar.update(int(bi_t.shape[0]), postfix=f"{loss_part}{tot_eta_part}")

        lr_now = opt.param_groups[0]["lr"]
        sched.step()

        raw_model.eval()
        preds = []
        val_amp = (
            torch.autocast("mps", dtype=torch.float16)
            if use_fp16_mps
            else (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16_cuda else nullcontext())
        )
        with torch.no_grad(), val_amp:
            for i in range(0, len(x_val_t), 512):
                preds.append(torch.sigmoid(raw_model(x_val_t[i : i + 512])).float().cpu().numpy())
        val_auc = calc_auroc(y_val, np.concatenate(preds))
        is_best = val_auc > best_auc
        if is_best:
            best_auc = val_auc
            best_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

        if resume_path:
            _atomic_torch_save(
                {
                    "completed_epoch": ep,
                    "model_sd": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    "opt_sd": opt.state_dict(),
                    "sched_sd": sched.state_dict(),
                    "scaler_sd": scaler.state_dict() if scaler is not None else None,
                    "best_auc": best_auc,
                    "best_sd": best_sd,
                    "dev_gen_state": dev_gen.get_state().cpu(),
                    "scalar_gen_state": scalar_gen.get_state().cpu(),
                    "torch_rng_state": torch.get_rng_state(),
                },
                resume_path,
            )
            if on_checkpoint_saved is not None:
                on_checkpoint_saved()

        ep_dt = time.monotonic() - ep_t0
        if tracker is not None:
            tracker.record_epoch(ep_work, ep_dt, is_compile_warmup=(is_compiled and ep == start_ep))
        star = " *" if is_best else ""
        if tracker is not None:
            print(
                f"     [Global {tracker.pct():5.1f}% (Ep {tracker.done_epochs:03d}/{tracker.total_epochs:03d}) | "
                f"M{model_idx}/{total_models} ep {ep:02d}/{epochs}] "
                f"loss={last_loss_val:.4f} | Fold-9 AUROC={val_auc:.4f} (best={best_auc:.4f}{star}) | "
                f"lr={lr_now:.2e} | {ep_dt:.1f}s | Total ETA {tracker.total_eta_str()}",
                flush=True,
            )
        else:
            print(
                f"     [{model_cls.__name__} s={seed} ep {ep:02d}/{epochs}] loss={last_loss_val:.4f} | "
                f"Fold-9 AUROC={val_auc:.4f} (best={best_auc:.4f}{star}) | lr={lr_now:.2e} | {ep_dt:.1f}s",
                flush=True,
            )

    return best_sd


def train_single_seed_from_cache(
    spec: dict,
    cache_dir: str,
    out_dir: str,
    device: torch.device,
    resume: bool = True,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> str:
    """Train one independent seed job (used by distributed cloud providers such as Modal .map() fan-out)."""
    seed_dir = os.path.join(out_dir, ".seeds")
    resume_dir = os.path.join(out_dir, ".resume")
    os.makedirs(seed_dir, exist_ok=True)
    os.makedirs(resume_dir, exist_ok=True)

    gkey = spec["group_key"]
    seed = int(spec["seed"])
    seed_out = os.path.join(seed_dir, f"{gkey}_seed{seed}.pt")
    if resume and os.path.exists(seed_out) and os.path.getsize(seed_out) > 0:
        print(f"[resume] Seed artifact already complete: {seed_out}", flush=True)
        return seed_out

    df = ensure_ptbxl_metadata(cache_dir)
    x5_tr_uni = ensure_ptbxl_train_f1_f8_250hz(cache_dir, df)
    y_tr = df[df["strat_fold"] <= 8]["is_mi"].values.astype(np.int64)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    idx_cal = np.where(ptb_f910["fold"] == 9)[0]
    x5_cal_uni = ptb_f910["X5"][idx_cal]
    y_cal = df[df["strat_fold"].isin([9, 10])]["is_mi"].values.astype(np.int64)[idx_cal]
    nstdb = ensure_nstdb_250hz(cache_dir)

    if spec["use_bipolar"]:
        x_tr = derive_bipolar_chest_leads(x5_tr_uni)[:, :5, :]
        x_cal = derive_bipolar_chest_leads(x5_cal_uni)
        x_val = slice_sequential_windows(x_cal[:, [0, 1, 3]]) if spec["asynchronous"] else x_cal[:, [0, 1, 3], :SEG_LEN]
    else:
        x_tr = x5_tr_uni
        x_val = x5_cal_uni[:, [0, 1, 3]]

    mcls = MODEL_REGISTRY[spec["model_name"]]
    best_sd = _train_single_seed(
        mcls,
        x_tr,
        y_tr,
        x_val,
        y_cal,
        nstdb,
        seg_len=int(spec["seg_len"]),
        asynchronous=bool(spec["asynchronous"]),
        seed=seed,
        epochs=int(spec["epochs"]),
        device=device,
        resume_path=os.path.join(resume_dir, f"{gkey}_seed{seed}.pt"),
        resume=resume,
        on_checkpoint_saved=on_checkpoint_saved,
    )
    _atomic_torch_save({"group_key": gkey, "seed": seed, "state_dict": best_sd}, seed_out)
    if on_checkpoint_saved is not None:
        on_checkpoint_saved()
    return seed_out


def assemble_checkpoints_from_seeds(target: str, out_dir: str) -> List[str]:
    """Assemble completed per-seed artifacts in `out_dir/.seeds/` into canonical ensemble `.pt` checkpoints."""
    seed_dir = os.path.join(out_dir, ".seeds")
    written: List[str] = []

    if target in ("all", "bipolar"):
        dest_bi = os.path.join(out_dir, "asyncwatchnet_bipolar.pt")
        sds = [torch.load(os.path.join(seed_dir, f"bipolar_seed{s}.pt"), map_location="cpu", weights_only=False)["state_dict"] for s in (1600, 1653)]
        _atomic_torch_save({"model": "AsyncWatchNet", "leads": ["I", "III", "CR2"], "fs_hz": 250, "state_dicts": sds}, dest_bi)
        written.append(dest_bi)

    if target in ("all", "unipolar"):
        dest_uni = os.path.join(out_dir, "asyncwatchnet_unipolar.pt")
        sds = [
            torch.load(os.path.join(seed_dir, f"unipolar_seed{s}.pt"), map_location="cpu", weights_only=False)["state_dict"]
            for s in (42, 1337, 2027)
        ]
        _atomic_torch_save({"model": "AsyncWatchNetUnipolar", "leads": ["I", "III", "V2"], "fs_hz": 250, "state_dicts": sds}, dest_uni)
        written.append(dest_uni)

    if target in ("all", "controls"):
        dest_ctrl = os.path.join(out_dir, "syncwatchnet_control.pt")
        uni_sds = [
            torch.load(os.path.join(seed_dir, f"controls_uni_seed{s}.pt"), map_location="cpu", weights_only=False)["state_dict"]
            for s in (101, 202)
        ]
        bip_sds = [torch.load(os.path.join(seed_dir, "controls_bip_seed303.pt"), map_location="cpu", weights_only=False)["state_dict"]]
        _atomic_torch_save({"model": "SyncWatchNetControls", "v2_state_dicts": uni_sds, "cr2_state_dicts": bip_sds}, dest_ctrl)
        written.append(dest_ctrl)

    return written


def train_models(
    target: str,
    cache_dir: str,
    out_dir: str,
    device: torch.device,
    resume: bool = True,
    on_checkpoint_saved: Optional[Callable[[], None]] = None,
) -> List[str]:
    """Train requested model checkpoints sequentially on one device with global ETA tracking and auto-resume."""
    os.makedirs(out_dir, exist_ok=True)
    resume_dir = os.path.join(out_dir, ".resume")
    os.makedirs(resume_dir, exist_ok=True)

    dest_bi = os.path.join(out_dir, "asyncwatchnet_bipolar.pt")
    dest_uni = os.path.join(out_dir, "asyncwatchnet_unipolar.pt")
    dest_ctrl = os.path.join(out_dir, "syncwatchnet_control.pt")

    done_map = {
        "bipolar": resume and _checkpoint_is_valid(dest_bi),
        "unipolar": resume and _checkpoint_is_valid(dest_uni),
        "controls_uni": resume and _checkpoint_is_valid(dest_ctrl, is_sync_controls=True),
        "controls_bip": resume and _checkpoint_is_valid(dest_ctrl, is_sync_controls=True),
    }

    specs = build_seed_specs(target)
    jobs: List[_SeedJob] = []
    tot_ep, tot_work, init_done_ep, init_done_work = 0, 0.0, 0, 0.0
    for i, sp in enumerate(specs, 1):
        gkey, seed, eps, slen = sp["group_key"], int(sp["seed"]), int(sp["epochs"]), int(sp["seg_len"])
        rpath = os.path.join(resume_dir, f"{gkey}_seed{seed}.pt")
        grp_done = done_map[gkey]
        done_ep = eps if grp_done else (_peek_completed_epochs(rpath, eps) if resume else 0)
        mcls = MODEL_REGISTRY[sp["model_name"]]
        ep_w = _epoch_work_units(mcls, slen)
        tot_ep += eps
        tot_work += float(eps) * ep_w
        init_done_ep += done_ep
        init_done_work += float(done_ep) * ep_w
        jobs.append(
            _SeedJob(
                idx=i,
                total_jobs=len(specs),
                group_key=gkey,
                model_cls=MODEL_REGISTRY[sp["model_name"]],
                seed=seed,
                epochs=eps,
                seg_len=slen,
                asynchronous=bool(sp["asynchronous"]),
                resume_path=rpath,
                already_done=grp_done or (done_ep >= eps),
                completed_ep_before=done_ep,
            )
        )

    tracker = _GlobalTracker(
        total_epochs=tot_ep,
        total_work=tot_work,
        initial_done_epochs=init_done_ep,
        initial_done_work=init_done_work,
    )

    prec_label = "fp16-autocast" if device.type == "mps" else ("bf16+fused-AdamW" if device.type == "cuda" else "fp32")
    print("=" * 86, flush=True)
    print(
        f"Global Training Campaign (target='{target}' | device='{device.type}' {prec_label} | "
        f"{len(jobs)} models | {tot_ep} total epochs)",
        flush=True,
    )
    for jb in jobs:
        win_s = "3.33s" if jb.seg_len == SEG_LEN else "10.0s"
        if jb.already_done:
            status = f"DONE ({jb.epochs}/{jb.epochs} ep cached)"
        elif jb.completed_ep_before > 0:
            status = f"RESUME at ep {jb.completed_ep_before + 1:02d}/{jb.epochs}"
        else:
            status = "PENDING"
        print(
            f"  [{jb.idx}/{jb.total_jobs}] {jb.model_cls.__name__:22s} seed={jb.seed:<4d} "
            f"({jb.epochs} ep, {win_s} window) -> {status}",
            flush=True,
        )
    print(
        f"Overall Progress: {tracker.pct():5.1f}% compute complete "
        f"({init_done_ep}/{tot_ep} epochs done, {tot_ep - init_done_ep} remaining)",
        flush=True,
    )
    print("=" * 86, flush=True)

    need_bi = target in ("all", "bipolar") and not done_map["bipolar"]
    need_uni = target in ("all", "unipolar") and not done_map["unipolar"]
    need_ctrl = target in ("all", "controls") and not done_map["controls_uni"]

    written: List[str] = []
    if target in ("all", "bipolar") and done_map["bipolar"]:
        written.append(dest_bi)
    if target in ("all", "unipolar") and done_map["unipolar"]:
        written.append(dest_uni)
    if target in ("all", "controls") and done_map["controls_uni"]:
        written.append(dest_ctrl)

    if not (need_bi or need_uni or need_ctrl):
        print("[resume] All requested checkpoints are already complete.", flush=True)
        return written

    if device.type == "cpu":
        print(
            f"[note] Running training on CPU ({torch.get_num_threads()} threads). "
            "If your host has Apple Silicon MPS or NVIDIA CUDA, `make train-native` runs ~15-25x faster.",
            flush=True,
        )

    print("[1/3] Loading cached PTB-XL metadata and 250 Hz waveform tensors...", flush=True)
    df = ensure_ptbxl_metadata(cache_dir)
    x5_tr_uni = ensure_ptbxl_train_f1_f8_250hz(cache_dir, df)
    y_tr = df[df["strat_fold"] <= 8]["is_mi"].values.astype(np.int64)

    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df)
    idx_cal = np.where(ptb_f910["fold"] == 9)[0]
    x5_cal_uni = ptb_f910["X5"][idx_cal]
    y_cal = df[df["strat_fold"].isin([9, 10])]["is_mi"].values.astype(np.int64)[idx_cal]
    nstdb = ensure_nstdb_250hz(cache_dir)

    x_cr_tr = x_cr_cal = None
    if need_bi or need_ctrl:
        print("[2/3] Deriving algebraic bipolar chest leads (CR1, CR2, CR3) in mV...", flush=True)
        x_cr_tr = derive_bipolar_chest_leads(x5_tr_uni)[:, :5, :]
        x_cr_cal = derive_bipolar_chest_leads(x5_cal_uni)

    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    print(f"[3/3] Executing remaining training stages (N_train={len(x5_tr_uni):,}, N_val={len(x5_cal_uni):,})...", flush=True)
    if need_bi:
        assert x_cr_tr is not None and x_cr_cal is not None
        print("\n=== Stage 1/3: AsyncWatchNet (2-seed bipolar I, III, CR2 3.33 s ensemble) ===", flush=True)
        x_cr_dev = torch.from_numpy(x_cr_tr).to(device)
        x_val_seq = slice_sequential_windows(x_cr_cal[:, [0, 1, 3]])
        bi_jobs = [jb for jb in jobs if jb.group_key == "bipolar"]
        sds = [
            _train_single_seed(
                jb.model_cls,
                x_cr_dev,
                y_tr_t,
                x_val_seq,
                y_cal,
                nstdb,
                seg_len=jb.seg_len,
                asynchronous=jb.asynchronous,
                seed=jb.seed,
                epochs=jb.epochs,
                device=device,
                resume_path=jb.resume_path,
                resume=resume,
                tracker=tracker,
                model_idx=jb.idx,
                total_models=jb.total_jobs,
                on_checkpoint_saved=on_checkpoint_saved,
            )
            for jb in bi_jobs
        ]
        del x_cr_dev
        _atomic_torch_save({"model": "AsyncWatchNet", "leads": ["I", "III", "CR2"], "fs_hz": 250, "state_dicts": sds}, dest_bi)
        if on_checkpoint_saved is not None:
            on_checkpoint_saved()
        written.append(dest_bi)

    if need_uni:
        print("\n=== Stage 2/3: AsyncWatchNetUnipolar (3-seed unipolar I, III, V2 10 s ensemble) ===", flush=True)
        x_uni_dev = torch.from_numpy(x5_tr_uni).to(device)
        x_val_uni = x5_cal_uni[:, [0, 1, 3]]
        uni_jobs = [jb for jb in jobs if jb.group_key == "unipolar"]
        sds = [
            _train_single_seed(
                jb.model_cls,
                x_uni_dev,
                y_tr_t,
                x_val_uni,
                y_cal,
                nstdb,
                seg_len=jb.seg_len,
                asynchronous=jb.asynchronous,
                seed=jb.seed,
                epochs=jb.epochs,
                device=device,
                resume_path=jb.resume_path,
                resume=resume,
                tracker=tracker,
                model_idx=jb.idx,
                total_models=jb.total_jobs,
                on_checkpoint_saved=on_checkpoint_saved,
            )
            for jb in uni_jobs
        ]
        del x_uni_dev
        _atomic_torch_save({"model": "AsyncWatchNetUnipolar", "leads": ["I", "III", "V2"], "fs_hz": 250, "state_dicts": sds}, dest_uni)
        if on_checkpoint_saved is not None:
            on_checkpoint_saved()
        written.append(dest_uni)

    if need_ctrl:
        assert x_cr_tr is not None and x_cr_cal is not None
        print("\n=== Stage 3/3: Matched-Backbone 250 Hz SyncWatchNet Controls ===", flush=True)
        x_uni_dev = torch.from_numpy(x5_tr_uni).to(device)
        x_val_uni = x5_cal_uni[:, [0, 1, 3]]
        c_uni_jobs = [jb for jb in jobs if jb.group_key == "controls_uni"]
        uni_sds = [
            _train_single_seed(
                jb.model_cls,
                x_uni_dev,
                y_tr_t,
                x_val_uni,
                y_cal,
                nstdb,
                seg_len=jb.seg_len,
                asynchronous=jb.asynchronous,
                seed=jb.seed,
                epochs=jb.epochs,
                device=device,
                resume_path=jb.resume_path,
                resume=resume,
                tracker=tracker,
                model_idx=jb.idx,
                total_models=jb.total_jobs,
                on_checkpoint_saved=on_checkpoint_saved,
            )
            for jb in c_uni_jobs
        ]
        del x_uni_dev

        x_cr_dev = torch.from_numpy(x_cr_tr).to(device)
        x_val_sync3 = x_cr_cal[:, [0, 1, 3], :SEG_LEN]
        c_bip_jobs = [jb for jb in jobs if jb.group_key == "controls_bip"]
        bip_sds = [
            _train_single_seed(
                jb.model_cls,
                x_cr_dev,
                y_tr_t,
                x_val_sync3,
                y_cal,
                nstdb,
                seg_len=jb.seg_len,
                asynchronous=jb.asynchronous,
                seed=jb.seed,
                epochs=jb.epochs,
                device=device,
                resume_path=jb.resume_path,
                resume=resume,
                tracker=tracker,
                model_idx=jb.idx,
                total_models=jb.total_jobs,
                on_checkpoint_saved=on_checkpoint_saved,
            )
            for jb in c_bip_jobs
        ]
        del x_cr_dev
        _atomic_torch_save({"model": "SyncWatchNetControls", "v2_state_dicts": uni_sds, "cr2_state_dicts": bip_sds}, dest_ctrl)
        if on_checkpoint_saved is not None:
            on_checkpoint_saved()
        written.append(dest_ctrl)

    return written
