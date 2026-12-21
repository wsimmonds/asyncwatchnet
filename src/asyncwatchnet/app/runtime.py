"""Runtime hardware detection, device selection, EMA, LR scheduling, balanced sampling, and progress telemetry."""

from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def format_duration(seconds: float) -> str:
    if not (seconds >= 0.0) or seconds > 359999:
        return "--:--"
    s = round(seconds)
    if s < 60:
        return f"{s:02d}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m:02d}m{sec:02d}s"
    h, rem_m = divmod(m, 60)
    return f"{h:d}h{rem_m:02d}m"


def format_bytes(num_bytes: float) -> str:
    if num_bytes < 1024.0:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024.0**2:
        return f"{num_bytes / 1024.0:.1f} KB"
    if num_bytes < 1024.0**3:
        return f"{num_bytes / (1024.0**2):.1f} MB"
    return f"{num_bytes / (1024.0**3):.2f} GB"


class ProgressBar:
    """Live progress indicator that renders an in-place bar on TTYs and periodic flushed lines in non-TTY logs."""

    def __init__(
        self,
        total: int,
        desc: str,
        unit: str = "it",
        is_bytes: bool = False,
        min_interval_tty: float = 0.12,
        min_interval_log: float = 2.0,
        stream=None,
    ):
        self.total = max(int(total), 0)
        self.desc = desc
        self.unit = unit
        self.is_bytes = is_bytes
        self.stream = stream if stream is not None else sys.stdout
        force_tty = os.environ.get("ASYNCWATCHNET_FORCE_TTY", "").strip()
        if force_tty in ("1", "true", "yes"):
            self.is_tty = True
        elif force_tty in ("0", "false", "no"):
            self.is_tty = False
        else:
            self.is_tty = bool(hasattr(self.stream, "isatty") and self.stream.isatty())
        self.min_interval = min_interval_tty if self.is_tty else min_interval_log
        self.count = 0
        self.extra_bytes = 0
        self.postfix = ""
        self.t0 = time.monotonic()
        self.last_print_t = 0.0
        self.last_line_len = 0
        self._last_logged_count = -1
        self._closed = False
        self._lock = threading.Lock()
        self._render(force=True)

    def update(self, n: int = 1, n_bytes: int = 0, postfix: Optional[str] = None) -> None:
        with self._lock:
            if self._closed:
                return
            self.count += n
            self.extra_bytes += n_bytes
            if postfix is not None:
                self.postfix = postfix
            now = time.monotonic()
            done = self.total > 0 and self.count >= self.total
            if done or (now - self.last_print_t) >= self.min_interval:
                self._render(force=done, now=now)

    def close(self, postfix: Optional[str] = None) -> None:
        with self._lock:
            if self._closed:
                return
            if postfix is not None:
                self.postfix = postfix
            self._render(force=True, final=True)
            self._closed = True

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._closed:
            self.close()

    def _render(self, force: bool = False, final: bool = False, now: Optional[float] = None) -> None:
        now_t = time.monotonic() if now is None else now
        elapsed = max(now_t - self.t0, 1e-6)
        self.last_print_t = now_t

        pct = (100.0 * self.count / self.total) if self.total > 0 else 100.0
        pct_clamped = min(max(pct, 0.0), 100.0)
        rate = self.count / elapsed
        if self.total > 0 and self.count >= self.total:
            rem = 0.0
        elif self.total > 0 and rate > 0:
            rem = (self.total - self.count) / rate
        else:
            rem = float("nan")

        if self.is_bytes:
            prog_str = f"{format_bytes(self.count)}/{format_bytes(self.total)}" if self.total > 0 else format_bytes(self.count)
            rate_str = f"{format_bytes(rate)}/s"
        else:
            prog_str = f"{self.count:,}/{self.total:,}" if self.total > 0 else f"{self.count:,}"
            rate_str = f"{rate:,.1f} {self.unit}/s"
            if self.extra_bytes > 0:
                rate_str += f" ({format_bytes(self.extra_bytes / elapsed)}/s)"

        bar_w = 18
        filled = round(bar_w * pct_clamped / 100.0)
        bar = "#" * filled + "-" * (bar_w - filled)
        tail = f" | {self.postfix}" if self.postfix else ""
        line = (
            f"  {self.desc} [{bar}] {pct_clamped:5.1f}% ({prog_str}) | "
            f"{rate_str} | {format_duration(elapsed)}<{format_duration(rem)}{tail}"
        )

        if self.is_tty:
            pad = " " * max(self.last_line_len - len(line), 0)
            end_ch = "\n" if final else ""
            self.stream.write(f"\r{line}{pad}{end_ch}")
            self.stream.flush()
            self.last_line_len = len(line)
        else:
            if (force or final or self.count > 0) and self.count != self._last_logged_count:
                self.stream.write(f"{line}\n")
                self.stream.flush()
                self._last_logged_count = self.count


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


FONT = "-apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


@torch.no_grad()
def _update_ema_model(ema_model: nn.Module, live_model: nn.Module, decay: float = 0.992) -> None:
    """Exponentially average trainable parameters while copying BatchNorm running statistics directly."""
    ema_params = dict(ema_model.named_parameters())
    for name, param in live_model.named_parameters():
        if name in ema_params:
            ema_params[name].data.mul_(decay).add_(param.data, alpha=1.0 - decay)
    ema_bufs = dict(ema_model.named_buffers())
    for name, buf in live_model.named_buffers():
        if name in ema_bufs:
            ema_bufs[name].data.copy_(buf.data)


def _set_optimizer_lr_scale(optimizer: torch.optim.Optimizer, base_lrs: List[float], scale: float) -> List[float]:
    cur_lrs: List[float] = []
    for pg, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        new_lr = max(base_lr * scale, 1e-6)
        pg["lr"] = new_lr
        cur_lrs.append(new_lr)
    return cur_lrs


def detect_and_configure_runtime(
    device: torch.device,
    requested_batch_size: int = 0,
    compile_mode: str = "auto",
    gpu_name_override: Optional[str] = None,
    total_vram_gib_override: Optional[float] = None,
    cc_override: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Auto-detect GPU tier (`CPU/MPS`, `L4/A100`, `H100`, `H200/B200`) and configure batch size, TF32, & `torch.compile`."""
    gpu_name = "cpu" if device.type != "cuda" else "cuda"
    total_vram_gib = 0.0
    cc_major, cc_minor = 0, 0

    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_name = str(props.name)
        total_vram_gib = float(props.total_memory) / float(1024**3)
        cc_major, cc_minor = int(props.major), int(props.minor)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        with contextlib.suppress(RuntimeError, AttributeError):
            torch.set_float32_matmul_precision("high")

    if gpu_name_override is not None:
        gpu_name = gpu_name_override
    if total_vram_gib_override is not None:
        total_vram_gib = float(total_vram_gib_override)
    if cc_override is not None:
        cc_major, cc_minor = int(cc_override[0]), int(cc_override[1])

    upper_name = gpu_name.upper()
    is_b200_or_h200 = (
        (cc_major >= 10)
        or (total_vram_gib >= 120.0)
        or any(tag in upper_name for tag in ("B200", "B100", "GB200", "H200"))
    )
    is_h100_or_a100 = (
        is_b200_or_h200
        or (cc_major >= 9)
        or (total_vram_gib >= 70.0)
        or any(tag in upper_name for tag in ("H100", "A100"))
    )

    if requested_batch_size > 0:
        effective_batch_size = int(requested_batch_size)
    elif is_b200_or_h200:
        effective_batch_size = 1024
    elif device.type == "cuda" or gpu_name_override is not None:
        effective_batch_size = 512
    else:
        effective_batch_size = 128

    cm = compile_mode.strip().lower()
    if cm in ("1", "true", "yes", "on", "always"):
        should_compile = (device.type == "cuda") or (gpu_name_override is not None and is_b200_or_h200)
    elif cm in ("0", "false", "no", "off", "never", "eager"):
        should_compile = False
    else:
        should_compile = is_b200_or_h200 and (device.type == "cuda" or gpu_name_override is not None)

    tier = "B200/H200-Ultra" if is_b200_or_h200 else ("H100/A100-HighVRAM" if is_h100_or_a100 else device.type.upper())
    infer_batch_size = 2048 if is_b200_or_h200 else (1024 if is_h100_or_a100 else 512)
    lr_batch_scale = min(max(math.sqrt(float(effective_batch_size) / 512.0), 1.0), 1.4142)

    return {
        "gpu_name": gpu_name,
        "gpu_tier": tier,
        "compute_capability": f"{cc_major}.{cc_minor}",
        "total_vram_gib": round(total_vram_gib, 2),
        "is_b200_or_h200": bool(is_b200_or_h200),
        "is_h100_or_a100": bool(is_h100_or_a100),
        "requested_batch_size": int(requested_batch_size),
        "effective_batch_size": int(effective_batch_size),
        "infer_batch_size": int(infer_batch_size),
        "lr_batch_scale": round(lr_batch_scale, 4),
        "use_torch_compile": bool(should_compile),
        "torch_compile_active": False,
        "use_bf16": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
    }


def compute_head_pos_weights(Y: np.ndarray, M: np.ndarray, device: torch.device) -> torch.Tensor:
    n_heads = Y.shape[1]
    pws = []
    for k in range(n_heads):
        n_pos = float(((Y[:, k] == 1.0) & (M[:, k] == 1.0)).sum())
        n_neg = float(((Y[:, k] == 0.0) & (M[:, k] == 1.0)).sum())
        pws.append(float(np.clip(math.sqrt(max(n_neg, 1.0) / max(n_pos, 1.0)), 1.5, 8.5)))
    return torch.tensor(pws, dtype=torch.float32, device=device)


def _build_balanced_epoch_indices(
    ptb_idx: np.ndarray,
    mimic_pos_idx: np.ndarray,
    mimic_head4_idx: np.ndarray,
    mimic_other_neg_idx: np.ndarray,
    epoch_budget: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Construct per-epoch index draw preserving 100% of PTB-XL and hard-mimic strips."""
    total_pool = len(ptb_idx) + len(mimic_pos_idx) + len(mimic_head4_idx) + len(mimic_other_neg_idx)
    if epoch_budget <= 0 or total_pool <= epoch_budget:
        all_idx = np.concatenate([ptb_idx, mimic_pos_idx, mimic_head4_idx, mimic_other_neg_idx])
        rng.shuffle(all_idx)
        return torch.from_numpy(all_idx.astype(np.int64))

    must_h4 = mimic_head4_idx
    rem = max(epoch_budget - len(ptb_idx) - len(must_h4), 1000)
    n_pos_take = min(len(mimic_pos_idx), round(0.42 * rem))
    n_neg_take = min(len(mimic_other_neg_idx), rem - n_pos_take)
    sel_pos = rng.choice(mimic_pos_idx, size=n_pos_take, replace=False) if n_pos_take < len(mimic_pos_idx) else mimic_pos_idx
    sel_neg = (
        rng.choice(mimic_other_neg_idx, size=n_neg_take, replace=False)
        if n_neg_take < len(mimic_other_neg_idx)
        else mimic_other_neg_idx
    )
    combined = np.concatenate([ptb_idx, must_h4, sel_pos, sel_neg]).astype(np.int64)
    rng.shuffle(combined)
    return torch.from_numpy(combined)

