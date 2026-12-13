"""Zero-dependency, thread-safe TTY & non-TTY progress bars with throughput and ETA telemetry."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Optional


def format_duration(seconds: float) -> str:
    if not (seconds >= 0.0) or seconds > 359999:
        return "--:--"
    s = int(round(seconds))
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
        filled = int(round(bar_w * pct_clamped / 100.0))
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
