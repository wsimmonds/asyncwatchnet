"""Unit tests for thread-safe TTY and non-TTY live progress bars, byte formatters, and ETA telemetry."""

from __future__ import annotations

import io
import os

from asyncwatchnet.progress import ProgressBar, format_bytes, format_duration


class _FakeStream(io.StringIO):
    def __init__(self, tty: bool):
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_format_helpers():
    assert format_duration(8.2) == "08s"
    assert format_duration(125.0) == "02m05s"
    assert format_duration(3720.0) == "1h02m"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1024 * 512) == "512.0 KB"
    assert format_bytes(1024**2 * 25) == "25.0 MB"


def test_progress_bar_tty_and_non_tty(monkeypatch):
    monkeypatch.delenv("ASYNCWATCHNET_FORCE_TTY", raising=False)

    # Interactive TTY stream uses carriage returns (\r) and terminates with \n on close
    s_tty = _FakeStream(tty=True)
    with ProgressBar(total=100, desc="Download test", unit="files", min_interval_tty=0.0, stream=s_tty) as pbar:
        pbar.update(50, n_bytes=50 * 120000)
        pbar.update(50, n_bytes=50 * 120000, postfix="ok")
    out_tty = s_tty.getvalue()
    assert "\r  Download test [" in out_tty
    assert "100.0% (100/100)" in out_tty
    assert any(u in out_tty for u in ("KB/s", "MB/s", "GB/s"))
    assert out_tty.endswith("\n")

    # Non-TTY log stream writes clean newline milestones without \r control clutter
    s_log = _FakeStream(tty=False)
    with ProgressBar(total=10, desc="Batch eval", unit="ECGs", min_interval_log=0.0, stream=s_log) as pbar:
        for _ in range(10):
            pbar.update(1)
    out_log = s_log.getvalue()
    assert "\r" not in out_log
    assert "100.0% (10/10)" in out_log
