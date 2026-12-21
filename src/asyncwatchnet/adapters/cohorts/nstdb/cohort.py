"""MIT-BIH Noise Stress Test Database (NSTDB) adapter: electrode motion, muscle artifact, and baseline wander."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

from ....app.runtime import ProgressBar
from ....core.signal.dsp import FS
from ..shared import _fetch_to_file

NSTDB_URLS = (
    "https://physionet-open.s3.amazonaws.com/nstdb/1.0.0",
    "https://physionet.org/files/nstdb/1.0.0",
)


def ensure_nstdb_250hz(cache_dir: str, fs: int = FS) -> Dict[str, np.ndarray]:
    """Unpack MIT format-212 NSTDB records (em, ma, bw), interpolate 360 -> 250 Hz, and per-channel z-score."""
    raw_dir = os.path.join(cache_dir, "nstdb_raw")
    os.makedirs(raw_dir, exist_ok=True)
    need_dl = any(not os.path.exists(os.path.join(raw_dir, n + ext)) for n in ("em", "ma", "bw") for ext in (".hea", ".dat"))
    pbar = ProgressBar(total=6, desc="Download MIT-BIH NSTDB noise", unit="files") if need_dl else None
    out: Dict[str, np.ndarray] = {}
    try:
        for name in ("em", "ma", "bw"):
            for ext in (".hea", ".dat"):
                nb = _fetch_to_file(os.path.join(raw_dir, name + ext), name + ext, NSTDB_URLS)
                if pbar is not None:
                    pbar.update(1, n_bytes=nb)
            dat_path = os.path.join(raw_dir, f"{name}.dat")
            raw = np.fromfile(dat_path, dtype=np.uint8).reshape(-1, 3)
            s0 = raw[:, 0].astype(np.int32) | ((raw[:, 1].astype(np.int32) & 0x0F) << 8)
            s1 = raw[:, 2].astype(np.int32) | ((raw[:, 1].astype(np.int32) & 0xF0) << 4)
            s0 = np.where(s0 >= 2048, s0 - 4096, s0).astype(np.float32)
            s1 = np.where(s1 >= 2048, s1 - 4096, s1).astype(np.float32)
            n_out = int(len(s0) * fs / 360)
            idx = np.linspace(0, len(s0) - 1, n_out)
            ar = np.arange(len(s0))
            c0 = np.interp(idx, ar, s0).astype(np.float32)
            c1 = np.interp(idx, ar, s1).astype(np.float32)
            c0 = (c0 - c0.mean()) / (c0.std() + 1e-6)
            c1 = (c1 - c1.mean()) / (c1.std() + 1e-6)
            out[name] = np.stack([c0, c1], axis=0)
    finally:
        if pbar is not None:
            pbar.close()
    return out
