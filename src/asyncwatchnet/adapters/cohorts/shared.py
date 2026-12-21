"""Shared HTTP download pool, atomic cache persistence, FUSE detection, and leakage-proof patient splits."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import ssl
import threading
import time
import urllib.parse
import urllib.request
from typing import Dict, Tuple

import numpy as np

from ...app.runtime import ProgressBar
from ...ports.cohort import SplitGuard


class _KeepAlivePool:
    """Thread-local persistent HTTPS connection pool to avoid 17,000+ repeated TCP/TLS handshakes."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._ssl_ctx = ssl.create_default_context()

    def get_bytes(self, url: str, timeout: float = 30.0) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.netloc
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conns: Dict[str, http.client.HTTPSConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns

        conn = conns.get(host)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=timeout, context=self._ssl_ctx)
            conns[host] = conn

        try:
            conn.request("GET", path, headers={"Connection": "keep-alive", "User-Agent": "asyncwatchnet/1.0"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if loc:
                    return self.get_bytes(urllib.parse.urljoin(url, loc), timeout=timeout)
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} for {url}")
            return body
        except Exception:
            with contextlib.suppress(OSError, http.client.HTTPException):
                conn.close()
            conns.pop(host, None)
            raise


_HTTP_POOL = _KeepAlivePool()


def _download_bytes(rel_path: str, base_urls: Tuple[str, ...], expected_len: int | None = None) -> bytes:
    last_err: Exception | None = None
    for attempt in range(4):
        for base in base_urls:
            url = f"{base}/{rel_path}"
            try:
                data = _HTTP_POOL.get_bytes(url, timeout=30.0)
                if expected_len is None or len(data) == expected_len:
                    return data
                last_err = RuntimeError(f"Unexpected length {len(data)} != {expected_len} for {url}")
            except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
                last_err = exc
        time.sleep(0.25 * (2**attempt))
    raise RuntimeError(f"Failed to download {rel_path}: {last_err}")


def _fetch_to_file(dest: str, rel_path: str, base_urls: Tuple[str, ...], expected_len: int | None = None) -> int:
    if os.path.exists(dest) and (expected_len is None or os.path.getsize(dest) == expected_len):
        return os.path.getsize(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = _download_bytes(rel_path, base_urls, expected_len=expected_len)
    tmp = f"{dest}.part.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return len(data)


def _stream_download_large_file(url: str, dest: str, desc: str) -> None:
    """Stream a large archive with live MB/s, %, and ETA progress into a .part file before atomic rename."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest}.part.{os.getpid()}"
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "asyncwatchnet/1.0"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
        total = int(resp.headers.get("Content-Length") or 0)
        chunk_sz = 1 << 20  # 1 MiB
        with open(tmp, "wb") as out_f, ProgressBar(total=total, desc=desc, is_bytes=True) as pbar:
            while True:
                chunk = resp.read(chunk_sz)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))
    os.replace(tmp, dest)


def _atomic_savez_compressed(dest_npz: str, **arrays: np.ndarray) -> None:
    """Write .npz atomically so interrupted runs never leave corrupt half-written cache files."""
    os.makedirs(os.path.dirname(dest_npz) or ".", exist_ok=True)
    # np.savez_compressed appends '.npz' unless filename already ends with '.npz'
    tmp_npz = f"{dest_npz[:-4]}.part.{os.getpid()}.npz" if dest_npz.endswith(".npz") else f"{dest_npz}.part.{os.getpid()}.npz"
    raw_mb = sum(np.asarray(a).nbytes for a in arrays.values()) / (1024**2)
    t0 = time.time()
    print(f"  Compressing & saving {os.path.basename(dest_npz)} (~{raw_mb:.0f} MB uncompressed)...", flush=True)
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, dest_npz)
    gz_mb = os.path.getsize(dest_npz) / (1024**2)
    print(f"  [OK] Saved {os.path.basename(dest_npz)} ({gz_mb:.1f} MB compressed, {time.time() - t0:.1f}s)", flush=True)


def is_remote_fuse_path(path: str) -> bool:
    """Return True when `path` resides on a remote FUSE mount (Modal `/vol/` or GCP Vertex AI `/gcs/`)."""
    abs_p = os.path.abspath(path)
    return abs_p.startswith("/vol/") or abs_p.startswith("/gcs/")


def assign_patient_3way_subsplit(patient_id: int, namespace: str) -> str:
    """Deterministic patient-level 1/3 split into `'dev_select'`, `'conformal_cal'`, or `'dev_eval'`."""
    key = f"{namespace}:{int(patient_id)}:subsplit_v2".encode("ascii")
    bucket = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % 3
    if bucket == 0:
        return "dev_select"
    if bucket == 1:
        return "conformal_cal"
    return "dev_eval"


def assert_strict_patient_disjointness(partitions: Dict[str, set], dataset_name: str) -> None:
    """Hard runtime assertion proving zero patient overlap across every pair of partitions."""
    names = list(partitions.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = partitions[names[i]] & partitions[names[j]]
            if overlap:
                raise AssertionError(
                    f"[{dataset_name}] CRITICAL LEAKAGE: {len(overlap)} overlapping patients between "
                    f"'{names[i]}' and '{names[j]}'!"
                )
    counts_str = ", ".join(f"{k}={len(v):,} pts" for k, v in partitions.items())
    print(f"[protocol] Verified 0-patient overlap across {dataset_name} ({counts_str})", flush=True)


class PatientSplitGuard(SplitGuard):
    """Deterministic patient-level split & zero-leakage guard implementing SplitGuard."""

    def assign_subsplit(self, patient_id: int, namespace: str) -> str:
        return assign_patient_3way_subsplit(patient_id, namespace)

    def assert_disjoint(self, partitions: Dict[str, set], dataset_name: str) -> None:
        assert_strict_patient_disjointness(partitions, dataset_name)
