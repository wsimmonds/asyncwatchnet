"""Idempotent PhysioNet dataset downloaders (with HTTP/1.1 keep-alive & live telemetry), WFDB parsers, and caching."""

from __future__ import annotations

import ast
import concurrent.futures
import http.client
import math
import os
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .dsp import FS, SEG_LEN
from .progress import ProgressBar

PTBXL_URLS = (
    "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3",
    "https://physionet.org/files/ptb-xl/1.0.3",
)
NSTDB_URLS = (
    "https://physionet-open.s3.amazonaws.com/nstdb/1.0.0",
    "https://physionet.org/files/nstdb/1.0.0",
)
SMARTWATCH_URLS = (
    "https://physionet-open.s3.amazonaws.com/ecg-capable-smartwatches/1.0.1",
    "https://physionet.org/files/ecg-capable-smartwatches/1.0.1",
)
CHAPMAN_ZIP_URL = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip"

ACUTE_INJ_CODES = {"INJAS", "INJAL", "INJIN", "INJLA", "INJIL", "STE_"}
MI_SCP_CODES = {
    "AMI",
    "ASMI",
    "IMI",
    "INJIN",
    "ALMI",
    "ILMI",
    "LMI",
    "INJLA",
    "INJAL",
    "INJIL",
    "PMI",
    "IPMI",
    "IPLMI",
}
KEEP_PTB_LEADS = [0, 2, 6, 7, 8]  # [I, III, V1, V2, V3]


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
            try:
                conn.close()
            except Exception:
                pass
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
            except Exception as exc:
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
    req = urllib.request.Request(url, headers={"User-Agent": "asyncwatchnet/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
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
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, dest_npz)


def ensure_ptbxl_metadata(cache_dir: str) -> pd.DataFrame:
    """Load PTB-XL v1.0.3 metadata (21,799 ECGs from 18,869 unique patients) with exact MI and stadium labels."""
    csv_path = os.path.join(cache_dir, "ptbxl_raw", "ptbxl_database.csv")
    if not os.path.exists(csv_path):
        _stream_download_large_file(f"{PTBXL_URLS[0]}/ptbxl_database.csv", csv_path, desc="PTB-XL metadata CSV")

    df = pd.read_csv(csv_path, index_col="ecg_id")
    is_mi, is_acute, st1_clean = [], [], []
    for _, r in df.iterrows():
        scp = ast.literal_eval(r["scp_codes"])
        hi = {k for k, v in scp.items() if v >= 50.0}
        m = int(bool(hi & MI_SCP_CODES))
        st1 = "" if pd.isna(r["infarction_stadium1"]) else str(r["infarction_stadium1"])
        ac = int(m == 1 and (bool(hi & ACUTE_INJ_CODES) or ("Stadium I" in st1 and "III" not in st1)))
        is_mi.append(m)
        is_acute.append(ac)
        st1_clean.append(st1)

    df["is_mi"] = is_mi
    df["is_acute"] = is_acute
    df["st1_clean"] = st1_clean
    df["age_capped"] = df["age"].apply(lambda a: 90.0 if (pd.notna(a) and a > 120) else a)
    return df


def _ensure_ptbxl_500hz_files(cache_dir: str, rel_paths: np.ndarray, split_label: str) -> str:
    raw_dir = os.path.join(cache_dir, "ptbxl_raw")
    os.makedirs(raw_dir, exist_ok=True)
    missing = [
        rel
        for rel in rel_paths
        if not (os.path.exists(os.path.join(raw_dir, rel + ".dat")) and os.path.getsize(os.path.join(raw_dir, rel + ".dat")) == 120000)
    ]
    if missing:
        with ProgressBar(total=len(missing), desc=f"Download PTB-XL {split_label} (500 Hz)", unit="files") as pbar:

            def _worker(rel: str) -> None:
                nb = _fetch_to_file(os.path.join(raw_dir, rel + ".dat"), rel + ".dat", PTBXL_URLS, expected_len=120000)
                pbar.update(1, n_bytes=nb)

            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                futures = [ex.submit(_worker, rel) for rel in missing]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
    return raw_dir


def ensure_ptbxl_f9_f10_250hz(cache_dir: str, df: pd.DataFrame | None = None) -> Dict[str, np.ndarray]:
    """Return cached 250 Hz [I, III, V1, V2, V3] arrays (N=4,381) for PTB-XL Fold 9 (calibration) and Fold 10 (test)."""
    if df is None:
        df = ensure_ptbxl_metadata(cache_dir)
    npz_path = os.path.join(cache_dir, "ptbxl_f9_f10_250hz.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        return {k: d[k] for k in d.files}

    sub = df[df["strat_fold"].isin([9, 10])].copy()
    raw_dir = _ensure_ptbxl_500hz_files(cache_dir, sub["filename_hr"].values, split_label="Folds 9-10")
    x5 = np.zeros((len(sub), 5, 2500), dtype=np.float32)
    with ProgressBar(total=len(sub), desc="Pack PTB-XL Folds 9-10 (250 Hz)", unit="ECGs") as pbar:
        for i, rel in enumerate(sub["filename_hr"].values):
            raw = np.fromfile(os.path.join(raw_dir, rel + ".dat"), dtype="<i2").reshape(5000, 12)
            leads5 = raw[:, KEEP_PTB_LEADS].astype(np.float32) / 1000.0
            x5[i] = 0.5 * (leads5[0::2] + leads5[1::2]).T
            if (i + 1) % 64 == 0 or (i + 1) == len(sub):
                pbar.update((i + 1) - pbar.count)

    out = {
        "X5": x5,
        "y": sub["is_mi"].values.astype(np.int64),
        "acute": sub["is_acute"].values.astype(np.int64),
        "fold": sub["strat_fold"].values.astype(np.int64),
        "patient_id": sub["patient_id"].values.astype(np.int64),
    }
    _atomic_savez_compressed(npz_path, **out)
    return out


def ensure_ptbxl_train_f1_f8_250hz(cache_dir: str, df: pd.DataFrame | None = None) -> np.ndarray:
    """Return cached 250 Hz [I, III, V1, V2, V3] training array (N=17,418) for PTB-XL Folds 1-8."""
    if df is None:
        df = ensure_ptbxl_metadata(cache_dir)
    npz_path = os.path.join(cache_dir, "ptbxl_f1_f8_full17418_250hz.npz")
    if os.path.exists(npz_path):
        return np.load(npz_path)["X5"]

    sub = df[df["strat_fold"] <= 8]
    raw_dir = _ensure_ptbxl_500hz_files(cache_dir, sub["filename_hr"].values, split_label="Folds 1-8")
    x5 = np.zeros((len(sub), 5, 2500), dtype=np.float32)
    with ProgressBar(total=len(sub), desc="Pack PTB-XL Folds 1-8 (250 Hz)", unit="ECGs") as pbar:
        for i, rel in enumerate(sub["filename_hr"].values):
            raw = np.fromfile(os.path.join(raw_dir, rel + ".dat"), dtype="<i2").reshape(5000, 12)
            leads5 = raw[:, KEEP_PTB_LEADS].astype(np.float32) / 1000.0
            x5[i] = 0.5 * (leads5[0::2] + leads5[1::2]).T
            if (i + 1) % 128 == 0 or (i + 1) == len(sub):
                pbar.update((i + 1) - pbar.count)
    _atomic_savez_compressed(npz_path, X5=x5)
    return x5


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


def ensure_smartwatch_benchmark(cache_dir: str) -> str:
    """Ensure PhysioNet 10.13026/g59m-vn30 METRON PS-440 smartwatch benchmark records exist locally."""
    sw_root = os.path.join(cache_dir, "smartwatch_raw")
    os.makedirs(sw_root, exist_ok=True)
    rec_file = os.path.join(sw_root, "RECORDS")
    if not os.path.exists(rec_file):
        _fetch_to_file(rec_file, "RECORDS", SMARTWATCH_URLS)

    with open(rec_file) as f:
        records = [ln.strip() for ln in f if ln.strip()]

    keep_prefixes = ("philips_tc30/", "applewatch_serie9/", "samsunggalaxy6/", "fitbitsense2/", "withingsscanwatch/")
    selected = [r for r in records if r.startswith(keep_prefixes)]
    missing_files = [r + ext for r in selected for ext in (".hea", ".dat") if not os.path.exists(os.path.join(sw_root, r + ext))]
    if missing_files:
        with ProgressBar(total=len(missing_files), desc="Download Smartwatch Bench (g59m-vn30)", unit="files") as pbar:

            def _worker(rel: str) -> None:
                nb = _fetch_to_file(os.path.join(sw_root, rel), rel, SMARTWATCH_URLS)
                pbar.update(1, n_bytes=nb)

            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
                futures = [ex.submit(_worker, rel) for rel in missing_files]
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()
    return sw_root


def ensure_chapman_45k_cr2_250hz(cache_dir: str) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Ensure complete 45,152-record Chapman-Shaoxing-Ningbo zero-shot bipolar (I, III, CR2) cache exists."""
    npz_path = os.path.join(cache_dir, "chapman_full_45k_cr2_250hz.npz")
    snomed_csv = os.path.join(cache_dir, "chapman_ConditionNames_SNOMED-CT.csv")
    if os.path.exists(npz_path) and os.path.exists(snomed_csv):
        d = np.load(npz_path, allow_pickle=True)
        return {k: d[k] for k in d.files}, pd.read_csv(snomed_csv)

    os.makedirs(cache_dir, exist_ok=True)
    zip_path = os.path.join(cache_dir, "ecg-arrhythmia-1.0.0.zip")
    if not os.path.exists(zip_path):
        _stream_download_large_file(CHAPMAN_ZIP_URL, zip_path, desc="Download Chapman-Shaoxing 45k ZIP")

    x_list, age_list, sex_list, dx_list, rec_ids = [], [], [], [], []
    n_hea_total, n_excluded = 0, 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for nm in names:
            if nm.endswith("ConditionNames_SNOMED-CT.csv"):
                with open(snomed_csv, "wb") as f:
                    f.write(zf.read(nm))
                break
        hea_names = sorted(nm for nm in names if nm.endswith(".hea") and "WFDBRecords/" in nm)
        name_set = set(names)
        with ProgressBar(total=len(hea_names), desc="Extract & derive CR2 (Chapman 45k)", unit="ECGs") as pbar:
            for idx_h, h_nm in enumerate(hea_names):
                n_hea_total += 1
                mat_nm = h_nm[:-4] + ".mat"
                if mat_nm not in name_set:
                    n_excluded += 1
                    continue
                try:
                    hdr_text = zf.read(h_nm).decode("utf-8", errors="ignore")
                    lines = [ln.strip() for ln in hdr_text.splitlines() if ln.strip()]
                    h0 = lines[0].split()
                    n_leads, fs_in, n_samp = int(h0[1]), float(h0[2]), int(h0[3])
                    if n_leads < 12 or n_samp < 5000:
                        n_excluded += 1
                        continue

                    gains = np.ones(12, dtype=np.float32) * 1000.0
                    bases = np.zeros(12, dtype=np.float32)
                    for c in range(12):
                        parts = lines[1 + c].split()
                        gb = parts[2].split("/")[0]
                        m = re.match(r"([0-9.eE+-]+)(?:\(([0-9.eE+-]+)\))?", gb)
                        if m and m.group(1):
                            gains[c] = float(m.group(1))
                        if m and m.group(2):
                            bases[c] = float(m.group(2))

                    age_val = float("nan")
                    sex_val = -1
                    dx_str = ""
                    for ln in lines[13:]:
                        if ln.startswith("#Age:"):
                            tok = ln.split(":", 1)[1].strip()
                            if tok.isdigit():
                                age_val = float(tok)
                        elif ln.startswith("#Sex:"):
                            tok = ln.split(":", 1)[1].strip().lower()
                            sex_val = 1 if tok.startswith("f") else (0 if tok.startswith("m") else -1)
                        elif ln.startswith("#Dx:"):
                            dx_str = ln.split(":", 1)[1].strip()

                    raw_bytes = zf.read(mat_nm)
                    offset = len(raw_bytes) - 2 * n_samp * n_leads
                    if offset < 0:
                        n_excluded += 1
                        continue
                    arr = np.frombuffer(raw_bytes, dtype="<i2", count=n_samp * n_leads, offset=offset).reshape(n_samp, n_leads)
                    mv = (arr[:5000, [0, 2, 7]].astype(np.float32) - bases[[0, 2, 7]]) / gains[[0, 2, 7]]
                    if not np.isfinite(mv).all():
                        mv = np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)
                    if abs(fs_in - 500.0) < 1.0:
                        s250 = 0.5 * (mv[0::2] + mv[1::2])
                    else:
                        g = math.gcd(250, int(round(fs_in)))
                        s250 = resample_poly(mv, 250 // g, int(round(fs_in)) // g, axis=0)
                    if len(s250) < 3 * SEG_LEN:
                        n_excluded += 1
                        continue

                    lead_i = s250[:, 0]
                    lead_iii = s250[:, 1]
                    cr2 = s250[:, 2] + (2.0 * lead_i + lead_iii) / 3.0
                    strip = np.stack([lead_i[:SEG_LEN], lead_iii[SEG_LEN : 2 * SEG_LEN], cr2[2 * SEG_LEN : 3 * SEG_LEN]], axis=0)
                    x_list.append(strip.astype(np.float16))
                    age_list.append(age_val)
                    sex_list.append(sex_val)
                    dx_list.append(dx_str)
                    rec_ids.append(os.path.splitext(os.path.basename(h_nm))[0])
                except Exception:
                    n_excluded += 1
                finally:
                    if (idx_h + 1) % 256 == 0 or (idx_h + 1) == len(hea_names):
                        pbar.update((idx_h + 1) - pbar.count)

    out = {
        "X_cr2": np.stack(x_list, axis=0),
        "age": np.array(age_list, dtype=np.float32),
        "sex": np.array(sex_list, dtype=np.int8),
        "dx": np.array(dx_list, dtype=object),
        "rec_id": np.array(rec_ids, dtype=object),
        "n_hea_total": np.array([n_hea_total], dtype=np.int64),
        "n_excluded": np.array([n_excluded], dtype=np.int64),
    }
    _atomic_savez_compressed(npz_path, **out)
    if os.path.exists(npz_path) and os.path.getsize(npz_path) > 10_000_000:
        os.remove(zip_path)
    return out, pd.read_csv(snomed_csv)
