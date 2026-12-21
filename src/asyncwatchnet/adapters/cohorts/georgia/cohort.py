"""US Georgia G12EC 12-lead cohort adapter: WFDB/Parquet download, decoding, and SNOMED label extraction."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import math
import os
import re
from typing import Dict, Tuple

import numpy as np
import scipy.signal
from scipy.signal import resample_poly

from ....app.runtime import ProgressBar
from ....core.signal.dsp import SEG_LEN
from ....ports.cohort import CohortSource
from ..shared import _atomic_savez_compressed, _download_bytes, _stream_download_large_file

GEORGIA_URLS = ("https://physionet.org/files/challenge-2021/1.0.3/training/georgia",)


GEORGIA_HF_PARQUET_SHARDS = (
    (
        "https://huggingface.co/datasets/dronefreak/PhysioNet-Challenge-2021/resolve/main/data/georgia/train-00000-of-00003.parquet",
        259529168,
        "59623c47c92ae681e8cc27d92545ac5b86ce3bb18e1aef3df57a55423be33fb2",
    ),
    (
        "https://huggingface.co/datasets/dronefreak/PhysioNet-Challenge-2021/resolve/main/data/georgia/train-00001-of-00003.parquet",
        260680774,
        "d8a985cdaf857fdba36b2dfe45fecc73ff348acb1ac3d0302c0b5ed8e60dd586",
    ),
    (
        "https://huggingface.co/datasets/dronefreak/PhysioNet-Challenge-2021/resolve/main/data/georgia/train-00002-of-00003.parquet",
        16600170,
        "14173a56904c01115a43774c69964fa0d282f94046ced6dea7508382e332b2f9",
    ),
)


CHALLENGE2021_DX_URLS = (
    "https://raw.githubusercontent.com/physionetchallenges/evaluation-2021/main/dx_mapping_scored.csv",
    "https://raw.githubusercontent.com/physionetchallenges/evaluation-2021/main/dx_mapping_unscored.csv",
)


DEFAULT_GEORGIA_SNOMED_NAMES: Dict[str, str] = {
    "164865005": "MI (Myocardial Infarction)",
    "413444003": "AMIs (Acute Myocardial Ischemia)",
    "426434006": "AnMIs (Anterior Ischemia)",
    "425419005": "IIs (Inferior Ischaemia)",
    "425623009": "LIs (Lateral Ischaemia)",
    "164917005": "QAb (Abnormal / Pathological Q Wave)",
    "164931005": "STE (ST-Segment Elevation)",
    "429622005": "STD (ST-Segment Depression)",
    "164930006": "STIAb (ST Interval Abnormal)",
    "59931005": "TInv (T-Wave Inversion)",
    "164934002": "TAb (T-Wave Abnormal)",
    "428750005": "NSSTTA (Nonspecific ST-T Abnormality)",
    "428417006": "ERe (Early Repolarization)",
    "164873001": "LVH (Left Ventricular Hypertrophy)",
    "164909002": "LBBB (Left Bundle Branch Block)",
    "251120003": "ILBBB (Incomplete LBBB)",
    "59118001": "RBBB (Right Bundle Branch Block)",
    "713427006": "CRBBB (Complete RBBB)",
    "713426002": "IRBBB (Incomplete RBBB)",
    "445118002": "LAnFB (Left Anterior Fascicular Block)",
    "164889003": "AF (Atrial Fibrillation)",
    "164890007": "AFL (Atrial Flutter)",
    "251146004": "LQRSV (Low QRS Voltages)",
    "426177001": "SB (Sinus Bradycardia)",
    "427084000": "STach (Sinus Tachycardia)",
    "17338001": "VPB (Ventricular Premature Beats)",
    "284470004": "PAC (Premature Atrial Contraction)",
    "426783006": "NSR (Normal Sinus Rhythm)",
}


def parse_georgia_header_and_signal(
    rec_id: str,
    hdr_text: str,
    val: np.ndarray,
    req_names: Tuple[str, ...] = ("I", "III", "V1", "V2", "V3"),
    fallback_idx: Tuple[int, ...] = (0, 2, 6, 7, 8),
) -> dict:
    """Parse verbatim WFDB .hea text + int16 signal matrix (n_leads, n_samples) into 250 Hz requested leads in mV."""
    lines = [ln.strip() for ln in hdr_text.splitlines() if ln.strip()]
    h0 = lines[0].split()
    n_leads, fs_in = int(h0[1]), float(h0[2])
    if n_leads < 12:
        raise ValueError(f"Record {rec_id} has {n_leads} < 12 leads")

    gains = np.ones(n_leads, dtype=np.float32) * 1000.0
    bases = np.zeros(n_leads, dtype=np.float32)
    lead_name_to_idx: Dict[str, int] = {}
    for c in range(n_leads):
        parts = lines[1 + c].split()
        gb = parts[2].split("/")[0]
        m = re.match(r"([0-9.eE+-]+)(?:\(([0-9.eE+-]+)\))?", gb)
        if m and m.group(1):
            gains[c] = float(m.group(1))
        if m and m.group(2):
            bases[c] = float(m.group(2))
        lead_name_to_idx[parts[-1].strip().upper()] = c

    sel_idx = [lead_name_to_idx[nm] for nm in req_names] if all(nm in lead_name_to_idx for nm in req_names) else list(fallback_idx)

    age_val = float("nan")
    age_raw_str = ""
    sex_val = -1
    dx_str = ""
    for ln in lines[1 + n_leads :]:
        ln_clean = ln.replace("# ", "#")
        if ln_clean.startswith("#Age:"):
            tok = ln_clean.split(":", 1)[1].strip()
            age_raw_str = tok
            if tok.isdigit():
                age_val = float(tok)
            elif tok.startswith(">") and tok[1:].isdigit():
                age_val = float(tok[1:]) + 1.0
        elif ln_clean.startswith("#Sex:"):
            tok = ln_clean.split(":", 1)[1].strip().lower()
            sex_val = 1 if tok.startswith("f") else (0 if tok.startswith("m") else -1)
        elif ln_clean.startswith("#Dx:"):
            dx_str = ln_clean.split(":", 1)[1].strip()

    if val.shape[0] != n_leads and val.shape[1] == n_leads:
        val = val.T

    mv5 = (val[sel_idx, :].astype(np.float32) - bases[sel_idx, None]) / gains[sel_idx, None]
    if not np.isfinite(mv5).all():
        mv5 = np.nan_to_num(mv5, nan=0.0, posinf=0.0, neginf=0.0)

    if abs(fs_in - 500.0) < 1.0:
        n_even = (mv5.shape[1] // 2) * 2
        s250 = 0.5 * (mv5[:, 0:n_even:2] + mv5[:, 1:n_even:2])
    elif abs(fs_in - 250.0) < 1.0:
        s250 = mv5
    else:
        fs_int = round(fs_in)
        g = math.gcd(250, fs_int)
        s250 = resample_poly(mv5, 250 // g, fs_int // g, axis=1).astype(np.float32)

    return {
        "rec_id": os.path.basename(rec_id),
        "s250": s250,
        "n_samp_250": int(s250.shape[1]),
        "age": age_val,
        "age_raw": age_raw_str,
        "sex": sex_val,
        "dx": dx_str,
    }


def parse_georgia_record(rec_rel: str, hea_bytes: bytes, mat_bytes: bytes) -> dict:
    """Parse a Georgia 12-Lead WFDB .hea + MATLAB .mat pair into 250 Hz [I, III, V1, V2, V3] mV waveforms."""
    hdr_text = hea_bytes.decode("utf-8", errors="ignore")
    mat = scipy.io.loadmat(io.BytesIO(mat_bytes))
    return parse_georgia_header_and_signal(os.path.basename(rec_rel), hdr_text, mat["val"])


def _try_load_georgia_from_parquet_mirror(
    cache_dir: str,
    req_names: Tuple[str, ...] = ("I", "III", "V1", "V2", "V3"),
    fallback_idx: Tuple[int, ...] = (0, 2, 6, 7, 8),
) -> Tuple[list[dict | None], int] | None:
    """Fast-path (~5-10s vs ~60m): stream 3 SHA-256-verified Parquet shards (bit-exact with PhysioNet v1.0.3 .mat/.hea)."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None

    pq_dir = os.path.join(cache_dir, "georgia_parquet_tmp")
    os.makedirs(pq_dir, exist_ok=True)
    shard_paths: list[str] = []
    try:
        for idx_s, (url, exp_bytes, exp_sha256) in enumerate(GEORGIA_HF_PARQUET_SHARDS, 1):
            dest = os.path.join(pq_dir, os.path.basename(url))
            if not (os.path.exists(dest) and os.path.getsize(dest) == exp_bytes):
                _stream_download_large_file(url, dest, desc=f"Georgia 12-Lead Parquet shard {idx_s}/3")
            h = hashlib.sha256()
            with open(dest, "rb") as bf:
                for chunk in iter(lambda: bf.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != exp_sha256:
                raise RuntimeError(f"SHA-256 mismatch on {dest}: {h.hexdigest()} != {exp_sha256}")
            shard_paths.append(dest)

        parsed_results: list[dict | None] = []
        n_corrupt = 0
        with ProgressBar(total=10344, desc="Unpack & anti-alias Georgia 12-Lead (10,344 ECGs)", unit="ECGs") as pbar:
            for sp in shard_paths:
                pf = pq.ParquetFile(sp)
                for batch in pf.iter_batches(batch_size=512, columns=["record", "header", "signal"]):
                    recs = batch.column("record").to_pylist()
                    hdrs = batch.column("header").to_pylist()
                    sig_col = batch.column("signal")
                    for i in range(len(recs)):
                        try:
                            sig_item = sig_col[i]
                            val = np.stack(
                                [
                                    (
                                        el.values.to_numpy(zero_copy_only=False)
                                        if hasattr(el, "values") and el.values is not None
                                        else np.asarray(el.as_py(), dtype=np.int16)
                                    )
                                    for el in sig_item
                                ],
                                axis=0,
                            ).astype(np.int16, copy=False)
                            parsed_results.append(
                                parse_georgia_header_and_signal(
                                    str(recs[i]),
                                    str(hdrs[i]),
                                    val,
                                    req_names=req_names,
                                    fallback_idx=fallback_idx,
                                )
                            )
                        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
                            parsed_results.append(None)
                            n_corrupt += 1
                    pbar.update(len(recs))

        for sp in shard_paths:
            with contextlib.suppress(OSError):
                os.remove(sp)
        with contextlib.suppress(OSError):
            os.rmdir(pq_dir)
        return parsed_results, n_corrupt
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"  [note] Parquet fast-path unavailable ({exc}); falling back to PhysioNet WFDB files...", flush=True)
        return None


GEORGIA_CACHE_FILENAME = "georgia_10k_8leads_250hz.npz"


def georgia_cache_path(cache_dir: str) -> str:
    """Return the canonical on-disk `.npz` cache path for Georgia G12EC 8-lead 250 Hz waveforms."""
    return os.path.join(cache_dir, GEORGIA_CACHE_FILENAME)


def ensure_georgia_10k_8lead_250hz(cache_dir: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Ensure 10,344-record US Georgia 12-Lead 250 Hz 8-lead `[I, III, V1, V2, V3, V4, V5, V6]` cache exists."""
    os.makedirs(cache_dir, exist_ok=True)
    snomed_names = dict(DEFAULT_GEORGIA_SNOMED_NAMES)
    npz_path = georgia_cache_path(cache_dir)
    if os.path.exists(npz_path):
        d = np.load(npz_path, allow_pickle=True)
        return {k: d[k] for k in d.files}, snomed_names

    req8 = ("I", "III", "V1", "V2", "V3", "V4", "V5", "V6")
    fb8 = (0, 2, 6, 7, 8, 9, 10, 11)
    fast_res = _try_load_georgia_from_parquet_mirror(cache_dir, req_names=req8, fallback_idx=fb8)
    if fast_res is not None:
        parsed_results, n_corrupt = fast_res
        n_archive_total = len(parsed_results)
    else:
        all_recs = []
        for g_idx in range(1, 12):
            rec_txt = _download_bytes(f"g{g_idx}/RECORDS", GEORGIA_URLS).decode("utf-8", errors="ignore")
            for ln in rec_txt.splitlines():
                ln = ln.strip()
                if ln:
                    all_recs.append(ln if ln.startswith(f"g{g_idx}/") else f"g{g_idx}/{ln}")
        n_archive_total = len(all_recs)
        parsed_results = [None] * n_archive_total
        n_corrupt = 0
        with ProgressBar(total=n_archive_total, desc="Download & parse Georgia 8-Lead (10,344 ECGs)", unit="ECGs") as pbar:

            def _worker(idx_rel: Tuple[int, str]) -> Tuple[int, dict | None, int]:
                idx, rel = idx_rel
                try:
                    hb = _download_bytes(rel + ".hea", GEORGIA_URLS)
                    mb = _download_bytes(rel + ".mat", GEORGIA_URLS)
                    mat = scipy.io.loadmat(io.BytesIO(mb))
                    return (
                        idx,
                        parse_georgia_header_and_signal(
                            os.path.basename(rel),
                            hb.decode("utf-8", errors="ignore"),
                            mat["val"],
                            req_names=req8,
                            fallback_idx=fb8,
                        ),
                        len(hb) + len(mb),
                    )
                except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
                    return idx, None, 0

            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                futures = [ex.submit(_worker, (i, r)) for i, r in enumerate(all_recs)]
                for fut in concurrent.futures.as_completed(futures):
                    idx, res, n_bytes = fut.result()
                    parsed_results[idx] = res
                    if res is None:
                        n_corrupt += 1
                    pbar.update(1, n_bytes=n_bytes)

    valid_records = [r for r in parsed_results if r is not None and r["n_samp_250"] >= 750]
    full_records = [r for r in valid_records if r["n_samp_250"] >= 3 * SEG_LEN]
    x8_full = np.stack([r["s250"][:, : 3 * SEG_LEN].astype(np.float16) for r in full_records], axis=0)
    out = {
        "n_archive_total": np.array([n_archive_total], dtype=np.int64),
        "n_corrupt": np.array([n_corrupt], dtype=np.int64),
        "X8_full": x8_full,
        "age_full": np.array([r["age"] for r in full_records], dtype=np.float32),
        "sex_full": np.array([r["sex"] for r in full_records], dtype=np.int8),
        "dx_full": np.array([r["dx"] for r in full_records], dtype=object),
        "rec_id_full": np.array([r["rec_id"] for r in full_records], dtype=object),
    }
    _atomic_savez_compressed(npz_path, **out)
    return out, snomed_names


class GeorgiaCohortAdapter(CohortSource):
    """US Georgia G12EC external hospital cohort adapter implementing CohortSource."""

    name = "georgia"

    def ensure_cached(self, cache_dir: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
        return ensure_georgia_10k_8lead_250hz(cache_dir)

    def build_labels(self, metadata_df: object) -> Tuple[np.ndarray, np.ndarray]:
        data = metadata_df if isinstance(metadata_df, dict) else {}
        y_ste = np.asarray(data.get("y_ste", np.zeros(0)), dtype=np.float32)
        y_isch = np.asarray(data.get("y_terr_isch", y_ste), dtype=np.float32)
        y = np.stack([y_ste, y_isch], axis=-1) if len(y_ste) else np.zeros((0, 2), dtype=np.float32)
        return y, np.ones_like(y, dtype=np.float32)
