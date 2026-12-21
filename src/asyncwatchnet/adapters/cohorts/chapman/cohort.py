"""Chapman-Shaoxing 45k cohort adapter: PhysioNet zip streaming, 3L/4L packing, and clean SNOMED labeling."""

from __future__ import annotations

import math
import os
import re
import zipfile
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from ....app.runtime import ProgressBar
from ....core.signal.dsp import SEG_LEN, SEG_LEN_4LEAD
from ....ports.cohort import CohortSource
from ..shared import _atomic_savez_compressed, _stream_download_large_file, is_remote_fuse_path

CHAPMAN_ZIP_URL = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip"


CHAPMAN_CACHE_FILENAME = "chapman_full_45k_dual_3l4l_250hz.npz"


def chapman_cache_path(cache_dir: str) -> str:
    """Return the canonical on-disk `.npz` cache path for Chapman-Shaoxing 45k dual 3L/4L waveforms."""
    return os.path.join(cache_dir, CHAPMAN_CACHE_FILENAME)


def ensure_chapman_45k_dual_3l4l_250hz(cache_dir: str) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Ensure complete 45,152-record Chapman-Shaoxing-Ningbo dual 3-scan `[I, III, CR2]` + 4-scan `[I, III, CR2, CR4]` cache.

    Streams the 1.8 GB ZIP into local `/tmp` when `cache_dir` is on a Modal Volume (`/vol/`) to avoid FUSE overhead,
    then writes one single compressed `.npz` artifact to `cache_dir`.
    """
    npz_path = chapman_cache_path(cache_dir)
    snomed_csv = os.path.join(cache_dir, "chapman_ConditionNames_SNOMED-CT.csv")
    if os.path.exists(npz_path) and os.path.exists(snomed_csv):
        d = np.load(npz_path, allow_pickle=True)
        return {k: d[k] for k in d.files}, pd.read_csv(snomed_csv)

    os.makedirs(cache_dir, exist_ok=True)
    use_tmp_zip = is_remote_fuse_path(cache_dir)
    zip_dir = "/tmp" if use_tmp_zip else cache_dir
    zip_path = os.path.join(zip_dir, "ecg-arrhythmia-1.0.0.zip")
    if not os.path.exists(zip_path):
        _stream_download_large_file(CHAPMAN_ZIP_URL, zip_path, desc="Download Chapman-Shaoxing 45k ZIP")

    x3_list, x4_list, age_list, sex_list, dx_list, rec_ids = [], [], [], [], [], []
    n_hea_total, n_excluded = 0, 0
    keep_idx = [0, 2, 7, 9]  # I, III, V2, V4

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        for nm in names:
            if nm.endswith("ConditionNames_SNOMED-CT.csv"):
                with open(snomed_csv, "wb") as f:
                    f.write(zf.read(nm))
                break
        hea_names = sorted(nm for nm in names if nm.endswith(".hea") and "WFDBRecords/" in nm)
        name_set = set(names)
        with ProgressBar(total=len(hea_names), desc="Extract Dual 3L/4L (Chapman 45k)", unit="ECGs") as pbar:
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
                    mv = (arr[:5000, keep_idx].astype(np.float32) - bases[keep_idx]) / gains[keep_idx]
                    if not np.isfinite(mv).all():
                        mv = np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)
                    if abs(fs_in - 500.0) < 1.0:
                        s250 = 0.5 * (mv[0::2] + mv[1::2])
                    else:
                        g = math.gcd(250, int(round(fs_in)))
                        s250 = resample_poly(mv, 250 // g, int(round(fs_in)) // g, axis=0)
                    if len(s250) < max(3 * SEG_LEN, 4 * SEG_LEN_4LEAD):
                        n_excluded += 1
                        continue

                    lead_i = s250[:, 0]
                    lead_iii = s250[:, 1]
                    wct_ra = (2.0 * lead_i + lead_iii) / 3.0
                    cr2 = s250[:, 2] + wct_ra
                    cr4 = s250[:, 3] + wct_ra

                    strip3 = np.stack([lead_i[:SEG_LEN], lead_iii[SEG_LEN : 2 * SEG_LEN], cr2[2 * SEG_LEN : 3 * SEG_LEN]], axis=0)
                    strip4 = np.stack(
                        [
                            lead_i[:SEG_LEN_4LEAD],
                            lead_iii[SEG_LEN_4LEAD : 2 * SEG_LEN_4LEAD],
                            cr2[2 * SEG_LEN_4LEAD : 3 * SEG_LEN_4LEAD],
                            cr4[3 * SEG_LEN_4LEAD : 4 * SEG_LEN_4LEAD],
                        ],
                        axis=0,
                    )
                    x3_list.append(strip3.astype(np.float16))
                    x4_list.append(strip4.astype(np.float16))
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
        "X_3l": np.stack(x3_list, axis=0),
        "X_4l": np.stack(x4_list, axis=0),
        "age": np.array(age_list, dtype=np.float32),
        "sex": np.array(sex_list, dtype=np.int8),
        "dx": np.array(dx_list, dtype=object),
        "rec_id": np.array(rec_ids, dtype=object),
        "n_hea_total": np.array([n_hea_total], dtype=np.int64),
        "n_excluded": np.array([n_excluded], dtype=np.int64),
    }
    _atomic_savez_compressed(npz_path, **out)
    if os.path.exists(npz_path) and os.path.getsize(npz_path) > 10_000_000 and os.path.exists(zip_path):
        os.remove(zip_path)
    return out, pd.read_csv(snomed_csv)


CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN = frozenset({
    "429622005",  # STD (ST-segment depression)
    "428750005",  # NSSTTA (Nonspecific ST-T abnormality)
    "164934002",  # TAb (T-wave abnormal)
    "59931005",   # TInv (T-wave inversion)
    "164861001",  # Myocardial ischemia
    "54329005",   # Acute myocardial infarction of anterior wall
    "57054005",   # Acute myocardial infarction
    "70422006",   # Acute subendocardial infarction
})


class ChapmanCohortAdapter(CohortSource):
    """Chapman-Shaoxing 45k external Asian hospital cohort adapter implementing CohortSource."""

    name = "chapman"

    def ensure_cached(self, cache_dir: str) -> Dict[str, object]:
        return ensure_chapman_45k_dual_3l4l_250hz(cache_dir)

    def build_labels(self, metadata_df: object) -> Tuple[np.ndarray, np.ndarray]:
        data = metadata_df if isinstance(metadata_df, dict) else {}
        y_ste = np.asarray(data.get("y_ste", np.zeros(0)), dtype=np.float32)
        y = y_ste[:, None] if y_ste.ndim == 1 and len(y_ste) else np.zeros((0, 1), dtype=np.float32)
        return y, np.ones_like(y, dtype=np.float32)
