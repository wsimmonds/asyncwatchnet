"""Full ~800,000-record MIMIC-IV-ECG v1.0 stream-and-pack & longitudinal patient-disjoint splitting pipeline.

Key engineering guarantees:
  1. Persists & reuses the single 33.80 GiB archive (`mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip`,
     36,295,288,053 bytes, SHA-256 verified) with HTTP Range resume—never extracting 1.6M loose files (90.4 GB).
  2. Streams `record_list.csv` + `machine_measurements.csv` directly from the `.zip`, assigning deterministic
     100% patient-disjoint 10-fold splits (`train` folds 0-7, `cal` fold 8, `test` fold 9) via BLAKE2b-64(`subject_id`)
     and indexing chronological per-patient longitudinal trajectories (`visit_idx`, `days_since_baseline`, `prev_study_id`).
  3. Unpacks all ~800,035 `.hea`/`.dat` pairs using zero-Central-Directory-duplication `os.pread` workers sorted by
     ZIP byte offset, dynamically parsing per-channel gain (`200.0(0)/mV`), baseline, and channel names
     (`I, III, V1, V2, V3`), masking/interpolating WFDB `-32768` lead-off sentinels before `500 -> 250 Hz` boxcar
     anti-aliasing, and checkpointing contiguous `(N_fold, 5, 2500)` `float16` shards (`~1.86 GiB`/fold).
"""

from __future__ import annotations

import bz2
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import lzma
import os
import re
import shutil
import ssl
import struct
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from ....app.runtime import ProgressBar, format_bytes
from ....core.signal.dsp import FS, FULL_LEN, derive_bipolar_chest_leads, slice_sequential_windows
from ..shared import is_remote_fuse_path

MIMIC_ZIP_FILENAME = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"
MIMIC_ZIP_PREFIX = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
MIMIC_ZIP_EXPECTED_BYTES = 36_295_288_053
MIMIC_ZIP_EXPECTED_SHA256 = "a2de85148e34984baca84460026ab439535d478233a638d521d4c2934b0d168f"

MIMIC_ZIP_URLS: Tuple[str, ...] = (
    "https://huggingface.co/datasets/PhurinutR/MIMIC-IV-ECG/resolve/main/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip",
    "https://physionet.org/static/published-projects/mimic-iv-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip",
)

TARGET_LEADS_5: Tuple[str, ...] = ("I", "III", "V1", "V2", "V3")
TARGET_LEADS_LAT3: Tuple[str, ...] = ("V4", "V5", "V6")
_LEAD_ALIASES: Dict[str, str] = {
    "I": "I",
    "LEAD I": "I",
    "MLI": "I",
    "III": "III",
    "LEAD III": "III",
    "MLIII": "III",
    "V1": "V1",
    "V2": "V2",
    "V3": "V3",
    "V4": "V4",
    "V5": "V5",
    "V6": "V6",
}
_GAIN_BASE_RE = re.compile(
    r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(?:\(([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\))?$"
)
_WFDB_INVALID_THRESHOLD = -32760
_FP16_CLIP_MV = 32.0

# Worker-process read-only file descriptor cache for zero-NameToInfo `os.pread` unpacking
_WORKER_ZIP_PATH: Optional[str] = None
_WORKER_ZIP_FD: Optional[int] = None


def _sha256_file(path: str, desc: str = "Verify SHA-256") -> str:
    total = os.path.getsize(path)
    h = hashlib.sha256()
    chunk_sz = 16 * 1024 * 1024
    with open(path, "rb") as f, ProgressBar(total=total, desc=desc, is_bytes=True) as pbar:
        while True:
            buf = f.read(chunk_sz)
            if not buf:
                break
            h.update(buf)
            pbar.update(len(buf))
    return h.hexdigest()


def _write_sha256_sidecar(zip_path: str, digest: str) -> None:
    sidecar = f"{zip_path}.sha256"
    tmp = f"{sidecar}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{digest}  {os.path.basename(zip_path)}\n")
    os.replace(tmp, sidecar)


def _read_sha256_sidecar(zip_path: str) -> Optional[str]:
    sidecar = f"{zip_path}.sha256"
    if not os.path.exists(sidecar):
        return None
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            tok = f.read().strip().split()
            return tok[0].lower() if tok else None
    except OSError:
        return None


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: str) -> Iterator[None]:
    """Acquire an exclusive advisory lock (`fcntl.flock`) on `lock_path` to serialize concurrent downloads."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _try_reuse_existing_mimic_zip(
    target_zip: str,
    *,
    expected_bytes: Optional[int],
    expected_sha256: Optional[str],
    verify_existing_sha256: bool,
) -> Optional[str]:
    """Return `target_zip` if it already exists and passes size/ZIP/SHA-256 checks, else None."""
    if not os.path.exists(target_zip):
        return None
    actual_sz = os.path.getsize(target_zip)
    size_ok = (expected_bytes is None) or (actual_sz == expected_bytes)
    if size_ok and zipfile.is_zipfile(target_zip):
        if expected_sha256:
            sidecar_digest = _read_sha256_sidecar(target_zip)
            if sidecar_digest and sidecar_digest != expected_sha256.lower():
                raise RuntimeError(
                    f"Cached MIMIC-IV-ECG ZIP sidecar SHA-256 mismatch: {sidecar_digest} != {expected_sha256}"
                )
            if verify_existing_sha256 and sidecar_digest != expected_sha256.lower():
                digest = _sha256_file(target_zip, desc="Verify cached MIMIC-IV-ECG ZIP")
                if digest.lower() != expected_sha256.lower():
                    raise RuntimeError(
                        f"Cached MIMIC-IV-ECG ZIP SHA-256 mismatch: {digest} != {expected_sha256}"
                    )
                _write_sha256_sidecar(target_zip, digest.lower())
        print(
            f"[mimic] Reusing persisted MIMIC-IV-ECG archive ({format_bytes(actual_sz)}): {target_zip}",
            flush=True,
        )
        return target_zip
    print(
        f"[mimic] Existing file at {target_zip} has unexpected size ({actual_sz} vs {expected_bytes}); re-acquiring.",
        flush=True,
    )
    return None


def _finalize_downloaded_mimic_part(
    part_path: str,
    target_zip: str,
    *,
    expected_sha256: Optional[str],
    inline_digest: Optional[str],
    mirror_host: str,
    on_persisted: Optional[Callable[[], None]],
) -> str:
    """Verify SHA-256 (if configured), atomically promote `.part` -> `target_zip`, write `.sha256`, and trigger `on_persisted`."""
    final_sz = os.path.getsize(part_path)
    verified_digest: Optional[str] = None
    if expected_sha256:
        digest = inline_digest if inline_digest is not None else _sha256_file(part_path, desc="Verify MIMIC-IV-ECG SHA-256")
        if digest.lower() != expected_sha256.lower():
            os.remove(part_path)
            raise RuntimeError(
                f"MIMIC-IV-ECG SHA-256 mismatch from {mirror_host}: got {digest}, expected {expected_sha256}"
            )
        verified_digest = digest.lower()

    os.replace(part_path, target_zip)
    if verified_digest is not None:
        _write_sha256_sidecar(target_zip, verified_digest)
    print(
        f"[mimic] Persisted verified archive ({format_bytes(final_sz)}) -> {target_zip}",
        flush=True,
    )
    if on_persisted is not None:
        on_persisted()
    return target_zip


def _stream_mimic_part_once(
    url: str,
    part_path: str,
    *,
    expected_bytes: Optional[int],
    expected_sha256: Optional[str],
    ssl_ctx: ssl.SSLContext,
    chunk_bytes: int,
) -> Optional[str]:
    """Perform one HTTP (Range-resumable) download attempt into `part_path`; return inline SHA-256 hex if computed."""
    mirror_host = urllib.parse.urlparse(url).netloc
    resume_offset = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    if expected_bytes is not None and resume_offset > expected_bytes:
        os.remove(part_path)
        resume_offset = 0
    if expected_bytes is not None and resume_offset == expected_bytes:
        return None

    headers = {"User-Agent": "asyncwatchnet/2.0"}
    if resume_offset > 0:
        headers["Range"] = f"bytes={resume_offset}-"

    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url!r}")
    req = urllib.request.Request(url, headers=headers)  # noqa: S310
    with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:  # noqa: S310
        status = getattr(resp, "status", 200)
        if resume_offset > 0 and status == 200:
            # Server ignored Range header; restart cleanly from byte 0
            resume_offset = 0
        content_len = resp.headers.get("Content-Length")
        total_bytes = (
            expected_bytes
            if expected_bytes is not None
            else ((resume_offset + int(content_len)) if content_len else 0)
        )
        inline_hasher = hashlib.sha256() if (resume_offset == 0 and expected_sha256) else None
        mode = "ab" if resume_offset > 0 else "wb"
        desc = f"Download MIMIC-IV-ECG ({mirror_host})"
        with open(part_path, mode) as out_f, ProgressBar(total=total_bytes, desc=desc, is_bytes=True) as pbar:
            if resume_offset > 0:
                pbar.update(resume_offset)
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                out_f.write(buf)
                if inline_hasher is not None:
                    inline_hasher.update(buf)
                pbar.update(len(buf))
            out_f.flush()
            os.fsync(out_f.fileno())

    final_sz = os.path.getsize(part_path)
    if expected_bytes is not None and final_sz != expected_bytes:
        raise IOError(f"Incomplete download ({final_sz} / {expected_bytes} bytes)")
    return inline_hasher.hexdigest() if inline_hasher is not None else None


def ensure_mimic_iv_ecg_zip(
    cache_dir: str,
    zip_path: Optional[str] = None,
    urls: Sequence[str] = MIMIC_ZIP_URLS,
    expected_bytes: Optional[int] = MIMIC_ZIP_EXPECTED_BYTES,
    expected_sha256: Optional[str] = MIMIC_ZIP_EXPECTED_SHA256,
    verify_existing_sha256: bool = False,
    on_persisted: Optional[Callable[[], None]] = None,
) -> str:
    """Persistently download (or reuse if already present) the 33.80 GiB MIMIC-IV-ECG v1.0 ZIP archive.

    Supports HTTP `Range` resumption across transient disconnects, guards `.part` with an exclusive advisory lock
    (`fcntl.flock` on `{part_path}.lock`) so concurrent downloads cannot corrupt `.part`, and commits immediately via
    `on_persisted` (e.g. `vol.commit` on Modal) so future runs reuse the archive with zero network transfer.
    """
    target_zip = zip_path or os.path.join(cache_dir, "mimic_iv_ecg", MIMIC_ZIP_FILENAME)
    os.makedirs(os.path.dirname(os.path.abspath(target_zip)), exist_ok=True)

    reused = _try_reuse_existing_mimic_zip(
        target_zip,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
        verify_existing_sha256=verify_existing_sha256,
    )
    if reused is not None:
        return reused

    part_path = f"{target_zip}.part"
    lock_path = f"{part_path}.lock"
    chunk_bytes = 8 * 1024 * 1024
    ssl_ctx = ssl.create_default_context()
    last_err: Optional[Exception] = None

    with _exclusive_file_lock(lock_path):
        # Double-check after acquiring lock in case a peer downloader just completed the archive
        reused = _try_reuse_existing_mimic_zip(
            target_zip,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            verify_existing_sha256=verify_existing_sha256,
        )
        if reused is not None:
            return reused

        for url in urls:
            mirror_host = urllib.parse.urlparse(url).netloc
            for attempt in range(1, 6):
                try:
                    inline_digest = _stream_mimic_part_once(
                        url,
                        part_path,
                        expected_bytes=expected_bytes,
                        expected_sha256=expected_sha256,
                        ssl_ctx=ssl_ctx,
                        chunk_bytes=chunk_bytes,
                    )
                    return _finalize_downloaded_mimic_part(
                        part_path,
                        target_zip,
                        expected_sha256=expected_sha256,
                        inline_digest=inline_digest,
                        mirror_host=mirror_host,
                        on_persisted=on_persisted,
                    )
                except urllib.error.HTTPError as exc:
                    last_err = exc
                    if exc.code == 416:
                        with contextlib.suppress(FileNotFoundError):
                            os.remove(part_path)
                        print(
                            f"[mimic] Mirror {mirror_host} returned HTTP 416 (Range Not Satisfiable); "
                            f"removed stale '{part_path}' and retrying from byte 0...",
                            flush=True,
                        )
                        continue
                    wait_s = min(2**attempt, 20)
                    print(
                        f"[mimic] Mirror {mirror_host} attempt {attempt}/5 interrupted ({exc}); retrying in {wait_s}s...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    wait_s = min(2**attempt, 20)
                    print(
                        f"[mimic] Mirror {mirror_host} attempt {attempt}/5 interrupted ({exc}); retrying in {wait_s}s...",
                        flush=True,
                    )
                    time.sleep(wait_s)

            # Check if `.part` actually reached exact completion before moving to next mirror
            if os.path.exists(part_path) and expected_bytes is not None and os.path.getsize(part_path) == expected_bytes:
                return _finalize_downloaded_mimic_part(
                    part_path,
                    target_zip,
                    expected_sha256=expected_sha256,
                    inline_digest=None,
                    mirror_host=mirror_host,
                    on_persisted=on_persisted,
                )

    raise RuntimeError(f"Failed to download MIMIC-IV-ECG archive from all mirrors. Last error: {last_err}")


def assign_subject_fold(subject_id: int) -> int:
    """Deterministic patient-disjoint fold in `0..9` from `subject_id` via 64-bit BLAKE2b."""
    digest = hashlib.blake2b(str(int(subject_id)).encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 10


def fold_to_split(fold: int) -> str:
    """Map fold `0..7 -> 'train'`, `8 -> 'cal'` (Mondrian conformal calibration), `9 -> 'test'`."""
    if fold < 8:
        return "train"
    if fold == 8:
        return "cal"
    return "test"


def _extract_clinical_report_flags(report_text: pd.Series) -> pd.DataFrame:
    """Vectorized extraction of machine-measurement ECG cart diagnostic flags from `report_0..report_17`."""
    txt = report_text.fillna("").astype(str).str.lower()

    neg_acute = txt.str.contains(
        r"\bno\s+acute\s+(?:ischemi|infarct|injury|mi\b|st)\b|\bno\s+st\s+elevation\b",
        regex=True,
    )
    raw_acute_mi = txt.str.contains(
        r"\*{2,}\s*acute\s+mi\b"
        r"|\bstemi\b"
        r"|\b(?:acute|recent|evolving)\s+(?:[a-z-]+\s+){0,3}(?:mi\b|myocardial\s+infarct|infarct|injury)\b"
        r"|\bst\s+elevation\b[^|]*\b(?:acute|infarct|injury)\b"
        r"|\btransmural\s+(?:ischemi|injury|infarct)\b",
        regex=True,
    )
    flag_acute_mi_stemi = raw_acute_mi & (~neg_acute)

    flag_st_elevation = txt.str.contains(
        r"\bst\s*(?:-|\s)\s*elevation\b|\bst\s+elev\b|\bste\b",
        regex=True,
    ) & (~txt.str.contains(r"\bno\s+st\s*(?:-|\s)\s*elevation\b", regex=True))

    flag_old_prior_infarct = txt.str.contains(
        r"\b(?:old|prior|previous|healed|chronic)\s+(?:[a-z-]+\s+){0,3}infarct"
        r"|\binfarct[a-z]*\s*,?\s*(?:age\s+undetermined|old|prior|probable|possible|cannot\s+rule\s+out)"
        r"|\bcannot\s+rule\s+out\s+(?:[a-z-]+\s+){0,3}infarct"
        r"|\bpathologic(?:al)?\s+q\b",
        regex=True,
    )

    flag_ischemia_stt = txt.str.contains(
        r"\bischemi[ac]?\b"
        r"|\bsubendocardial\s+injury\b"
        r"|\bst\s*(?:-|\s)\s*depression\b"
        r"|\bt\s*(?:-|\s)\s*wave\s+inversion\b"
        r"|\binverted\s+t\b"
        r"|\bst-t\s+(?:abnormality|change)\b",
        regex=True,
    ) & (~txt.str.contains(r"\bno\s+(?:acute\s+)?ischemi", regex=True))

    flag_mimic_bbb_lvh_paced = txt.str.contains(
        r"\b(?:left|right)\s+bundle\s+branch\s+block\b"
        r"|\b[lr]bbb\b"
        r"|\bleft\s+ventricular\s+hypertrophy\b"
        r"|\blvh\b"
        r"|\bpaced\b|\bpacemaker\b"
        r"|\bwolff-parkinson-white\b|\bwpw\b",
        regex=True,
    )

    flag_early_repol_pericarditis = txt.str.contains(
        r"\bearly\s+repolarization\b|\bpericarditis\b",
        regex=True,
    )

    flag_afib_flutter = txt.str.contains(
        r"\batrial\s+fibrillation\b|\batrial\s+flutter\b|\ba-fib\b",
        regex=True,
    )

    flag_normal_ecg = txt.str.contains(
        r"\bnormal\s+ecg\b|\bwithin\s+normal\s+limits\b",
        regex=True,
    ) & (~txt.str.contains(r"\babnormal\s+ecg\b|\bborderline\s+ecg\b", regex=True))

    return pd.DataFrame(
        {
            "flag_acute_mi_stemi": flag_acute_mi_stemi.astype(bool),
            "flag_st_elevation": flag_st_elevation.astype(bool),
            "flag_ischemia_stt": flag_ischemia_stt.astype(bool),
            "flag_old_prior_infarct": flag_old_prior_infarct.astype(bool),
            "flag_mimic_bbb_lvh_paced": flag_mimic_bbb_lvh_paced.astype(bool),
            "flag_early_repol_pericarditis": flag_early_repol_pericarditis.astype(bool),
            "flag_afib_flutter": flag_afib_flutter.astype(bool),
            "flag_normal_ecg": flag_normal_ecg.astype(bool),
        },
        index=report_text.index,
    )


def _locate_zip_member(zf: zipfile.ZipFile, basename: str) -> Tuple[str, str]:
    """Locate `record_list.csv` either under the canonical prefix or at archive root, returning `(member, prefix)`."""
    cand = f"{MIMIC_ZIP_PREFIX}/{basename}"
    if cand in zf.NameToInfo:
        return cand, f"{MIMIC_ZIP_PREFIX}/"
    if basename in zf.NameToInfo:
        return basename, ""
    suffix = f"/{basename}"
    for name in zf.NameToInfo:
        if name.endswith(suffix):
            return name, name[: -len(basename)]
    raise FileNotFoundError(f"Could not find '{basename}' inside {zf.filename}")


def build_mimic_metadata_and_splits(
    zf: zipfile.ZipFile,
    max_records: Optional[int] = None,
) -> Tuple[pd.DataFrame, str]:
    """Stream `record_list.csv` + `machine_measurements.csv` from open `ZipFile` and build longitudinal splits."""
    rec_member, prefix = _locate_zip_member(zf, "record_list.csv")
    print(f"[mimic] Streaming {rec_member} from ZIP...", flush=True)
    with zf.open(rec_member, "r") as f:
        rec_df = pd.read_csv(
            f,
            dtype={
                "subject_id": "int64",
                "study_id": "int64",
                "ecg_time": "string",
                "path": "string",
            },
        )
    rec_df = rec_df.drop_duplicates(subset=["study_id"], keep="first").reset_index(drop=True)

    mm_name = f"{prefix}machine_measurements.csv"
    if mm_name in zf.NameToInfo:
        print(f"[mimic] Streaming {mm_name} from ZIP...", flush=True)
        report_Cols = [f"report_{i}" for i in range(18)]
        mm_dtypes: Dict[str, str] = {c: "string" for c in report_Cols}
        mm_dtypes.update(
            {
                "subject_id": "int64",
                "study_id": "int64",
                "cart_id": "string",
                "ecg_time": "string",
                "bandwidth": "string",
                "filtering": "string",
            }
        )
        with zf.open(mm_name, "r") as f:
            mm_df = pd.read_csv(f, dtype=mm_dtypes, low_memory=False)
        mm_df = mm_df.drop_duplicates(subset=["study_id"], keep="first")

        present_reports = [c for c in report_Cols if c in mm_df.columns]
        if present_reports:
            rep_mat = mm_df[present_reports].fillna("").astype(str)
            # Concatenate non-empty cart statements cleanly with ' | '
            joined_reports = [
                " | ".join(s.strip() for s in row if s and s.strip())
                for row in rep_mat.itertuples(index=False, name=None)
            ]
            mm_df = mm_df.assign(report_text=pd.Series(joined_reports, index=mm_df.index, dtype="string"))
        else:
            mm_df = mm_df.assign(report_text=pd.Series([""] * len(mm_df), index=mm_df.index, dtype="string"))

        keep_mm_cols = ["study_id", "cart_id", "bandwidth", "filtering", "report_text"]
        for num_col in (
            "rr_interval",
            "p_onset",
            "p_end",
            "qrs_onset",
            "qrs_end",
            "t_end",
            "p_axis",
            "qrs_axis",
            "t_axis",
        ):
            if num_col in mm_df.columns:
                mm_df[num_col] = pd.to_numeric(mm_df[num_col], errors="coerce").astype("float32")
                keep_mm_cols.append(num_col)

        keep_mm_cols = [c for c in keep_mm_cols if c in mm_df.columns]
        df = rec_df.merge(mm_df[keep_mm_cols], on="study_id", how="left")
    else:
        df = rec_df.copy()
        df["report_text"] = pd.Series([""] * len(df), dtype="string")

    if max_records is not None and 0 < max_records < len(df):
        # Select complete longitudinal patient trajectories deterministically so multi-visit pairs stay intact
        subj_counts = df.groupby("subject_id", sort=True).size()
        selected_subjects: List[int] = []
        acc = 0
        for sid, cnt in subj_counts.items():
            if acc + int(cnt) > max_records and acc > 0 and int(cnt) > (max_records - acc):
                continue
            selected_subjects.append(int(sid))
            acc += int(cnt)
            if acc >= max_records:
                break
        df = df[df["subject_id"].isin(selected_subjects)].iloc[:max_records].copy()

    # Deterministic 10-fold patient-disjoint assignment
    unique_subjects = df["subject_id"].unique()
    subj_to_fold = {int(sid): assign_subject_fold(int(sid)) for sid in unique_subjects}
    df["fold"] = df["subject_id"].map(subj_to_fold).astype("int8")
    df["split"] = df["fold"].map(fold_to_split).astype("string")

    # Verify strict 0-patient leakage across splits
    train_s = set(df.loc[df["split"] == "train", "subject_id"].unique())
    cal_s = set(df.loc[df["split"] == "cal", "subject_id"].unique())
    test_s = set(df.loc[df["split"] == "test", "subject_id"].unique())
    if (train_s & cal_s) or (train_s & test_s) or (cal_s & test_s):
        raise AssertionError("Patient overlap detected across train/cal/test splits!")

    # Chronological longitudinal sorting & delta indexing within each patient
    ecg_dt = pd.to_datetime(df["ecg_time"], errors="coerce")
    df["_ecg_dt"] = ecg_dt
    df = df.sort_values(["fold", "subject_id", "_ecg_dt", "study_id"], kind="mergesort").reset_index(drop=True)

    grp = df.groupby("subject_id", sort=False)
    df["visit_idx"] = grp.cumcount().astype("int32")
    df["n_patient_visits"] = grp["study_id"].transform("size").astype("int32")
    df["baseline_study_id"] = grp["study_id"].transform("first").astype("int64")
    df["prev_study_id"] = grp["study_id"].shift(1).fillna(-1).astype("int64")

    first_dt = grp["_ecg_dt"].transform("first")
    prev_dt = grp["_ecg_dt"].shift(1)
    df["days_since_baseline"] = ((df["_ecg_dt"] - first_dt).dt.total_seconds() / 86400.0).astype("float32")
    df["days_since_prev"] = ((df["_ecg_dt"] - prev_dt).dt.total_seconds() / 86400.0).astype("float32")
    df = df.drop(columns=["_ecg_dt"])

    # Structured clinical machine-report boolean flags
    flags_df = _extract_clinical_report_flags(df["report_text"])
    for col in flags_df.columns:
        df[col] = flags_df[col].values

    return df, prefix


def _interpolate_1d_invalids(sig: np.ndarray, invalid_mask: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Linearly interpolate isolated WFDB invalid samples (`-32768`); return `(clean_sig, lead_has_valid_signal)`."""
    if not np.any(invalid_mask):
        return sig, True
    valid_idx = np.flatnonzero(~invalid_mask)
    if valid_idx.size == 0:
        return np.zeros_like(sig), False
    if valid_idx.size == 1:
        return np.full_like(sig, sig[valid_idx[0]]), True
    out = sig.copy()
    inv_idx = np.flatnonzero(invalid_mask)
    out[inv_idx] = np.interp(inv_idx, valid_idx, sig[valid_idx])
    return out, True


def _parse_wfdb_header_channels(
    lines: Sequence[str],
    n_sig: int,
    target_set: set[str],
) -> Tuple[Dict[str, Tuple[int, float, float, int]], int]:
    """Parse WFDB signal specification lines and return `(lead_to_chan, data_byte_offset)`."""
    lead_to_chan: Dict[str, Tuple[int, float, float, int]] = {}
    data_byte_offset = 0

    for ch_idx in range(n_sig):
        parts = lines[1 + ch_idx].split()
        if len(parts) < 3:
            continue
        fmt_tok = parts[1]
        if "+" in fmt_tok:
            with contextlib.suppress(ValueError):
                data_byte_offset = int(fmt_tok.split("+", 1)[1].split(":", 1)[0])
        fmt_code = re.split(r"[+x:]", fmt_tok)[0]
        if fmt_code not in ("16", "61"):
            raise ValueError(f"Unsupported WFDB binary format '{fmt_tok}' (expected format 16)")
        little_endian = fmt_code == "16"

        gain_unit = parts[2].split("/")
        gain_str = gain_unit[0]
        unit_str = gain_unit[1].strip().lower() if len(gain_unit) > 1 else "mv"

        adc_zero = float(parts[4]) if len(parts) > 4 else 0.0
        m = _GAIN_BASE_RE.match(gain_str)
        if m:
            gain = float(m.group(1))
            baseline = float(m.group(2)) if m.group(2) is not None else adc_zero
        else:
            gain = 200.0
            baseline = adc_zero
        if gain == 0.0:
            gain = 200.0

        if unit_str in ("uv", "microvolt", "microvolts"):
            gain *= 1000.0
        elif unit_str in ("v", "volt", "volts"):
            gain *= 0.001

        raw_name = " ".join(parts[8:]).strip().upper() if len(parts) >= 9 else parts[-1].strip().upper()
        canon_name = _LEAD_ALIASES.get(raw_name, raw_name)
        if canon_name in target_set and canon_name not in lead_to_chan:
            lead_to_chan[canon_name] = (ch_idx, gain, baseline, 1 if little_endian else 0)

    return lead_to_chan, data_byte_offset


def decode_mimic_wfdb_leads_250hz(
    hea_bytes: bytes,
    dat_bytes: bytes,
    target_leads: Sequence[str] = TARGET_LEADS_5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a MIMIC-IV-ECG `.hea` + `.dat` pair to `(len(target_leads), 2500)` `float16` mV at `250 Hz`."""
    n_target = len(target_leads)
    target_set = set(target_leads)
    lines = [
        ln.strip()
        for ln in hea_bytes.decode("latin-1", errors="replace").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("Empty WFDB .hea header")

    hdr = lines[0].split()
    if len(hdr) < 4:
        raise ValueError(f"Malformed WFDB header line: {lines[0]!r}")
    n_sig = int(hdr[1])
    fs = float(hdr[2].split("/")[0])
    n_samp_hdr = int(hdr[3])

    if len(lines) < 1 + n_sig:
        raise ValueError(f"WFDB header declares {n_sig} signals but only has {len(lines) - 1} signal lines")

    lead_to_chan, data_byte_offset = _parse_wfdb_header_channels(lines, n_sig, target_set)

    payload = memoryview(dat_bytes)[data_byte_offset:]
    bytes_per_frame = 2 * n_sig
    avail_frames = len(payload) // bytes_per_frame
    n_frames = min(n_samp_hdr, avail_frames) if n_samp_hdr > 0 else avail_frames
    if n_frames <= 0:
        return np.zeros((n_target, FULL_LEN), dtype=np.float16), {
            "decode_ok": False,
            "is_full_10s": False,
            "orig_fs": float(fs),
            "orig_samples": 0,
            "valid_lead_mask": 0,
            "has_invalid_samples": True,
            "invalid_sample_frac": 1.0,
            "lead_ptp_mv_max": 0.0,
        }

    first_le = next(iter(lead_to_chan.values()))[3] if lead_to_chan else 1
    dt = "<i2" if first_le == 1 else ">i2"
    raw_mat = np.frombuffer(payload[: n_frames * bytes_per_frame], dtype=dt).reshape(n_frames, n_sig)

    leads_mv = np.zeros((n_target, n_frames), dtype=np.float32)
    valid_lead_mask = 0
    total_invalid_samples = 0
    total_checked_samples = n_target * n_frames

    for out_i, lead_name in enumerate(target_leads):
        spec = lead_to_chan.get(lead_name)
        if spec is None:
            total_invalid_samples += n_frames
            continue
        ch_idx, gain, baseline, _ = spec
        raw_ch = raw_mat[:, ch_idx]
        inv_mask = (raw_ch <= _WFDB_INVALID_THRESHOLD) | (raw_ch >= 32767)
        n_inv = int(np.count_nonzero(inv_mask))
        total_invalid_samples += n_inv

        mv_ch = (raw_ch.astype(np.float32) - np.float32(baseline)) / np.float32(gain)
        if n_inv > 0:
            mv_ch, has_valid = _interpolate_1d_invalids(mv_ch, inv_mask)
        else:
            has_valid = True

        if has_valid:
            valid_lead_mask |= 1 << out_i
            leads_mv[out_i] = mv_ch

    fs_round = round(fs)
    if fs_round == 500:
        n_even = (min(n_frames, 5000) // 2) * 2
        decim = 0.5 * (leads_mv[:, 0:n_even:2] + leads_mv[:, 1:n_even:2])
    elif fs_round == FS:
        decim = leads_mv[:, : min(n_frames, FULL_LEN)]
    else:
        decim = resample_poly(leads_mv, up=FS, down=max(fs_round, 1), axis=1).astype(np.float32)

    out_250 = np.zeros((n_target, FULL_LEN), dtype=np.float32)
    keep_len = min(decim.shape[1], FULL_LEN)
    if keep_len > 0:
        out_250[:, :keep_len] = decim[:, :keep_len]

    np.clip(out_250, -_FP16_CLIP_MV, _FP16_CLIP_MV, out=out_250)
    ptp_max = float(np.max(np.ptp(out_250, axis=1))) if keep_len > 1 else 0.0
    is_full_10s = bool((n_frames / max(fs, 1.0)) >= 9.9 and keep_len == FULL_LEN)

    full_mask = (1 << n_target) - 1
    return out_250.astype(np.float16), {
        "decode_ok": bool(valid_lead_mask == full_mask),
        "is_full_10s": is_full_10s,
        "orig_fs": float(fs),
        "orig_samples": int(n_frames),
        "valid_lead_mask": int(valid_lead_mask),
        "has_invalid_samples": bool(total_invalid_samples > 0),
        "invalid_sample_frac": float(total_invalid_samples / max(total_checked_samples, 1)),
        "lead_ptp_mv_max": ptp_max,
    }


def decode_mimic_wfdb_5lead_250hz(hea_bytes: bytes, dat_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a MIMIC-IV-ECG `.hea` + `.dat` pair to `(5, 2500)` `float16` mV `[I, III, V1, V2, V3]` at `250 Hz`."""
    return decode_mimic_wfdb_leads_250hz(hea_bytes, dat_bytes, target_leads=TARGET_LEADS_5)


def decode_mimic_wfdb_lat3_250hz(hea_bytes: bytes, dat_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode a MIMIC-IV-ECG `.hea` + `.dat` pair to `(3, 2500)` `float16` mV `[V4, V5, V6]` at `250 Hz`."""
    return decode_mimic_wfdb_leads_250hz(hea_bytes, dat_bytes, target_leads=TARGET_LEADS_LAT3)


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read up to `size` bytes starting at `offset` via `os.pread`, handling short kernel reads."""
    chunks: List[bytes] = []
    rem = size
    pos = offset
    while rem > 0:
        buf = os.pread(fd, rem, pos)
        if not buf:
            break
        chunks.append(buf)
        got = len(buf)
        rem -= got
        pos += got
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _pread_zip_entry(fd: int, header_offset: int, compress_size: int, compress_type: int) -> bytes:
    """Decompress a ZIP entry directly via `os.pread` using its Central Directory offset—zero `NameToInfo` RAM."""
    initial_read = 256 + compress_size
    buf = _pread_exact(fd, initial_read, header_offset)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP local file header signature at offset {header_offset}")
    fname_len, extra_len = struct.unpack_from("<HH", buf, 26)
    data_rel = 30 + fname_len + extra_len
    needed = data_rel + compress_size
    if len(buf) < needed:
        tail = _pread_exact(fd, needed - len(buf), header_offset + len(buf))
        comp_bytes = buf[data_rel:] + tail
    else:
        comp_bytes = memoryview(buf)[data_rel:needed]

    if compress_type == zipfile.ZIP_STORED:
        return bytes(comp_bytes)
    if compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp_bytes, -15)
    if compress_type == zipfile.ZIP_BZIP2:
        return bz2.decompress(comp_bytes)
    if compress_type == zipfile.ZIP_LZMA:
        return lzma.decompress(comp_bytes)
    raise NotImplementedError(f"Unsupported ZIP compression method: {compress_type}")


def _init_zip_worker(zip_path: str) -> None:
    global _WORKER_ZIP_PATH, _WORKER_ZIP_FD
    if _WORKER_ZIP_FD is not None:
        with contextlib.suppress(OSError):
            os.close(_WORKER_ZIP_FD)
    _WORKER_ZIP_PATH = zip_path
    _WORKER_ZIP_FD = os.open(zip_path, os.O_RDONLY)


def _decode_zip_batch_worker(
    batch: List[Tuple[int, int, int, int, int, int, int]]
) -> List[Tuple[int, Optional[np.ndarray], Dict[str, Any]]]:
    """Decode a batch of `(row_in_fold, hea_off, hea_csz, hea_ct, dat_off, dat_csz, dat_ct)` tuples in C/NumPy."""
    assert _WORKER_ZIP_FD is not None, "Worker ZIP file descriptor not initialized"
    fd = _WORKER_ZIP_FD
    results: List[Tuple[int, Optional[np.ndarray], Dict[str, Any]]] = []
    for row_idx, h_off, h_csz, h_ct, d_off, d_csz, d_ct in batch:
        if h_off < 0 or d_off < 0:
            results.append(
                (
                    row_idx,
                    None,
                    {
                        "decode_ok": False,
                        "is_full_10s": False,
                        "orig_fs": 0.0,
                        "orig_samples": 0,
                        "valid_lead_mask": 0,
                        "has_invalid_samples": True,
                        "invalid_sample_frac": 1.0,
                        "lead_ptp_mv_max": 0.0,
                    },
                )
            )
            continue
        try:
            hea_bytes = _pread_zip_entry(fd, h_off, h_csz, h_ct)
            dat_bytes = _pread_zip_entry(fd, d_off, d_csz, d_ct)
            arr_fp16, stats = decode_mimic_wfdb_5lead_250hz(hea_bytes, dat_bytes)
            results.append((row_idx, arr_fp16, stats))
        except Exception:  # noqa: BLE001
            results.append(
                (
                    row_idx,
                    None,
                    {
                        "decode_ok": False,
                        "is_full_10s": False,
                        "orig_fs": 0.0,
                        "orig_samples": 0,
                        "valid_lead_mask": 0,
                        "has_invalid_samples": True,
                        "invalid_sample_frac": 1.0,
                        "lead_ptp_mv_max": 0.0,
                    },
                )
            )
    return results


def has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def write_metadata_table(df: pd.DataFrame, target_parquet_path: str) -> str:
    """Write metadata table as Zstandard-compressed Apache Parquet (or `.csv.gz` fallback if pyarrow is absent)."""
    os.makedirs(os.path.dirname(os.path.abspath(target_parquet_path)), exist_ok=True)
    if has_pyarrow():
        tmp = f"{target_parquet_path}.tmp.{os.getpid()}"
        df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
        os.replace(tmp, target_parquet_path)
        return target_parquet_path

    fallback_path = re.sub(r"\.parquet$", "", target_parquet_path) + ".csv.gz"
    tmp = f"{fallback_path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, fallback_path)
    return fallback_path


def read_metadata_table(path_or_stem: str) -> pd.DataFrame:
    """Read metadata table written by `write_metadata_table` (`.parquet` or `.csv.gz` fallback)."""
    if os.path.exists(path_or_stem):
        if path_or_stem.endswith(".parquet"):
            return pd.read_parquet(path_or_stem)
        return pd.read_csv(path_or_stem, low_memory=False)
    alt_pq = re.sub(r"\.csv\.gz$", "", path_or_stem) + ".parquet"
    if os.path.exists(alt_pq):
        return pd.read_parquet(alt_pq)
    alt_csv = re.sub(r"\.parquet$", "", path_or_stem) + ".csv.gz"
    if os.path.exists(alt_csv):
        return pd.read_csv(alt_csv, low_memory=False)
    raise FileNotFoundError(f"Metadata table not found at {path_or_stem}")


def _stage_and_commit_npy(staging_npy: str, final_npy: str) -> None:
    """Atomically move or stream-copy staged `.npy` shard onto destination (handles cross-device `/tmp -> /vol`)."""
    os.makedirs(os.path.dirname(os.path.abspath(final_npy)), exist_ok=True)
    try:
        os.replace(staging_npy, final_npy)
    except OSError:
        part = f"{final_npy}.part.{os.getpid()}"
        with open(staging_npy, "rb") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst, length=32 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(part, final_npy)
        with contextlib.suppress(OSError):
            os.remove(staging_npy)


def _fold_complete_marker_path(out_root: str, fold_id: int) -> str:
    return os.path.join(out_root, f".fold_{fold_id}.complete")


def _fold_lat3_complete_marker_path(out_root: str, fold_id: int) -> str:
    return os.path.join(out_root, f".fold_{fold_id}_lat3.complete")


def _invalidate_fold_pair(out_root: str, fold_id: int) -> None:
    """Remove completion markers, stale fold metadata, and stale lateral sidecars before committing a new `fold_k.npy`."""
    for path in (
        _fold_complete_marker_path(out_root, fold_id),
        os.path.join(out_root, f"fold_{fold_id}_meta.parquet"),
        os.path.join(out_root, f"fold_{fold_id}_meta.csv.gz"),
        _fold_lat3_complete_marker_path(out_root, fold_id),
        os.path.join(out_root, f"fold_{fold_id}_lat3.npy"),
    ):
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _write_fold_lat3_complete_marker(out_root: str, fold_id: int, n_records: int) -> str:
    """Atomically write `.fold_{k}_lat3.complete` only after `fold_{k}_lat3.npy` is committed."""
    marker_path = _fold_lat3_complete_marker_path(out_root, fold_id)
    tmp = f"{marker_path}.tmp.{os.getpid()}"
    payload = {
        "fold": int(fold_id),
        "n_records": int(n_records),
        "npy_file": f"fold_{fold_id}_lat3.npy",
    }
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, marker_path)
    return marker_path


def _is_lat3_fold_complete(out_root: str, fold_id: int, meta_path: str) -> bool:
    """Return True only if `.fold_{k}_lat3.complete` and `fold_{k}_lat3.npy` exist and match `fold_{k}_meta`."""
    marker_path = _fold_lat3_complete_marker_path(out_root, fold_id)
    lat_path = os.path.join(out_root, f"fold_{fold_id}_lat3.npy")
    if not (os.path.exists(marker_path) and os.path.exists(lat_path)):
        return False
    try:
        with open(marker_path, "r", encoding="utf-8") as fh:
            marker = json.load(fh)
        m_df = read_metadata_table(meta_path)
        if int(marker.get("n_records", -1)) != len(m_df) or marker.get("npy_file") != os.path.basename(lat_path):
            return False
        arr = np.load(lat_path, mmap_mode="r" if len(m_df) > 0 else None)
        return arr.shape == (len(m_df), 3, FULL_LEN) and arr.dtype == np.float16
    except Exception:  # noqa: BLE001
        return False


def _write_fold_complete_marker(out_root: str, fold_id: int, n_records: int, meta_file: str) -> str:
    """Atomically write `.fold_{k}.complete` only after both `fold_k.npy` and `fold_k_meta` are committed."""
    marker_path = _fold_complete_marker_path(out_root, fold_id)
    tmp = f"{marker_path}.tmp.{os.getpid()}"
    payload = {
        "fold": int(fold_id),
        "n_records": int(n_records),
        "npy_file": f"fold_{fold_id}.npy",
        "meta_file": meta_file,
    }
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, marker_path)
    return marker_path


def _try_resume_packed_fold(
    out_root: str,
    fold_id: int,
    n_fold: int,
) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Verify `.fold_{k}.complete`, `fold_k.npy`, and `fold_k_meta` consistency before resuming a fold."""
    marker_path = _fold_complete_marker_path(out_root, fold_id)
    npy_path = os.path.join(out_root, f"fold_{fold_id}.npy")
    meta_target = os.path.join(out_root, f"fold_{fold_id}_meta.parquet")
    alt_meta_csv = os.path.join(out_root, f"fold_{fold_id}_meta.csv.gz")
    existing_meta_path = (
        meta_target
        if os.path.exists(meta_target)
        else (alt_meta_csv if os.path.exists(alt_meta_csv) else None)
    )
    if not (os.path.exists(marker_path) and os.path.exists(npy_path) and existing_meta_path is not None):
        return None
    try:
        with open(marker_path, "r", encoding="utf-8") as fh:
            marker = json.load(fh)
        if int(marker.get("n_records", -1)) != n_fold or marker.get("meta_file") != os.path.basename(existing_meta_path):
            return None
        cached_meta = read_metadata_table(existing_meta_path)
        arr_chk = np.load(npy_path, mmap_mode="r" if len(cached_meta) > 0 else None)
        if arr_chk.shape != (n_fold, 5, FULL_LEN) or len(cached_meta) != n_fold:
            return None
    except Exception:  # noqa: BLE001
        return None

    print(
        f"[mimic] Fold {fold_id}/9 ({fold_to_split(fold_id):5s}) already packed "
        f"(n={n_fold:,}, {format_bytes(os.path.getsize(npy_path))}) — reusing.",
        flush=True,
    )
    shard_manifest = {
        "fold": fold_id,
        "split": fold_to_split(fold_id),
        "n_records": int(n_fold),
        "n_patients": int(cached_meta["subject_id"].nunique()) if n_fold > 0 else 0,
        "npy_file": os.path.basename(npy_path),
        "npy_bytes": int(os.path.getsize(npy_path)),
        "meta_file": os.path.basename(existing_meta_path),
        "decode_ok_count": int(cached_meta["decode_ok"].sum()) if n_fold > 0 else 0,
        "full_10s_count": int(cached_meta["is_full_10s"].sum()) if n_fold > 0 else 0,
        "records_with_invalid_samples": int(cached_meta["has_invalid_samples"].sum()) if n_fold > 0 else 0,
    }
    return cached_meta, shard_manifest


def _compute_longitudinal_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize patient-level longitudinal visit trajectories and acute transitions across splits."""
    n_records = len(df)
    n_subjects = int(df["subject_id"].nunique())
    per_subj_visits = df.groupby("subject_id", sort=False)["n_patient_visits"].first()
    multi_subj = int((per_subj_visits >= 2).sum())
    three_plus_subj = int((per_subj_visits >= 3).sum())
    followup_ecgs = int((df["visit_idx"] >= 1).sum())

    # Patients with non-acute baseline (visit_idx == 0) who later have an acute MI/STEMI or ST-elevation/ischemia ECG
    base = df[df["visit_idx"] == 0].set_index("subject_id")
    fup = df[df["visit_idx"] >= 1]
    if len(fup) > 0:
        fup_acute_by_subj = fup.groupby("subject_id", sort=False)["flag_acute_mi_stemi"].any()
        fup_isch_by_subj = fup.groupby("subject_id", sort=False)[
            ["flag_acute_mi_stemi", "flag_st_elevation", "flag_ischemia_stt"]
        ].any().any(axis=1)
        non_acute_base_ids = set(base.index[~base["flag_acute_mi_stemi"]])
        non_isch_base_ids = set(
            base.index[~(base["flag_acute_mi_stemi"] | base["flag_st_elevation"] | base["flag_ischemia_stt"])]
        )
        new_onset_acute_mi_patients = int(
            sum(1 for sid, has_ac in fup_acute_by_subj.items() if has_ac and sid in non_acute_base_ids)
        )
        new_onset_ischemic_patients = int(
            sum(1 for sid, has_is in fup_isch_by_subj.items() if has_is and sid in non_isch_base_ids)
        )
    else:
        new_onset_acute_mi_patients = 0
        new_onset_ischemic_patients = 0

    splits_summary: Dict[str, Any] = {}
    for sp in ("train", "cal", "test"):
        sub = df[df["split"] == sp]
        splits_summary[sp] = {
            "n_ecgs": len(sub),
            "n_patients": int(sub["subject_id"].nunique()),
            "n_followup_ecgs": int((sub["visit_idx"] >= 1).sum()),
            "n_acute_mi_stemi_flag": int(sub["flag_acute_mi_stemi"].sum()),
            "n_st_elevation_flag": int(sub["flag_st_elevation"].sum()),
            "n_ischemia_stt_flag": int(sub["flag_ischemia_stt"].sum()),
            "n_old_prior_infarct_flag": int(sub["flag_old_prior_infarct"].sum()),
            "n_normal_ecg_flag": int(sub["flag_normal_ecg"].sum()),
        }

    return {
        "total_ecgs": n_records,
        "total_unique_patients": n_subjects,
        "patients_with_2plus_visits": multi_subj,
        "patients_with_3plus_visits": three_plus_subj,
        "total_longitudinal_followup_ecgs": followup_ecgs,
        "patients_new_onset_acute_mi_after_baseline": new_onset_acute_mi_patients,
        "patients_new_onset_ischemia_or_ste_after_baseline": new_onset_ischemic_patients,
        "splits": splits_summary,
    }


def ingest_mimic_iv_ecg_800k(
    cache_dir: str,
    packed_dir: Optional[str] = None,
    manifest_out_dir: Optional[str] = None,
    zip_path: Optional[str] = None,
    urls: Sequence[str] = MIMIC_ZIP_URLS,
    expected_bytes: Optional[int] = MIMIC_ZIP_EXPECTED_BYTES,
    expected_sha256: Optional[str] = MIMIC_ZIP_EXPECTED_SHA256,
    num_workers: Optional[int] = None,
    batch_size: int = 256,
    max_records: Optional[int] = None,
    overwrite: bool = False,
    on_checkpoint: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Download/reuse the 33.80 GiB MIMIC-IV-ECG archive and stream-pack all 10 patient-disjoint folds at 250 Hz.

    Outputs under `packed_dir` (defaults to `<cache_dir>/mimic_iv_ecg_250hz_5lead`):
      - `fold_0.npy` .. `fold_9.npy`: contiguous `(N_fold, 5, 2500)` `float16` arrays in mV `[I, III, V1, V2, V3]`
      - `fold_0_meta.parquet` .. `fold_9_meta.parquet`: per-fold longitudinal & waveform quality metadata
      - `metadata.parquet`: consolidated 800k metadata table with `fold`, `split`, `row_in_fold`, longitudinal visits,
        machine-report clinical flags, and WFDB decode/lead-off quality columns
      - `mimic_iv_ecg_ingest_manifest.json`: dataset & split audit manifest (also copied to `manifest_out_dir`)
    """
    t0 = time.time()
    out_root = packed_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    os.makedirs(out_root, exist_ok=True)

    persisted_zip = ensure_mimic_iv_ecg_zip(
        cache_dir=cache_dir,
        zip_path=zip_path,
        urls=urls,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
        on_persisted=on_checkpoint,
    )

    workers = num_workers if (num_workers is not None and num_workers > 0) else min(os.cpu_count() or 4, 16)
    use_tmp_staging = is_remote_fuse_path(out_root)

    print(
        f"[mimic] Opening Central Directory of {os.path.basename(persisted_zip)} (workers={workers})...",
        flush=True,
    )
    fold_meta_frames: List[pd.DataFrame] = []
    fold_shard_manifests: List[Dict[str, Any]] = []

    with zipfile.ZipFile(persisted_zip, "r") as zf:
        full_df, prefix = build_mimic_metadata_and_splits(zf, max_records=max_records)
        name_to_info = zf.NameToInfo

        # Pre-resolve per-fold tasks from Central Directory once in parent process
        fold_groups = {int(k): grp.copy().reset_index(drop=True) for k, grp in full_df.groupby("fold", sort=True)}

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_zip_worker,
            initargs=(persisted_zip,),
        ) as pool:
            for fold_id in range(10):
                sub_df = fold_groups.get(
                    fold_id, full_df.iloc[0:0].copy().reset_index(drop=True)
                )
                n_fold = len(sub_df)
                sub_df["row_in_fold"] = np.arange(n_fold, dtype=np.int32)

                npy_path = os.path.join(out_root, f"fold_{fold_id}.npy")
                meta_target = os.path.join(out_root, f"fold_{fold_id}_meta.parquet")

                # Auto-resume check for already-packed folds (requires verified `.fold_{k}.complete` marker)
                if not overwrite:
                    resumed_fold = _try_resume_packed_fold(out_root, fold_id, n_fold)
                    if resumed_fold is not None:
                        cached_meta, shard_manifest = resumed_fold
                        fold_meta_frames.append(cached_meta)
                        fold_shard_manifests.append(shard_manifest)
                        continue

                # Build offset descriptors & sort by `dat_offset` so disk/Volume reads sweep forward sequentially
                tasks: List[Tuple[int, int, int, int, int, int, int]] = []
                paths_col = sub_df["path"].astype(str).tolist()
                for row_i, rel_p in enumerate(paths_col):
                    clean_rel = rel_p.lstrip("/")
                    h_info = name_to_info.get(f"{prefix}{clean_rel}.hea") or name_to_info.get(f"{clean_rel}.hea")
                    d_info = name_to_info.get(f"{prefix}{clean_rel}.dat") or name_to_info.get(f"{clean_rel}.dat")
                    if h_info is None or d_info is None:
                        tasks.append((row_i, -1, 0, 0, -1, 0, 0))
                    else:
                        tasks.append(
                            (
                                row_i,
                                int(h_info.header_offset),
                                int(h_info.compress_size),
                                int(h_info.compress_type),
                                int(d_info.header_offset),
                                int(d_info.compress_size),
                                int(d_info.compress_type),
                            )
                        )
                tasks.sort(key=lambda t: t[4])

                stage_dir = tempfile.gettempdir() if use_tmp_staging else out_root
                stage_npy = os.path.join(stage_dir, f".fold_{fold_id}.staging.{os.getpid()}.npy")

                decode_ok = np.zeros(n_fold, dtype=bool)
                is_full_10s = np.zeros(n_fold, dtype=bool)
                orig_fs = np.zeros(n_fold, dtype=np.float32)
                orig_samples = np.zeros(n_fold, dtype=np.int32)
                valid_lead_mask = np.zeros(n_fold, dtype=np.uint8)
                has_invalid_samples = np.zeros(n_fold, dtype=bool)
                invalid_sample_frac = np.zeros(n_fold, dtype=np.float32)
                lead_ptp_mv_max = np.zeros(n_fold, dtype=np.float32)

                if n_fold > 0:
                    mmap_arr = np.lib.format.open_memmap(
                        stage_npy, mode="w+", dtype=np.float16, shape=(n_fold, 5, FULL_LEN)
                    )
                    batches = [tasks[i : i + batch_size] for i in range(0, len(tasks), batch_size)]
                    desc = f"Pack Fold {fold_id}/9 ({fold_to_split(fold_id):5s})"
                    with ProgressBar(total=n_fold, desc=desc, unit="ECGs") as pbar:
                        futures = [pool.submit(_decode_zip_batch_worker, b) for b in batches]
                        for fut in concurrent.futures.as_completed(futures):
                            batch_res = fut.result()
                            for row_i, arr_fp16, st in batch_res:
                                if arr_fp16 is not None:
                                    mmap_arr[row_i] = arr_fp16
                                else:
                                    mmap_arr[row_i] = 0.0
                                decode_ok[row_i] = st["decode_ok"]
                                is_full_10s[row_i] = st["is_full_10s"]
                                orig_fs[row_i] = st["orig_fs"]
                                orig_samples[row_i] = st["orig_samples"]
                                valid_lead_mask[row_i] = st["valid_lead_mask"]
                                has_invalid_samples[row_i] = st["has_invalid_samples"]
                                invalid_sample_frac[row_i] = st["invalid_sample_frac"]
                                lead_ptp_mv_max[row_i] = st["lead_ptp_mv_max"]
                            pbar.update(len(batch_res))
                    mmap_arr.flush()
                    del mmap_arr
                else:
                    np.save(stage_npy, np.zeros((0, 5, FULL_LEN), dtype=np.float16))

                # Invalidate completion marker & stale metadata BEFORE committing new `fold_k.npy` so a crash
                # between `.npy` commit and `_meta.parquet` write can never pair new waveforms with stale metadata.
                _invalidate_fold_pair(out_root, fold_id)
                _stage_and_commit_npy(stage_npy, npy_path)

                sub_df["decode_ok"] = decode_ok
                sub_df["is_full_10s"] = is_full_10s
                sub_df["orig_fs"] = orig_fs
                sub_df["orig_samples"] = orig_samples
                sub_df["valid_lead_mask"] = valid_lead_mask
                sub_df["has_invalid_samples"] = has_invalid_samples
                sub_df["invalid_sample_frac"] = invalid_sample_frac
                sub_df["lead_ptp_mv_max"] = lead_ptp_mv_max

                written_meta_path = write_metadata_table(sub_df, meta_target)
                _write_fold_complete_marker(out_root, fold_id, n_fold, os.path.basename(written_meta_path))
                fold_meta_frames.append(sub_df)
                fold_shard_manifests.append(
                    {
                        "fold": fold_id,
                        "split": fold_to_split(fold_id),
                        "n_records": int(n_fold),
                        "n_patients": int(sub_df["subject_id"].nunique()) if n_fold > 0 else 0,
                        "npy_file": os.path.basename(npy_path),
                        "npy_bytes": int(os.path.getsize(npy_path)),
                        "meta_file": os.path.basename(written_meta_path),
                        "decode_ok_count": int(decode_ok.sum()),
                        "full_10s_count": int(is_full_10s.sum()),
                        "records_with_invalid_samples": int(has_invalid_samples.sum()),
                    }
                )
                if on_checkpoint is not None:
                    on_checkpoint()

    consolidated_df = (
        pd.concat(fold_meta_frames, ignore_index=True)
        if fold_meta_frames
        else pd.DataFrame()
    )
    consolidated_meta_path = write_metadata_table(
        consolidated_df, os.path.join(out_root, "metadata.parquet")
    )

    total_npy_bytes = sum(s["npy_bytes"] for s in fold_shard_manifests)
    longitudinal_summary = _compute_longitudinal_summary(consolidated_df) if len(consolidated_df) > 0 else {}

    manifest: Dict[str, Any] = {
        "dataset": "MIMIC-IV-ECG Diagnostic Electrocardiogram Matched Subset v1.0",
        "doi": "https://doi.org/10.13026/4nqg-sb35",
        "persisted_zip_path": persisted_zip,
        "persisted_zip_bytes": int(os.path.getsize(persisted_zip)),
        "packed_dir": out_root,
        "consolidated_metadata_file": os.path.basename(consolidated_meta_path),
        "tensor_spec": {
            "leads": list(TARGET_LEADS_5),
            "sampling_rate_hz": FS,
            "samples_per_lead": FULL_LEN,
            "duration_seconds": 10.0,
            "units": "mV",
            "dtype": "float16",
            "clip_range_mv": [-_FP16_CLIP_MV, _FP16_CLIP_MV],
            "total_packed_npy_bytes": int(total_npy_bytes),
        },
        "split_scheme": {
            "method": "100% patient-disjoint 64-bit BLAKE2b(subject_id) mod 10",
            "train_folds": [0, 1, 2, 3, 4, 5, 6, 7],
            "cal_folds": [8],
            "test_folds": [9],
            "patient_overlap_verified_zero": True,
        },
        "quality_summary": {
            "total_records": len(consolidated_df),
            "decode_ok_all_5_leads": int(consolidated_df["decode_ok"].sum()) if len(consolidated_df) > 0 else 0,
            "full_10s_records": int(consolidated_df["is_full_10s"].sum()) if len(consolidated_df) > 0 else 0,
            "records_with_wfdb_invalid_interpolated": int(consolidated_df["has_invalid_samples"].sum())
            if len(consolidated_df) > 0
            else 0,
        },
        "longitudinal_summary": longitudinal_summary,
        "folds": fold_shard_manifests,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    manifest_path = os.path.join(out_root, "mimic_iv_ecg_ingest_manifest.json")
    tmp_m = f"{manifest_path}.tmp.{os.getpid()}"
    with open(tmp_m, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_m, manifest_path)

    if manifest_out_dir and os.path.abspath(manifest_out_dir) != os.path.abspath(out_root):
        os.makedirs(manifest_out_dir, exist_ok=True)
        ext_manifest = os.path.join(manifest_out_dir, "mimic_iv_ecg_ingest_manifest.json")
        shutil.copyfile(manifest_path, ext_manifest)

    if on_checkpoint is not None:
        on_checkpoint()

    return manifest


def _decode_zip_lat3_batch_worker(
    batch: List[Tuple[int, int, int, int, int, int, int]]
) -> List[Tuple[int, Optional[np.ndarray], bool]]:
    """Decode a batch of MIMIC ZIP entries strictly for lateral precordial `[V4, V5, V6]` sidecar shards."""
    assert _WORKER_ZIP_FD is not None, "Worker ZIP file descriptor not initialized"
    fd = _WORKER_ZIP_FD
    results: List[Tuple[int, Optional[np.ndarray], bool]] = []
    for row_idx, h_off, h_csz, h_ct, d_off, d_csz, d_ct in batch:
        if h_off < 0 or d_off < 0:
            results.append((row_idx, None, False))
            continue
        try:
            hea_bytes = _pread_zip_entry(fd, h_off, h_csz, h_ct)
            dat_bytes = _pread_zip_entry(fd, d_off, d_csz, d_ct)
            arr_fp16, st = decode_mimic_wfdb_lat3_250hz(hea_bytes, dat_bytes)
            results.append((row_idx, arr_fp16, bool(st["decode_ok"])))
        except Exception:  # noqa: BLE001
            results.append((row_idx, None, False))
    return results


def pack_mimic_lat3_sidecars(
    cache_dir: str,
    packed_dir: Optional[str] = None,
    zip_path: Optional[str] = None,
    folds: Sequence[int] = tuple(range(10)),
    num_workers: int = 16,
    overwrite: bool = False,
    expected_bytes: Optional[int] = MIMIC_ZIP_EXPECTED_BYTES,
    expected_sha256: Optional[str] = MIMIC_ZIP_EXPECTED_SHA256,
    on_checkpoint: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Pack `[V4, V5, V6]` (`(N_fold, 3, 2500)` float16) sidecar shards aligned 1:1 with existing `fold_k_meta.parquet`.

    Reuses the already-persisted 33.80 GiB MIMIC-IV-ECG ZIP archive on disk / Modal Volume with zero GPU cost,
    never modifying the existing 5-lead `fold_k.npy` files.
    """
    t0 = time.time()
    out_root = packed_dir or os.path.join(cache_dir, "mimic_iv_ecg_250hz_5lead")
    os.makedirs(out_root, exist_ok=True)
    persisted_zip = ensure_mimic_iv_ecg_zip(
        cache_dir,
        zip_path=zip_path,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
        on_persisted=on_checkpoint,
    )

    # Check if all requested folds are already packed before opening ZIP central directory
    needed_folds: List[int] = []
    for fk in folds:
        meta_path = os.path.join(out_root, f"fold_{fk}_meta.parquet")
        if not (os.path.exists(meta_path) or os.path.exists(re.sub(r"\.parquet$", "", meta_path) + ".csv.gz")):
            continue
        if overwrite or not _is_lat3_fold_complete(out_root, fk, meta_path):
            needed_folds.append(fk)

    summary_folds: List[Dict[str, Any]] = []
    if needed_folds:
        print(
            f"[mimic-lat3] Packing [V4, V5, V6] sidecars for folds {needed_folds} from {persisted_zip} "
            f"(workers={num_workers})...",
            flush=True,
        )
        with zipfile.ZipFile(persisted_zip, "r") as zf:
            name_to_info = {info.filename: info for info in zf.infolist()}
        prefix = f"{MIMIC_ZIP_PREFIX}/"
        if not any(k.startswith(prefix) for k in name_to_info):
            prefix = ""

        n_w = max(1, min(int(num_workers), os.cpu_count() or 16))
        batch_size = 512
        use_tmp_staging = not out_root.startswith("/tmp")

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_w,
            initializer=_init_zip_worker,
            initargs=(persisted_zip,),
        ) as pool:
            for fk in needed_folds:
                meta_path = os.path.join(out_root, f"fold_{fk}_meta.parquet")
                sub_df = read_metadata_table(meta_path)
                n_fold = len(sub_df)
                lat_path = os.path.join(out_root, f"fold_{fk}_lat3.npy")

                tasks: List[Tuple[int, int, int, int, int, int, int]] = []
                for row_i, rel_p in enumerate(sub_df["path"].astype(str).tolist()):
                    clean_rel = rel_p.lstrip("/")
                    h_info = name_to_info.get(f"{prefix}{clean_rel}.hea") or name_to_info.get(f"{clean_rel}.hea")
                    d_info = name_to_info.get(f"{prefix}{clean_rel}.dat") or name_to_info.get(f"{clean_rel}.dat")
                    if h_info is None or d_info is None:
                        tasks.append((row_i, -1, 0, 0, -1, 0, 0))
                    else:
                        tasks.append(
                            (
                                row_i,
                                int(h_info.header_offset),
                                int(h_info.compress_size),
                                int(h_info.compress_type),
                                int(d_info.header_offset),
                                int(d_info.compress_size),
                                int(d_info.compress_type),
                            )
                        )
                tasks.sort(key=lambda t: t[4])

                stage_dir = tempfile.gettempdir() if use_tmp_staging else out_root
                stage_npy = os.path.join(stage_dir, f".fold_{fk}_lat3.staging.{os.getpid()}.npy")
                ok_count = 0

                if n_fold > 0:
                    mmap_arr = np.lib.format.open_memmap(
                        stage_npy, mode="w+", dtype=np.float16, shape=(n_fold, 3, FULL_LEN)
                    )
                    batches = [tasks[i : i + batch_size] for i in range(0, len(tasks), batch_size)]
                    desc = f"Pack V4-V6 Fold {fk}/9 ({fold_to_split(fk):5s})"
                    with ProgressBar(total=n_fold, desc=desc, unit="ECGs") as pbar:
                        futures = [pool.submit(_decode_zip_lat3_batch_worker, b) for b in batches]
                        for fut in concurrent.futures.as_completed(futures):
                            bres = fut.result()
                            for row_i, arr_fp16, ok in bres:
                                if arr_fp16 is not None:
                                    mmap_arr[row_i] = arr_fp16
                                else:
                                    mmap_arr[row_i] = 0.0
                                if ok:
                                    ok_count += 1
                            pbar.update(len(bres))
                    mmap_arr.flush()
                    del mmap_arr
                else:
                    np.save(stage_npy, np.zeros((0, 3, FULL_LEN), dtype=np.float16))

                with contextlib.suppress(FileNotFoundError):
                    os.remove(_fold_lat3_complete_marker_path(out_root, fk))
                _stage_and_commit_npy(stage_npy, lat_path)
                _write_fold_lat3_complete_marker(out_root, fk, n_fold)
                summary_folds.append(
                    {
                        "fold": int(fk),
                        "n_records": int(n_fold),
                        "decode_ok_lat3": int(ok_count),
                        "npy_bytes": int(os.path.getsize(lat_path)),
                    }
                )
                if on_checkpoint is not None:
                    on_checkpoint()

    return {
        "packed_dir": out_root,
        "leads": list(TARGET_LEADS_LAT3),
        "packed_folds": summary_folds,
        "already_present_folds": [int(f) for f in folds if f not in needed_folds],
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def load_mimic_fold_lat3(
    packed_dir: str,
    fold: int,
    mmap_mode: Optional[str] = "r",
) -> np.ndarray:
    """Zero-copy memory-mapped loader for a packed MIMIC-IV-ECG `[V4, V5, V6]` sidecar (`(N_fold, 3, 2500)` float16)."""
    if not (0 <= fold <= 9):
        raise ValueError(f"fold must be in 0..9, got {fold}")
    lat_path = os.path.join(packed_dir, f"fold_{fold}_lat3.npy")
    if not os.path.exists(lat_path):
        raise FileNotFoundError(
            f"Lateral precordial sidecar '{lat_path}' not found. Run `make ingest-lateral DATASET=mimic` (or `PROVIDER=modal`, CPU-only) first."
        )
    return np.load(lat_path, mmap_mode=mmap_mode)


def _verify_fold_commit_integrity(packed_dir: str, fold: int) -> None:
    """Fail loudly on half-committed folds while staying backward-compatible with pre-marker test fixtures."""
    marker_path = _fold_complete_marker_path(packed_dir, fold)
    try:
        entries = os.listdir(packed_dir)
    except OSError:
        entries = []

    staging_prefix = f".fold_{fold}.staging."
    has_staging = any(name.startswith(staging_prefix) for name in entries)
    has_any_fold_marker = any(
        name.startswith(".fold_") and name.endswith(".complete") and "_lat3" not in name
        for name in entries
    )
    if (has_any_fold_marker or has_staging) and not os.path.exists(marker_path):
        raise RuntimeError(
            f"MIMIC fold {fold} in '{packed_dir}' is incomplete or half-committed "
            f"(missing '{os.path.basename(marker_path)}')."
        )


def load_mimic_fold(
    packed_dir: str,
    fold: int,
    mmap_mode: Optional[str] = "r",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Zero-copy memory-mapped loader for a packed MIMIC-IV-ECG fold (`(N_fold, 5, 2500)` `float16` + metadata)."""
    if not (0 <= fold <= 9):
        raise ValueError(f"fold must be in 0..9, got {fold}")
    _verify_fold_commit_integrity(packed_dir, fold)
    npy_path = os.path.join(packed_dir, f"fold_{fold}.npy")
    meta_path = os.path.join(packed_dir, f"fold_{fold}_meta.parquet")
    meta = read_metadata_table(meta_path)
    x5 = np.load(npy_path, mmap_mode=mmap_mode if len(meta) > 0 else None)
    return x5, meta


def extract_sequential_cr2_pair(
    x5_fold: np.ndarray,
    baseline_row: int,
    followup_row: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Derive 3.33 s sequential bipolar `(I, III, CR2)` smartwatch strips for a `(baseline, followup)` patient pair."""
    pair_x5 = np.stack(
        [
            np.asarray(x5_fold[baseline_row], dtype=np.float32),
            np.asarray(x5_fold[followup_row], dtype=np.float32),
        ],
        axis=0,
    )
    bipolar6 = derive_bipolar_chest_leads(pair_x5)  # [I, III, CR1, CR2, CR3, CL2]
    cr2_full = bipolar6[:, [0, 1, 3], :]  # [I, III, CR2]
    seq_3_33s = slice_sequential_windows(cr2_full)  # (2, 3, 832)
    return seq_3_33s[0], seq_3_33s[1]


def print_mimic_ingest_summary(manifest: Dict[str, Any]) -> None:
    """Print a concise clinical & engineering summary of the packed MIMIC-IV-ECG v1.0 dataset."""
    q = manifest.get("quality_summary", {})
    lg = manifest.get("longitudinal_summary", {})
    ts = manifest.get("tensor_spec", {})
    print("\n=== MIMIC-IV-ECG v1.0 Packed 250 Hz 5-Lead Longitudinal Dataset ===")
    print(
        f"  Persisted Raw Archive      : {manifest['persisted_zip_path']} "
        f"({format_bytes(manifest['persisted_zip_bytes'])})"
    )
    print(
        f"  Packed 250 Hz Shards       : {manifest['packed_dir']} "
        f"(10 folds, {format_bytes(ts.get('total_packed_npy_bytes', 0))} float16)"
    )
    print(
        f"  Total ECGs / Patients      : {lg.get('total_ecgs', 0):,} ECGs across "
        f"{lg.get('total_unique_patients', 0):,} unique patients (0 patient overlap across splits)"
    )
    print(
        f"  Waveform Quality           : {q.get('decode_ok_all_5_leads', 0):,} all-5-lead valid | "
        f"{q.get('full_10s_records', 0):,} full 10s | "
        f"{q.get('records_with_wfdb_invalid_interpolated', 0):,} lead-off interpolated"
    )
    print(
        f"  Longitudinal Cohort        : {lg.get('patients_with_2plus_visits', 0):,} patients >=2 visits "
        f"({lg.get('total_longitudinal_followup_ecgs', 0):,} follow-up ECGs) | "
        f"New-onset Acute MI={lg.get('patients_new_onset_acute_mi_after_baseline', 0):,}, "
        f"New-onset Ischemia/STE={lg.get('patients_new_onset_ischemia_or_ste_after_baseline', 0):,}"
    )
    splits = lg.get("splits", {})
    for sp in ("train", "cal", "test"):
        if sp in splits:
            s = splits[sp]
            print(
                f"  Split '{sp:5s}'              : {s['n_ecgs']:7,d} ECGs ({s['n_patients']:6,d} pts, "
                f"{s['n_followup_ecgs']:6,d} follow-ups) | AcuteMI={s['n_acute_mi_stemi_flag']:,}, "
                f"STE={s['n_st_elevation_flag']:,}, Isch={s['n_ischemia_stt_flag']:,}, "
                f"PriorMI={s['n_old_prior_infarct_flag']:,}"
            )
