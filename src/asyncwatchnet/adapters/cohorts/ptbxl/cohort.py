"""PTB-XL cohort adapter: download, 250 Hz 5-lead/lat3 packing, 6-head clinical labelers, and SCP territories."""

from __future__ import annotations

import ast
import concurrent.futures
import os
import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ....app.runtime import ProgressBar
from ....ports.cohort import CohortSource
from ..shared import (
    _atomic_savez_compressed,
    _download_bytes,
    _fetch_to_file,
    _stream_download_large_file,
    is_remote_fuse_path,
)

PTBXL_URLS = (
    "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3",
    "https://physionet.org/files/ptb-xl/1.0.3",
)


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


KEEP_PTB_LAT3_LEADS = [9, 10, 11]  # [V4, V5, V6] lateral precordial sidecar for dual 3/4-lead mode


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

    def _is_missing(rel: str) -> str | None:
        p = os.path.join(raw_dir, rel + ".dat")
        try:
            if os.stat(p).st_size == 120000:
                return None
        except OSError:
            pass
        return rel

    rel_list = [str(r) for r in rel_paths]
    if len(rel_list) > 256:
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            missing = [r for r in ex.map(_is_missing, rel_list, chunksize=32) if r is not None]
    else:
        missing = [r for r in (_is_missing(x) for x in rel_list) if r is not None]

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


def _pack_ptbxl_lat3_parallel(
    cache_dir: str,
    rel_paths: np.ndarray,
    desc: str,
    split_label: str,
    stream_remote: bool | None = None,
) -> np.ndarray:
    """Pack PTB-XL `[V4, V5, V6]` at 250 Hz (`(N, 3, 2500)` float16).

    On Modal Volumes (`/vol/...`), reading 21,799 tiny loose `.dat` files over FUSE saturates the volume RPC daemon
    (~4 files/s and heartbeat timeouts). Instead, when `stream_remote` is enabled (auto on `/vol/`), we stream directly
    from PhysioNet's AWS S3 Open Data mirror (`PTBXL_URLS`) into RAM over 32 persistent HTTP/1.1 keep-alive connections
    with ZERO `/vol` FUSE reads and ZERO loose-file writes (~15-30 seconds for all 21,799 ECGs).
    """
    n = len(rel_paths)
    x_lat3 = np.zeros((n, 3, 2500), dtype=np.float16)
    rel_list = [str(r) for r in rel_paths]
    use_remote = is_remote_fuse_path(cache_dir) if stream_remote is None else bool(stream_remote)

    if use_remote:
        def _fetch_one(idx: int) -> int:
            buf = _download_bytes(rel_list[idx] + ".dat", PTBXL_URLS, expected_len=120000)
            raw = np.frombuffer(buf, dtype="<i2").reshape(5000, 12)
            l3 = raw[:, KEEP_PTB_LAT3_LEADS].astype(np.float32) / 1000.0
            x_lat3[idx] = (0.5 * (l3[0::2] + l3[1::2]).T).astype(np.float16)
            return len(buf)

        with ProgressBar(total=n, desc=f"{desc} [S3 RAM stream]", unit="ECGs") as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                futs = [ex.submit(_fetch_one, i) for i in range(n)]
                done = 0
                acc_bytes = 0
                for fut in concurrent.futures.as_completed(futs):
                    acc_bytes += fut.result()
                    done += 1
                    if done % 128 == 0 or done == n:
                        pbar.update(done - pbar.count, n_bytes=acc_bytes)
                        acc_bytes = 0
        return x_lat3

    raw_dir = _ensure_ptbxl_500hz_files(cache_dir, rel_paths, split_label=split_label)

    def _read_one(idx: int) -> int:
        raw = np.fromfile(os.path.join(raw_dir, rel_list[idx] + ".dat"), dtype="<i2").reshape(5000, 12)
        l3 = raw[:, KEEP_PTB_LAT3_LEADS].astype(np.float32) / 1000.0
        x_lat3[idx] = (0.5 * (l3[0::2] + l3[1::2]).T).astype(np.float16)
        return 1

    with ProgressBar(total=n, desc=desc, unit="ECGs") as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            done = 0
            for _ in ex.map(_read_one, range(n), chunksize=16):
                done += 1
                if done % 128 == 0 or done == n:
                    pbar.update(done - pbar.count)
    return x_lat3


def ensure_ptbxl_f9_f10_lat3_250hz(
    cache_dir: str,
    df: pd.DataFrame | None = None,
    stream_remote: bool | None = None,
) -> np.ndarray:
    """Return cached 250 Hz `[V4, V5, V6]` sidecar `(N, 3, 2500)` float16 aligned 1:1 with `ensure_ptbxl_f9_f10_250hz`."""
    if df is None:
        df = ensure_ptbxl_metadata(cache_dir)
    npz_path = os.path.join(cache_dir, "ptbxl_f9_f10_lat3_250hz.npz")
    if os.path.exists(npz_path):
        return np.load(npz_path)["X_lat3"]

    sub = df[df["strat_fold"].isin([9, 10])].copy()
    x_lat3 = _pack_ptbxl_lat3_parallel(
        cache_dir,
        sub["filename_hr"].values,
        desc="Pack PTB-XL Folds 9-10 V4-V6 (250 Hz)",
        split_label="Folds 9-10 (V4-V6)",
        stream_remote=stream_remote,
    )
    _atomic_savez_compressed(npz_path, X_lat3=x_lat3)
    return x_lat3


def ensure_ptbxl_train_f1_f8_lat3_250hz(
    cache_dir: str,
    df: pd.DataFrame | None = None,
    stream_remote: bool | None = None,
) -> np.ndarray:
    """Return cached 250 Hz `[V4, V5, V6]` sidecar `(17418, 3, 2500)` float16 aligned 1:1 with `ensure_ptbxl_train_f1_f8_250hz`."""
    if df is None:
        df = ensure_ptbxl_metadata(cache_dir)
    npz_path = os.path.join(cache_dir, "ptbxl_f1_f8_lat3_250hz.npz")
    if os.path.exists(npz_path):
        return np.load(npz_path)["X_lat3"]

    sub = df[df["strat_fold"] <= 8]
    x_lat3 = _pack_ptbxl_lat3_parallel(
        cache_dir,
        sub["filename_hr"].values,
        desc="Pack PTB-XL Folds 1-8 V4-V6 (250 Hz)",
        split_label="Folds 1-8 (V4-V6)",
        stream_remote=stream_remote,
    )
    _atomic_savez_compressed(npz_path, X_lat3=x_lat3)
    return x_lat3


PTB_ISC_CODES = {"ISC_", "ISCAL", "ISCIN", "ISCIL", "ISCAS", "ISCLA"}


PTB_CONDUCTION_CODES = {"CLBBB", "ILBBB", "CRBBB", "IRBBB", "PACE", "WPW"}
PTB_CONFOUNDER_CODES = PTB_CONDUCTION_CODES | {"LVH"}


_PTB_BER_RE = re.compile(
    r"\bearly\s+repol(?:ari[sz]ation)?\b"
    r"|\bfr(?:ue|ü)he?\s+repol(?:ari[sz]ation)?\b"
    r"|\bbenign\s+(?:st\b|st[\s-]*t\b|repol)"
    r"|\bj\s*(?:-|\s)\s*p(?:oint|unkt)\s*(?:-|\s)?\s*(?:elev|heb)"
    r"|\bnormal[\s-]+variant\s+(?:st\b|repol)"
    r"|\bnormvariante\s+st\b"
)


_PTB_PERICARDITIS_RE = re.compile(r"\b(?:myo)?peri[ck]ardit(?:is|ic)?\b")


_PTB_STE_MENTION_RE = re.compile(r"\bst\s*(?:-|\s)?\s*(?:elev|hebung)\b")


_PTB_NORMVAR_CONTEXT_RE = re.compile(r"\bnormal[\s-]+variant\b|\bnormvariante\b|\bvagoton")


_PTB_UNKNOWN_FRESH_RE = re.compile(
    r"\bst\s*(?:-|\s)?\s*(?:elev|hebung)"
    r"|\bfrisch(?:e|er|es|em|en)?\b"
    r"|\bakut(?:e|er|es|em|en)?\b"
    r"|\bsubakut(?:e|er|es|em|en)?\b"
    r"|\bpossibly\s+fresh\b"
    r"|\bacute\b"
    r"|\brecent\s+(?:mi|infarct)"
    r"|\bage\s+undetermined\b"
)


_PTB_EXPLICIT_OLD_RE = re.compile(r"\balt(?:e|er|es|em|en)?\s+(?:infarkt|mi)\b|\bold\s+(?:mi|infarct)\b|\bprior\s+infarct\b")


_PTB_TERR_CODES: Dict[str, set] = {
    "anterior_anteroseptal": {"AMI", "ASMI", "ALMI"},
    "inferior": {"IMI", "ILMI", "IPMI", "IPLMI"},
    "lateral_any": {"LMI", "ALMI", "ILMI", "IPLMI"},
    "posterior_any": {"PMI", "IPMI", "IPLMI"},
}


def build_ptbxl_6head_labels(
    df_sub: pd.DataFrame,
    *,
    split_confounder_head: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct `(Y, M)` (`(N, 6)` or `(N, 7)` float32) for PTB-XL separating BER, Pericarditis, and optionally LVH."""
    n = len(df_sub)
    n_h = 7 if split_confounder_head else 6
    Y = np.zeros((n, n_h), dtype=np.float32)
    M = np.ones((n, n_h), dtype=np.float32)
    has_rep_col = "report" in df_sub.columns

    for i, (_, row) in enumerate(df_sub.iterrows()):
        scp = ast.literal_eval(row["scp_codes"]) if isinstance(row["scp_codes"], str) else dict(row["scp_codes"])
        hi = {k for k, v in scp.items() if float(v) >= 50.0}
        all_k = set(scp.keys())
        is_mi = int(row["is_mi"]) == 1
        is_ac = int(row["is_acute"]) == 1
        has_el = "EL" in all_k
        has_aneur = "ANEUR" in hi

        rep_txt = str(row["report"]).lower() if (has_rep_col and pd.notna(row["report"])) else ""
        has_peric = (bool(all_k & {"PERIC"}) or bool(_PTB_PERICARDITIS_RE.search(rep_txt))) and (not is_ac)
        has_ber = (
            (
                bool(all_k & {"EREP", "BER"})
                or bool(_PTB_BER_RE.search(rep_txt))
                or (
                    (("STE_" in all_k) or bool(_PTB_STE_MENTION_RE.search(rep_txt)))
                    and bool(_PTB_NORMVAR_CONTEXT_RE.search(rep_txt))
                )
            )
            and (not is_ac)
            and (not has_peric)
        )
        has_any_non_isch_ste = has_ber or has_peric

        has_cond_conf = bool((hi & PTB_CONFOUNDER_CODES) or ("PACE" in all_k) or ("WPW" in all_k))
        # RBBB does NOT mask primary acute STE out of Head 0
        sec_mimic = bool((hi & {"CLBBB", "LVH"}) or ("PACE" in all_k) or ("WPW" in all_k))

        h0_pos = is_ac or (
            ("STE_" in all_k)
            and (not has_any_non_isch_ste)
            and (not has_el)
            and (not has_aneur)
            and (not sec_mimic)
        )
        if h0_pos:
            Y[i, 0] = 1.0
        elif (has_aneur or (("STE_" in all_k) and (sec_mimic or has_el))) and (not is_ac) and (not has_any_non_isch_ste):
            M[i, 0] = 0.0

        has_isc = bool(hi & PTB_ISC_CODES)
        has_std_invt = bool(all_k & {"STD_", "INVT"})
        has_nst = ("NST_" in hi) or ("NT_" in all_k)

        if has_any_non_isch_ste:
            Y[i, 0] = 0.0
            Y[i, 1] = 0.0
            M[i, 0] = 1.0
            M[i, 1] = 1.0
        else:
            if h0_pos or has_isc or (has_std_invt and not sec_mimic):
                Y[i, 1] = 1.0
            elif has_nst or (has_std_invt and sec_mimic) or (has_aneur and not is_ac):
                M[i, 1] = 0.0

        subthresh_mi = (not is_mi) and any((k in MI_SCP_CODES) and (0.0 < float(v) < 50.0) for k, v in scp.items())
        if (is_mi and not is_ac) or ("QWAVE" in all_k) or has_aneur:
            Y[i, 2] = 1.0
        elif subthresh_mi:
            M[i, 2] = 0.0

        if split_confounder_head:
            has_cd_only = bool((hi & PTB_CONDUCTION_CODES) or ("PACE" in all_k) or ("WPW" in all_k))
            if has_cd_only:
                Y[i, 3] = 1.0
            if "LVH" in hi:
                Y[i, 6] = 1.0
            elif "LVH" in all_k:
                M[i, 6] = 0.0
        elif has_cond_conf:
            Y[i, 3] = 1.0

        if has_ber:
            Y[i, 4] = 1.0
        elif has_peric:
            M[i, 4] = 0.0

        if has_peric:
            Y[i, 5] = 1.0

    return Y, M


def build_ptbxl_6head_labels_clean(
    df_sub: pd.DataFrame,
    *,
    split_confounder_head: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct cleaned `(Y, M)` (`(N, 6)` or `(N, 7)`) for PTB-XL fixing `infarction_stadium1 == unknown` acute-MI mislabeling.

    Forensics History:
      `probe-v3` on PTB-XL Fold 9 revealed multiple `+2.1-5.2 mm` acute STEMIs with `infarction_stadium1 == unknown`
      and reports explicitly stating `"possibly fresh"` or `"st-hebung iii, avf st-senkung i, avl"` that were labeled
      as Isolated Old Scar (`Head 0 = 0, Head 2 = 1`). V4 masks `M[:, 0] = 0` and `M[:, 2] = 0` on these ambiguous
      fresh-appearing `unknown`-stadium MI records instead of penalizing `Head 0` for detecting acute STE.
    """
    Y, M = build_ptbxl_6head_labels(df_sub, split_confounder_head=split_confounder_head)
    has_rep_col = "report" in df_sub.columns
    has_stad_col = "infarction_stadium1" in df_sub.columns

    for i, (_, row) in enumerate(df_sub.iterrows()):
        if int(row.get("is_mi", 0)) != 1 or int(row.get("is_acute", 0)) == 1:
            continue
        if Y[i, 4] == 1.0 or Y[i, 5] == 1.0:
            continue
        stad = str(row["infarction_stadium1"]).strip().lower() if (has_stad_col and pd.notna(row["infarction_stadium1"])) else "unknown"
        if stad not in ("", "unknown", "nan", "none"):
            continue
        scp = ast.literal_eval(row["scp_codes"]) if isinstance(row["scp_codes"], str) else dict(row["scp_codes"])
        rep_txt = str(row["report"]).lower() if (has_rep_col and pd.notna(row["report"])) else ""
        has_fresh_cue = ("STE_" in scp) or bool(_PTB_UNKNOWN_FRESH_RE.search(rep_txt))
        is_explicit_old = bool(_PTB_EXPLICIT_OLD_RE.search(rep_txt))
        if has_fresh_cue and not is_explicit_old:
            if Y[i, 0] == 0.0:
                M[i, 0] = 0.0
            Y[i, 2] = 0.0
            M[i, 2] = 0.0
    return Y, M


def build_ptbxl_territory_masks(df_f10: pd.DataFrame, m_acute: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Classify PTB-XL acute/subacute MIs into anatomical infarct territories from SCP diagnostic codes."""
    n = len(df_f10)
    ac = np.asarray(m_acute, dtype=bool)
    masks: Dict[str, np.ndarray] = {k: np.zeros(n, dtype=bool) for k in _PTB_TERR_CODES}
    scp_counts: Dict[str, int] = {}

    for i, raw_scp in enumerate(df_f10["scp_codes"].values):
        if not ac[i]:
            continue
        scp = ast.literal_eval(raw_scp) if isinstance(raw_scp, str) else dict(raw_scp)
        hi = {k for k, v in scp.items() if float(v) >= 50.0}
        for code in sorted(hi):
            if "MI" in code or code in {"STE_", "STD_", "ISC_"}:
                scp_counts[code] = scp_counts.get(code, 0) + 1
        for tname, cset in _PTB_TERR_CODES.items():
            if hi & cset:
                masks[tname][i] = True

    masks["non_anterior_lateral_or_posterior"] = (masks["lateral_any"] | masks["posterior_any"]) & (~masks["anterior_anteroseptal"])
    any_t = masks["anterior_anteroseptal"] | masks["inferior"] | masks["lateral_any"] | masks["posterior_any"]
    masks["other_or_unspecified"] = ac & (~any_t)
    return masks, scp_counts


class PTBXLCohortAdapter(CohortSource):
    """PTB-XL 12-lead European hospital cohort adapter implementing CohortSource."""

    name = "ptbxl"

    def ensure_cached(self, cache_dir: str) -> Dict[str, object]:
        df = ensure_ptbxl_metadata(cache_dir)
        return {
            "metadata": df,
            "f9_f10": ensure_ptbxl_f9_f10_250hz(cache_dir, df),
            "f9_f10_lat3": ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df),
        }

    def build_labels(self, metadata_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        return build_ptbxl_6head_labels_clean(metadata_df)
