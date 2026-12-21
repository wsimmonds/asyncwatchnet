"""MIMIC-IV-ECG 6-head clinical labelers and anatomical infarct territory masks."""

from __future__ import annotations

import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ....ports.cohort import CohortSource
from .ingest import load_mimic_fold, load_mimic_fold_lat3
from .parser import build_mimic_6head_labels_deterministic, parse_single_mimic_report

_MIMIC_BER_RE = re.compile(
    r"\bearly\s+repol(?:ari[sz]ation)?\b"
    r"|\bbenign\s+(?:st\b|st[\s-]*t\b|repol(?:ari[sz]ation)?\b|j[\s-]*(?:point|junction))"
    r"|\bj\s*(?:-|\s)\s*(?:point|junction)\s+elev(?:ation)?\b"
    r"|\belevated\s+j\s*(?:-|\s)\s*(?:point|junction)\b"
    r"|\bnormal[\s-]+variant\s+(?:st\b|st[\s-]*t\b|repol(?:ari[sz]ation)?\b|j[\s-]*(?:point|junction))"
)


_MIMIC_PERICARDITIS_RE = re.compile(r"\b(?:myo)?pericardit(?:is|ic)\b")


_MIMIC_SECONDARY_STE_MIMIC_RE = re.compile(
    r"\blbbb\b|\bleft\s+bundle\s+branch\s+block\b"
    r"|\blvh\b|\bleft\s+ventricular\s+hypertrophy\b"
    r"|\bpaced\b|\bpacemaker\b|\bventricular\s+pacing\b"
    r"|\bwpw\b|\bwolff[\s-]+parkinson[\s-]+white\b|\bpre[\s-]*excitation\b"
)


_MIMIC_RBBB_ONLY_RE = re.compile(r"\brbbb\b|\bright\s+bundle\s+branch\s+block\b")


_MIMIC_TERR_RES: Dict[str, re.Pattern] = {
    "anterior_septal": re.compile(r"\banter(?:ior|oseptal|o[\s-]?septal|o[\s-]?apical|o[\s-]?lateral)\b|\bseptal\b"),
    "inferior": re.compile(r"\binferior\b|\binfero(?:lateral|posterior|apical)\b"),
    "lateral_any": re.compile(r"\blateral\b|\banterolateral\b|\binferolateral\b|\bposterolateral\b|\bhigh[\s-]+lateral\b"),
    "posterior_any": re.compile(r"\bposterior\b|\binferoposterior\b|\bposterolateral\b"),
}


def extract_mimic_ber_and_pericarditis_flags(meta_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Cleanly separate Benign Early Repolarization (Head 4) from Acute Pericarditis (Head 5) in MIMIC cart reports."""
    n = len(meta_df)
    txt = (
        meta_df["report_text"].fillna("").astype(str).str.lower()
        if "report_text" in meta_df.columns
        else pd.Series([""] * n)
    )
    f_ac_col = (
        meta_df["flag_acute_mi_stemi"].astype(bool).values
        if "flag_acute_mi_stemi" in meta_df.columns
        else np.zeros(n, dtype=bool)
    )
    f_ste_col = (
        meta_df["flag_st_elevation"].astype(bool).values
        if "flag_st_elevation" in meta_df.columns
        else np.zeros(n, dtype=bool)
    )
    f_erep_col = (
        meta_df["flag_early_repol_pericarditis"].astype(bool).values
        if "flag_early_repol_pericarditis" in meta_df.columns
        else np.zeros(n, dtype=bool)
    )

    neg_ste = txt.str.contains(r"\bno\s+st\s*(?:-|\s)?\s*(?:segment\s+)?elev", regex=True).values
    f_ste_txt = (
        txt.str.contains(
            r"\bst\s*(?:-|\s)?\s*(?:segment\s+)?elev(?:ation)?\b|\bst\s+elev\b|\bste\b",
            regex=True,
        ).values
        & (~neg_ste)
    )
    has_ste = f_ste_col | f_ste_txt

    neg_acute = txt.str.contains(
        r"\bno\s+acute\s+(?:ischemi|infarct|injury|mi\b|st)\b|\bno\s+st\s+elevation\b",
        regex=True,
    ).values
    banner_stemi = txt.str.contains(r"\*{2,}\s*acute\s+mi\b|\bstemi\b", regex=True).values & (~neg_acute)

    raw_peric = txt.str.contains(_MIMIC_PERICARDITIS_RE).values
    direct_ber = txt.str.contains(_MIMIC_BER_RE).values
    contextual_norm_var = (
        has_ste
        & txt.str.contains(r"\bnormal[\s-]+variant\b|\bbenign\s+variant\b", regex=True).values
        & (~banner_stemi)
    )
    # Any legacy `flag_early_repol_pericarditis` record that does NOT mention pericarditis maps to BER
    raw_ber = (direct_ber | contextual_norm_var | (f_erep_col & (~raw_peric))) & (~raw_peric)

    raw_any_non_isch_ste = raw_ber | raw_peric
    confirmed_ber = raw_ber & (~f_ac_col) & (~banner_stemi)
    confirmed_peric = raw_peric & (~f_ac_col) & (~banner_stemi)
    equivocal_ste_diff = (
        raw_any_non_isch_ste
        & (f_ac_col | banner_stemi)
        & (~(banner_stemi & (~direct_ber) & (~raw_peric) & (~f_erep_col)))
    )

    return {
        "raw_ber": raw_ber,
        "confirmed_ber": confirmed_ber,
        "raw_pericarditis": raw_peric,
        "confirmed_pericarditis": confirmed_peric,
        "raw_any_ste_mimic": raw_any_non_isch_ste,
        "equivocal_ste_diff": equivocal_ste_diff,
        "has_ste_expanded": has_ste,
        "banner_stemi": banner_stemi,
    }


def build_mimic_6head_labels(meta_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Construct `(Y, M)` (`(N, 6)` float32) separating Head 4 (BER) from Head 5 (Acute Pericarditis) and preserving STE+RBBB."""
    n = len(meta_df)
    Y = np.zeros((n, 6), dtype=np.float32)
    M = np.ones((n, 6), dtype=np.float32)

    txt = meta_df["report_text"].fillna("").astype(str).str.lower()
    f_ac = meta_df["flag_acute_mi_stemi"].astype(bool).values
    f_mim = meta_df["flag_mimic_bbb_lvh_paced"].astype(bool).values
    f_old = meta_df["flag_old_prior_infarct"].astype(bool).values

    bflags = extract_mimic_ber_and_pericarditis_flags(meta_df)
    f_ste = bflags["has_ste_expanded"]
    raw_any_mimic = bflags["raw_any_ste_mimic"]
    conf_ber = bflags["confirmed_ber"]
    conf_peric = bflags["confirmed_pericarditis"]
    equiv_diff = bflags["equivocal_ste_diff"]

    has_aneur = txt.str.contains(r"\baneurysm\b", regex=True).values
    # Only LBBB / LVH / Paced / WPW cause secondary STE masking; RBBB + STE stays Head 0 = 1.
    has_sec_ste_cond = txt.str.contains(_MIMIC_SECONDARY_STE_MIMIC_RE).values
    has_rbbb_only = txt.str.contains(_MIMIC_RBBB_ONLY_RE).values & (~has_sec_ste_cond)
    # If text is empty (e.g. minimal metadata), fall back to f_mim unless explicitly identified as RBBB-only
    sec_ste_blocker = (has_sec_ste_cond | (f_mim & (~has_rbbb_only)))
    sec_ste_mimic = f_ste & sec_ste_blocker & (~f_ac)

    # Head 0 (AcuteSTE): preserves STE + RBBB while never labeling confirmed BER/pericarditis as acute MI
    h0_pos = (f_ac & (~raw_any_mimic)) | (f_ste & (~raw_any_mimic) & (~has_aneur) & (~sec_ste_blocker))
    Y[:, 0] = h0_pos.astype(np.float32)
    M[(has_aneur | sec_ste_mimic | equiv_diff) & (~h0_pos), 0] = 0.0

    # Head 1 (ActiveIschemia)
    neg_isch = txt.str.contains(r"\bno\s+(?:acute\s+)?ischemi", regex=True).values
    explicit_isch = (
        txt.str.contains(
            r"\bischemi[ac]?\b|\bsubendocardial\s+injury\b|\bst\s*(?:-|\s)\s*depression\b"
            r"|\bt\s*(?:-|\s)\s*wave\s+inversion\b|\binverted\s+t\b",
            regex=True,
        ).values
        & (~neg_isch)
    )
    sec_stt_mimic = explicit_isch & sec_ste_blocker & (
        ~txt.str.contains(r"\bischemi[ac]?\b|\bsubendocardial\s+injury\b", regex=True).values
    )
    vague_stt = (
        txt.str.contains(r"\bnonspecific\s+st|\bst-t\s+(?:abnormality|change)|\bborderline\s+st", regex=True).values
        & (~explicit_isch)
        & (~h0_pos)
        & (~conf_ber)
        & (~conf_peric)
    )
    h1_pos = h0_pos | (explicit_isch & (~sec_stt_mimic) & (~raw_any_mimic))
    Y[:, 1] = h1_pos.astype(np.float32)
    M[(vague_stt | sec_ste_mimic | sec_stt_mimic | equiv_diff) & (~h1_pos), 1] = 0.0

    # Head 2 (PriorScar)
    equivocal_old = (
        txt.str.contains(r"\bcannot\s+rule\s+out[^|]*infarct|\bpossible\s+[^|]*infarct", regex=True).values
        & (
            ~txt.str.contains(
                r"\b(?:old|prior|previous|healed)\s+[^|]*infarct|\bpathologic(?:al)?\s+q\b",
                regex=True,
            ).values
        )
    )
    confirmed_old = (f_old & (~equivocal_old)) | has_aneur
    Y[:, 2] = confirmed_old.astype(np.float32)
    M[equivocal_old & (~confirmed_old), 2] = 0.0

    # Head 3 (ConductionMimic)
    Y[:, 3] = f_mim.astype(np.float32)

    # Head 4 (BenignEarlyRepol — strictly BER / normal-variant J-point STE ONLY!)
    Y[:, 4] = conf_ber.astype(np.float32)
    M[(equiv_diff | conf_peric) & (~conf_ber), 4] = 0.0

    # Head 5 (AcutePericarditis — strictly pericarditis / myopericarditis ONLY!)
    Y[:, 5] = conf_peric.astype(np.float32)
    M[equiv_diff & (~conf_peric), 5] = 0.0

    return Y, M


def build_mimic_territory_masks(report_text: pd.Series, m_acute: np.ndarray) -> Dict[str, np.ndarray]:
    """Classify MIMIC-IV-ECG acute MI/STEMI records into anatomical territories strictly from acute/STE cart statements."""
    ac = np.asarray(m_acute, dtype=bool)
    n = len(ac)
    ant_sep = np.zeros(n, dtype=bool)
    inf_m = np.zeros(n, dtype=bool)
    lat_m = np.zeros(n, dtype=bool)
    post_m = np.zeros(n, dtype=bool)
    reps = report_text.fillna("").astype(str).tolist()
    cache: Dict[str, Tuple[str, ...]] = {}
    for i, (rep, is_a) in enumerate(zip(reps, ac, strict=True)):
        if not is_a:
            continue
        ts = cache.get(rep)
        if ts is None:
            ts = parse_single_mimic_report(rep, strict=False)["acute_territories"]
            cache[rep] = ts
        if "anterior" in ts or "septal" in ts:
            ant_sep[i] = True
        if "inferior" in ts:
            inf_m[i] = True
        if "lateral" in ts:
            lat_m[i] = True
        if "posterior" in ts:
            post_m[i] = True
    masks: Dict[str, np.ndarray] = {
        "anterior_septal": ac & ant_sep,
        "inferior": ac & inf_m,
        "lateral_any": ac & lat_m,
        "posterior_any": ac & post_m,
    }
    masks["isolated_lateral"] = masks["lateral_any"] & (~masks["anterior_septal"]) & (~masks["inferior"])
    masks["posterior_or_inferoposterior_non_anterior"] = masks["posterior_any"] & (~masks["anterior_septal"])
    any_t = masks["anterior_septal"] | masks["inferior"] | masks["lateral_any"] | masks["posterior_any"]
    masks["unspecified_territory"] = ac & (~any_t)
    return masks



class MIMICCohortAdapter(CohortSource):
    """MIMIC-IV-ECG 800k Boston hospital cohort adapter implementing CohortSource."""

    name = "mimic"

    def ensure_cached(self, cache_dir: str, fold: int = 9) -> Dict[str, object]:
        x5, meta = load_mimic_fold(cache_dir, fold=fold)
        x_lat3 = load_mimic_fold_lat3(cache_dir, fold=fold)
        return {"x5": x5, "x_lat3": x_lat3, "metadata": meta}

    def build_labels(self, metadata_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        y, m, _ = build_mimic_6head_labels_deterministic(metadata_df, strict=True)
        return y, m
