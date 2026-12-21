"""Exhaustive MIMIC-IV-ECG machine-statement census & strict deterministic parser.

This module replaces ad-hoc regex label extraction on MIMIC-IV-ECG
(`machine_measurements.csv` `report_0..report_17`) with a strictly verified,
two-stage deterministic parser validated exhaustively against all 800,035
records (3,723 unique atomic statements, 201,912 unique full reports):

1. **Atomic Statement Classifier (`classify_atomic_statement`)**:
   Every atomic cart statement is deterministically mapped to typed semantic
   tags (clinical pathology, conduction/mimics, BER, pericarditis, recording
   quality/lead-suitability, territories) OR an explicitly audited benign
   rhythm/axis/interval/morphology allowlist. Under `strict=True`, any
   unrecognized statement raises `UnknownMimicStatementError`—zero silent
   fallthrough.

2. **Pair-Context & Precedence-Ordered Record Combiner (`parse_single_mimic_report`)**:
   Handles multi-vendor MIMIC cart formats (single-line Philips/GE statements
   AND two-line Glasgow/Mortara continuation pairs such as
   `Extensive ST elevation | CONSIDER PERICARDITIS` or
   `Poor R wave progression V2-V4 | PROBABLE NORMAL VARIANT`), preventing
   cross-line leakage while strictly resolving:
     - Head 0 (`acute_ste`): Definite acute/recent MI/STEMI (both prefix AND
       postfix `infarct, acute/recent`, `*** CONSIDER ACUTE ST ELEVATION MI ***`)
       and primary unqualified STE (preserving STE+RBBB; excluding pericarditis,
       BER, and secondary LBBB/LVH/IVCD/paced/WPW STE; confidence-masking
       borderline/equivocal/possibly-acute STE).
     - Head 1 (`active_ischemia`): Head 0 positives + definite myocardial
       ischemia / ischemic ST depression / T-wave inversion, confidence-masking
       mixed `hypertrophy and/or ischemia`, nonspecific ST-T, and co-occurring
       BER + ischemia (never forcing BER+ischemia to hard negative).
     - Head 2 (`prior_scar`): Definite old/prior/healed/age-undetermined/
       age-indeterminate infarct, pathological Q-waves, or ventricular aneurysm;
       confidence-masking `possible`/`cannot rule out`/`consider` infarct.
     - Head 3 (`conduction_mimic`): LBBB, RBBB, IVCD, LVH, BVH, ventricular/
       dual/demand electronic pacing (excluding pure atrial pacing, wandering
       atrial pacemaker, and pacer-noise artifacts), and WPW/pre-excitation.
     - Head 4 (`benign_early_repol`): Strict BER / normal-variant STE ONLY
       (never triggered by PRWP/RSR' normal-variant lines; never overlapping
       pericarditis or acute MI).
     - Head 5 (`acute_pericarditis`): Acute & post-operative pericarditis
       (recovering all `"ST elevation suggests acute pericarditis"` statements
       that legacy `mimic.py` misrouted into Acute MI).
     - Strict `quality_exclude`: Excludes unusable recordings, analysis/
       technical/measurement errors, arm/limb/precordial lead reversals,
       dextrocardia, pediatric ECGs, and records with faulty/unsuitable/missing
       watch-derivation leads (`I`, `III`, `V2`, `V4`).
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

_WS_RE = re.compile(r"\s+")


class UnknownMimicStatementError(ValueError):
    """Raised in strict mode when an ECG cart statement does not match any verified rule or allowlist."""


# Watch derivation leads required to compute I, III, CR2 (from I, III, V2) and CR4 (from I, III, V4)
WATCH_REQUIRED_LEADS: FrozenSet[str] = frozenset({"i", "iii", "v2", "v4"})

# Canonical atomic tags
TAG_Q_UNSUITABLE = "Q_UNSUITABLE_RECORDING"
TAG_Q_LEAD_REVERSAL = "Q_LEAD_REVERSAL"
TAG_Q_DEXTROCARDIA = "Q_DEXTROCARDIA"
TAG_Q_WATCH_LEAD_BAD = "Q_WATCH_LEAD_BAD"
TAG_Q_OTHER_LEAD_BAD = "Q_OTHER_LEAD_BAD"
TAG_Q_PEDIATRIC = "Q_PEDIATRIC"
TAG_Q_PACER_ARTIFACT = "Q_PACER_ARTIFACT"
TAG_Q_SOFT_WARNING = "Q_SOFT_WARNING"

TAG_ACUTE_MI_BANNER = "ACUTE_MI_BANNER"
TAG_ACUTE_MI_DEFINITE = "ACUTE_MI_DEFINITE"
TAG_ACUTE_MI_POSSIBLE = "ACUTE_MI_POSSIBLE"
TAG_STE_BARE = "STE_BARE"
TAG_STE_EQUIVOCAL = "STE_EQUIVOCAL"
TAG_STE_SECONDARY_LVH = "STE_SECONDARY_LVH"
TAG_NEG_ACUTE = "NEG_ACUTE"
TAG_NEG_STE = "NEG_STE"
TAG_NEG_ISCH = "NEG_ISCH"

TAG_ISCH_DEFINITE = "ISCH_DEFINITE"
TAG_ISCH_EQUIVOCAL = "ISCH_EQUIVOCAL"
TAG_STT_NONSPECIFIC = "STT_NONSPECIFIC"
TAG_STT_SECONDARY_HYP = "STT_SECONDARY_HYP"
TAG_STT_SECONDARY_PACER = "STT_SECONDARY_PACER"
TAG_STT_SECONDARY_OTHER = "STT_SECONDARY_OTHER"
TAG_STT_TWI_ALONE = "STT_TWI_ALONE"

TAG_OLD_SCAR_DEFINITE = "OLD_SCAR_DEFINITE"
TAG_OLD_SCAR_EQUIVOCAL = "OLD_SCAR_EQUIVOCAL"
TAG_ANEURYSM = "ANEURYSM"

TAG_COND_LBBB = "COND_LBBB"
TAG_COND_RBBB = "COND_RBBB"
TAG_COND_IVCD = "COND_IVCD"
TAG_COND_LVH = "COND_LVH"
TAG_COND_LVH_POSSIBLE = "COND_LVH_POSSIBLE"
TAG_COND_PACED_VENT = "COND_PACED_VENT"
TAG_COND_PACED_ATRIAL_ONLY = "COND_PACED_ATRIAL_ONLY"
TAG_COND_WPW = "COND_WPW"
TAG_COND_WPW_POSSIBLE = "COND_WPW_POSSIBLE"
TAG_PACER_NO_FURTHER_ANALYSIS = "PACER_NO_FURTHER_ANALYSIS"

TAG_BER_DEFINITE = "BER_DEFINITE"
TAG_BER_POSSIBLE = "BER_POSSIBLE"
TAG_PERICARDITIS = "PERICARDITIS"

TAG_CONT_PROBABLE_NORMAL_VARIANT = "CONT_PROBABLE_NORMAL_VARIANT"
TAG_CONT_REPEAT_IF_INJURY = "CONT_REPEAT_IF_INJURY"
TAG_CONT_LATERAL_INVOLVED = "CONT_LATERAL_INVOLVED"

TAG_NORMAL_ECG = "NORMAL_ECG"
TAG_NORMAL_ECG_RATE_ONLY = "NORMAL_ECG_RATE_ONLY"
TAG_NORMAL_AVAILABLE_LEADS = "NORMAL_AVAILABLE_LEADS"
TAG_BORDERLINE_ECG = "BORDERLINE_ECG"
TAG_ABNORMAL_ECG = "ABNORMAL_ECG"
TAG_BENIGN_OTHER = "BENIGN_OTHER"

# Clinical / quality tags used for unique-combination auditing (excluding purely cosmetic summary/benign tags)
AUDIT_CLINICAL_TAGS: FrozenSet[str] = frozenset(
    {
        TAG_Q_UNSUITABLE,
        TAG_Q_LEAD_REVERSAL,
        TAG_Q_DEXTROCARDIA,
        TAG_Q_WATCH_LEAD_BAD,
        TAG_Q_PEDIATRIC,
        TAG_Q_PACER_ARTIFACT,
        TAG_ACUTE_MI_BANNER,
        TAG_ACUTE_MI_DEFINITE,
        TAG_ACUTE_MI_POSSIBLE,
        TAG_STE_BARE,
        TAG_STE_EQUIVOCAL,
        TAG_STE_SECONDARY_LVH,
        TAG_NEG_ACUTE,
        TAG_NEG_STE,
        TAG_NEG_ISCH,
        TAG_ISCH_DEFINITE,
        TAG_ISCH_EQUIVOCAL,
        TAG_STT_NONSPECIFIC,
        TAG_STT_SECONDARY_HYP,
        TAG_STT_SECONDARY_PACER,
        TAG_STT_SECONDARY_OTHER,
        TAG_STT_TWI_ALONE,
        TAG_OLD_SCAR_DEFINITE,
        TAG_OLD_SCAR_EQUIVOCAL,
        TAG_ANEURYSM,
        TAG_COND_LBBB,
        TAG_COND_RBBB,
        TAG_COND_IVCD,
        TAG_COND_LVH,
        TAG_COND_LVH_POSSIBLE,
        TAG_COND_PACED_VENT,
        TAG_COND_WPW,
        TAG_COND_WPW_POSSIBLE,
        TAG_PACER_NO_FURTHER_ANALYSIS,
        TAG_BER_DEFINITE,
        TAG_BER_POSSIBLE,
        TAG_PERICARDITIS,
        TAG_NORMAL_ECG,
        TAG_NORMAL_ECG_RATE_ONLY,
    }
)


def _read_table_any(path: str) -> pd.DataFrame:
    """Read a metadata table from `.parquet`, `.pkl`, or `.csv.gz` without importing `scipy`."""
    if os.path.exists(path):
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        if path.endswith(".pkl"):
            return pd.read_pickle(path)  # noqa: S301
        return pd.read_csv(path)
    stem = path[:-8] if path.endswith(".parquet") else os.path.splitext(path)[0]
    for ext, reader in ((".pkl", pd.read_pickle), (".csv.gz", pd.read_csv)):
        cand = stem + ext
        if os.path.exists(cand):
            return reader(cand)
    raise FileNotFoundError(f"Metadata table not found at '{path}' (or .pkl/.csv.gz fallback)")


def canonicalize_atomic_statement(stmt: str) -> str:
    """Normalize whitespace and case of a single ECG cart statement while preserving punctuation (`***`, `---`, `-`)."""
    s = _WS_RE.sub(" ", str(stmt or "").strip()).strip()
    return s.lower()


def normalize_for_matching(stmt: str) -> str:
    """Canonical lowercase representation with trailing periods/spaces stripped."""
    s = canonicalize_atomic_statement(stmt)
    while s.endswith("."):
        s = s[:-1].strip()
    return s


def split_report_statements(report_text: str) -> List[str]:
    """Split a `' | '`-joined MIMIC-IV-ECG cart report into non-empty stripped atomic statements."""
    if not report_text:
        return []
    out: List[str] = []
    for part in str(report_text).split(" | "):
        p = _WS_RE.sub(" ", part.strip()).strip()
        if p:
            out.append(p)
    return out


# =============================================================================
# Precompiled Atomic Statement Rules (Verified 100% Against 3,723 MIMIC Statements)
# =============================================================================

_LEAD_TOKEN_RE = re.compile(r"\b(i|ii|iii|avr|avl|avf|v1|v2|v3|v4|v5|v6)\b", re.I)

_LEAD_LIST_BAD_RE = re.compile(
    r"^(?:lead\(s\)\s+unsuitable\s+for\s+analysis|(?:partial\s+)?missing\s+lead\(s\))\s*:(.*)$"
    r"|^artifact\s+in\s+lead\(s\)\s*:?(.*)$"
    r"|^lead\(s\)\s+([a-z0-9,\s]+?)\s+were\s+not\s+used\s+for\s+morphology\s+analysis$"
    r"|^(?:possible\s+|\?\s*)?faulty\s+(v[1-6]|i{1,3}|av[rlf])\s*-\s*omitted\s+from\s+analysis$"
    r"|^(?:possible\s+)?sequence\s+error\s*:\s*([a-z0-9,\s]+?)\s+(?:therefore\s+)?omitted$",
    re.I,
)

_BASELINE_WANDER_LEAD_RE = re.compile(r"^baseline\s+wander\s+in\s+lead\(s\)\s+(.+)$", re.I)

_UNSUITABLE_RE = re.compile(
    r"recording\s+unsuitable\s+for\s+analysis"
    r"|^all\s+12\s+leads\s+are\s+missing$"
    r"|^analysis\s+error$"
    r"|(?:^|:\s*)technical\s+error$"
    r"|repeat\s+ecg\s+to\s+exclude\s+technical\s+error"
    r"|possible\s+measurement\s+error"
    r"|complex\s+qrs\s+morphology\s*-\s*no\s+further\s+analysis"
    r"|no\s+further\s+analysis\s+due\s+to\s+lack\s+of\s+dominant\s+qrs"
    r"|no\s+further\s+analysis\s+attempted\s*-\s*not\s+enough\s+leads"
    r"|no\s+further\s+analysis\s+made\s*-\s*doubt\s+as\s+to\s+suitable\s+beat"
    r"|possible\s+(?:simulated\s+ecg|electronic\s+simulator)"
    r"|similar\s+qrs\s+in\s+v\s+leads"
    r"|incomplete\s+analysis\s+due\s+to\s+missing\s+data\s+in\s+precordial"
    r"|technically\s+unsatisfactory\s+tracing"
    r"|^unclassified\s+ecg$"
    r"|^summary:\s*none\s+available$"
    r"|^repeat\s+ecg\s+advised$"
    r"|no\s+interpretation\s+offered\s+because\s+of\s+unknown",
    re.I,
)

_LEAD_REVERSAL_RE = re.compile(
    r"(?:arm|limb|precordial)\s+(?:lead|electrode)s?\s+revers"
    r"|right\s+and\s+left\s+arm\s+electrode\s+revers",
    re.I,
)

_DEXTROCARDIA_RE = re.compile(r"\bdextrocardia\b", re.I)
_PEDIATRIC_RE = re.compile(r"\bpediatric\b", re.I)

_PACER_ARTIFACT_RE = re.compile(
    r"pacer\s+detection\s+suspended"
    r"|pacemaker\s+spikes\s+or\s+artifacts",
    re.I,
)

_SOFT_WARNING_RE = re.compile(
    r"data\s+quality\s+may\s+affect"
    r"|poor\s+quality\s+data"
    r"|if\s+rhythm\s+(?:correct|is\s+confirmed).*may\s+(?:be|not\s+be)\s+(?:in)?valid"
    r"|without\s+knowing\s+patient'?s\s+(?:sex|age|gender)"
    r"|without\s+knowledge\s+of\s+patient'?s\s+(?:sex|age|gender)"
    r"|age\s+not\s+entered,\s+assumed"
    r"|\*unconfirmedanalysis\*",
    re.I,
)

# Negations
_NEG_ACUTE_RE = re.compile(r"\bno\s+acute\s+(?:ischemi|infarct|injury|mi\b|st)\b", re.I)
_NEG_STE_RE = re.compile(r"\bno\s+st\s*(?:-|\s)?\s*(?:segment\s+)?elev", re.I)
_NEG_ISCH_RE = re.compile(r"\bno\s+(?:acute\s+)?ischemi", re.I)

# Pericarditis (MUST precede acute-MI matching so "ST elevation suggests acute pericarditis" NEVER triggers Acute MI!)
_PERICARDITIS_RE = re.compile(r"\b(?:myo)?pericardit(?:is|ic)\b", re.I)

# Benign Early Repolarization / explicit normal-variant STE
_BER_DEFINITE_RE = re.compile(
    r"\bearly\s+repol(?:ari[sz]ation)?\b"
    r"|\bbenign\s+(?:st\b|st[\s-]*t\b|repol(?:ari[sz]ation)?\b|j[\s-]*(?:point|junction))"
    r"|\bj\s*(?:-|\s)\s*(?:point|junction)\s+elev(?:ation)?\b"
    r"|\belevated\s+j\s*(?:-|\s)\s*(?:point|junction)\b"
    r"|\bnormal[\s-]+variant\s+(?:st\b|st[\s-]*t\b|repol(?:ari[sz]ation)?\b|j[\s-]*(?:point|junction))"
    r"|\bst\s+elevation\s+may\s+be\s+a\s+normal\s+variant\b"
    r"|\bst\s+elevation\s*,?\s*(?:probabl[ey]\s+)?normal\s+variant\b",
    re.I,
)
_BER_POSSIBLE_MOD_RE = re.compile(r"\bpossible\s+early\s+repol", re.I)

# Acute MI / STEMI
_ACUTE_BANNER_RE = re.compile(
    r"\*{2,}\s*(?:consider\s+)?acute\s+(?:st\s+elevation\s+)?mi\b"
    r"|\bstemi\b",
    re.I,
)

_ACUTE_POSSIBLE_RE = re.compile(
    r"\*{2,}\s*[^|]*\bpossibly\s+acute\b"
    r"|\bpossible\s+(?:acute|recent)\s+(?:[a-z/+-]+\s+){0,3}infarct(?:ion)?\b"
    r"|\bpossible\s+extensive\s+infarct\s+with\s+acute\b"
    r"|\*{2,}\s*extensive\s+infarct\s*\*{2,}\s*with\s+possible\s+acute\b"
    r"|\binfarct(?:ion)?\s*(?:,|-)\s*possibly\s+acute\b"
    r"|\bpossible\s+posterior\s+extension\s+of\s+infarct\b",
    re.I,
)

_ACUTE_DEFINITE_RE = re.compile(
    # Prefix acute/recent/evolving MI/infarct/injury (excluding pericarditis & hyperkalemia & possible)
    r"\b(?:acute|recent|evolving)\s+(?:[a-z/+-]+\s+){0,3}(?:mi\b|myocardial\s+infarct(?:ion)?|infarct(?:ion)?|injury)\b"
    # Postfix: "inferior infarct, acute", "probable posterior infarct, acute", "inferior infarct - probably acute",
    # "probable anteroseptal infarct, recent", "posterior infarct, acute (lcx)"
    r"|\binfarct(?:ion)?\s*(?:,|-)\s*(?:probabl[ey]\s+)?(?:acute|recent)\b"
    # Extensive infarct with acute changes
    r"|\bextensive\s+infarct(?:ion)?\s+with\s+(?:some\s+)?acute\b"
    # Explicit ST elevation with acute/recent infarct or injury (excluding "cannot rule out" & "repeat if")
    r"|\bst\s+elevation\b[^|]*\bconsider\s+(?:acute|recent)\b"
    r"|\bst\s+elevation\b[^|]*\bconsider\s+(?:[a-z/+-]+\s+){0,2}injury\b"
    # Explicit ST elevation indicating infarct extension
    r"|\bst\s+elevation\s*-\s*probable\s+(?:[a-z/+-]+\s+)?extension\s+of\s+infarct"
    r"|\bprobable\s+(?:[a-z/+-]+\s+)?extension\s+of\s+infarct(?:ion)?\b"
    # Marked precordial / V-lead ST depression -> acute/recent infarct (posterior / LAD OMI)
    r"|\bmarked\s+(?:precordial\s+)?st\s+depression\b[^|]*\bconsider\s+(?:acute|recent)\s+infarct(?:ion)?\b"
    # Transmural injury / infarct
    r"|\btransmural\s+(?:ischemi|injury|infarct)",
    re.I,
)

_STE_EQUIVOCAL_RE = re.compile(
    r"\b(?:borderline|minimal)\s+st\s+elevation\b"
    r"|\bst\s+elevation\s*-\s*(?:cannot\s+rule\s+out\s+myocardial\s+injury|repeat\s+if\s+myocardial\s+injury\s+is\s+suspected)\b"
    r"|^\(9@192\)\s*-\s*cannot\s+rule\s+out\s+myocardial\s+injury$",
    re.I,
)

_STE_SECONDARY_LVH_RE = re.compile(r"\bst\s+elevation\s*,\s*probably\s+due\s+to\s+lvh\b", re.I)

_STE_BARE_RE = re.compile(
    r"\bst\s*(?:-|\s)?\s*(?:segment\s+)?elev(?:ation)?\b|\bst\s+elev\b|\bste\b",
    re.I,
)

# Active Ischemia vs Equivocal/Mixed vs Nonspecific/Secondary ST-T
_ISCH_EQUIVOCAL_RE = re.compile(
    r"hypertrophy\s+and/or\s+ischemia"
    r"|hypertension/ischemia"
    r"|ischemia/digitalis\s+effect"
    r"|possible\s+ischemia"
    r"|possibly\s+due\s+to\s+myocardial\s+ischemia"
    r"|equivocal\s+evidence\s+of\s+myocardial\s+ischemia"
    r"|tall\s+t\s+waves?\s*-\s*consider\s+acute\s+ischemia\s+or\s+hyperkalemia"
    r"|tall\s+t,\s*consider\s+metabolic/ischemic\s+abnrm"
    r"|myocardial\s+infarct(?:ion)?\s+or\s+(?:cva|cerebrovascular\s+accident)"
    r"|infarct\s+or\s+cva",
    re.I,
)

_ISCH_DEFINITE_RE = re.compile(
    r"suggest(?:s)?\s+myocardial\s+injury/ischemia"
    r"|suggest(?:s)?\s+myocardial\s+infarct(?:ion)?"
    r"|suggest(?:s)?\s+myocardial\s+ischemia"
    r"|consistent\s+with\s+myocardial\s+ischemia"
    r"|may\s+be\s+due\s+to\s+myocardial\s+ischemia"
    r"|additional\s+evidence\s+of\s+(?:myocardial\s+)?ischemia"
    r"|repol\s+abnrm(?:,|\s+suggests)\s*(?:prob(?:able)?\s+|global\s+)?ischemia"
    r"|abnrm(?:al)?\s+t,\s*(?:consider|probable)\s+ischemia"
    r"|st\s+depr(?:ession)?,\s*consider\s+ischemia"
    r"|st\s+depression\s+v1-v3,\s*suggest\s+recording\s+posterior\s+leads"
    r"|marked\s+(?:ant/septal\s+stj|st)\s+depression"
    r"|probably\s+reciprocal\s+to\s+inferior\s+infarct"
    r"|subendocardial\s+injury"
    r"|\bischemi[ac]?\b",
    re.I,
)

_STT_SECONDARY_HYP_RE = re.compile(
    r"probably\s+due\s+to\s+(?:left\s+|right\s+)?ventricular\s+hypertrophy"
    r"|secondary\s+(?:repol(?:arization)?|st-t)"
    r"|lvh\s+with\s+(?:st-t|repolarization)\s+(?:changes|abnormality)"
    r"|rvh\s+with\s+(?:st-t|repolarization)\s+(?:changes|abnormality)"
    r"|bvh\s+with\s+(?:st-t|repolarization)\s+(?:changes|abnormality)"
    r"|repolarization\s+abnormality\s+suggests\s+lvh",
    re.I,
)

_STT_SECONDARY_PACER_RE = re.compile(r"related\s+to\s+(?:the\s+)?electronic\s+pacemaker", re.I)

_STT_SECONDARY_OTHER_RE = re.compile(
    r"(?:partly\s+due\s+to|due\s+partly\s+to|also\s+partly\s+be\s+due\s+to)\s+(?:rate|rhythm)"
    r"|changes\s+may\s+also\s+partly\s+be\s+due\s+to\s+(?:rate|rhythm)"
    r"|prob(?:ably)?\s+rate\s+related"
    r"|digitalis\s+effect"
    r"|cardiac\s+surgery"
    r"|congenital\s+heart\s+disease"
    r"|valvular\s+heart\s+disease"
    r"|secondary\s+to\s+hypertension$"
    r"|normal\s+(?:for\s+age|juvenile|variant\s+for\s+a\s+(?:female|male))"
    r"|could\s+be\s+a\s+normal\s+variant\s+in\s+young\s+women"
    r"|unusual\s+for\s+a\s+male\s+of\s+this\s+age\s+but\s+(?:could\s+be|consider)\s+(?:a\s+)?normal\s+variant",
    re.I,
)

_STT_TWI_ALONE_RE = re.compile(r"\bt[\s-]*wave\s+inversion\b|\binverted\s+t\b", re.I)

_STT_NONSPECIFIC_RE = re.compile(
    r"\bnonspecific\b|\bnon\s+specific\b"
    r"|\bborderline\s+(?:st\b|st-t\b|t\b|repol)"
    r"|\bminimal\s+st\s+depression\b"
    r"|\bst\s+junctional\s+depression\b"
    r"|minor\s+changes\s+are\s+of\s+equivocal\s+significance"
    r"|regard\s+as\s+borderline\s+change"
    r"|(?:st-t|st|t\s+wave|t)\s+changes?(?:\s+in\s+(?:the\s+)?[a-z/+\s]+leads?)?(?:\s+are\s+(?:borderline\s+abnormal|borderline|abnormal)(?:\s+for\s+age/sex)?)?$",
    re.I,
)

# Chronic / Old / Age-Undetermined Infarct & Q-waves
_ANEURYSM_RE = re.compile(r"\baneurysm\b", re.I)

_OLD_SCAR_EQUIVOCAL_RE = re.compile(
    r"\b(?:possible|cannot\s+rule\s+out|consider)\b[^|]*\b(?:infarct(?:ion)?|pmi)\b"
    r"|\bbut\s+(?:cannot\s+rule\s+out|consider)\b[^|]*\binfarct(?:ion)?\b"
    r"|\bcannot\s+be\s+excluded\b"
    r"|\bq\s+waves?,\s*possibl[ey]\s+due\s+to\s+(?:lvh|ilbbb)\b"
    r"|\bq\s+waves?,\s*probably\s+(?:due\s+to\s+lvh|normal\s+for\s+age)\b"
    r"|\bq\s+waves?\s+may\s+be\s+due\s+to\s+cardiomyopathy\b"
    r"|\batypical\s+q\b"
    r"|\blad,\s*consider\s+lafb\s+or\s+inferior\s+infarct\b"
    r"|\btall\s+r\s+wave\s+in\s+v2,\s*consider\s+rvh\s+or\s+pmi\b"
    r"|\bv1,\s*v2\s+suggest\s+posterior\s+extension\b",
    re.I,
)

_OLD_SCAR_DEFINITE_RE = re.compile(
    # Old/prior/previous/healed/chronic infarct (prefix OR postfix!)
    r"\b(?:old|prior|previous|healed|chronic)\s+(?:[a-z/+-]+\s+){0,3}infarct(?:ion)?\b"
    r"|\binfarct(?:ion)?\s*,\s*(?:old|prior|previous|healed|chronic)\b"
    # Age undetermined / age indeterminate (when NOT equivocal possible/cannot-rule-out/consider)
    r"|\binfarct(?:ion)?\s*(?:,|-)\s*age\s+(?:undetermined|indeterm(?:inate)?)\b"
    # Unqualified definite infarct without acute/possible/consider (e.g., "extensive infarct")
    r"|\bextensive\s+infarct$"
    # Definite pathological Q-waves / infarct-reflecting R waves
    r"|\bpathologic(?:al)?\s+q\b"
    r"|\babnormal\s+(?:[a-z]+\s+)?q(?:\s+waves?)?\b"
    r"|\b(?:extensive\s+)?q\s+waves?\s+in\s+[a-z/+\s]+leads?\b"
    r"|\bextensive\s+q\s+waves?\b"
    r"|\bq\s+wave\s+in\s+septal\s+lead\b"
    r"|\bq\s+in\s+[a-z/+\s]+leads?\b"
    r"|\bq\s+equivalent\s+in\s+[a-z/+\s]+leads?\b"
    r"|\b(?:inferior|lat(?:eral)?)\s+q\s*\+"
    r"|\+\s*(?:inferior\s+q|q\s+in\s+lateral\s+lead)"
    r"|\blow\s+r\s+(?:waves\s+)?\+\s*(?:extensive\s+)?q\b"
    r"|\btall\s+r\s+v1/v2\s+(?:probably\s+reflect|consistent\s+with)\s+the\s+infarct\b",
    re.I,
)

# Conduction / Hypertrophy / Pacing / WPW
_COND_LBBB_RE = re.compile(
    r"\b(?:incomplete\s+)?(?:left\s+bundle\s+branch\s+block|lbbb|ilbbb)\b"
    r"|conduction\s+defect\s+of\s+(?:lbbb|left\s+bundle\s+branch\s+block)\s+type"
    r"|ivcd,\s*consider\s+atypical\s+lbbb",
    re.I,
)
_COND_RBBB_RE = re.compile(
    r"\b(?:incomplete\s+)?(?:right\s+bundle\s+branch\s+block|rbbb|irbbb)\b"
    r"|conduction\s+defect\s+of\s+(?:rbbb|right\s+bundle\s+branch\s+block)\s+type"
    r"|ivcd,\s*consider\s+atypical\s+rbbb",
    re.I,
)
_COND_IVCD_RE = re.compile(
    r"\b(?:nonspecific\s+|extensive\s+)?(?:i\.?v\.?|intraventricular)\s+conduction\s+(?:defect|delay)\b"
    r"|\b(?:nonspecific|extensive)\s+ivcd\b"
    r"|\bborderline\s+intraventricular\s+conduction\s+delay\b",
    re.I,
)
_COND_LVH_POSSIBLE_RE = re.compile(
    r"\b(?:possible|consider)\s+(?:left\s+ventricular\s+hypertrophy|lvh|biventricular\s+hypertrophy|bvh)\b"
    r"|voltage\s+criteria\s+for\s+left\s+ventricular\s+hypertrophy"
    r"|lvh\s+by\s+voltage"
    r"|left\s+ventricular\s+hypertrophy\s+by\s+voltage\s+only"
    r"|qrs\s+changes\s+(?:v3/v4\s+|in\s+v2\s+)?(?:may\s+be|are\s+probably|probably)\s+due\s+to\s+lvh"
    r"|anterior\s+q\s+waves,\s*possibly\s+due\s+to\s+lvh"
    r"|changes\s+(?:v3-v4\s+)?are\s+probably\s+due\s+to\s+(?:left\s+ventricular\s+hypertrophy|lvh)",
    re.I,
)
_COND_LVH_DEF_RE = re.compile(
    r"\b(?:left\s+ventricular\s+hypertrophy|lvh|biventricular\s+hypertrophy|bvh)\b",
    re.I,
)
_COND_PACED_ATRIAL_ONLY_RE = re.compile(
    r"^(?:-\s*)?(?:regular\s+|demand\s+)?atrial[\s-]+pac(?:ed|ing)\b"
    r"|^wandering\s+atrial\s+pacemaker$"
    r"|^demand\s+pacing;\s*interpretation\s+is\s+based\s+on\s+unpaced\s+beats",
    re.I,
)
_COND_PACED_VENT_RE = re.compile(
    r"\b(?:ventricular|v|dual|a-?v\s+sequential|a-?v\s+dual|atrial-ventricular\s+dual)[\s-]+pac(?:ed|ing|emaker)\b"
    r"|\bdual\s+chamber\s+pacemaker\b"
    r"|\bpacemaker\s+rhythm\b"
    r"|\bdue\s+to\s+paced\s+rhythm\b"
    r"|\bdemand\s+pacing\b"
    r"|\belectronic\s+pacemaker\b"
    r"|implanted\s+pacemaker\s+activity"
    r"|failure\s+to\s+sense\s+and/or\s+capture"
    r"|ecg\s+acquired\s+with\s+magnet\s+in\s+place",
    re.I,
)
_PACER_NO_FURTHER_RE = re.compile(
    r"pacemaker\s+rhythm\s*-\s*no\s+further\s+analysis"
    r"|no\s+further\s+(?:rhythm\s+)?analysis\s+(?:made|attempted)\s+(?:because\s+of|due\s+to)\s+(?:pacemaker|paced)\s+rhythm",
    re.I,
)
_COND_WPW_POSSIBLE_RE = re.compile(
    r"\b(?:possible|consider)\s+(?:wpw|wolff[\s-]+parkinson[\s-]+white|ventricular\s+pre[\s-]*excitation)\b"
    r"|\bpossible\s+delta\s+wave\b",
    re.I,
)
_COND_WPW_DEF_RE = re.compile(
    r"\b(?:wpw|wolff[\s-]+parkinson[\s-]+white|ventricular\s+pre[\s-]*excitation|vent\s+pre-excit)\b"
    r"|\bdelta\s+wave\b",
    re.I,
)

# Continuation & Summary statements
_NORMAL_ECG_RE = re.compile(r"^(?:summary:\s*)?(?:normal\s+ecg|within\s+normal\s+limits(?:\s+for\s+age)?)$", re.I)
_NORMAL_RATE_RE = re.compile(r"^(?:summary:\s*)?normal\s+ecg\s+except\s+for\s+rate$", re.I)
_NORMAL_AVAIL_RE = re.compile(r"^(?:summary:\s*)?(?:normal\s+ecg\s+based\s+on\s+available\s+leads|available\s+leads\s+normal)$", re.I)
_BORDERLINE_ECG_RE = re.compile(r"^(?:summary:\s*)?borderline(?:\s+ecg)?$", re.I)
_ABNORMAL_ECG_RE = re.compile(r"^(?:summary:\s*)?abnormal(?:\s+ecg)?$", re.I)

# Explicitly audited benign allowlist (rhythm, rate, axis, atrial abnormality, AV/SA block, fascicular block,
# PR/QT interval, QRS voltage, R-wave progression, RVH, hyperkalemia/hypocalcemia without ischemia, etc.)
_BENIGN_ALLOWLIST_RE = re.compile(
    r"sinus|atrial|supraventricular|junctional|ventricular|idioventricular|escape|ectopic|bigemin|trigemin|couplet|run\s+of|"
    r"pvc|pac\b|pacs|premature|aberrant|tachycard|bradycard|arrhythmi|fibrillation|flutter|undetermined\s+rhythm|regular\s+rhythm|"
    r"irregular\s+rhythm|wide[\s-]+(?:qrs|complex)|narrow\s+complex|rhythm|fusion|interpolated|pause|arrest|"
    r"a-?v\s+block|s-?a\s+block|a-?v\s+dissoc|mobitz|wenckebach|second\s+degree|third\s+degree|first\s+degree|1st\s+degree|2nd\s+degree|complete\s+av|"
    r"axis|leftward|rightward|indeterminate|northwest|s1-?s2-?s3|s1,\s*s2,\s*s3|s\s+i,\s*ii,\s*iii|clockwise|counterclockwise|transition|"
    r"fascicular|lafb|lpfb|bifascicular|trifascicular|intermittent\s+conduction\s+defect|rv\s+conduction\s+delay|vcd|"
    r"voltage|lewis\s+index|sokolow|cornell|qrs\s+duration|prolonged\s+qrs|broad\s+(?:r|qrs)|low\s+(?:maximum|terminal)\s+qrs|"
    r"rvh|right\s+ventricular\s+hypertrophy|pulmonary|copd|"
    r"pr\s+interval|qt\s+interval|qtc|short\s+pr|prolonged\s+pr|long\s+qt|short\s+qt|t-u\s+fusion|hypocalc|hypercalc|hyperkal|hypokal|"
    r"p\s+(?:wave|terminal|axis|mitrale|pulmonale)|biatrial|left\s+atrial|right\s+atrial|"
    r"poor\s+r\s+wave|r-wave\s+progression|reversed\s+r\s+wave|low\s+r\s+waves|tall\s+r|deep\s+s|rsr'|r'\s+in\s+v|qr\s+complex\s+in\s+v|r\s+wave|r\s+in\s+v|"
    r"delayed\s+intrinsicoid|t\s+amp\s+exceeds|no\s+other\s+finding|may\s+be\s+normal\s+variant|normal\s+variant|"
    r"qrs\s+changes\s+may\s+be\s+due\s+to\s+ventricular\s+hypertrophy|ventricular\s+hypertrophy$|"
    r"ventricular\s+rate|rate\s+is|cannot\s+be\s+determined|electronic|abnormally|borderline\s+(?:pr|qt|axis|first|1st|high|low|rhythm)",
    re.I,
)

# Anatomical territories (applied strictly to acute/STE/MI statements for territory attribution)
_TERR_PATTERNS: Dict[str, re.Pattern] = {
    "anterior": re.compile(r"\banterior\b|\banteroseptal\b|\banterolateral\b|\bant/septal\b|\bant/lateral\b|\bprecordial\b|\bv1-v3\b|\bv2-v4\b|\bv\s+lead\b|\blad\)", re.I),
    "septal": re.compile(r"\bseptal\b|\banteroseptal\b|\bant/septal\b", re.I),
    "inferior": re.compile(r"\binferior\b|\binferolateral\b|\binferoposterior\b", re.I),
    "lateral": re.compile(r"\blateral\b|\banterolateral\b|\binferolateral\b|\bant/lateral\b|\blcx\)", re.I),
    "posterior": re.compile(r"\bposterior\b|\binferoposterior\b|\bpmi\b|\brecording\s+posterior\s+leads\b", re.I),
    "extensive": re.compile(r"\bextensive\b|\bdiffuse\b|\bwidespread\b|\bglobal\b", re.I),
}


def extract_statement_territories(stmt: str) -> Tuple[str, ...]:
    """Extract canonical anatomical territory names mentioned in a single atomic statement."""
    s = normalize_for_matching(stmt)
    return tuple(k for k, pat in _TERR_PATTERNS.items() if pat.search(s))


def classify_atomic_statement(stmt: str, strict: bool = True) -> Tuple[str, ...]:  # noqa: C901
    """Deterministically map one atomic MIMIC-IV-ECG cart statement to typed semantic tags.

    Under `strict=True`, raises `UnknownMimicStatementError` if the statement matches neither
    a clinical/quality rule nor the explicitly audited benign allowlist.
    """
    s = normalize_for_matching(stmt)
    if not s:
        return ()

    tags: List[str] = []

    # 1. Exact continuation statements (resolved via predecessor in parse_single_mimic_report)
    if s == "probable normal variant":
        return (TAG_CONT_PROBABLE_NORMAL_VARIANT,)
    if s == "repeat if myocardial injury is suspected":
        return (TAG_CONT_REPEAT_IF_INJURY,)
    if s == "lateral leads are also involved":
        return (TAG_CONT_LATERAL_INVOLVED,)

    # 2. Recording quality, missing/unsuitable leads, reversals, pediatric
    m_ll = _LEAD_LIST_BAD_RE.match(s)
    if m_ll:
        lead_blob = " ".join(g for g in m_ll.groups() if g)
        bad_leads = {tok.lower() for tok in _LEAD_TOKEN_RE.findall(lead_blob)}
        if bad_leads & WATCH_REQUIRED_LEADS:
            tags.append(TAG_Q_WATCH_LEAD_BAD)
        else:
            tags.append(TAG_Q_OTHER_LEAD_BAD)
        return tuple(tags)

    if _BASELINE_WANDER_LEAD_RE.match(s):
        return (TAG_Q_SOFT_WARNING,)

    if _UNSUITABLE_RE.search(s):
        tags.append(TAG_Q_UNSUITABLE)
    if _LEAD_REVERSAL_RE.search(s):
        tags.append(TAG_Q_LEAD_REVERSAL)
    if _DEXTROCARDIA_RE.search(s):
        tags.append(TAG_Q_DEXTROCARDIA)
    if _PEDIATRIC_RE.search(s):
        tags.append(TAG_Q_PEDIATRIC)
    if _PACER_ARTIFACT_RE.search(s):
        tags.append(TAG_Q_PACER_ARTIFACT)
    if _SOFT_WARNING_RE.search(s):
        tags.append(TAG_Q_SOFT_WARNING)
    if tags:
        return tuple(dict.fromkeys(tags))

    # 3. Summary / normal statements
    if _NORMAL_ECG_RE.match(s):
        return (TAG_NORMAL_ECG,)
    if _NORMAL_RATE_RE.match(s):
        return (TAG_NORMAL_ECG_RATE_ONLY,)
    if _NORMAL_AVAIL_RE.match(s):
        return (TAG_NORMAL_AVAILABLE_LEADS,)
    if _BORDERLINE_ECG_RE.match(s):
        return (TAG_BORDERLINE_ECG,)
    if _ABNORMAL_ECG_RE.match(s):
        return (TAG_ABNORMAL_ECG,)

    # 4. Explicit negations
    has_neg_acute = bool(_NEG_ACUTE_RE.search(s))
    has_neg_ste = bool(_NEG_STE_RE.search(s))
    has_neg_isch = bool(_NEG_ISCH_RE.search(s))
    if has_neg_acute:
        tags.append(TAG_NEG_ACUTE)
    if has_neg_ste:
        tags.append(TAG_NEG_STE)
    if has_neg_isch:
        tags.append(TAG_NEG_ISCH)

    # 5. Pericarditis (checked BEFORE Acute MI so "ST elevation suggests acute pericarditis" NEVER sets ACUTE_MI!)
    is_peric = bool(_PERICARDITIS_RE.search(s))
    if is_peric:
        tags.append(TAG_PERICARDITIS)

    # 6. Benign Early Repolarization / normal-variant STE (atomic only—never matches PRWP/RSR' normal variant!)
    is_ber = False
    if (not is_peric) and _BER_DEFINITE_RE.search(s):
        is_ber = True
        if _BER_POSSIBLE_MOD_RE.search(s):
            tags.append(TAG_BER_POSSIBLE)
        else:
            tags.append(TAG_BER_DEFINITE)

    # 7. Acute MI / STEMI / ST Elevation (skip if already classified as pericarditis or BER)
    is_acute_stmt = False
    if not is_peric and not is_ber:
        if _ACUTE_BANNER_RE.search(s) and not has_neg_acute:
            tags.append(TAG_ACUTE_MI_BANNER)
            is_acute_stmt = True
        elif _ACUTE_POSSIBLE_RE.search(s) and not has_neg_acute:
            tags.append(TAG_ACUTE_MI_POSSIBLE)
            is_acute_stmt = True
        elif _STE_EQUIVOCAL_RE.search(s) and not has_neg_ste:
            tags.append(TAG_STE_EQUIVOCAL)
        elif _STE_SECONDARY_LVH_RE.search(s):
            tags.append(TAG_STE_SECONDARY_LVH)
            tags.append(TAG_COND_LVH)
        elif _ACUTE_DEFINITE_RE.search(s) and not has_neg_acute and not _ISCH_EQUIVOCAL_RE.search(s):
            tags.append(TAG_ACUTE_MI_DEFINITE)
            is_acute_stmt = True
        elif _STE_BARE_RE.search(s) and not has_neg_ste:
            tags.append(TAG_STE_BARE)

    # 8. Active Ischemia / ST-T / T-wave statements (skip if pericarditis, BER, or already Acute MI banner/definite)
    if not is_peric and not is_ber and not is_acute_stmt:
        if _ISCH_EQUIVOCAL_RE.search(s) and not has_neg_isch:
            tags.append(TAG_ISCH_EQUIVOCAL)
        elif _ISCH_DEFINITE_RE.search(s) and not has_neg_isch:
            tags.append(TAG_ISCH_DEFINITE)
        elif _STT_SECONDARY_PACER_RE.search(s):
            tags.append(TAG_STT_SECONDARY_PACER)
            tags.append(TAG_COND_PACED_VENT)
        elif _STT_SECONDARY_HYP_RE.search(s):
            tags.append(TAG_STT_SECONDARY_HYP)
        elif _STT_SECONDARY_OTHER_RE.search(s):
            tags.append(TAG_STT_SECONDARY_OTHER)
        elif _STT_TWI_ALONE_RE.search(s):
            tags.append(TAG_STT_TWI_ALONE)
        elif _STT_NONSPECIFIC_RE.search(s) and not (TAG_STE_EQUIVOCAL in tags or TAG_STE_BARE in tags or TAG_STE_SECONDARY_LVH in tags):
            tags.append(TAG_STT_NONSPECIFIC)

    # 9. Chronic / Prior / Age-Undetermined Infarct & Q-waves (skip if already Acute MI or ST-T infarct statement)
    if _ANEURYSM_RE.search(s):
        tags.append(TAG_ANEURYSM)
    if not is_acute_stmt and (TAG_ISCH_DEFINITE not in tags) and (TAG_ISCH_EQUIVOCAL not in tags):
        if _OLD_SCAR_EQUIVOCAL_RE.search(s):
            tags.append(TAG_OLD_SCAR_EQUIVOCAL)
        elif _OLD_SCAR_DEFINITE_RE.search(s):
            tags.append(TAG_OLD_SCAR_DEFINITE)

    # 10. Conduction / Hypertrophy / Electronic Pacing / WPW (can co-occur with ST-T/scar lines, e.g., "LVH with secondary repol abnrm")
    if _COND_LBBB_RE.search(s):
        tags.append(TAG_COND_LBBB)
    if _COND_RBBB_RE.search(s):
        tags.append(TAG_COND_RBBB)
    if _COND_IVCD_RE.search(s) and (TAG_COND_LBBB not in tags) and (TAG_COND_RBBB not in tags):
        tags.append(TAG_COND_IVCD)
    if _COND_LVH_POSSIBLE_RE.search(s):
        tags.append(TAG_COND_LVH_POSSIBLE)
    elif _COND_LVH_DEF_RE.search(s) and (TAG_STE_SECONDARY_LVH not in tags):
        tags.append(TAG_COND_LVH)
    if _PACER_NO_FURTHER_RE.search(s):
        tags.append(TAG_PACER_NO_FURTHER_ANALYSIS)
        tags.append(TAG_COND_PACED_VENT)
    elif _COND_PACED_ATRIAL_ONLY_RE.search(s):
        tags.append(TAG_COND_PACED_ATRIAL_ONLY)
    elif _COND_PACED_VENT_RE.search(s):
        tags.append(TAG_COND_PACED_VENT)
    if _COND_WPW_POSSIBLE_RE.search(s):
        tags.append(TAG_COND_WPW_POSSIBLE)
    elif _COND_WPW_DEF_RE.search(s):
        tags.append(TAG_COND_WPW)

    if tags:
        return tuple(dict.fromkeys(tags))

    # 11. Explicitly audited benign allowlist (zero silent fallback!)
    if _BENIGN_ALLOWLIST_RE.search(s):
        return (TAG_BENIGN_OTHER,)

    if strict:
        raise UnknownMimicStatementError(f"Unclassified MIMIC-IV-ECG atomic statement: {stmt!r} (norm={s!r})")
    return (TAG_BENIGN_OTHER,)


def parse_single_mimic_report(report_text: str, strict: bool = True) -> Dict[str, Any]:  # noqa: C901
    """Deterministically parse a complete `' | '`-joined MIMIC-IV-ECG report into 6-head `(y6, m6)`, quality, and territory."""
    parts = split_report_statements(report_text)
    if not parts:
        # Empty report: unusable / mask all 6 heads
        return {
            "tags": (TAG_Q_UNSUITABLE,),
            "audit_tags": (TAG_Q_UNSUITABLE,),
            "y6": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "m6": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "y7": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "m7": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "quality_exclude": True,
            "is_control": False,
            "is_pure_normal": False,
            "is_definite_acute_mi": False,
            "acute_territories": (),
        }

    stmt_tags: List[Set[str]] = [set(classify_atomic_statement(p, strict=strict)) for p in parts]
    acute_terrs: Set[str] = set()

    # Pair-context resolution for Vendor-B two-line statements (strictly adjacent pairs only!)
    for idx in range(len(parts)):
        cur = stmt_tags[idx]
        prev = stmt_tags[idx - 1] if idx > 0 else set()

        # "Extensive ST elevation | CONSIDER PERICARDITIS" or "| STRONGLY SUGGESTS PERICARDITIS"
        if TAG_PERICARDITIS in cur and TAG_STE_BARE in prev:
            prev.discard(TAG_STE_BARE)

        # "<terr> ST elevation | SUGGESTS EARLY REPOLARIZATION" or "| POSSIBLE EARLY REPOLARIZATION"
        if (TAG_BER_DEFINITE in cur or TAG_BER_POSSIBLE in cur) and TAG_STE_BARE in prev:
            prev.discard(TAG_STE_BARE)

        # "<terr> ST elevation | REPEAT IF MYOCARDIAL INJURY IS SUSPECTED"
        if TAG_CONT_REPEAT_IF_INJURY in cur:
            cur.discard(TAG_CONT_REPEAT_IF_INJURY)
            cur.add(TAG_STE_EQUIVOCAL)
            prev.discard(TAG_STE_BARE)

        # "<terr> ST elevation | CONSIDER ACUTE <TERR> INFARCTION"
        if (TAG_ACUTE_MI_DEFINITE in cur or TAG_ACUTE_MI_POSSIBLE in cur) and TAG_STE_BARE in prev:
            # Propagate territory from the preceding STE line if the acute line omitted it
            acute_terrs.update(extract_statement_territories(parts[idx - 1]))
            prev.discard(TAG_STE_BARE)

        # "ST elevation also present | PROBABLE NORMAL VARIANT" (ONLY if immediately preceded by bare STE!)
        if TAG_CONT_PROBABLE_NORMAL_VARIANT in cur:
            cur.discard(TAG_CONT_PROBABLE_NORMAL_VARIANT)
            if TAG_STE_BARE in prev:
                prev.discard(TAG_STE_BARE)
                cur.add(TAG_BER_DEFINITE)
            else:
                cur.add(TAG_BENIGN_OTHER)

        # "Inferior infarct, acute | Lateral leads are also involved"
        if TAG_CONT_LATERAL_INVOLVED in cur:
            cur.discard(TAG_CONT_LATERAL_INVOLVED)
            if prev & {TAG_ACUTE_MI_BANNER, TAG_ACUTE_MI_DEFINITE, TAG_STE_BARE}:
                acute_terrs.add("lateral")
            else:
                cur.add(TAG_BENIGN_OTHER)

    # Collect acute territories strictly from acute/primary-STE statements (NOT from co-occurring old scar lines!)
    for p, tset in zip(parts, stmt_tags, strict=True):
        if tset & {TAG_ACUTE_MI_BANNER, TAG_ACUTE_MI_DEFINITE, TAG_STE_BARE}:
            acute_terrs.update(extract_statement_territories(p))

    all_tags: Set[str] = set().union(*stmt_tags)

    # 1. Recording-quality exclusion (hard mask on ALL 6 heads)
    quality_exclude = bool(
        all_tags
        & {
            TAG_Q_UNSUITABLE,
            TAG_Q_LEAD_REVERSAL,
            TAG_Q_DEXTROCARDIA,
            TAG_Q_WATCH_LEAD_BAD,
            TAG_Q_PEDIATRIC,
        }
    )

    if quality_exclude:
        audit_tags = tuple(sorted(all_tags & AUDIT_CLINICAL_TAGS))
        return {
            "tags": tuple(sorted(all_tags)),
            "audit_tags": audit_tags,
            "y6": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "m6": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "y7": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "m7": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "quality_exclude": True,
            "is_control": False,
            "is_pure_normal": False,
            "is_definite_acute_mi": False,
            "acute_territories": tuple(sorted(acute_terrs)),
        }

    # 2. Precedence-ordered 6-head truth logic.
    # Intentionally implemented as a flat deterministic boolean projection (not an FSM):
    # every unique tag combination across all 800,035 MIMIC-IV-ECG records (201,912 unique reports)
    # is exhaustively verified by `verify_combination_invariants` to preserve exact clinical precedence.
    has_neg_acute = TAG_NEG_ACUTE in all_tags
    has_neg_ste = TAG_NEG_STE in all_tags
    has_neg_isch = TAG_NEG_ISCH in all_tags

    has_banner = (TAG_ACUTE_MI_BANNER in all_tags) and not has_neg_acute
    has_ac_def = (TAG_ACUTE_MI_DEFINITE in all_tags) and not has_neg_acute
    has_ac_pos = (TAG_ACUTE_MI_POSSIBLE in all_tags) and not has_neg_acute
    has_ste_bare = (TAG_STE_BARE in all_tags) and not has_neg_ste
    has_ste_equiv = TAG_STE_EQUIVOCAL in all_tags
    has_ste_lvh = TAG_STE_SECONDARY_LVH in all_tags

    has_peric = TAG_PERICARDITIS in all_tags
    has_ber_def = TAG_BER_DEFINITE in all_tags
    has_ber_pos = TAG_BER_POSSIBLE in all_tags
    has_any_ber = has_ber_def or has_ber_pos
    has_any_ste_mimic = has_peric or has_any_ber

    has_lbbb = TAG_COND_LBBB in all_tags
    has_rbbb = TAG_COND_RBBB in all_tags
    has_ivcd = TAG_COND_IVCD in all_tags
    has_lvh = TAG_COND_LVH in all_tags
    has_lvh_pos = TAG_COND_LVH_POSSIBLE in all_tags
    has_paced = TAG_COND_PACED_VENT in all_tags
    has_wpw = TAG_COND_WPW in all_tags
    has_wpw_pos = TAG_COND_WPW_POSSIBLE in all_tags
    has_aneur = TAG_ANEURYSM in all_tags

    # Secondary STE blockers (LBBB / LVH / IVCD / Ventricular Pacing / WPW) — RBBB NEVER blocks Head 0!
    has_sec_ste_blocker = has_lbbb or has_lvh or has_ivcd or has_paced or has_wpw

    # Conflicted acute MI vs pericarditis / BER (e.g., 41 post-op pericarditis records with STEMI banner)
    equiv_acute_vs_mimic = (has_banner or has_ac_def) and has_any_ste_mimic

    # --- Head 0: Acute Transmural Injury / Definite Acute MI / Primary Unqualified STE ---
    is_def_acute_mi = (has_banner or has_ac_def) and (not has_any_ste_mimic)
    h0_from_bare_ste = (
        has_ste_bare
        and (not has_any_ste_mimic)
        and (not has_sec_ste_blocker)
        and (not has_aneur)
        and (not has_ac_pos)
        and (not has_ste_equiv)
    )
    y0 = 1.0 if (is_def_acute_mi or h0_from_bare_ste) else 0.0
    m0 = 1.0
    if y0 == 0.0 and (
        equiv_acute_vs_mimic
        or has_ac_pos
        or has_ste_equiv
        or has_ste_lvh
        or has_aneur
        or (has_ste_bare and has_sec_ste_blocker)
    ):
        m0 = 0.0

    # --- Head 1: Active Myocardial Ischemia (STE or NSTE) ---
    has_isch_def = (TAG_ISCH_DEFINITE in all_tags) and not has_neg_isch
    has_isch_equiv = (TAG_ISCH_EQUIVOCAL in all_tags) and not has_neg_isch
    has_twi = TAG_STT_TWI_ALONE in all_tags
    has_stt_ns = TAG_STT_NONSPECIFIC in all_tags
    has_stt_sec = bool(all_tags & {TAG_STT_SECONDARY_HYP, TAG_STT_SECONDARY_PACER, TAG_STT_SECONDARY_OTHER})

    # Clean confirmed BER/Pericarditis with NO definite/equivocal ischemia stays a hard negative on Head 1
    ber_plus_isch = has_any_ber and (has_isch_def or has_isch_equiv)
    peric_plus_isch = has_peric and (has_isch_def or has_isch_equiv)

    y1 = 1.0 if (
        y0 == 1.0
        or (has_isch_def and not has_any_ste_mimic)
        or (has_twi and not has_any_ste_mimic and not has_sec_ste_blocker)
    ) else 0.0
    m1 = 1.0
    if y1 == 0.0 and (
        m0 == 0.0
        or has_isch_equiv
        or ber_plus_isch
        or peric_plus_isch
        or (has_twi and has_sec_ste_blocker)
        or ((has_stt_ns or has_stt_sec) and not (has_any_ste_mimic and not (ber_plus_isch or peric_plus_isch)))
    ):
        m1 = 0.0

    # --- Head 2: Chronic / Prior / Age-Undetermined Infarct Scar ---
    has_old_def = (TAG_OLD_SCAR_DEFINITE in all_tags) or has_aneur
    has_old_equiv = TAG_OLD_SCAR_EQUIVOCAL in all_tags
    y2 = 1.0 if has_old_def else 0.0
    m2 = 1.0
    if y2 == 0.0 and (has_old_equiv or has_ac_pos):
        m2 = 0.0

    # --- Head 3: Conduction / Hypertrophy / Paced / WPW Depolarization Mimic (plus split CD vs LVH for 7-head mode) ---
    has_cd_only_def = has_lbbb or has_rbbb or has_ivcd or has_paced or has_wpw
    has_cd_only_equiv = has_wpw_pos or (TAG_Q_PACER_ARTIFACT in all_tags)
    y3_cd = 1.0 if has_cd_only_def else 0.0
    m3_cd = 0.0 if (y3_cd == 0.0 and has_cd_only_equiv) else 1.0
    y6_lvh = 1.0 if has_lvh else 0.0
    m6_lvh = 0.0 if (y6_lvh == 0.0 and has_lvh_pos) else 1.0

    has_cond_def = has_cd_only_def or has_lvh
    has_cond_equiv = has_lvh_pos or has_cd_only_equiv
    y3 = 1.0 if has_cond_def else 0.0
    m3 = 1.0
    if y3 == 0.0 and has_cond_equiv:
        m3 = 0.0

    # --- Head 4: Benign Early Repolarization / Normal-Variant STE ONLY ---
    y4 = 1.0 if (has_any_ber and not has_peric and not (has_banner or has_ac_def or has_ac_pos) and not has_isch_def) else 0.0
    m4 = 1.0
    if y4 == 0.0 and (has_peric or equiv_acute_vs_mimic or (has_any_ber and (has_ac_pos or has_isch_def))):
        m4 = 0.0

    # --- Head 5: Acute & Post-Operative Pericarditis ONLY ---
    y5 = 1.0 if (has_peric and not (has_banner or has_ac_def or has_ac_pos)) else 0.0
    m5 = 1.0
    if y5 == 0.0 and (equiv_acute_vs_mimic or (has_peric and has_ac_pos)):
        m5 = 0.0

    # Non-ischemic control & pure normal masks (strictly zero equivocal/possibly-acute/scar/ischemia leakage!)
    is_control = (y0 == 0.0) and (y1 == 0.0) and (y2 == 0.0) and (m0 == 1.0) and (m1 == 1.0) and (m2 == 1.0)
    is_pure_normal = (
        is_control
        and (y3 == 0.0)
        and (y4 == 0.0)
        and (y5 == 0.0)
        and (m3 == 1.0)
        and bool(all_tags & {TAG_NORMAL_ECG, TAG_NORMAL_ECG_RATE_ONLY})
        and (TAG_ABNORMAL_ECG not in all_tags)
        and (TAG_BORDERLINE_ECG not in all_tags)
    )

    audit_tags = tuple(sorted(all_tags & AUDIT_CLINICAL_TAGS))
    return {
        "tags": tuple(sorted(all_tags)),
        "audit_tags": audit_tags,
        "y6": (y0, y1, y2, y3, y4, y5),
        "m6": (m0, m1, m2, m3, m4, m5),
        "y7": (y0, y1, y2, y3_cd, y4, y5, y6_lvh),
        "m7": (m0, m1, m2, m3_cd, m4, m5, m6_lvh),
        "quality_exclude": False,
        "is_control": bool(is_control),
        "is_pure_normal": bool(is_pure_normal),
        "is_definite_acute_mi": bool(is_def_acute_mi),
        "acute_territories": tuple(sorted(acute_terrs)),
    }


def build_mimic_6head_labels_deterministic(
    meta_df: pd.DataFrame,
    strict: bool = False,
    *,
    split_confounder_head: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Fast deterministic 6-head (or 7-head with split CD/LVH) `(Y, M, aux)` builder cached by unique `report_text`.

    Evaluates all 800,035 MIMIC-IV-ECG rows in ~1-2 seconds with 100% deterministic
    reproducibility and zero cross-stage drift across ingestion and training.
    """
    n = len(meta_df)
    n_h = 7 if split_confounder_head else 6
    yk = "y7" if split_confounder_head else "y6"
    mk = "m7" if split_confounder_head else "m6"
    Y = np.zeros((n, n_h), dtype=np.float32)
    M = np.zeros((n, n_h), dtype=np.float32)
    q_excl = np.zeros(n, dtype=bool)
    is_ctrl = np.zeros(n, dtype=bool)
    is_norm = np.zeros(n, dtype=bool)
    is_def_ac = np.zeros(n, dtype=bool)
    has_rbbb = np.zeros(n, dtype=bool)
    terr_ant = np.zeros(n, dtype=bool)
    terr_sep = np.zeros(n, dtype=bool)
    terr_inf = np.zeros(n, dtype=bool)
    terr_lat = np.zeros(n, dtype=bool)
    terr_post = np.zeros(n, dtype=bool)
    terr_ext = np.zeros(n, dtype=bool)

    reports = meta_df["report_text"].fillna("").astype(str).tolist() if "report_text" in meta_df.columns else [""] * n

    cache: Dict[str, Dict[str, Any]] = {}
    for i, rep in enumerate(reports):
        parsed = cache.get(rep)
        if parsed is None:
            parsed = parse_single_mimic_report(rep, strict=strict)
            cache[rep] = parsed
        Y[i] = parsed[yk]
        M[i] = parsed[mk]
        q_excl[i] = parsed["quality_exclude"]
        is_ctrl[i] = parsed["is_control"]
        is_norm[i] = parsed["is_pure_normal"]
        is_def_ac[i] = parsed["is_definite_acute_mi"]
        if TAG_COND_RBBB in parsed["tags"]:
            has_rbbb[i] = True
        ts = parsed["acute_territories"]
        if ts:
            if "anterior" in ts:
                terr_ant[i] = True
            if "septal" in ts:
                terr_sep[i] = True
            if "inferior" in ts:
                terr_inf[i] = True
            if "lateral" in ts:
                terr_lat[i] = True
            if "posterior" in ts:
                terr_post[i] = True
            if "extensive" in ts:
                terr_ext[i] = True

    aux = {
        "quality_exclude": q_excl,
        "usable_mask": ~q_excl,
        "is_control": is_ctrl,
        "is_pure_normal": is_norm,
        "is_definite_acute_mi": is_def_ac,
        "has_rbbb": has_rbbb,
        "terr_anterior": terr_ant,
        "terr_septal": terr_sep,
        "terr_inferior": terr_inf,
        "terr_lateral": terr_lat,
        "terr_posterior": terr_post,
        "terr_extensive": terr_ext,
    }
    return Y, M, aux


# =============================================================================
# Exhaustive 800k Statement Census Extractor
# =============================================================================


def _load_full_mimic_metadata_for_census(packed_dir: str) -> pd.DataFrame:
    """Load `report_text`, `fold`, `split`, `decode_ok`, `is_full_10s` for all packed MIMIC records."""
    meta_path = os.path.join(packed_dir, "metadata.parquet")
    df: Optional[pd.DataFrame] = None
    try:
        df = _read_table_any(meta_path)
    except FileNotFoundError:
        parts = []
        for fold in range(10):
            fp = os.path.join(packed_dir, f"fold_{fold}_meta.parquet")
            try:
                parts.append(_read_table_any(fp))
            except FileNotFoundError:
                continue
        if not parts:
            raise FileNotFoundError(
                f"No metadata.parquet or fold_*_meta.parquet found in packed_dir='{packed_dir}'"
            ) from None
        df = pd.concat(parts, axis=0, ignore_index=True)

    if "report_text" not in df.columns:
        raise KeyError(f"'report_text' column missing from MIMIC metadata in '{packed_dir}'")
    if "split" not in df.columns:
        if "fold" in df.columns:
            f = df["fold"].astype(int)
            df["split"] = np.where(f < 8, "train", np.where(f == 8, "cal", "test"))
        else:
            df["split"] = "train"
    return df


def extract_mimic_report_census(
    packed_dir: str,
    out_dir: str,
) -> Dict[str, Any]:
    """Extract 100% lossless census of all unique atomic statements and unique full reports across MIMIC-IV-ECG."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    df = _load_full_mimic_metadata_for_census(packed_dir)

    n_records = len(df)
    if "decode_ok" in df.columns and "is_full_10s" in df.columns:
        valid_mask = df["decode_ok"].astype(bool).values & df["is_full_10s"].astype(bool).values
        n_valid = int(valid_mask.sum())
    else:
        valid_mask = np.ones(n_records, dtype=bool)
        n_valid = n_records

    reports = df["report_text"].fillna("").astype(str).tolist()
    splits = df["split"].fillna("train").astype(str).str.lower().tolist()

    rep_counts: Dict[str, List[int]] = {}
    stmt_counts: Dict[str, List[int]] = {}
    stmt_examples: Dict[str, List[str]] = defaultdict(list)
    stmt_example_seen: Dict[str, set] = defaultdict(set)

    split_to_idx = {"train": 1, "cal": 2, "test": 3}
    split_totals = Counter()
    n_empty = 0
    total_stmt_occurrences = 0

    for rep, sp, is_val in zip(reports, splits, valid_mask, strict=True):
        if not is_val:
            continue
        sp_idx = split_to_idx.get(sp, 1)
        split_totals[sp] += 1

        rep_clean = " | ".join(split_report_statements(rep))
        if not rep_clean:
            n_empty += 1

        rc = rep_counts.get(rep_clean)
        if rc is None:
            rc = [0, 0, 0, 0]
            rep_counts[rep_clean] = rc
        rc[0] += 1
        rc[sp_idx] += 1

        seen_in_rec = set()
        for raw_s in split_report_statements(rep):
            total_stmt_occurrences += 1
            canon = canonicalize_atomic_statement(raw_s)
            if not canon:
                continue
            if len(stmt_examples[canon]) < 3 and raw_s not in stmt_example_seen[canon]:
                stmt_example_seen[canon].add(raw_s)
                stmt_examples[canon].append(raw_s)
            if canon in seen_in_rec:
                continue
            seen_in_rec.add(canon)
            sc = stmt_counts.get(canon)
            if sc is None:
                sc = [0, 0, 0, 0]
                stmt_counts[canon] = sc
            sc[0] += 1
            sc[sp_idx] += 1

    rep_rows = sorted(rep_counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
    uniq_rep_df = pd.DataFrame(
        {
            "report_text": pd.Series([r for r, _ in rep_rows], dtype="string"),
            "n_total": np.array([c[0] for _, c in rep_rows], dtype=np.int32),
            "n_train": np.array([c[1] for _, c in rep_rows], dtype=np.int32),
            "n_cal": np.array([c[2] for _, c in rep_rows], dtype=np.int32),
            "n_test": np.array([c[3] for _, c in rep_rows], dtype=np.int32),
        }
    )
    uniq_reports_name = "mimic_unique_reports.tsv.gz"
    uniq_reports_path = os.path.join(out_dir, uniq_reports_name)
    uniq_rep_df.to_csv(uniq_reports_path, sep="\t", index=False, compression="gzip")

    stmt_rows = sorted(stmt_counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
    statements_payload = [
        {
            "canonical": canon,
            "n_total": int(cnts[0]),
            "n_train": int(cnts[1]),
            "n_cal": int(cnts[2]),
            "n_test": int(cnts[3]),
            "examples": stmt_examples[canon],
        }
        for canon, cnts in stmt_rows
    ]

    n_ge_1000 = sum(1 for _, c in stmt_rows if c[0] >= 1000)
    n_ge_100 = sum(1 for _, c in stmt_rows if c[0] >= 100)
    n_ge_10 = sum(1 for _, c in stmt_rows if c[0] >= 10)
    n_singleton = sum(1 for _, c in stmt_rows if c[0] == 1)

    elapsed = round(time.time() - t0, 2)
    census_json_name = "mimic_atomic_statements.json"
    census_json_path = os.path.join(out_dir, census_json_name)
    payload: Dict[str, Any] = {
        "schema_version": "mimic_statement_census_v1",
        "elapsed_seconds": elapsed,
        "packed_dir": packed_dir,
        "summary": {
            "n_records_total": n_records,
            "n_records_valid_10s": n_valid,
            "n_train": int(split_totals.get("train", 0)),
            "n_cal": int(split_totals.get("cal", 0)),
            "n_test": int(split_totals.get("test", 0)),
            "n_empty_reports": int(n_empty),
            "total_atomic_statement_occurrences": int(total_stmt_occurrences),
            "n_unique_atomic_statements": len(statements_payload),
            "n_atomic_ge_1000": int(n_ge_1000),
            "n_atomic_ge_100": int(n_ge_100),
            "n_atomic_ge_10": int(n_ge_10),
            "n_atomic_singleton": int(n_singleton),
            "n_unique_full_reports": len(uniq_rep_df),
            "unique_reports_file": uniq_reports_name,
            "unique_reports_bytes": int(os.path.getsize(uniq_reports_path)),
        },
        "json_artifact": census_json_name,
        "reports_artifact": uniq_reports_name,
        "atomic_statements": statements_payload,
    }
    with open(census_json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(
        f"[mimic-census] Audited {n_valid:,} valid MIMIC-IV-ECG records in {elapsed:.1f}s: "
        f"{len(statements_payload):,} unique atomic statements, {len(uniq_rep_df):,} unique full reports "
        f"({os.path.getsize(uniq_reports_path) / (1024 * 1024):.2f} MiB tsv.gz)",
        flush=True,
    )
    return {k: v for k, v in payload.items() if k != "atomic_statements"} | {
        "top_25_atomic_statements": statements_payload[:25],
    }


# =============================================================================
# Exhaustive 800k Combination Audit & Diff Engine
# =============================================================================


def verify_combination_invariants(combo_tags: Sequence[str], parsed: Dict[str, Any]) -> List[str]:
    """Check strict clinical safety invariants on a single unique tag combination. Returns list of violations (empty=PASS)."""
    tset = set(combo_tags)
    y0, y1, _y2, _y3, y4, y5 = parsed["y6"]
    _m0, m1, _m2, _m3, _m4, _m5 = parsed["m6"]
    q_excl = parsed["quality_exclude"]
    errs: List[str] = []

    if q_excl:
        if any(m != 0.0 for m in parsed["m6"]) or any(y != 0.0 for y in parsed["y6"]):
            errs.append("quality_exclude=True must force all y6=0 and m6=0")
        if parsed["is_control"] or parsed["is_pure_normal"] or parsed["is_definite_acute_mi"]:
            errs.append("quality_exclude=True must disable control/normal/acute flags")
        return errs

    # Invariant 1: Pericarditis MUST NEVER set Head 0 = 1 or Head 4 = 1
    if TAG_PERICARDITIS in tset:
        if y0 == 1.0:
            errs.append("PERICARDITIS must never be labeled Head 0 (AcuteSTE) = 1")
        if y4 == 1.0:
            errs.append("PERICARDITIS must never be labeled Head 4 (BER) = 1")

    # Invariant 2: Clean definite Acute MI / STEMI banner (without pericarditis/BER/negation) MUST set Head 0 = 1 & Head 1 = 1
    if (
        ((TAG_ACUTE_MI_BANNER in tset) or (TAG_ACUTE_MI_DEFINITE in tset))
        and not (tset & {TAG_PERICARDITIS, TAG_BER_DEFINITE, TAG_BER_POSSIBLE, TAG_NEG_ACUTE})
        and (y0 != 1.0 or y1 != 1.0)
    ):
        errs.append("Clean definite Acute MI/STEMI must set Head 0 = 1 and Head 1 = 1")

    # Invariant 3: Possibly-acute MI or equivocal STE MUST NEVER enter non-ischemic control mask
    if (tset & {TAG_ACUTE_MI_POSSIBLE, TAG_STE_EQUIVOCAL}) and (parsed["is_control"] or parsed["is_pure_normal"]):
        errs.append("ACUTE_MI_POSSIBLE / STE_EQUIVOCAL must never enter is_control or is_pure_normal")

    # Invariant 4: Co-occurring BER + definite ischemia MUST NOT be forced to Head 1 = 0, Mask 1 = 1 hard negative
    if (
        (tset & {TAG_BER_DEFINITE, TAG_BER_POSSIBLE})
        and (TAG_ISCH_DEFINITE in tset)
        and (TAG_NEG_ISCH not in tset)
        and y1 == 0.0
        and m1 == 1.0
    ):
        errs.append("BER + ISCH_DEFINITE must not be forced to unmasked Head 1 hard negative")

    # Invariant 5: Head 0 = 1 implies Head 1 = 1
    if y0 == 1.0 and y1 != 1.0:
        errs.append("Head 0 = 1 must always imply Head 1 = 1")

    # Invariant 6: Pure normal must have all 6 heads = 0 and unmasked on Heads 0..3
    if parsed["is_pure_normal"]:
        if any(y != 0.0 for y in parsed["y6"]):
            errs.append("is_pure_normal must have all 6 heads = 0")
        if not parsed["is_control"]:
            errs.append("is_pure_normal must be a subset of is_control")

    # Invariant 7: Head 4 (BER) and Head 5 (Pericarditis) are mutually exclusive
    if y4 == 1.0 and y5 == 1.0:
        errs.append("Head 4 (BER) and Head 5 (Pericarditis) must be mutually exclusive")

    return errs


def run_exhaustive_mimic_parser_audit(  # noqa: C901
    atomic_json_path: str,
    unique_reports_path: str,
    out_dir: str,
) -> Dict[str, Any]:
    """Exhaustively audit all 3,723 atomic statements & all 201,912 unique reports (800,035 records) under strict mode."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    with open(atomic_json_path, "r", encoding="utf-8") as fh:
        atomic_data = json.load(fh)
    stmts = atomic_data["atomic_statements"]

    # 1. Exhaustive atomic statement classification (strict=True)
    unknown_stmts: List[Dict[str, Any]] = []
    tag_stmt_counts: Counter = Counter()
    tag_occ_counts: Counter = Counter()
    for row in stmts:
        canon = row["canonical"]
        try:
            tags = classify_atomic_statement(canon, strict=True)
            for t in tags:
                tag_stmt_counts[t] += 1
                tag_occ_counts[t] += int(row["n_total"])
        except UnknownMimicStatementError:
            unknown_stmts.append(row)

    # 2. Exhaustive unique-report & unique-combination audit across all 800,035 records
    df_rep = pd.read_csv(unique_reports_path, sep="\t", keep_default_na=False)
    combo_stats: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    invariant_violations: List[Dict[str, Any]] = []

    head_totals = {sp: {"pos": [0] * 6, "neg": [0] * 6, "mask": [0] * 6} for sp in ("total", "train", "cal", "test")}
    meta_totals = {
        sp: {
            "n_records": 0,
            "n_usable": 0,
            "n_quality_excluded": 0,
            "n_control": 0,
            "n_pure_normal": 0,
            "n_definite_acute_mi": 0,
            "n_rbbb_ste": 0,
            "terr_anterior": 0,
            "terr_septal": 0,
            "terr_inferior": 0,
            "terr_lateral": 0,
            "terr_posterior": 0,
            "terr_extensive": 0,
        }
        for sp in ("total", "train", "cal", "test")
    }

    for rep_txt, nt, ntr, nca, nte in zip(
        df_rep["report_text"].tolist(),
        df_rep["n_total"].tolist(),
        df_rep["n_train"].tolist(),
        df_rep["n_cal"].tolist(),
        df_rep["n_test"].tolist(),
        strict=True,
    ):
        parsed = parse_single_mimic_report(rep_txt, strict=(len(unknown_stmts) == 0))
        key = parsed["audit_tags"]
        entry = combo_stats.get(key)
        if entry is None:
            errs = verify_combination_invariants(key, parsed)
            if errs:
                invariant_violations.append({"combo": list(key), "errors": errs, "example": rep_txt})
            entry = {
                "audit_tags": list(key),
                "y6": list(parsed["y6"]),
                "m6": list(parsed["m6"]),
                "quality_exclude": parsed["quality_exclude"],
                "is_control": parsed["is_control"],
                "is_pure_normal": parsed["is_pure_normal"],
                "is_definite_acute_mi": parsed["is_definite_acute_mi"],
                "n_unique_reports": 0,
                "n_total": 0,
                "n_train": 0,
                "n_cal": 0,
                "n_test": 0,
                "example_report": rep_txt,
            }
            combo_stats[key] = entry
        else:
            # Determinism check: identical audit_tags must produce consistent (y6, m6) except pure-normal rate/summary nuance
            if entry["y6"] != list(parsed["y6"]) or entry["m6"] != list(parsed["m6"]):
                # Record sub-keyed determinism mismatch if any!
                invariant_violations.append(
                    {
                        "combo": list(key),
                        "errors": [f"Non-unique (y6,m6) for same audit_tags: {entry['y6']}/{entry['m6']} vs {parsed['y6']}/{parsed['m6']}"],
                        "example": rep_txt,
                        "first_example": entry["example_report"],
                    }
                )
        entry["n_unique_reports"] += 1
        entry["n_total"] += int(nt)
        entry["n_train"] += int(ntr)
        entry["n_cal"] += int(nca)
        entry["n_test"] += int(nte)

        # Accumulate split totals
        sp_vals = (("total", int(nt)), ("train", int(ntr)), ("cal", int(nca)), ("test", int(nte)))
        y6 = parsed["y6"]
        m6 = parsed["m6"]
        is_rbbb_ste = (y6[0] == 1.0) and (TAG_COND_RBBB in parsed["tags"])
        ts = parsed["acute_territories"]
        for sp_name, cnt in sp_vals:
            if cnt == 0:
                continue
            mt = meta_totals[sp_name]
            mt["n_records"] += cnt
            if parsed["quality_exclude"]:
                mt["n_quality_excluded"] += cnt
            else:
                mt["n_usable"] += cnt
            if parsed["is_control"]:
                mt["n_control"] += cnt
            if parsed["is_pure_normal"]:
                mt["n_pure_normal"] += cnt
            if parsed["is_definite_acute_mi"]:
                mt["n_definite_acute_mi"] += cnt
            if is_rbbb_ste:
                mt["n_rbbb_ste"] += cnt
            if y6[0] == 1.0:
                for tn in ("anterior", "septal", "inferior", "lateral", "posterior", "extensive"):
                    if tn in ts:
                        mt[f"terr_{tn}"] += cnt
            ht = head_totals[sp_name]
            for h_i in range(6):
                if m6[h_i] == 0.0:
                    ht["mask"][h_i] += cnt
                elif y6[h_i] == 1.0:
                    ht["pos"][h_i] += cnt
                else:
                    ht["neg"][h_i] += cnt

    sorted_combos = sorted(combo_stats.values(), key=lambda r: (-r["n_total"], r["audit_tags"]))

    # Write full human-auditable combination truth table CSV
    csv_path = os.path.join(out_dir, "mimic_combination_truth_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(
            [
                "rank",
                "n_total",
                "n_train",
                "n_cal",
                "n_test",
                "n_unique_reports",
                "quality_exclude",
                "y0_ste",
                "y1_isch",
                "y2_scar",
                "y3_cond",
                "y4_ber",
                "y5_peric",
                "m0",
                "m1",
                "m2",
                "m3",
                "m4",
                "m5",
                "is_control",
                "is_pure_normal",
                "is_def_acute_mi",
                "audit_tags",
                "example_report",
            ]
        )
        for rank, c in enumerate(sorted_combos, start=1):
            w.writerow(
                [
                    rank,
                    c["n_total"],
                    c["n_train"],
                    c["n_cal"],
                    c["n_test"],
                    c["n_unique_reports"],
                    int(c["quality_exclude"]),
                    *(int(v) for v in c["y6"]),
                    *(int(v) for v in c["m6"]),
                    int(c["is_control"]),
                    int(c["is_pure_normal"]),
                    int(c["is_definite_acute_mi"]),
                    " + ".join(c["audit_tags"]),
                    c["example_report"],
                ]
            )

    summary_payload = {
        "schema_version": "mimic_deterministic_parser_audit_v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "atomic_coverage": {
            "n_unique_atomic_statements": len(stmts),
            "n_classified": len(stmts) - len(unknown_stmts),
            "n_unknown": len(unknown_stmts),
            "coverage_pct": round(100.0 * (len(stmts) - len(unknown_stmts)) / max(len(stmts), 1), 4),
            "unknown_examples": unknown_stmts[:50],
            "tag_statement_counts": dict(tag_stmt_counts.most_common()),
            "tag_occurrence_counts": dict(tag_occ_counts.most_common()),
        },
        "combination_verification": {
            "n_unique_full_reports": len(df_rep),
            "n_unique_clinical_tag_combinations": len(sorted_combos),
            "n_invariant_violations": len(invariant_violations),
            "invariant_violations": invariant_violations[:50],
            "truth_table_csv": "mimic_combination_truth_table.csv",
            "top_40_combinations": sorted_combos[:40],
        },
        "dataset_totals": meta_totals,
        "head_totals": head_totals,
    }
    json_path = os.path.join(out_dir, "mimic_parser_exhaustive_audit.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary_payload, jf, indent=2)

    return summary_payload
