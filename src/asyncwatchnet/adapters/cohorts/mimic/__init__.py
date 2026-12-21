"""MIMIC-IV-ECG 800k cohort adapter: streaming WFDB ingest, fail-closed report parser, and clinical labeler."""

from .cohort import (
    build_mimic_6head_labels,
    build_mimic_6head_labels_deterministic,
    build_mimic_territory_masks,
    extract_mimic_ber_and_pericarditis_flags,
)
from .ingest import (
    MIMIC_ZIP_PREFIX,
    assign_subject_fold,
    decode_mimic_wfdb_5lead_250hz,
    ensure_mimic_iv_ecg_zip,
    extract_sequential_cr2_pair,
    ingest_mimic_iv_ecg_800k,
    load_mimic_fold,
    load_mimic_fold_lat3,
    pack_mimic_lat3_sidecars,
    print_mimic_ingest_summary,
    read_metadata_table,
    write_metadata_table,
)
from .parser import (
    UnknownMimicStatementError,
    canonicalize_atomic_statement,
    classify_atomic_statement,
    extract_mimic_report_census,
    parse_single_mimic_report,
    split_report_statements,
    verify_combination_invariants,
)

__all__ = [
    "MIMIC_ZIP_PREFIX",
    "UnknownMimicStatementError",
    "assign_subject_fold",
    "build_mimic_6head_labels",
    "build_mimic_6head_labels_deterministic",
    "build_mimic_territory_masks",
    "canonicalize_atomic_statement",
    "classify_atomic_statement",
    "decode_mimic_wfdb_5lead_250hz",
    "ensure_mimic_iv_ecg_zip",
    "extract_mimic_ber_and_pericarditis_flags",
    "extract_mimic_report_census",
    "extract_sequential_cr2_pair",
    "ingest_mimic_iv_ecg_800k",
    "load_mimic_fold",
    "load_mimic_fold_lat3",
    "pack_mimic_lat3_sidecars",
    "parse_single_mimic_report",
    "print_mimic_ingest_summary",
    "read_metadata_table",
    "split_report_statements",
    "verify_combination_invariants",
    "write_metadata_table",
]
