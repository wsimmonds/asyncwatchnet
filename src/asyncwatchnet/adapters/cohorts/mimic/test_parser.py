"""Tests for MIMIC-IV-ECG fail-closed report parser, census extraction, invariants, and 6-head/territory labelers."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from asyncwatchnet.adapters.cli import build_parser
from asyncwatchnet.adapters.cohorts.mimic.cohort import build_mimic_6head_labels, build_mimic_territory_masks
from asyncwatchnet.adapters.cohorts.mimic.ingest import write_metadata_table
from asyncwatchnet.adapters.cohorts.mimic.parser import (
    TAG_ACUTE_MI_BANNER,
    TAG_BER_DEFINITE,
    TAG_COND_IVCD,
    TAG_COND_PACED_ATRIAL_ONLY,
    TAG_COND_PACED_VENT,
    TAG_COND_RBBB,
    TAG_PERICARDITIS,
    TAG_Q_LEAD_REVERSAL,
    TAG_Q_PEDIATRIC,
    TAG_Q_UNSUITABLE,
    TAG_Q_WATCH_LEAD_BAD,
    UnknownMimicStatementError,
    build_mimic_6head_labels_deterministic,
    canonicalize_atomic_statement,
    classify_atomic_statement,
    extract_mimic_report_census,
    parse_single_mimic_report,
    split_report_statements,
    verify_combination_invariants,
)


def test_split_and_canonicalize_preserves_banners_and_punctuation() -> None:
    rep = "  *** CONSIDER ACUTE ST ELEVATION MI *** | Sinus   rhythm | ST elevation suggests acute pericarditis |  "
    parts = split_report_statements(rep)
    assert parts == [
        "*** CONSIDER ACUTE ST ELEVATION MI ***",
        "Sinus rhythm",
        "ST elevation suggests acute pericarditis",
    ]
    assert canonicalize_atomic_statement(parts[0]) == "*** consider acute st elevation mi ***"


def test_extract_mimic_report_census_lossless_and_phi_free(tmp_path) -> None:
    packed = tmp_path / "packed"
    out = tmp_path / "out"
    packed.mkdir()

    meta = pd.DataFrame(
        [
            {
                "subject_id": 101,
                "study_id": 1,
                "fold": 0,
                "split": "train",
                "decode_ok": True,
                "is_full_10s": True,
                "report_text": "Sinus rhythm | Normal ECG",
            },
            {
                "subject_id": 102,
                "study_id": 2,
                "fold": 1,
                "split": "train",
                "decode_ok": True,
                "is_full_10s": True,
                "report_text": "Sinus rhythm | Normal ECG",
            },
            {
                "subject_id": 103,
                "study_id": 3,
                "fold": 8,
                "split": "cal",
                "decode_ok": True,
                "is_full_10s": True,
                "report_text": "Sinus rhythm | ST elevation suggests acute pericarditis",
            },
            {
                "subject_id": 104,
                "study_id": 4,
                "fold": 9,
                "split": "test",
                "decode_ok": True,
                "is_full_10s": True,
                "report_text": "Sinus tachycardia | Probable posterior infarct, acute | Lateral infarct, old",
            },
            {
                "subject_id": 105,
                "study_id": 5,
                "fold": 9,
                "split": "test",
                "decode_ok": True,
                "is_full_10s": True,
                "report_text": "",
            },
            # Invalid record must be excluded from valid census
            {
                "subject_id": 106,
                "study_id": 6,
                "fold": 0,
                "split": "train",
                "decode_ok": False,
                "is_full_10s": True,
                "report_text": "INVALID RECORD SHOULD NOT APPEAR",
            },
        ]
    )
    write_metadata_table(meta, str(packed / "metadata.parquet"))

    res = extract_mimic_report_census(str(packed), str(out))
    s = res["summary"]
    assert s["n_records_total"] == 6
    assert s["n_records_valid_10s"] == 5
    assert s["n_train"] == 2 and s["n_cal"] == 1 and s["n_test"] == 2
    assert s["n_empty_reports"] == 1
    assert s["n_unique_full_reports"] == 4

    with open(out / "mimic_atomic_statements.json", "r", encoding="utf-8") as fh:
        full_json = json.load(fh)
    by_canon = {row["canonical"]: row for row in full_json["atomic_statements"]}
    assert "invalid record should not appear" not in by_canon
    assert by_canon["sinus rhythm"]["n_total"] == 3
    assert by_canon["sinus rhythm"]["n_train"] == 2
    assert by_canon["sinus rhythm"]["n_cal"] == 1
    assert by_canon["probable posterior infarct, acute"]["n_test"] == 1

    pq = pd.read_csv(out / "mimic_unique_reports.tsv.gz", sep="\t", keep_default_na=False)
    # Strictly PHI-free schema: zero subject_id / study_id / ecg_time
    assert list(pq.columns) == ["report_text", "n_total", "n_train", "n_cal", "n_test"]
    assert int(pq["n_total"].sum()) == 5
    assert int(pq["n_train"].sum()) == 2
    assert int(pq["n_cal"].sum()) == 1
    assert int(pq["n_test"].sum()) == 2


def test_cli_parses_ingest_census_flags() -> None:
    args = build_parser().parse_args(["ingest", "--dataset", "mimic", "--census", "--provider", "modal", "--out-dir", "artifacts"])
    assert args.command == "ingest"
    assert args.dataset == "mimic"
    assert args.census is True
    assert args.provider == "modal"
    assert args.out_dir == "artifacts"


def test_strict_mode_rejects_unseen_gibberish_statement() -> None:
    with pytest.raises(UnknownMimicStatementError):
        classify_atomic_statement("Completely invented unseen cardiac zebra syndrome xyz123", strict=True)


def test_postfix_acute_posterior_infarct_maps_to_head0_and_isolates_acute_territory() -> None:
    report = "Sinus tachycardia | RBBB and LAFB | Probable posterior infarct, acute | Lateral infarct, old"

    parsed = parse_single_mimic_report(report, strict=True)

    assert parsed["y6"][:4] == (1.0, 1.0, 1.0, 1.0)
    assert parsed["is_definite_acute_mi"] is True
    assert "posterior" in parsed["acute_territories"]
    assert "lateral" not in parsed["acute_territories"]


def test_st_elevation_acute_pericarditis_routes_to_head5_not_acute_mi() -> None:
    parsed = parse_single_mimic_report("Sinus rhythm | ST elevation suggests acute pericarditis", strict=True)

    assert TAG_PERICARDITIS in parsed["tags"]
    assert parsed["y6"] == (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert parsed["m6"] == (1.0, 1.0, 1.0, 1.0, 0.0, 1.0)
    assert parsed["is_definite_acute_mi"] is False


def test_acute_ste_banner_with_prwp_normal_variant_does_not_trigger_ber() -> None:
    report = (
        "*** CONSIDER ACUTE ST ELEVATION MI *** | Sinus rhythm. | "
        "Poor R wave progression - probable normal variant | "
        "Inferior ST elevation, CONSIDER ACUTE INFARCT | Abnormal ECG"
    )

    parsed = parse_single_mimic_report(report, strict=True)

    assert TAG_ACUTE_MI_BANNER in parsed["tags"]
    assert TAG_BER_DEFINITE not in parsed["tags"]
    assert parsed["y6"][0] == 1.0 and parsed["y6"][1] == 1.0 and parsed["y6"][4] == 0.0
    assert parsed["m6"][0] == 1.0 and parsed["is_definite_acute_mi"] is True
    assert "inferior" in parsed["acute_territories"]


@pytest.mark.parametrize(
    "report",
    [
        "Sinus rhythm | Borderline ST elevation, anterior leads",
        "Sinus rhythm | Septal ST elevation - cannot rule out myocardial injury | Borderline ECG",
        "Sinus bradycardia | Lateral ST elevation - repeat if myocardial injury is suspected | Borderline ECG",
        "Sinus rhythm | *** ANTEROSEPTAL INFARCT - POSSIBLY ACUTE *** | Abnormal ECG",
    ],
)
def test_equivocal_or_borderline_ste_is_confidence_masked(report: str) -> None:
    parsed = parse_single_mimic_report(report, strict=True)

    assert parsed["y6"][0] == 0.0 and parsed["m6"][0] == 0.0
    assert parsed["is_control"] is False and parsed["is_pure_normal"] is False


def test_cooccurring_ber_and_ischemia_is_masked_not_hard_negative() -> None:
    report = (
        "Sinus rhythm | Anteroseptal ST elevation - possible early repolarization | "
        "Inferior/lateral ST-T changes may be due to myocardial ischemia | Abnormal ECG"
    )

    parsed = parse_single_mimic_report(report, strict=True)

    assert parsed["m6"][1] == 0.0 and parsed["m6"][4] == 0.0 and parsed["is_control"] is False


@pytest.mark.parametrize(
    "report",
    [
        "Sinus rhythm | Inferior infarct - age undetermined | Abnormal ECG",
        "Sinus rhythm | Anteroseptal infarct, age indeterminate",
    ],
)
def test_age_undetermined_and_indeterminate_infarcts_map_to_prior_scar(report: str) -> None:
    parsed = parse_single_mimic_report(report, strict=True)

    assert parsed["y6"][2] == 1.0 and parsed["m6"][2] == 1.0


@pytest.mark.parametrize(
    ("report", "expected_head3", "expected_tag"),
    [
        ("Ventricular pacing | Pacemaker rhythm - no further analysis | Abnormal ECG", 1.0, TAG_COND_PACED_VENT),
        ("Atrial pacing | Abnormal ECG", 0.0, TAG_COND_PACED_ATRIAL_ONLY),
        ("Wandering atrial pacemaker", 0.0, None),
        ("Sinus rhythm | IV conduction defect | Abnormal ECG", 1.0, TAG_COND_IVCD),
    ],
)
def test_pacing_and_conduction_precision_distinguishes_ventricular_from_atrial(
    report: str, expected_head3: float, expected_tag: str | None
) -> None:
    parsed = parse_single_mimic_report(report, strict=True)

    assert parsed["y6"][3] == expected_head3
    if expected_tag is not None:
        assert expected_tag in parsed["tags"]


def test_concurrent_ste_and_rbbb_activates_both_head0_and_head3() -> None:
    parsed = parse_single_mimic_report("Sinus rhythm | Right bundle branch block | Anterior ST elevation", strict=True)

    assert parsed["y6"][0] == 1.0 and parsed["y6"][3] == 1.0 and TAG_COND_RBBB in parsed["tags"]


def test_quality_exclusion_hygiene_and_vendor_b_pair_continuations() -> None:
    # Unusable / reversed / faulty watch-lead / pediatric MUST be excluded (all masks = 0)
    for bad_rep, expected_tag in (
        ("--- Recording unsuitable for analysis - please repeat --- | Analysis error", TAG_Q_UNSUITABLE),
        ("--- Suspect arm lead reversal - only aVF, V1-V6 analyzed --- | Sinus rhythm", TAG_Q_LEAD_REVERSAL),
        ("Sinus rhythm | Lead(s) unsuitable for analysis: V2 | Normal ECG based on available leads", TAG_Q_WATCH_LEAD_BAD),
        ("Sinus rhythm | Possible faulty V4 - omitted from analysis | Normal ECG", TAG_Q_WATCH_LEAD_BAD),
        ("--- Pediatric criteria used --- | Sinus bradycardia | Abnormal ECG", TAG_Q_PEDIATRIC),
    ):
        p = parse_single_mimic_report(bad_rep, strict=True)
        assert p["quality_exclude"] is True and expected_tag in p["tags"]
        assert p["m6"] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert p["is_control"] is False and p["is_definite_acute_mi"] is False

    # Non-watch lead unsuitable (e.g. V6 only) stays USABLE because I, III, V2, V4 are untouched
    p_v6 = parse_single_mimic_report("Sinus rhythm | Lead(s) unsuitable for analysis: V6 | Normal ECG based on available leads", strict=True)
    assert p_v6["quality_exclude"] is False

    # Vendor B two-line continuations
    vb_peric = parse_single_mimic_report("SINUS RHYTHM | Extensive ST elevation | CONSIDER PERICARDITIS | Summary: BORDERLINE ECG", strict=True)
    assert vb_peric["y6"] == (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    vb_rep = parse_single_mimic_report("SINUS RHYTHM | Inferior ST elevation | REPEAT IF MYOCARDIAL INJURY IS SUSPECTED", strict=True)
    assert vb_rep["y6"][0] == 0.0 and vb_rep["m6"][0] == 0.0

    vb_lat = parse_single_mimic_report("Sinus rhythm | Inferior infarct, acute | Lateral leads are also involved", strict=True)
    assert vb_lat["y6"][0] == 1.0 and "inferior" in vb_lat["acute_territories"] and "lateral" in vb_lat["acute_territories"]


def test_batch_deterministic_builder_and_cli() -> None:
    df = pd.DataFrame(
        {
            "report_text": [
                "Sinus rhythm | Normal ECG",
                "Sinus rhythm | Posterior infarct, acute",
                "Sinus rhythm | ST elevation suggests acute pericarditis",
                "Sinus rhythm | ST elev, probable normal early repol pattern",
                "--- Recording unsuitable for analysis - please repeat ---",
            ]
        }
    )
    Y, M, aux = build_mimic_6head_labels_deterministic(df, strict=True)
    assert Y.shape == (5, 6) and M.shape == (5, 6)
    assert bool(aux["is_pure_normal"][0]) is True
    assert bool(aux["is_definite_acute_mi"][1]) is True and bool(aux["terr_posterior"][1]) is True
    assert Y[2, 5] == 1.0 and Y[2, 0] == 0.0
    assert Y[3, 4] == 1.0 and Y[3, 0] == 0.0
    assert bool(aux["quality_exclude"][4]) is True and float(M[4].sum()) == 0.0

    args = build_parser().parse_args(["train", "--provider", "modal"])
    assert args.command == "train"
    assert args.min_epochs == 14 and args.max_epochs == 28


def test_mimic_parser_combination_invariants_hold_across_clinical_strata() -> None:
    """Given representative clinical reports (and full 800k census when present), strict parsing must satisfy all invariants."""
    representative_reports = [
        "Sinus rhythm | Normal ECG",
        "Sinus tachycardia | Anterior ST elevation, consider acute injury",
        "Sinus rhythm | ST elevation suggests acute pericarditis",
        "Sinus bradycardia | Early repolarization | ST elevation, normal variant",
        "Sinus rhythm | Right bundle branch block | Anterior ST elevation",
        "Sinus rhythm | Left bundle branch block | ST elevation",
        "Sinus rhythm | Inferior infarct, old",
        "Ventricular pacing | Pacemaker rhythm - no further analysis",
        "--- Recording unsuitable for analysis - please repeat ---",
    ]

    for report in representative_reports:
        parsed = parse_single_mimic_report(report, strict=True)
        assert verify_combination_invariants(parsed["audit_tags"], parsed) == []

    # When optional local 800k census outputs exist from `make ingest-census`, verify 100% coverage too.
    art_dir = pathlib.Path(__file__).resolve().parents[5] / "artifacts"
    atomic_path = art_dir / "mimic_atomic_statements.json"
    audit_path = art_dir / "mimic_parser_exhaustive_audit.json"
    if atomic_path.exists() and audit_path.exists():
        with open(atomic_path, "r", encoding="utf-8") as fh:
            stmts = json.load(fh)["atomic_statements"]
        assert len(stmts) >= 3700
        for row in stmts:
            tags = classify_atomic_statement(row["canonical"], strict=True)
            assert len(tags) >= 1
        with open(audit_path, "r", encoding="utf-8") as fh:
            audit = json.load(fh)
        assert audit["atomic_coverage"]["n_unknown"] == 0
        assert audit["atomic_coverage"]["coverage_pct"] == 100.0
        assert audit["combination_verification"]["n_invariant_violations"] == 0
        for combo in audit["combination_verification"]["top_40_combinations"]:
            parsed = parse_single_mimic_report(combo["example_report"], strict=True)
            assert verify_combination_invariants(parsed["audit_tags"], parsed) == []


def test_mimic_6head_labeler_splits_ber_from_pericarditis_and_preserves_rbbb_ste() -> None:
    mimic_df = pd.DataFrame(
        [
            # 0: Pure Benign Early Repol -> Head 4 = 1, Head 5 = 0, Head 0 = 0
            {
                "report_text": "Sinus bradycardia | Early repolarization | ST elevation, normal variant",
                "flag_acute_mi_stemi": False,
                "flag_st_elevation": True,
                "flag_mimic_bbb_lvh_paced": False,
                "flag_old_prior_infarct": False,
                "flag_early_repol_pericarditis": True,
            },
            # 1: Acute Pericarditis -> Head 5 = 1, Head 4 = 0, Head 0 = 0
            {
                "report_text": "Sinus tachycardia | Diffuse ST elevation consistent with acute pericarditis",
                "flag_acute_mi_stemi": False,
                "flag_st_elevation": True,
                "flag_mimic_bbb_lvh_paced": False,
                "flag_old_prior_infarct": False,
                "flag_early_repol_pericarditis": True,
            },
            # 2: Concurrent STEMI/STE + RBBB -> Head 0 = 1 AND Head 3 = 1 (never masked out by RBBB!)
            {
                "report_text": "Sinus rhythm | Right bundle branch block | Anterior ST elevation",
                "flag_acute_mi_stemi": False,
                "flag_st_elevation": True,
                "flag_mimic_bbb_lvh_paced": True,
                "flag_old_prior_infarct": False,
                "flag_early_repol_pericarditis": False,
            },
            # 3: Secondary STE with LBBB (no acute banner) -> Head 0 = 0, masked M[:, 0] = 0
            {
                "report_text": "Sinus rhythm | Left bundle branch block | ST elevation",
                "flag_acute_mi_stemi": False,
                "flag_st_elevation": True,
                "flag_mimic_bbb_lvh_paced": True,
                "flag_old_prior_infarct": False,
                "flag_early_repol_pericarditis": False,
            },
        ]
    )
    Y_m, M_m = build_mimic_6head_labels(mimic_df)
    assert Y_m.shape == (4, 6)
    assert Y_m[0, 4] == 1.0 and Y_m[0, 5] == 0.0 and Y_m[0, 0] == 0.0
    assert Y_m[1, 5] == 1.0 and Y_m[1, 4] == 0.0 and Y_m[1, 0] == 0.0
    assert Y_m[2, 0] == 1.0 and Y_m[2, 3] == 1.0, "STE + RBBB was wrongly masked out of Head 0!"
    assert Y_m[3, 0] == 0.0 and M_m[3, 0] == 0.0


def test_mimic_territory_parser() -> None:
    rep_m = pd.Series(
        [
            "ACUTE ANTEROSEPTAL MI | ST ELEVATION",
            "ACUTE INFEROPOSTERIOR INJURY",
            "ACUTE HIGH LATERAL STEMI",
            "ACUTE MI",
            "NORMAL ECG",
        ]
    )
    ac_m = np.array([True, True, True, True, False])
    tm_m = build_mimic_territory_masks(rep_m, ac_m)
    assert int(tm_m["anterior_septal"].sum()) == 1
    assert int(tm_m["inferior"].sum()) == 1
    assert int(tm_m["posterior_any"].sum()) == 1
    assert int(tm_m["isolated_lateral"].sum()) == 1
    assert int(tm_m["unspecified_territory"].sum()) == 1
