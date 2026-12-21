"""Tests for PTB-XL 6-head clinical labelers and anatomical territory masks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from asyncwatchnet.adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels,
    build_ptbxl_6head_labels_clean,
    build_ptbxl_territory_masks,
)


def test_ptbxl_6head_labeler_splits_ber_from_pericarditis_and_preserves_rbbb_ste() -> None:
    ptb_df = pd.DataFrame(
        [
            {"scp_codes": "{'NORM': 100.0, 'EREP': 80.0}", "is_mi": 0, "is_acute": 0, "report": "Early repolarization"},
            {"scp_codes": "{'PERIC': 100.0, 'STE_': 80.0}", "is_mi": 0, "is_acute": 0, "report": "Acute myopericarditis"},
            {"scp_codes": "{'CRBBB': 100.0, 'STE_': 80.0}", "is_mi": 0, "is_acute": 0, "report": "RBBB with anterior STE"},
        ]
    )
    Y_p, _ = build_ptbxl_6head_labels(ptb_df)
    assert Y_p[0, 4] == 1.0 and Y_p[0, 5] == 0.0
    assert Y_p[1, 5] == 1.0 and Y_p[1, 4] == 0.0
    assert Y_p[2, 0] == 1.0 and Y_p[2, 3] == 1.0


def test_ptbxl_labeler_masks_ambiguous_unknown_stadium_fresh_stemi() -> None:
    df = pd.DataFrame(
        [
            # 0: Unknown stadium with fresh ST-elevation report -> MUST be masked out of H0=0 and H2=1!
            {
                "scp_codes": "{'IMI': 100.0, 'INJAS': 80.0}",
                "is_mi": 1,
                "is_acute": 0,
                "infarction_stadium1": "unknown",
                "report": "st-hebung iii, avf st-senkung i, avl possibly fresh",
            },
            # 1: Confirmed old scar -> stays H2=1, H0=0, M[:, 0]=1, M[:, 2]=1
            {
                "scp_codes": "{'IMI': 100.0}",
                "is_mi": 1,
                "is_acute": 0,
                "infarction_stadium1": "Stadium III",
                "report": "old inferior myocardial infarction",
            },
            # 2: Confirmed BER -> H4=1, H5=0, H0=0
            {
                "scp_codes": "{'NORM': 100.0, 'EREP': 80.0}",
                "is_mi": 0,
                "is_acute": 0,
                "infarction_stadium1": "",
                "report": "Early repolarization",
            },
            # 3: Confirmed Acute Pericarditis -> H5=1, H4=0, H0=0
            {
                "scp_codes": "{'PERIC': 100.0, 'STE_': 80.0}",
                "is_mi": 0,
                "is_acute": 0,
                "infarction_stadium1": "",
                "report": "Acute myopericarditis",
            },
        ]
    )
    Y, M = build_ptbxl_6head_labels_clean(df)
    assert M[0, 0] == 0.0 and Y[0, 2] == 0.0 and M[0, 2] == 0.0, "Ambiguous unknown-stadium fresh MI was wrongly treated as Old Scar!"
    assert Y[1, 2] == 1.0 and M[1, 2] == 1.0 and M[1, 0] == 1.0
    assert Y[2, 4] == 1.0 and Y[2, 5] == 0.0
    assert Y[3, 5] == 1.0 and Y[3, 4] == 0.0


def test_ptbxl_territory_parser() -> None:
    df_p = pd.DataFrame(
        {
            "scp_codes": [
                "{'ASMI': 100.0, 'STE_': 80.0}",
                "{'IPMI': 100.0}",
                "{'LMI': 100.0}",
                "{'NORM': 100.0}",
            ]
        }
    )
    ac_p = np.array([True, True, True, False])
    tm_p, counts = build_ptbxl_territory_masks(df_p, ac_p)
    assert int(tm_p["anterior_anteroseptal"].sum()) == 1
    assert int(tm_p["inferior"].sum()) == 1
    assert int(tm_p["posterior_any"].sum()) == 1
    assert int(tm_p["lateral_any"].sum()) == 1
    assert int(tm_p["non_anterior_lateral_or_posterior"].sum()) == 2
    assert counts["ASMI"] == 1
