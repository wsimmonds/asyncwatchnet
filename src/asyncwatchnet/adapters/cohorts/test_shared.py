"""Tests for shared cohort patient-splitting and zero-leakage guards."""

from __future__ import annotations

import pytest

from asyncwatchnet.adapters.cohorts.shared import (
    assert_strict_patient_disjointness,
    assign_patient_3way_subsplit,
)


def test_patient_disjointness_and_deterministic_3way_subsplit() -> None:
    """Patient subsplitting must be deterministic and strict disjointness must fail closed on any overlap."""
    s1 = [assign_patient_3way_subsplit(pid, "ptbxl_f9") for pid in range(100)]
    s2 = [assign_patient_3way_subsplit(pid, "ptbxl_f9") for pid in range(100)]
    assert s1 == s2
    assert set(s1) == {"dev_select", "conformal_cal", "dev_eval"}

    assert_strict_patient_disjointness(
        {"train": {1, 2, 3}, "dev_select": {4, 5}, "conformal_cal": {6}, "test_vault": {7, 8}},
        "synthetic_cohort",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        assert_strict_patient_disjointness(
            {"train": {1, 2, 3}, "test_vault": {3, 4}},
            "leaky_cohort",
        )
