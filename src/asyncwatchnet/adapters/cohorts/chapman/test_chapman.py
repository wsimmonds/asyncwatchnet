"""Tests for Chapman-Shaoxing cohort SNOMED labeling."""

from __future__ import annotations

from asyncwatchnet.adapters.cohorts.chapman import CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN


def test_chapman_sinus_bradycardia_snomed_removed() -> None:
    # 426177001 = Sinus Bradycardia; must NOT be treated as ST-T abnormality
    assert "426177001" not in CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN
    assert "429622005" in CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN
    assert "59931005" in CHAPMAN_STT_OR_ISCH_SNOMED_CLEAN
