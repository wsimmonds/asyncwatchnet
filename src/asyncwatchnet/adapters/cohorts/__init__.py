"""Self-contained per-cohort adapters and CohortSource registry."""

from __future__ import annotations

from typing import Dict, List

from ...ports.cohort import CohortSource, LabeledCohort, SplitGuard
from .chapman import ChapmanCohortAdapter
from .georgia import GeorgiaCohortAdapter
from .mimic.cohort import MIMICCohortAdapter
from .ptbxl import PTBXLCohortAdapter
from .shared import (
    PatientSplitGuard,
    assert_strict_patient_disjointness,
    assign_patient_3way_subsplit,
    is_remote_fuse_path,
)

_COHORT_REGISTRY: Dict[str, CohortSource] = {
    PTBXLCohortAdapter.name: PTBXLCohortAdapter(),
    GeorgiaCohortAdapter.name: GeorgiaCohortAdapter(),
    ChapmanCohortAdapter.name: ChapmanCohortAdapter(),
    MIMICCohortAdapter.name: MIMICCohortAdapter(),
}


def register_cohort(adapter: CohortSource) -> None:
    """Register a CohortSource implementation by its unique `name`."""
    _COHORT_REGISTRY[adapter.name] = adapter


def list_cohorts() -> List[str]:
    return sorted(_COHORT_REGISTRY.keys())


def get_cohort(name: str) -> CohortSource:
    key = name.strip().lower()
    if key not in _COHORT_REGISTRY:
        avail = ", ".join(list_cohorts())
        raise KeyError(f"Unknown cohort '{name}'. Available cohorts: {avail}")
    return _COHORT_REGISTRY[key]


__all__ = [
    "ChapmanCohortAdapter",
    "CohortSource",
    "GeorgiaCohortAdapter",
    "LabeledCohort",
    "MIMICCohortAdapter",
    "PTBXLCohortAdapter",
    "PatientSplitGuard",
    "SplitGuard",
    "assert_strict_patient_disjointness",
    "assign_patient_3way_subsplit",
    "get_cohort",
    "is_remote_fuse_path",
    "list_cohorts",
    "register_cohort",
]
