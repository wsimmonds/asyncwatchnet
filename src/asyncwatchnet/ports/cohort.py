"""Cohort port: typed contract implemented by every external ECG cohort adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Protocol, Set, Tuple, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class LabeledCohort:
    """Standardized cohort payload returned by a CohortSource adapter."""

    name: str
    waveforms: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    patient_ids: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CohortSource(Protocol):
    """Port for loading and labeling an external ECG cohort."""

    name: str

    def ensure_cached(self, cache_dir: str) -> Any: ...

    def build_labels(self, metadata_df: Any) -> Tuple[np.ndarray, np.ndarray]: ...


@runtime_checkable
class SplitGuard(Protocol):
    """Port for enforcing strict patient-level disjointness across cohort partitions."""

    def assign_subsplit(self, patient_id: int, namespace: str) -> str: ...

    def assert_disjoint(self, partitions: Dict[str, Set[Any]], dataset_name: str) -> None: ...
