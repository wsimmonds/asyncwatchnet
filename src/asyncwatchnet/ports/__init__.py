"""Hexagonal ports: typed interfaces separating the pure clinical core from external adapters."""

from .cohort import CohortSource, LabeledCohort, SplitGuard
from .compute import (
    JobSpec,
    ProviderConfigError,
    TrainingConfig,
    TrainingProvider,
    is_placeholder_secret,
    load_env_file,
    normalize_gpu_tier,
)
from .storage import ArtifactSink, CheckpointStore

__all__ = [
    "ArtifactSink",
    "CheckpointStore",
    "CohortSource",
    "JobSpec",
    "LabeledCohort",
    "ProviderConfigError",
    "SplitGuard",
    "TrainingConfig",
    "TrainingProvider",
    "is_placeholder_secret",
    "load_env_file",
    "normalize_gpu_tier",
]
