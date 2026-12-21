"""Compute provider registry (strategy pattern: local, modal, gcp, future backends)."""

from __future__ import annotations

from typing import Dict, List, Type

from ...ports.compute import (
    JobSpec,
    ProviderConfigError,
    TrainingConfig,
    TrainingProvider,
    load_env_file,
    normalize_gpu_tier,
)
from .gcp_vertex import GCPMachineSpec, GCPProvider, resolve_gcp_machine_spec
from .local import LocalProvider
from .modal import (
    ModalProvider,
    run_clinical_eval_on_modal,
    run_clinical_train_on_modal,
    run_manuscript_supplement_on_modal,
    run_mimic_census_on_modal,
    run_mimic_ingest_on_modal,
    run_pack_lat3_on_modal,
    run_recalibrate_bestsqi_on_modal,
    run_window_benchmark_on_modal,
)

_REGISTRY: Dict[str, Type[TrainingProvider]] = {
    LocalProvider.name: LocalProvider,
    ModalProvider.name: ModalProvider,
    GCPProvider.name: GCPProvider,
}


def register_provider(provider_cls: Type[TrainingProvider]) -> None:
    """Register a custom TrainingProvider implementation by its unique `name`."""
    _REGISTRY[provider_cls.name] = provider_cls


def list_providers() -> List[str]:
    return sorted(_REGISTRY.keys())


def get_provider(name: str) -> TrainingProvider:
    key = name.strip().lower()
    if key not in _REGISTRY:
        avail = ", ".join(list_providers())
        raise ProviderConfigError(f"Unknown training provider '{name}'. Available providers: {avail}")
    return _REGISTRY[key]()


__all__ = [
    "GCPMachineSpec",
    "GCPProvider",
    "JobSpec",
    "LocalProvider",
    "ModalProvider",
    "ProviderConfigError",
    "TrainingConfig",
    "TrainingProvider",
    "get_provider",
    "list_providers",
    "load_env_file",
    "normalize_gpu_tier",
    "register_provider",
    "resolve_gcp_machine_spec",
    "run_clinical_eval_on_modal",
    "run_clinical_train_on_modal",
    "run_manuscript_supplement_on_modal",
    "run_mimic_census_on_modal",
    "run_mimic_ingest_on_modal",
    "run_pack_lat3_on_modal",
    "run_recalibrate_bestsqi_on_modal",
    "run_window_benchmark_on_modal",
]
