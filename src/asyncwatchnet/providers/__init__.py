"""Training compute provider registry (strategy pattern: local, modal, future colab API, etc.)."""

from __future__ import annotations

from typing import Dict, List, Type

from .base import ProviderConfigError, TrainingConfig, TrainingProvider, load_env_file
from .local import LocalProvider
from .modal_provider import ModalProvider

_REGISTRY: Dict[str, Type[TrainingProvider]] = {
    LocalProvider.name: LocalProvider,
    ModalProvider.name: ModalProvider,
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
    "ProviderConfigError",
    "TrainingConfig",
    "TrainingProvider",
    "LocalProvider",
    "ModalProvider",
    "load_env_file",
    "register_provider",
    "list_providers",
    "get_provider",
]
