"""Abstract training provider contract, configuration model, and zero-dependency .env loader."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class ProviderConfigError(RuntimeError):
    """Raised when a training provider is missing required credentials, environment config, or optional SDKs."""


@dataclass
class TrainingConfig:
    """Provider-agnostic training request passed from CLI to any TrainingProvider implementation."""

    target: str = "all"
    cache_dir: str = ".cache"
    out_dir: str = "weights.retrained"
    device: str = "auto"
    resume: bool = True
    gpu: Optional[str] = None
    env_file: str = ".env"
    parallel: bool = False


def load_env_file(env_file: str, override: bool = False) -> Tuple[bool, Dict[str, str]]:
    """Parse a KEY=VALUE .env file into os.environ (preserving already-exported shell vars by default)."""
    if not env_file or not os.path.exists(env_file):
        return False, {}

    parsed: Dict[str, str] = {}
    with open(env_file, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            else:
                # Strip inline comments on unquoted values
                if " #" in val:
                    val = val.split(" #", 1)[0].strip()
            parsed[key] = val
            if override or key not in os.environ or not os.environ[key].strip():
                os.environ[key] = val
    return True, parsed


def is_placeholder_secret(val: Optional[str]) -> bool:
    if not val:
        return True
    s = val.strip().lower()
    return (
        not s
        or "replace" in s
        or "your_" in s
        or "example" in s
        or "changeme" in s
        or s in ("ak-...", "as-...", "todo", "xxx")
    )


class TrainingProvider(ABC):
    """Strategy interface for local or remote compute backends (Local, Modal, future Colab API, etc.)."""

    name: str
    description: str

    @abstractmethod
    def validate(self, config: TrainingConfig) -> None:
        """Verify credentials, configuration, and optional SDKs before launching compute."""

    @abstractmethod
    def run(self, config: TrainingConfig) -> List[str]:
        """Execute training and return local filesystem paths to all produced checkpoints."""
