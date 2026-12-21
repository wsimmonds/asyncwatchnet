"""Abstract compute provider contract, provider-agnostic JobSpec, GPU normalization, and zero-dependency .env loader."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class ProviderConfigError(RuntimeError):
    """Raised when a compute provider is missing required credentials, environment config, or optional SDKs/CLIs."""


@dataclass
class TrainingConfig:
    """Provider-agnostic v1 training request passed from CLI to any TrainingProvider implementation."""

    target: str = "all"
    cache_dir: str = ".cache"
    out_dir: str = "weights.retrained"
    device: str = "auto"
    resume: bool = True
    gpu: Optional[str] = None
    env_file: str = ".env"
    parallel: bool = False
    spot: bool = False


@dataclass
class JobSpec:
    """Provider-agnostic compute job executable identically on Local, Modal, or GCP Vertex AI.

    Remote providers execute `asyncwatchnet <command> --provider local <local_args>` inside a container with
    persistent cloud storage mapped for `cache`, `weights`, and `artifacts`, then download outputs back locally.
    """

    command: str
    local_args: List[str] = field(default_factory=list)
    gpu: Optional[str] = None
    cpu: float = 8.0
    memory_gb: int = 32
    timeout_s: int = 14400
    env_file: str = ".env"
    device: str = "auto"
    spot: bool = False
    # Mapping of local filesystem path (file or directory) -> relative path inside remote workspace (e.g. "weights")
    upload_paths: Dict[str, str] = field(default_factory=dict)
    # List of (remote_storage_rel_path, local_dest_path) pairs to download after successful execution
    download_paths: List[Tuple[str, str]] = field(default_factory=list)
    # Optional friendly name for cloud job dashboards
    display_name: Optional[str] = None


_GPU_ALIASES: Dict[str, Optional[str]] = {
    "": None,
    "none": None,
    "cpu": None,
    "t4": "T4",
    "nvidia-tesla-t4": "T4",
    "l4": "L4",
    "nvidia-l4": "L4",
    "a10g": "A10G",
    "a100": "A100",
    "a100-40gb": "A100",
    "a100_40gb": "A100",
    "a100-80gb": "A100-80GB",
    "a100_80gb": "A100-80GB",
    "h100": "H100",
    "h100-80gb": "H100",
    "h200": "H200",
    "b200": "B200",
}


def normalize_gpu_tier(gpu: Optional[str]) -> Optional[str]:
    """Normalize user-supplied GPU tier strings (`l4`, `a100-80gb`, `cpu`, etc.) to canonical tokens."""
    if gpu is None:
        return None
    raw = str(gpu).strip()
    low = raw.lower()
    if low in _GPU_ALIASES:
        return _GPU_ALIASES[low]
    return raw.upper()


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
        or "your-" in s
        or "example" in s
        or "changeme" in s
        or s in ("ak-...", "as-...", "todo", "xxx", "my-gcp-project", "my-asyncwatchnet-bucket")
    )


class TrainingProvider(ABC):
    """Strategy interface for local or remote compute backends (Local, Modal, GCP Vertex AI, etc.)."""

    name: str
    description: str

    @abstractmethod
    def validate(self, config: TrainingConfig) -> None:
        """Verify credentials, configuration, and optional SDKs/CLIs before launching compute."""

    @abstractmethod
    def run(self, config: TrainingConfig) -> List[str]:
        """Execute v1 training and return local filesystem paths to all produced checkpoints."""

    def execute_job(self, job: JobSpec) -> int:
        """Execute any generic AsyncWatchNet CLI command (`train`, `eval`, `ingest`, etc.) on this provider."""
        raise NotImplementedError(f"Provider '{self.name}' does not implement generic JobSpec execution.")
