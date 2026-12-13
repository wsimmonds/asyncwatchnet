"""Local compute provider (Apple Silicon MPS, local NVIDIA CUDA, or CPU)."""

from __future__ import annotations

from typing import List

from ..evaluate import resolve_device
from ..train import train_models
from .base import TrainingConfig, TrainingProvider


class LocalProvider(TrainingProvider):
    name = "local"
    description = "Local host or container execution (auto-detects CUDA, Apple Silicon MPS, or CPU)"

    def validate(self, config: TrainingConfig) -> None:
        return None

    def run(self, config: TrainingConfig) -> List[str]:
        dev = resolve_device(config.device)
        print(
            f"[asyncwatchnet] provider='local' | target='{config.target}' | "
            f"device='{dev}' -> {config.out_dir} (resume={config.resume})",
            flush=True,
        )
        return train_models(
            target=config.target,
            cache_dir=config.cache_dir,
            out_dir=config.out_dir,
            device=dev,
            resume=config.resume,
        )
