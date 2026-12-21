"""Local compute provider (Apple Silicon MPS, local NVIDIA CUDA, or CPU)."""

from __future__ import annotations

import subprocess
import sys
from typing import List

from ...ports.compute import JobSpec, ProviderConfigError, TrainingConfig, TrainingProvider


class LocalProvider(TrainingProvider):
    name = "local"
    description = "Local host or container execution (auto-detects CUDA, Apple Silicon MPS, or CPU)"

    def validate(self, config: TrainingConfig) -> None:
        return None

    def run(self, config: TrainingConfig) -> List[str]:
        raise ProviderConfigError("Use `execute_job(JobSpec)` or CLI subcommands (`train`, `eval`, etc.).")

    def execute_job(self, job: JobSpec) -> int:
        cmd = [sys.executable, "-m", "asyncwatchnet.adapters.cli", job.command, "--provider", "local", *job.local_args]
        res = subprocess.run(cmd, check=False)  # noqa: S603
        return int(res.returncode)
