"""Local filesystem storage adapters implementing CheckpointStore and ArtifactSink ports."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import torch

from ..core.models.clinical import load_clinical_checkpoint
from ..ports.storage import ArtifactSink, CheckpointStore


class LocalCheckpointStore(CheckpointStore):
    """Filesystem implementation of CheckpointStore with atomic `.part` writes."""

    def load(self, path: str, device: Any) -> Any:
        return load_clinical_checkpoint(path, device=device)

    def save(self, payload: Dict[str, Any], path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = f"{path}.part.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path


class LocalArtifactSink(ArtifactSink):
    """Filesystem implementation of ArtifactSink with atomic JSON writes."""

    def write_json(self, payload: Dict[str, Any], path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = f"{path}.part.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)
        return path
