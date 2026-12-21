"""Storage ports: checkpoint and JSON/SVG artifact persistence boundaries."""

from __future__ import annotations

from typing import Any, Dict, Protocol, runtime_checkable


@runtime_checkable
class CheckpointStore(Protocol):
    """Port for loading and persisting model checkpoints."""

    def load(self, path: str, device: Any) -> Any: ...

    def save(self, payload: Dict[str, Any], path: str) -> str: ...


@runtime_checkable
class ArtifactSink(Protocol):
    """Port for persisting structured JSON evaluation artifacts."""

    def write_json(self, payload: Dict[str, Any], path: str) -> str: ...
