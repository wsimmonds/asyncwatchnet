"""Self-registering CLI Command base class, shared argument builders, and remote JobSpec builder."""

from __future__ import annotations

import argparse
import os
from abc import ABC, abstractmethod
from enum import Enum
from typing import ClassVar

from ..providers import JobSpec, ProviderConfigError, list_providers, load_env_file

DEFAULT_CHECKPOINT = "weights.v43/asyncwatchnet_v4_3_clinical.pt"


class CommandStage(str, Enum):
    """Lifecycle phase for grouping CLI commands and generated documentation."""

    INGESTION = "ingestion"
    TRAINING = "training"
    CALIBRATION = "calibration"
    EVALUATION = "evaluation"
    BENCHMARKS = "benchmarks"


class CommandTier(str, Enum):
    """User-facing complexity tier for commands."""

    BASIC = "basic"
    ADVANCED = "advanced"


class Command(ABC):
    """Self-registering CLI command. Subclasses register automatically on definition."""

    _registry: ClassVar[dict[str, type[Command]]] = {}

    name: ClassVar[str]
    help: ClassVar[str]
    stage: ClassVar[CommandStage]
    tier: ClassVar[CommandTier] = CommandTier.ADVANCED
    make_target: ClassVar[str] = ""
    default_gpu: ClassVar[str | None] = None
    memory_gb: ClassVar[int] = 32
    timeout_s: ClassVar[int] = 7200
    expected_outputs: ClassVar[tuple[tuple[str, str], ...]] = ()
    uses_generic_modal: ClassVar[bool] = False

    def __init_subclass__(cls, *, abstract: bool = False, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if abstract:
            return
        cmd_name = getattr(cls, "name", "")
        if not cmd_name:
            raise TypeError(f"{cls.__name__} must define a non-empty class attribute `name`")
        if not isinstance(getattr(cls, "stage", None), CommandStage):
            raise TypeError(f"{cls.__name__} must define a `CommandStage` class attribute `stage`")
        if not getattr(cls, "make_target", ""):
            cls.make_target = cmd_name
        if cmd_name in Command._registry and Command._registry[cmd_name] is not cls:
            raise ValueError(f"Duplicate CLI command name {cmd_name!r} registered by {cls.__name__}")
        Command._registry[cmd_name] = cls

    @classmethod
    def registered(cls) -> dict[str, type[Command]]:
        return dict(cls._registry)

    @classmethod
    @abstractmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        """Attach subcommand-specific arguments to `parser`."""

    @abstractmethod
    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        """Execute this command locally or via a dedicated Modal runner."""


def add_runtime_args(
    parser: argparse.ArgumentParser,
    *,
    default_provider: str = "modal",
    include_packed_dir: bool = True,
    include_gpu: bool = True,
    gpu_hint: str = "L4",
) -> None:
    """Attach shared provider, I/O, and optional GPU/device arguments."""
    parser.add_argument(
        "--provider",
        choices=tuple(list_providers()),
        default=None,
        help="Compute provider: local, modal, or gcp (defaults to PROVIDER in .env/env, else command default).",
    )
    parser.set_defaults(_default_provider=default_provider)
    parser.add_argument("--cache-dir", default=".cache", help="Local dataset cache directory.")
    if include_packed_dir:
        parser.add_argument(
            "--packed-dir",
            default=None,
            help="Optional override directory for packed MIMIC-IV-ECG folds.",
        )
    parser.add_argument("--out-dir", default="artifacts", help="Local output directory for JSON/SVG reports.")
    parser.add_argument("--env-file", default=".env", help="Path to .env file for cloud credentials.")
    parser.add_argument(
        "--spot",
        action="store_true",
        help="Request Spot / preemptible cloud VMs where supported (e.g. GCP Vertex AI).",
    )
    if include_gpu:
        parser.add_argument("--device", default="auto", help="Local compute device: auto, cpu, cuda, or mps.")
        parser.add_argument(
            "--gpu",
            default=None,
            help=f"Remote GPU tier when --provider modal/gcp (default: {gpu_hint}).",
        )


def add_checkpoint_arg(
    parser: argparse.ArgumentParser,
    *,
    default: str = DEFAULT_CHECKPOINT,
    help_text: str = "Frozen clinical checkpoint path.",
) -> None:
    parser.add_argument("--checkpoint", default=default, help=help_text)


def _strip_provider_flags_for_worker(raw_sub_args: list[str]) -> list[str]:
    """Strip host-only orchestration flags before forwarding CLI args to a remote `--provider local` worker."""
    skip_with_val = {"--provider", "--gpu", "--env-file"}
    skip_bare = {"--spot"}
    out: list[str] = []
    i = 0
    while i < len(raw_sub_args):
        tok = raw_sub_args[i]
        if tok in skip_with_val:
            i += 2
            continue
        if tok in skip_bare or any(tok.startswith(f"{flag}=") for flag in skip_with_val):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def resolve_provider(args: argparse.Namespace) -> str:
    """Resolve compute provider: explicit `--provider` > shell `PROVIDER` > `.env` `PROVIDER` > command default."""
    explicit = getattr(args, "provider", None)
    if explicit:
        return str(explicit).strip().lower()

    env_file = str(getattr(args, "env_file", ".env"))
    _, parsed = load_env_file(env_file, override=False)
    env_val = os.environ.get("PROVIDER") or parsed.get("PROVIDER")
    if env_val and env_val.strip():
        resolved = env_val.strip().lower()
        avail = list_providers()
        if resolved not in avail:
            raise ProviderConfigError(
                f"Unknown PROVIDER={env_val!r} in environment or '{env_file}'. Available providers: {', '.join(avail)}"
            )
        return resolved

    return str(getattr(args, "_default_provider", "local"))


def build_job_spec(command_cls: type[Command], args: argparse.Namespace, raw_argv: list[str]) -> JobSpec:
    """Build a provider-agnostic `JobSpec` from parsed CLI args for remote execution."""
    cmd = command_cls.name
    worker_args = _strip_provider_flags_for_worker(raw_argv[1:])

    for attr, flag in (("cache_dir", "--cache-dir"), ("out_dir", "--out-dir"), ("out_weights_dir", "--out-weights-dir")):
        if hasattr(args, attr) and flag not in worker_args:
            worker_args.extend([flag, str(getattr(args, attr))])

    upload_paths: dict[str, str] = {}
    for attr_name, val in vars(args).items():
        if (attr_name == "checkpoint" or attr_name.endswith("_ckpt")) and isinstance(val, str) and val and os.path.isfile(val):
            rel_dir = os.path.basename(os.path.dirname(os.path.normpath(val))).replace(".", "_") or "weights_ckpts"
            upload_paths[val] = f"{rel_dir}/{os.path.basename(val)}"

    out_dir = str(getattr(args, "out_dir", "artifacts"))
    out_w_dir = str(getattr(args, "out_weights_dir", "weights.v43"))
    out_w_dir_vol = os.path.basename(os.path.normpath(out_w_dir)).replace(".", "_") or "weights_v43"
    download_paths = [
        (
            r_rel.format(out_dir=out_dir, out_weights_dir=out_w_dir, out_weights_dir_vol=out_w_dir_vol),
            l_tmpl.format(out_dir=out_dir, out_weights_dir=out_w_dir, out_weights_dir_vol=out_w_dir_vol),
        )
        for r_rel, l_tmpl in command_cls.expected_outputs
    ]

    chosen_gpu = getattr(args, "gpu", None)
    return JobSpec(
        command=cmd,
        local_args=worker_args,
        gpu=chosen_gpu if chosen_gpu is not None else command_cls.default_gpu,
        memory_gb=command_cls.memory_gb,
        timeout_s=command_cls.timeout_s,
        env_file=str(getattr(args, "env_file", ".env")),
        spot=bool(getattr(args, "spot", False)),
        upload_paths=upload_paths,
        download_paths=download_paths,
        display_name=f"asyncwatchnet-{cmd}",
    )
