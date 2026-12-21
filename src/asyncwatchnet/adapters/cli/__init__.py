"""Auto-discovering CLI adapter entrypoint (`asyncwatchnet`)."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
import time

from ..providers import JobSpec, ProviderConfigError, get_provider
from .base import Command, build_job_spec, resolve_provider

_DISCOVERED = False


def discover_commands() -> dict[str, type[Command]]:
    """Auto-discover all self-registering `Command` subclasses across `app` and `adapters`."""
    global _DISCOVERED
    if not _DISCOVERED:
        from ... import adapters as _adapters_pkg
        from ... import app as _app_pkg

        for pkg in (_app_pkg, _adapters_pkg):
            for mod_info in sorted(
                pkgutil.walk_packages(pkg.__path__, prefix=f"{pkg.__name__}."),
                key=lambda m: m.name,
            ):
                leaf = mod_info.name.rsplit(".", 1)[-1]
                if leaf.startswith(("test_", "_")) or ".adapters.cli" in mod_info.name:
                    continue
                importlib.import_module(mod_info.name)
        _DISCOVERED = True
    return Command.registered()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asyncwatchnet",
        description="Immutable reproduction, evaluation, and training CLI for AsyncWatchNet 3-lead smartwatch MI triage.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, cmd_cls in discover_commands().items():
        sp = sub.add_parser(name, help=cmd_cls.help)
        cmd_cls.register_args(sp)
    return parser


def _build_job_spec_for_cli(args: argparse.Namespace, raw_argv: list[str]) -> JobSpec:
    cmd_cls = discover_commands()[str(args.command)]
    return build_job_spec(cmd_cls, args, raw_argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = build_parser().parse_args(raw_argv)
    cmd_cls = discover_commands()[args.command]
    t0 = time.time()

    try:
        provider = resolve_provider(args)
        if provider not in ("local", "modal") or (provider == "modal" and cmd_cls.uses_generic_modal):
            job = build_job_spec(cmd_cls, args, raw_argv)
            return int(get_provider(provider).execute_job(job))
        return cmd_cls().run(args, t0, use_modal=(provider == "modal"))
    except ProviderConfigError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2


__all__ = ["Command", "_build_job_spec_for_cli", "build_parser", "discover_commands", "main", "resolve_provider"]
