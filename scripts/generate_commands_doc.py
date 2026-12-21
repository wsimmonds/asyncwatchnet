#!/usr/bin/env python3
"""Auto-generate `docs/commands.md` from the live CLI Command registry and Makefile targets."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

from asyncwatchnet.adapters.cli import discover_commands
from asyncwatchnet.adapters.cli.base import CommandStage, CommandTier


@dataclass(frozen=True)
class MakeOnlyCommand:
    make_target: str
    stage: str
    tier: CommandTier
    default_compute: str
    description: str
    cli_equivalent: str = "-"


STAGE_ORDER: Tuple[Tuple[str, str], ...] = (
    ("verify", "1. Verify, Quality & Security"),
    (CommandStage.INGESTION.value, "2. Data Ingestion"),
    (CommandStage.TRAINING.value, "3. Training"),
    (CommandStage.CALIBRATION.value, "4. Calibration"),
    (CommandStage.EVALUATION.value, "5. Evaluation & Audits"),
    (CommandStage.BENCHMARKS.value, "6. Research Benchmarks & Ablations"),
)

STAGE_NOTES: Dict[str, str] = {
    CommandStage.BENCHMARKS.value: (
        "_Work in progress: all commands in this group are under active development._"
    ),
}

# Repository-level Make targets that do not have their own dedicated CLI Command subclass
MAKE_ONLY_COMMANDS: Tuple[MakeOnlyCommand, ...] = (
    MakeOnlyCommand("verify", "verify", CommandTier.BASIC, "CPU (offline)", "Verify SHA-256 checksums of shipped weights/JSONs, SBOM integrity, and all unit tests."),
    MakeOnlyCommand("docker-verify", "verify", CommandTier.ADVANCED, "Docker", "Build the minimal Wolfi verification container and run `make verify` inside it (sole current use of `Dockerfile`)."),
    MakeOnlyCommand("test", "verify", CommandTier.ADVANCED, "CPU (offline)", "Run only the co-located pytest suite with verbose spec output (already included in `make verify`)."),
    MakeOnlyCommand("coverage", "verify", CommandTier.ADVANCED, "CPU (offline)", "Measure production line coverage (excluding tests), write Cobertura XML/JSON reports, and enforce a 90% floor on `core/`."),
    MakeOnlyCommand("security", "verify", CommandTier.ADVANCED, "CPU", "Run Apache-2.0 license policy check, Ruff SAST, and full-tree dependency CVE scan."),
    MakeOnlyCommand("licenses", "verify", CommandTier.ADVANCED, "CPU (offline)", "List every installed dependency with its resolved license and Apache-2.0 compatibility status."),
    MakeOnlyCommand("lint", "verify", CommandTier.ADVANCED, "CPU (offline)", "Run Ruff static analysis and McCabe complexity checks across `src/`, `scripts/`, and `notebooks/`."),
    MakeOnlyCommand("typecheck", "verify", CommandTier.ADVANCED, "CPU (offline)", "Run Astral `ty` static type checks across `core/` and `ports/`."),
    MakeOnlyCommand("sbom", "verify", CommandTier.ADVANCED, "CPU (offline)", "Regenerate the CycloneDX Software Bill of Materials (`sbom.cdx.json`) from `uv.lock`."),
    MakeOnlyCommand("docs", "verify", CommandTier.ADVANCED, "CPU (offline)", "Regenerate `docs/commands.md` from the live CLI command registry."),
    MakeOnlyCommand(
        "ingest-lateral",
        CommandStage.INGESTION.value,
        CommandTier.ADVANCED,
        "CPU",
        "Pack optional `[V4, V5, V6]` lateral chest-lead sidecars (`DATASET=all`, `mimic`, `ptbxl`, or `georgia`) needed only for 12-lead/Pareto benchmarks.",
        cli_equivalent="`asyncwatchnet ingest --dataset <name> --lateral`",
    ),
    MakeOnlyCommand(
        "ingest-census",
        CommandStage.INGESTION.value,
        CommandTier.ADVANCED,
        "CPU",
        "Extract every unique cardiologist/cart statement in MIMIC-IV-ECG to audit deterministic label-parser coverage.",
        cli_equivalent="`asyncwatchnet ingest --dataset mimic --census`",
    ),
    MakeOnlyCommand(
        "wearables",
        CommandStage.EVALUATION.value,
        CommandTier.ADVANCED,
        "CPU / GPU",
        "Evaluate the clinical model and LeadPolarityGuardNet on live human smartwatch ECGs (SJLIFE, WatchMyHeart, wECGdb).",
    ),
)

CLOUD_HELPER_COMMANDS: Tuple[MakeOnlyCommand, ...] = (
    MakeOnlyCommand(
        "pull-modal",
        "cloud",
        CommandTier.BASIC,
        "CPU (Modal)",
        "Download completed checkpoints and evaluation JSON artifacts from your Modal Volume into `./artifacts`.",
    ),
)


def _clean_help(text: str) -> str:
    return text.replace("%%", "%").strip()


def render_commands_markdown() -> str:
    cmds = discover_commands()

    # Collect unified rows: (tier, make_target, cli_cmd, compute, description)
    rows_by_stage: Dict[str, List[Tuple[CommandTier, str, str, str, str]]] = {k: [] for k, _ in STAGE_ORDER}

    for mc in MAKE_ONLY_COMMANDS:
        rows_by_stage[mc.stage].append((mc.tier, f"`make {mc.make_target}`", mc.cli_equivalent, mc.default_compute, mc.description))

    for name, cls in cmds.items():
        compute = cls.default_gpu if cls.default_gpu else "CPU"
        rows_by_stage[cls.stage.value].append(
            (cls.tier, f"`make {cls.make_target}`", f"`asyncwatchnet {name}`", compute, _clean_help(cls.help))
        )

    # Sort each stage: Basic first, then Advanced, preserving declaration order within tier
    for stage_key in rows_by_stage:
        rows_by_stage[stage_key].sort(key=lambda r: 0 if r[0] is CommandTier.BASIC else 1)

    lines: List[str] = [
        "<!-- AUTO-GENERATED by scripts/generate_commands_doc.py via `make docs`. Do not edit by hand. -->",
        "",
        "# Command Reference",
        "",
        "## Quickstart",
        "",
        "Everything runs locally by default. To run on Modal or GCP cloud GPUs, copy `.env.example` to `.env` first (see [Cloud Compute](#cloud-compute-modal--gcp-vertex-ai)).",
        "",
        "### 1. Verify the shipped release (offline, ~20 s)",
        "",
        "```bash",
        "make verify",
        "```",
        "",
        "### 2. Re-run clinical evaluation on shipped weights (GPU)",
        "",
        "```bash",
        "make ingest",
        "make eval",
        "```",
        "",
        "### 3. Retrain from scratch (~1 h on B200, ~1.5-2 h on A100)",
        "",
        "```bash",
        "make ingest",
        "make train",
        "make eval",
        "```",
        "",
        "Training runs calibration automatically; you do not need `make recalibrate` afterward.",
        "",
        "## Key Terms",
        "",
        "| Term | Meaning |",
        "| :--- | :--- |",
        "| Calibration | Sets the Alert / Indeterminate / Safe probability cutoffs on held-out folds without changing model weights. |",
        "| Lateral sidecars | Extra V4-V6 chest leads needed only for optional 12-lead comparison benchmarks (pareto, eval-supplement). |",
        "| Sealed Test Vault | Held-out test cohorts (PTB-XL Fold 10, MIMIC Fold 9, Georgia, Chapman) excluded from training and calibration. |",
        "| Deep audits | Optional stress tests beyond core evaluation: robustness/drift, 3-to-4-lead escalation, and live smartwatches. |",
        "| Research benchmarks | Optional paper experiments: lead-count trade-offs, published comparators, ablations, and window length. |",
        "",
        "## All Commands by Stage",
        "",
    ]

    stage_labels = dict(STAGE_ORDER)
    for stage_key, stage_title in STAGE_ORDER:
        rows = rows_by_stage[stage_key]
        if not rows:
            continue
        lines.extend([f"### {stage_title}", ""])
        if stage_key in STAGE_NOTES:
            lines.extend([STAGE_NOTES[stage_key], ""])
        lines.extend(
            [
                "| Tier | Make Target | CLI Equivalent | Default Compute | Description |",
                "| :---: | :--- | :--- | :---: | :--- |",
            ]
        )
        for tier, mk, cli, comp, desc in rows:
            tier_lbl = "Basic" if tier is CommandTier.BASIC else "Advanced"
            lines.append(f"| {tier_lbl} | {mk} | {cli} | {comp} | {desc} |")
        lines.append("")

    lines.extend(
        [
            "## Cloud Compute (Modal / GCP Vertex AI)",
            "",
            "1. Copy `.env.example` to `.env` and add your Modal or GCP credentials.",
            "2. Set `PROVIDER=modal` or `PROVIDER=gcp` in `.env`, or pass it on the command line:",
            "",
            "```bash",
            "make eval PROVIDER=modal GPU=H100",
            "make train PROVIDER=gcp GPU=A100 SPOT=1",
            "```",
            "",
            "| Make Target | Default Compute | Description |",
            "| :--- | :---: | :--- |",
        ]
    )

    for ch in CLOUD_HELPER_COMMANDS:
        lines.append(f"| `make {ch.make_target}` | {ch.default_compute} | {ch.description} |")

    total_make_only = len(MAKE_ONLY_COMMANDS) + len(CLOUD_HELPER_COMMANDS)
    lines.extend(
        [
            "",
            f"_Generated automatically from {len(cmds)} registered CLI commands and {total_make_only} Make targets across {len(stage_labels)} lifecycle stages._",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify docs/commands.md.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if docs/commands.md is out of date.")
    args = parser.parse_args(argv)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo_root, "docs", "commands.md")
    rendered = render_commands_markdown()

    if args.check:
        if not os.path.exists(out_path):
            print(f"[FAIL] {out_path} does not exist. Run `make docs`.", file=sys.stderr)
            return 1
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = fh.read()
        if existing != rendered:
            print("[FAIL] docs/commands.md is out of date. Run `make docs`.", file=sys.stderr)
            return 1
        print("[OK] docs/commands.md is up to date.")
        return 0

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(rendered)
    print(f"[OK] Generated {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
