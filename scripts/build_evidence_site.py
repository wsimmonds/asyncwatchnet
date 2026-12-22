#!/usr/bin/env python3
"""Build the deterministic static AsyncWatchNet Clinical Evidence Observatory (local preview or GitHub Pages)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from asyncwatchnet.app.evidence import build_evidence_site
from asyncwatchnet.app.evidence.ledger import DEFAULT_REPO_SLUG


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build static Clinical Evidence Observatory from committed JSON artifacts.")
    p.add_argument("--out-dir", default="_site", help="Output directory for generated static site (default: _site).")
    p.add_argument(
        "--repo-slug",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO_SLUG),
        help="GitHub owner/repo slug used to construct Release links dynamically (default: $GITHUB_REPOSITORY or wsimmonds/smartwatch-cardiac-triage).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    summary = build_evidence_site(root, out_dir, repo_slug=args.repo_slug)
    print(
        f"[evidence] Built observatory in '{summary['out_dir']}' "
        f"({summary['n_releases']} releases: {', '.join(summary['release_tags'])} | "
        f"latest safety gates: {summary['latest_gate_status']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
