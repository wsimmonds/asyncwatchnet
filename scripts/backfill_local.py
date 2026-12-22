#!/usr/bin/env python3
"""Local ($0) Predictions-First backfill runner for historical AsyncWatchNet v4.x checkpoints.

Runs `run_virtual_trial` locally on MPS/CPU against cached cohorts, writes virtual-trial JSONs into
`artifacts/archive/<tag>/`, optionally caches compact per-model predictions under `.evidence_cache/`,
and rebuilds the static Evidence Observatory (`_site/`).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from asyncwatchnet.app.evaluation.virtual_trial import VIRTUAL_TRIAL_ARTIFACT, run_virtual_trial
from asyncwatchnet.app.evidence import build_evidence_site
from asyncwatchnet.app.runtime import resolve_device

# Canonical v4.x historical checkpoints on local disk
DEFAULT_V4_TARGETS: tuple[tuple[str, str], ...] = (
    ("v4.0", "weights.v4/asyncwatchnet_v4_bestsqi_clinical.pt"),
    ("v4.1", "weights.v41/asyncwatchnet_v4_1_clinical.pt"),
    ("v4.2", "weights.v42/asyncwatchnet_v4_2_clinical.pt"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backfill virtual-trial JSONs locally for historical v4.x checkpoints.")
    p.add_argument("--cache-dir", default=".cache", help="Local dataset cache directory (PTB-XL, NSTDB, Georgia, Chapman).")
    p.add_argument("--packed-dir", default=None, help="Optional packed MIMIC-IV-ECG directory (only fold_9.npy needed).")
    p.add_argument("--device", default="auto", help="Local compute device: auto, mps, cuda, or cpu.")
    p.add_argument("--n-draws", type=int, default=200, help="Monte Carlo trial draws per cohort (default: 200).")
    p.add_argument("--allow-downloads", action="store_true", help="Allow downloading missing Georgia/Chapman shards.")
    p.add_argument("--force", action="store_true", help="Overwrite existing virtual-trial JSONs in archive folders.")
    p.add_argument("--tags", default="", help="Optional comma-separated subset of tags (e.g. v4.0,v4.1,v4.2).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    device = resolve_device(args.device)
    cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    want_tags = {t.strip() for t in args.tags.split(",") if t.strip()} if args.tags else None

    ran = 0
    for tag, rel_ckpt in DEFAULT_V4_TARGETS:
        if want_tags is not None and tag not in want_tags:
            continue
        ckpt_path = root / rel_ckpt
        if not ckpt_path.is_file():
            print(f"[backfill] Skipping {tag}: checkpoint not found at {ckpt_path}")
            continue
        out_dir = root / "artifacts" / "archive" / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / VIRTUAL_TRIAL_ARTIFACT
        if out_json.is_file() and not args.force:
            print(f"[backfill] Skipping {tag}: {out_json.relative_to(root)} already exists (pass --force to re-run)")
            continue
        print(f"\n[backfill] Running local virtual-trial for {tag} ({rel_ckpt}) on {device}...", flush=True)
        run_virtual_trial(
            cache_dir=cache_dir,
            checkpoint_path=str(ckpt_path),
            out_artifacts_dir=str(out_dir),
            device=device,
            packed_mimic_dir=args.packed_dir,
            n_draws=args.n_draws,
            allow_downloads=bool(args.allow_downloads),
        )
        ran += 1

    # Ensure gitignored .evidence_cache/ exists for future scenario predictions
    (root / ".evidence_cache").mkdir(exist_ok=True)
    summary = build_evidence_site(root, root / "_site")
    print(
        f"\n[backfill] Done ({ran} model(s) evaluated locally). "
        f"Observatory rebuilt: {summary['n_releases']} releases ({', '.join(summary['release_tags'])}) -> {os.path.relpath(summary['out_dir'], root)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
