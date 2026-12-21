"""Unified dataset ingestion CLI command covering all supported ECG cohorts."""

from __future__ import annotations

import argparse
import os
import time
from typing import Tuple

from ..cli.base import Command, CommandStage, CommandTier, add_runtime_args
from ..providers import (
    ProviderConfigError,
    run_mimic_census_on_modal,
    run_mimic_ingest_on_modal,
    run_pack_lat3_on_modal,
)
from .chapman import ensure_chapman_45k_dual_3l4l_250hz
from .georgia import ensure_georgia_10k_8lead_250hz
from .mimic.ingest import (
    ingest_mimic_iv_ecg_800k,
    pack_mimic_lat3_sidecars,
    print_mimic_ingest_summary,
)
from .mimic.parser import extract_mimic_report_census
from .nstdb import ensure_nstdb_250hz
from .ptbxl import (
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_train_f1_f8_250hz,
    ensure_ptbxl_train_f1_f8_lat3_250hz,
)
from .smartwatches import ensure_smartwatch_benchmark

ALL_INDIVIDUAL_DATASETS: Tuple[str, ...] = (
    "ptbxl",
    "georgia",
    "chapman",
    "nstdb",
    "smartwatches",
    "mimic",
)
SUPPORTED_DATASETS: Tuple[str, ...] = ("all", *ALL_INDIVIDUAL_DATASETS)
LATERAL_DATASETS: Tuple[str, ...] = ("all", "mimic", "ptbxl", "georgia")


def _ingest_single_dataset_local(name: str, args: argparse.Namespace) -> None:
    if name == "ptbxl":
        ensure_ptbxl_train_f1_f8_250hz(args.cache_dir)
        ensure_ptbxl_f9_f10_250hz(args.cache_dir)
    elif name == "georgia":
        ensure_georgia_10k_8lead_250hz(args.cache_dir)
    elif name == "chapman":
        ensure_chapman_45k_dual_3l4l_250hz(args.cache_dir)
    elif name == "nstdb":
        ensure_nstdb_250hz(args.cache_dir)
    elif name == "smartwatches":
        ensure_smartwatch_benchmark(args.cache_dir)
    elif name == "mimic":
        manifest = ingest_mimic_iv_ecg_800k(
            cache_dir=args.cache_dir,
            packed_dir=args.packed_dir,
            manifest_out_dir=args.out_dir,
            num_workers=args.num_workers,
            max_records=args.max_records,
            overwrite=args.overwrite,
        )
        print_mimic_ingest_summary(manifest)
    else:
        raise ValueError(f"Unsupported dataset: {name!r}")


def _run_census(args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
    if args.dataset != "mimic":
        raise ValueError("--census is only supported with --dataset mimic.")
    if use_modal:
        csum = run_mimic_census_on_modal(out_artifacts_dir=args.out_dir, env_file=args.env_file)
    else:
        pdir = args.packed_dir or os.path.join(args.cache_dir, "mimic_iv_ecg_250hz_5lead")
        csum = extract_mimic_report_census(packed_dir=pdir, out_dir=args.out_dir)
    s = csum["summary"]
    print(
        f"\n=== MIMIC-IV-ECG 800k Statement Census ===\n"
        f"  Valid 10s records        : {s['n_records_valid_10s']:,} "
        f"(train={s['n_train']:,}, cal={s['n_cal']:,}, test={s['n_test']:,})\n"
        f"  Empty reports            : {s['n_empty_reports']:,}\n"
        f"  Unique atomic statements : {s['n_unique_atomic_statements']:,} "
        f"(>=1000: {s['n_atomic_ge_1000']}, >=100: {s['n_atomic_ge_100']}, "
        f">=10: {s['n_atomic_ge_10']}, singleton: {s['n_atomic_singleton']})\n"
        f"  Unique full reports      : {s['n_unique_full_reports']:,} "
        f"({s['unique_reports_bytes'] / (1024 * 1024):.2f} MiB tsv.gz)\n"
        f"[OK] Saved {csum['json_artifact']} & {csum['reports_artifact']} "
        f"in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}"
    )
    return 0


def _run_lateral(args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
    if args.dataset not in LATERAL_DATASETS:
        raise ValueError(f"--lateral is only supported for datasets: {', '.join(LATERAL_DATASETS)}.")
    if use_modal:
        lat_res = run_pack_lat3_on_modal(
            out_dir=args.out_dir,
            env_file=args.env_file,
            num_workers=args.num_workers,
            overwrite=args.overwrite,
        )
        print(
            f"\n[OK] Packed [V4, V5, V6] lateral sidecars in {time.time() - t0:.1f}s "
            f"(newly packed={len(lat_res.get('packed_folds', []))}, "
            f"already present={len(lat_res.get('already_present_folds', []))})"
        )
        return 0

    targets = ("mimic", "ptbxl", "georgia") if args.dataset == "all" else (args.dataset,)
    for target in targets:
        if target == "mimic":
            pack_mimic_lat3_sidecars(
                cache_dir=args.cache_dir,
                packed_dir=args.packed_dir,
                num_workers=args.num_workers,
                overwrite=args.overwrite,
            )
        elif target == "ptbxl":
            ensure_ptbxl_train_f1_f8_lat3_250hz(args.cache_dir)
            ensure_ptbxl_f9_f10_lat3_250hz(args.cache_dir)
        elif target == "georgia":
            ensure_georgia_10k_8lead_250hz(args.cache_dir)
    print(f"\n[OK] Packed [V4, V5, V6] lateral sidecars ({', '.join(targets)}) in {time.time() - t0:.1f}s")
    return 0


class IngestCommand(Command):
    name = "ingest"
    help = "Download, verify, and cache ECG datasets (`all`, `ptbxl`, `georgia`, `chapman`, `mimic`, `nstdb`, `smartwatches`)."
    stage = CommandStage.INGESTION
    tier = CommandTier.BASIC
    make_target = "ingest"
    default_gpu = None
    memory_gb = 32
    timeout_s = 7200

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="local", include_gpu=False)
        parser.add_argument(
            "--dataset",
            choices=SUPPORTED_DATASETS,
            default="all",
            help="Dataset to download and cache (default: all).",
        )
        parser.add_argument(
            "--lateral",
            action="store_true",
            help="Pack optional [V4, V5, V6] lateral precordial sidecars (supported for all, mimic, ptbxl, georgia).",
        )
        parser.add_argument(
            "--census",
            action="store_true",
            help="Extract the lossless MIMIC-IV-ECG cart-statement census (requires --dataset mimic).",
        )
        parser.add_argument(
            "--num-workers",
            type=int,
            default=16,
            help="Parallel worker processes for MIMIC / lateral packing (default: 16).",
        )
        parser.add_argument(
            "--max-records",
            type=int,
            default=None,
            help="Optional record cap for MIMIC smoke tests.",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="Re-pack existing shards/sidecars even if valid files already exist.",
        )

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        if args.lateral and args.census:
            raise ValueError("Cannot combine --lateral and --census in a single invocation.")
        if args.census:
            return _run_census(args, t0, use_modal=use_modal)
        if args.lateral:
            return _run_lateral(args, t0, use_modal=use_modal)

        if use_modal:
            if args.dataset != "mimic":
                raise ProviderConfigError(
                    "Modal ingestion shortcut only applies to `--dataset mimic`, `--lateral`, or `--census`; "
                    "smaller cohorts auto-download on Modal during `eval`/`train` or locally via `PROVIDER=local`."
                )
            manifest = run_mimic_ingest_on_modal(
                out_dir=args.out_dir,
                env_file=args.env_file,
                num_workers=args.num_workers,
                max_records=args.max_records,
                overwrite=args.overwrite,
            )
            print_mimic_ingest_summary(manifest)
            print(f"\n[OK] Completed MIMIC-IV-ECG ingestion on Modal in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
            return 0

        targets = ALL_INDIVIDUAL_DATASETS if args.dataset == "all" else (args.dataset,)
        for target in targets:
            _ingest_single_dataset_local(target, args)
        print(f"\n[OK] Completed dataset ingestion ({', '.join(targets)}) in {time.time() - t0:.1f}s")
        return 0
