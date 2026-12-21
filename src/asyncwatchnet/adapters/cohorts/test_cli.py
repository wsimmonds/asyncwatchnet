"""Behavior specs for the unified `asyncwatchnet ingest` CLI command."""

from __future__ import annotations

import pytest

from asyncwatchnet.adapters.cli import build_parser, discover_commands
from asyncwatchnet.adapters.cohorts import cli as cohorts_cli
from asyncwatchnet.adapters.providers import ProviderConfigError


class TestUnifiedIngestCommand:
    def test_only_unified_ingest_is_registered_at_top_level(self) -> None:
        cmds = discover_commands()
        assert "ingest" in cmds
        for legacy in ("ingest-mimic", "pack-lat3", "mimic-census"):
            assert legacy not in cmds

    def test_rejects_mutually_exclusive_lateral_and_census_flags(self) -> None:
        args = build_parser().parse_args(["ingest", "--dataset", "mimic", "--lateral", "--census"])
        with pytest.raises(ValueError, match="Cannot combine --lateral and --census"):
            cohorts_cli.IngestCommand().run(args, 0.0, use_modal=False)

    def test_rejects_census_for_non_mimic_dataset(self) -> None:
        args = build_parser().parse_args(["ingest", "--dataset", "ptbxl", "--census"])
        with pytest.raises(ValueError, match="--census is only supported with --dataset mimic"):
            cohorts_cli.IngestCommand().run(args, 0.0, use_modal=False)

    def test_rejects_lateral_for_unsupported_dataset(self) -> None:
        args = build_parser().parse_args(["ingest", "--dataset", "nstdb", "--lateral"])
        with pytest.raises(ValueError, match="--lateral is only supported for datasets"):
            cohorts_cli.IngestCommand().run(args, 0.0, use_modal=False)

    def test_rejects_modal_shortcut_for_non_mimic_standard_ingest(self) -> None:
        args = build_parser().parse_args(["ingest", "--dataset", "ptbxl", "--provider", "modal"])
        with pytest.raises(ProviderConfigError, match="Modal ingestion shortcut"):
            cohorts_cli.IngestCommand().run(args, 0.0, use_modal=True)

    def test_dispatches_single_dataset_and_all_datasets_locally(self, monkeypatch: pytest.MonkeyPatch) -> None:
        called: list[str] = []

        monkeypatch.setattr(cohorts_cli, "ensure_ptbxl_train_f1_f8_250hz", lambda _d: called.append("ptbxl_train"))
        monkeypatch.setattr(cohorts_cli, "ensure_ptbxl_f9_f10_250hz", lambda _d: called.append("ptbxl_eval"))
        monkeypatch.setattr(cohorts_cli, "ensure_georgia_10k_8lead_250hz", lambda _d: called.append("georgia"))
        monkeypatch.setattr(cohorts_cli, "ensure_chapman_45k_dual_3l4l_250hz", lambda _d: called.append("chapman"))
        monkeypatch.setattr(cohorts_cli, "ensure_nstdb_250hz", lambda _d: called.append("nstdb"))
        monkeypatch.setattr(cohorts_cli, "ensure_smartwatch_benchmark", lambda _d: called.append("smartwatches"))
        monkeypatch.setattr(cohorts_cli, "ingest_mimic_iv_ecg_800k", lambda **_kw: (called.append("mimic"), {})[1])
        monkeypatch.setattr(cohorts_cli, "print_mimic_ingest_summary", lambda _m: None)

        args_single = build_parser().parse_args(["ingest", "--dataset", "georgia"])
        assert cohorts_cli.IngestCommand().run(args_single, 0.0, use_modal=False) == 0
        assert called == ["georgia"]

        called.clear()
        args_all = build_parser().parse_args(["ingest", "--dataset", "all"])
        assert cohorts_cli.IngestCommand().run(args_all, 0.0, use_modal=False) == 0
        assert called == ["ptbxl_train", "ptbxl_eval", "georgia", "chapman", "nstdb", "smartwatches", "mimic"]

    def test_canonical_cohort_cache_paths_match_producers(self) -> None:
        from asyncwatchnet.adapters.cohorts.chapman import CHAPMAN_CACHE_FILENAME, chapman_cache_path
        from asyncwatchnet.adapters.cohorts.georgia import GEORGIA_CACHE_FILENAME, georgia_cache_path

        assert GEORGIA_CACHE_FILENAME == "georgia_10k_8leads_250hz.npz"
        assert CHAPMAN_CACHE_FILENAME == "chapman_full_45k_dual_3l4l_250hz.npz"
        assert georgia_cache_path("/tmp/cache").endswith("/georgia_10k_8leads_250hz.npz")
        assert chapman_cache_path("/tmp/cache").endswith("/chapman_full_45k_dual_3l4l_250hz.npz")

