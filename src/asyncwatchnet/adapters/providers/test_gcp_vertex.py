"""Behavior specs for GCP Vertex AI CustomJob lifecycle cancellation invariants."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from typing import Any, List

import pytest

from asyncwatchnet.adapters.providers import gcp_vertex


class TestVertexJobCancellationInvariants:
    def test_poll_timeout_cancels_vertex_job_and_reraises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cancelled: List[tuple[str, str]] = []

        def fake_run(cmd: List[str], **_kw: Any) -> SimpleNamespace:
            if "create" in cmd:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/us/customJobs/123"}), stderr="")
            if "stream-logs" in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            raise AssertionError(f"Unexpected command: {cmd}")

        monkeypatch.setattr(gcp_vertex.subprocess, "run", fake_run)
        monkeypatch.setattr(
            gcp_vertex,
            "_poll_vertex_job_until_terminal",
            lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("poll deadline exceeded")),
        )
        monkeypatch.setattr(
            gcp_vertex,
            "_cancel_vertex_job",
            lambda _bin, job_name, _p, _r, *, reason="": cancelled.append((job_name, reason)),
        )

        with pytest.raises(TimeoutError, match="poll deadline exceeded"):
            gcp_vertex.GCPProvider()._submit_and_wait_vertex_job(
                gcloud_bin="gcloud",
                project="p",
                region="us",
                display_name="awn-test-job",
                cfg_path="/tmp/cfg.json",
                timeout_s=60,
                use_spot=False,
                max_spot_retries=0,
            )

        assert len(cancelled) == 1
        assert cancelled[0][0] == "projects/p/locations/us/customJobs/123"
        assert "polling" in cancelled[0][1]

    def test_submit_timeout_resolves_server_created_job_by_display_name_and_cancels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cancelled: List[tuple[str, str]] = []
        listed_filters: List[str] = []

        def fake_run(cmd: List[str], **_kw: Any) -> SimpleNamespace:
            if "create" in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)
            if "list" in cmd:
                listed_filters.extend(arg for arg in cmd if arg.startswith("--filter="))
                return SimpleNamespace(
                    returncode=0,
                    stdout="projects/p/locations/us/customJobs/999\n",
                    stderr="",
                )
            raise AssertionError(f"Unexpected command: {cmd}")

        monkeypatch.setattr(gcp_vertex.subprocess, "run", fake_run)
        monkeypatch.setattr(
            gcp_vertex,
            "_cancel_vertex_job",
            lambda _bin, job_name, _p, _r, *, reason="": cancelled.append((job_name, reason)),
        )

        with pytest.raises(subprocess.TimeoutExpired):
            gcp_vertex.GCPProvider()._submit_and_wait_vertex_job(
                gcloud_bin="gcloud",
                project="p",
                region="us",
                display_name="awn-unique-123",
                cfg_path="/tmp/cfg.json",
                timeout_s=60,
                use_spot=False,
                max_spot_retries=0,
            )

        assert len(listed_filters) == 1
        assert 'displayName="awn-unique-123"' in listed_filters[0]
        assert 'state!="JOB_STATE_SUCCEEDED"' in listed_filters[0]
        assert len(cancelled) == 1
        assert cancelled[0][0] == "projects/p/locations/us/customJobs/999"
        assert "submitting" in cancelled[0][1]

    def test_submit_interrupt_resolves_server_created_job_by_display_name_and_cancels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cancelled: List[tuple[str, str]] = []

        def fake_run(cmd: List[str], **_kw: Any) -> SimpleNamespace:
            if "create" in cmd:
                raise KeyboardInterrupt()
            if "list" in cmd:
                return SimpleNamespace(
                    returncode=0,
                    stdout="projects/p/locations/us/customJobs/777\n",
                    stderr="",
                )
            raise AssertionError(f"Unexpected command: {cmd}")

        monkeypatch.setattr(gcp_vertex.subprocess, "run", fake_run)
        monkeypatch.setattr(
            gcp_vertex,
            "_cancel_vertex_job",
            lambda _bin, job_name, _p, _r, *, reason="": cancelled.append((job_name, reason)),
        )

        with pytest.raises(KeyboardInterrupt):
            gcp_vertex.GCPProvider()._submit_and_wait_vertex_job(
                gcloud_bin="gcloud",
                project="p",
                region="us",
                display_name="awn-unique-int",
                cfg_path="/tmp/cfg.json",
                timeout_s=60,
                use_spot=False,
                max_spot_retries=0,
            )

        assert cancelled == [("projects/p/locations/us/customJobs/777", "Interrupt received")]

    def test_execute_job_appends_unique_suffix_to_static_display_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from asyncwatchnet.ports.compute import JobSpec

        seen_display_names: List[str] = []
        provider = gcp_vertex.GCPProvider()
        monkeypatch.setattr(
            provider,
            "_validate_env_and_cli",
            lambda *_a, **_kw: {
                "gcloud_bin": "gcloud",
                "project": "p",
                "region": "us",
                "bucket": "bkt",
                "credentials": None,
                "spot_env": False,
                "resolved_gpu": "CPU",
                "machine_spec": gcp_vertex.resolve_gcp_machine_spec("CPU", memory_gb=16),
                "container_image": "img:latest",
                "service_account": None,
            },
        )
        monkeypatch.setattr(provider, "_activate_sa_if_configured", lambda *_a, **_kw: None)
        monkeypatch.setattr(provider, "_stage_bundle_to_gcs", lambda *_a, **_kw: ("runs/x/bundle.tar.gz", {}))
        monkeypatch.setattr(
            provider,
            "_submit_and_wait_vertex_job",
            lambda **kw: seen_display_names.append(kw["display_name"]),
        )

        job = JobSpec(command="train", local_args=[], display_name="asyncwatchnet-train", gpu="CPU", memory_gb=16)
        assert provider.execute_job(job) == 0
        assert provider.execute_job(job) == 0
        assert len(seen_display_names) == 2
        assert seen_display_names[0].startswith("asyncwatchnet-train-")
        assert seen_display_names[0] != seen_display_names[1]

