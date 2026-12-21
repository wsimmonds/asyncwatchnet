"""Lifecycle Stage 6: Release artifact integrity, frozen weight verification, provider execution, and progress telemetry."""

from __future__ import annotations

import ast
import io
import os
from pathlib import Path

import pytest
import torch

from asyncwatchnet.adapters import cli
from asyncwatchnet.adapters.cohorts.shared import is_remote_fuse_path
from asyncwatchnet.adapters.providers import (
    GCPProvider,
    LocalProvider,
    ModalProvider,
    ProviderConfigError,
    TrainingConfig,
    get_provider,
    list_providers,
    load_env_file,
    normalize_gpu_tier,
    resolve_gcp_machine_spec,
)
from asyncwatchnet.adapters.providers.gcp_vertex import (
    build_vertex_custom_job_config,
    rewrite_args_for_gcp_fuse,
)
from asyncwatchnet.app.runtime import ProgressBar, format_bytes, format_duration
from asyncwatchnet.ports.compute import is_placeholder_secret


def test_locked_checkpoints_sha256_and_deserialization():
    """All locked v4.3 checkpoints & artifacts must match SHA256SUMS.txt and deserialize cleanly."""
    import hashlib
    import json

    from asyncwatchnet.core.models.clinical import load_clinical_checkpoint

    repo_root = str(Path(__file__).resolve().parents[3])
    sums_path = os.path.join(repo_root, "SHA256SUMS.txt")
    assert os.path.isfile(sums_path), "Missing SHA256SUMS.txt"

    verified = {}
    with open(sums_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split(None, 1)
            full = os.path.join(repo_root, rel.strip())
            assert os.path.isfile(full), f"Missing manifest file: {rel}"
            h = hashlib.sha256()
            with open(full, "rb") as bf:
                for chunk in iter(lambda: bf.read(1 << 20), b""):
                    h.update(chunk)
            assert h.hexdigest() == expected, f"SHA-256 mismatch for {rel}"
            verified[rel.strip()] = expected

    assert "weights.v43/asyncwatchnet_v4_3_clinical.pt" in verified
    assert "weights.v43/asyncwatchnet_polarity_guard.pt" in verified

    # Verify frozen v4.3 ensemble deserializes cleanly on CPU
    models, *_ = load_clinical_checkpoint(
        os.path.join(repo_root, "weights.v43/asyncwatchnet_v4_3_clinical.pt"),
        device=torch.device("cpu"),
    )
    assert len(models) == 2

    # Verify CycloneDX SBOM is present and well-formed
    sbom_path = os.path.join(repo_root, "sbom.cdx.json")
    with open(sbom_path, "r", encoding="utf-8") as fh:
        sbom = json.load(fh)
    assert sbom["bomFormat"] == "CycloneDX"
    assert len(sbom["components"]) >= 40


def test_provider_registry_and_unknown_provider():
    assert TrainingConfig().parallel is False
    providers = list_providers()
    assert "local" in providers
    assert "modal" in providers
    assert "gcp" in providers
    assert isinstance(get_provider("local"), LocalProvider)
    assert isinstance(get_provider("modal"), ModalProvider)
    assert isinstance(get_provider("gcp"), GCPProvider)
    with pytest.raises(ProviderConfigError, match="Unknown training provider"):
        get_provider("nonexistent_cloud")


def test_load_env_file_parsing_and_shell_precedence(tmp_path, monkeypatch):
    env_p = tmp_path / ".env"
    env_p.write_text(
        '# comment line\n'
        'MODAL_TOKEN_ID="ak-from-file"\n'
        "export MODAL_TOKEN_SECRET='as-from-file'\n"
        "MODAL_GPU=A10G # inline comment\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MODAL_GPU", "H100")
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    found, parsed = load_env_file(str(env_p), override=False)
    assert found is True
    assert parsed["MODAL_TOKEN_ID"] == "ak-from-file"
    assert parsed["MODAL_TOKEN_SECRET"] == "as-from-file"
    assert parsed["MODAL_GPU"] == "A10G"
    assert os.environ["MODAL_GPU"] == "H100"
    assert os.environ["MODAL_TOKEN_ID"] == "ak-from-file"
    assert os.environ["MODAL_TOKEN_SECRET"] == "as-from-file"


def test_placeholder_detection_and_missing_modal_env_devex(tmp_path, monkeypatch, capsys):
    assert is_placeholder_secret("ak-REPLACE_ME") is True
    assert is_placeholder_secret("as-REPLACE_ME") is True
    assert is_placeholder_secret("ak-real1234567890") is False

    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    monkeypatch.setattr("asyncwatchnet.adapters.providers.modal._has_modal_toml", lambda: False)

    missing_env = str(tmp_path / "does_not_exist.env")
    rc = cli.main(["train", "--provider", "modal", "--env-file", missing_env])
    assert rc == 2
    err = capsys.readouterr().err
    assert "cp .env.example .env" in err
    assert "modal.com/settings/tokens" in err
    assert "make train-modal" in err

    placeholder_env = tmp_path / ".env"
    placeholder_env.write_text("MODAL_TOKEN_ID=ak-REPLACE_ME\nMODAL_TOKEN_SECRET=as-REPLACE_ME\n", encoding="utf-8")
    with pytest.raises(ProviderConfigError, match="placeholder"):
        ModalProvider().validate(TrainingConfig(env_file=str(placeholder_env)))


def test_gpu_tier_normalization_and_gcp_machine_mapping():
    assert normalize_gpu_tier("cpu") is None
    assert normalize_gpu_tier("l4") == "L4"
    assert normalize_gpu_tier("a100_80gb") == "A100-80GB"
    assert normalize_gpu_tier("h100") == "H100"

    assert resolve_gcp_machine_spec("cpu").accelerator_type is None
    assert resolve_gcp_machine_spec("L4", memory_gb=32).machine_type == "g2-standard-12"
    assert resolve_gcp_machine_spec("L4", memory_gb=64).machine_type == "g2-standard-24"
    assert resolve_gcp_machine_spec("A100").accelerator_type == "NVIDIA_TESLA_A100"
    assert resolve_gcp_machine_spec("A100-80GB").accelerator_type == "NVIDIA_A100_80GB"
    assert resolve_gcp_machine_spec("H100").accelerator_type == "NVIDIA_H100_80GB"

    with pytest.raises(ProviderConfigError, match="Unsupported GCP GPU tier"):
        resolve_gcp_machine_spec("B200")


def test_gcp_validation_devex_missing_project_bucket_and_credentials(tmp_path, monkeypatch, capsys):
    for var in ("GCP_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCP_GCS_BUCKET", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)

    missing_env = str(tmp_path / "missing.env")
    rc = cli.main(["train", "--provider", "gcp", "--env-file", missing_env])
    assert rc == 2
    err = capsys.readouterr().err
    assert "GCP_PROJECT" in err and "GCP_GCS_BUCKET" in err

    # Nonexistent service account key path triggers clear error
    bad_cred_env = tmp_path / ".env"
    bad_cred_env.write_text(
        "GCP_PROJECT=ecg-research-123\n"
        "GCP_GCS_BUCKET=ecg-research-bucket-123\n"
        "GOOGLE_APPLICATION_CREDENTIALS=/nonexistent/key.json\n",
        encoding="utf-8",
    )
    with pytest.raises(ProviderConfigError, match="GOOGLE_APPLICATION_CREDENTIALS"):
        GCPProvider().validate(TrainingConfig(env_file=str(bad_cred_env)))

    # Missing gcloud binary triggers clear install hint
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(ProviderConfigError, match="gcloud"):
        GCPProvider().validate(TrainingConfig(env_file=str(bad_cred_env)))


def test_gcp_vertex_custom_job_spec_and_fuse_path_rewriting(tmp_path):
    w_dir = tmp_path / "weights"
    w_dir.mkdir()
    uploaded = {os.path.abspath(str(w_dir)): "weights"}

    rewritten = rewrite_args_for_gcp_fuse(
        [
            "--cache-dir", ".cache",
            "--weights-dir", str(w_dir),
            "--out-weights-dir", "weights.v43",
            "--out-dir", "artifacts",
            "--checkpoint", "weights.v43/asyncwatchnet_v4_3_clinical.pt",
            "--max-epochs", "20",
        ],
        bucket="gs://my-ecg-bucket/",
        uploaded_rel_map=uploaded,
    )
    assert "/gcs/my-ecg-bucket/cache" in rewritten
    assert "/gcs/my-ecg-bucket/weights_v43" in rewritten
    assert "/gcs/my-ecg-bucket/artifacts" in rewritten
    assert "/tmp/awn_work/weights" in rewritten
    assert "/gcs/my-ecg-bucket/weights_v43/asyncwatchnet_v4_3_clinical.pt" in rewritten
    assert "--max-epochs" in rewritten and "20" in rewritten

    spec_spot = build_vertex_custom_job_config(
        bucket="my-ecg-bucket",
        bundle_rel_path="runs/test/bundle.tar.gz",
        command="train",
        remote_local_args=rewritten,
        gpu="A100",
        memory_gb=64,
        timeout_s=14400,
        spot=True,
        service_account="runner@ecg-proj.iam.gserviceaccount.com",
    )
    wp = spec_spot["workerPoolSpecs"][0]
    assert wp["machineSpec"]["machineType"] == "a2-highgpu-1g"
    assert wp["machineSpec"]["acceleratorType"] == "NVIDIA_TESLA_A100"
    assert spec_spot["scheduling"]["strategy"] == "SPOT"
    assert spec_spot["serviceAccount"] == "runner@ecg-proj.iam.gserviceaccount.com"
    assert "asyncwatchnet train --provider local" in wp["containerSpec"]["args"][0]

    # CPU-only job omits accelerator keys cleanly
    spec_cpu = build_vertex_custom_job_config(
        bucket="my-ecg-bucket",
        bundle_rel_path="runs/test/bundle.tar.gz",
        command="ingest",
        remote_local_args=["--cache-dir", "/gcs/my-ecg-bucket/cache"],
        gpu="CPU",
        spot=False,
    )
    assert "acceleratorType" not in spec_cpu["workerPoolSpecs"][0]["machineSpec"]
    assert spec_cpu["scheduling"]["strategy"] == "STANDARD"


def test_cli_unified_provider_parsing_and_job_spec_builder():
    parser = cli.build_parser()
    for cmd_argv in (
        ["train", "--provider", "gcp", "--gpu", "A100", "--spot", "--max-epochs", "12"],
        ["eval-supplement", "--provider", "gcp", "--gpu", "L4", "--spot"],
        ["ingest", "--dataset", "mimic", "--provider", "gcp", "--spot"],
        ["ingest", "--dataset", "all", "--lateral", "--provider", "gcp"],
        ["eval", "--provider", "gcp", "--gpu", "L4"],
        ["audit", "--provider", "gcp", "--gpu", "L4", "--spot"],
    ):
        ns = parser.parse_args(cmd_argv)
        assert ns.provider == "gcp"

    argv = ["train", "--provider", "gcp", "--gpu", "A100-80GB", "--spot", "--max-epochs", "15"]
    ns = parser.parse_args(argv)
    job = cli._build_job_spec_for_cli(ns, argv)
    assert job.command == "train"
    assert job.gpu == "A100-80GB"
    assert job.spot is True
    assert "--provider" not in job.local_args
    assert "--gpu" not in job.local_args
    assert "--spot" not in job.local_args
    assert "--max-epochs" in job.local_args and "15" in job.local_args
    assert any("asyncwatchnet_v4_3_clinical.pt" in d[0] for d in job.download_paths)


def test_cli_resolves_provider_from_env_file_with_cli_and_shell_precedence(tmp_path, monkeypatch):
    # Context: `.env` sets PROVIDER=gcp, no shell PROVIDER set
    monkeypatch.delenv("PROVIDER", raising=False)
    env_p = tmp_path / ".env"
    env_p.write_text("PROVIDER=gcp\n", encoding="utf-8")
    parser = cli.build_parser()

    # Action + Outcome: omitting --provider reads PROVIDER from .env
    ns_from_env = parser.parse_args(["train", "--env-file", str(env_p)])
    assert cli.resolve_provider(ns_from_env) == "gcp"

    # Explicit --provider overrides .env
    ns_explicit = parser.parse_args(["train", "--provider", "local", "--env-file", str(env_p)])
    assert cli.resolve_provider(ns_explicit) == "local"

    # Shell PROVIDER overrides .env
    monkeypatch.setenv("PROVIDER", "modal")
    ns_from_shell = parser.parse_args(["train", "--env-file", str(env_p)])
    assert cli.resolve_provider(ns_from_shell) == "modal"

    # Invalid PROVIDER in .env raises ProviderConfigError
    monkeypatch.delenv("PROVIDER", raising=False)
    bad_env = tmp_path / "bad.env"
    bad_env.write_text("PROVIDER=invalid_cloud\n", encoding="utf-8")
    ns_bad = parser.parse_args(["train", "--env-file", str(bad_env)])
    with pytest.raises(ProviderConfigError, match="Unknown PROVIDER"):
        cli.resolve_provider(ns_bad)


def test_remote_fuse_path_detection_covers_both_modal_and_gcp():
    assert is_remote_fuse_path("/vol/cache") is True
    assert is_remote_fuse_path("/gcs/my-bucket/cache") is True
    assert is_remote_fuse_path("/tmp/local_cache") is False


def test_hexagonal_core_has_zero_external_adapter_or_app_dependencies():
    """Core clinical/physics modules must never import adapters, app workflows, HTTP clients, CLI, or cloud SDKs."""
    core_dir = Path(__file__).resolve().parents[1] / "core"
    forbidden = ("adapters", "app", "urllib", "http", "requests", "modal", "argparse")
    violations: list[str] = []

    for py_file in sorted(core_dir.rglob("*.py")):
        if py_file.name.startswith("test_") or py_file.name == "_synth_ecg.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden or any(f".{bad}" in alias.name for bad in ("adapters", "app")):
                        violations.append(f"{py_file.relative_to(core_dir)}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                if top in forbidden or any(bad in mod.split(".") for bad in ("adapters", "app")):
                    violations.append(f"{py_file.relative_to(core_dir)}: from {mod} import ...")

    assert violations == [], f"Hexagonal boundary violated inside core/: {violations}"


def test_cohort_and_storage_ports_are_implemented_and_registered(tmp_path):
    """Every cohort adapter and storage adapter must satisfy its typed hexagonal Port protocol."""
    import json

    from asyncwatchnet.adapters.cohorts import (
        PatientSplitGuard,
        get_cohort,
        list_cohorts,
    )
    from asyncwatchnet.adapters.storage import LocalArtifactSink, LocalCheckpointStore
    from asyncwatchnet.ports.cohort import CohortSource, SplitGuard
    from asyncwatchnet.ports.storage import ArtifactSink, CheckpointStore

    # CohortSource registry
    names = list_cohorts()
    assert names == ["chapman", "georgia", "mimic", "ptbxl"]
    for nm in names:
        adapter = get_cohort(nm)
        assert isinstance(adapter, CohortSource)
        assert adapter.name == nm
    with pytest.raises(KeyError, match="Unknown cohort"):
        get_cohort("nonexistent_cohort")

    # SplitGuard
    guard = PatientSplitGuard()
    assert isinstance(guard, SplitGuard)
    assert guard.assign_subsplit(42, "ptbxl") in {"dev_select", "conformal_cal", "dev_eval"}
    guard.assert_disjoint({"train": {1, 2}, "test": {3, 4}}, "unit_check")

    # CheckpointStore & ArtifactSink
    store = LocalCheckpointStore()
    sink = LocalArtifactSink()
    assert isinstance(store, CheckpointStore)
    assert isinstance(sink, ArtifactSink)

    out_json = str(tmp_path / "nested" / "report.json")
    written = sink.write_json({"status": "ok", "n": 42}, out_json)
    assert written == out_json
    with open(out_json, "r", encoding="utf-8") as fh:
        assert json.load(fh) == {"status": "ok", "n": 42}
    assert is_remote_fuse_path(".cache") is False


class _FakeStream(io.StringIO):
    def __init__(self, tty: bool):
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_format_helpers():
    assert format_duration(8.2) == "08s"
    assert format_duration(125.0) == "02m05s"
    assert format_duration(3720.0) == "1h02m"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1024 * 512) == "512.0 KB"
    assert format_bytes(1024**2 * 25) == "25.0 MB"


def test_progress_bar_tty_and_non_tty(monkeypatch):
    monkeypatch.delenv("ASYNCWATCHNET_FORCE_TTY", raising=False)

    # Interactive TTY stream uses carriage returns (\r) and terminates with \n on close
    s_tty = _FakeStream(tty=True)
    with ProgressBar(total=100, desc="Download test", unit="files", min_interval_tty=0.0, stream=s_tty) as pbar:
        pbar.update(50, n_bytes=50 * 120000)
        pbar.update(50, n_bytes=50 * 120000, postfix="ok")
    out_tty = s_tty.getvalue()
    assert "\r  Download test [" in out_tty
    assert "100.0% (100/100)" in out_tty
    assert any(u in out_tty for u in ("KB/s", "MB/s", "GB/s"))
    assert out_tty.endswith("\n")

    # Non-TTY log stream writes clean newline milestones without \r control clutter
    s_log = _FakeStream(tty=False)
    with ProgressBar(total=10, desc="Batch eval", unit="ECGs", min_interval_log=0.0, stream=s_log) as pbar:
        for _ in range(10):
            pbar.update(1)
    out_log = s_log.getvalue()
    assert "\r" not in out_log
    assert "100.0% (10/10)" in out_log


def test_gcp_execute_job_uses_unique_run_id_and_polls_until_terminal_state(tmp_path, monkeypatch):
    """GCPProvider.execute_job must mint unique UUID run_ids and poll describe until a terminal state."""
    import json
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers import gcp_vertex as gcp_mod
    from asyncwatchnet.ports.compute import JobSpec

    monkeypatch.setenv("GCP_PROJECT", "proj-test")
    monkeypatch.setenv("GCP_GCS_BUCKET", "bucket-test")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(gcp_mod, "_check_gcloud_authenticated", lambda _: True)
    monkeypatch.setattr(gcp_mod.time, "time", lambda: 1_700_000_000.0)
    monkeypatch.setattr(gcp_mod.time, "sleep", lambda _: None)

    staged_run_ids: list[str] = []

    def _fake_stage(self, gcloud_bin, bucket, run_id, upload_paths):
        staged_run_ids.append(run_id)
        return f"runs/{run_id}/bundle.tar.gz", {}

    monkeypatch.setattr(gcp_mod.GCPProvider, "_stage_bundle_to_gcs", _fake_stage)

    describe_states = iter(["JOB_STATE_RUNNING", "JOB_STATE_RUNNING", "JOB_STATE_SUCCEEDED", "JOB_STATE_SUCCEEDED"])
    describe_calls = 0

    def _fake_run(cmd, **kwargs):
        nonlocal describe_calls
        if cmd[1:4] == ["ai", "custom-jobs", "create"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/r/customJobs/123"}), stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "stream-logs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "describe"]:
            describe_calls += 1
            return SimpleNamespace(returncode=0, stdout=next(describe_states) + "\n", stderr="")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run)

    job = JobSpec(command="eval", local_args=[], gpu="L4", env_file=str(tmp_path / "missing.env"))
    provider = GCPProvider()
    assert provider.execute_job(job) == 0
    assert provider.execute_job(job) == 0

    assert len(staged_run_ids) == 2
    assert staged_run_ids[0] != staged_run_ids[1]
    assert describe_calls == 4


def test_gcp_execute_job_cancels_remote_job_on_keyboard_interrupt(tmp_path, monkeypatch):
    """Interrupting GCP log streaming must cancel the remote Vertex AI job before re-raising."""
    import json
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers import gcp_vertex as gcp_mod
    from asyncwatchnet.ports.compute import JobSpec

    monkeypatch.setenv("GCP_PROJECT", "proj-test")
    monkeypatch.setenv("GCP_GCS_BUCKET", "bucket-test")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(gcp_mod, "_check_gcloud_authenticated", lambda _: True)
    monkeypatch.setattr(gcp_mod.GCPProvider, "_stage_bundle_to_gcs", lambda *a, **k: ("runs/x/bundle.tar.gz", {}))

    cancelled_jobs: list[str] = []

    def _fake_run(cmd, **kwargs):
        if cmd[1:4] == ["ai", "custom-jobs", "create"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/r/customJobs/999"}), stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "stream-logs"]:
            raise KeyboardInterrupt("user cancelled")
        if cmd[1:4] == ["ai", "custom-jobs", "cancel"]:
            cancelled_jobs.append(cmd[4])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run)

    job = JobSpec(command="train", local_args=[], gpu="L4", env_file=str(tmp_path / "missing.env"))
    with pytest.raises(KeyboardInterrupt):
        GCPProvider().execute_job(job)

    assert cancelled_jobs == ["projects/p/locations/r/customJobs/999"]


def test_gcp_execute_job_fails_loudly_when_artifact_download_fails(tmp_path, monkeypatch):
    """A failed `gcloud storage cp` for a requested download_path must raise RuntimeError."""
    import json
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers import gcp_vertex as gcp_mod
    from asyncwatchnet.ports.compute import JobSpec

    monkeypatch.setenv("GCP_PROJECT", "proj-test")
    monkeypatch.setenv("GCP_GCS_BUCKET", "bucket-test")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(gcp_mod, "_check_gcloud_authenticated", lambda _: True)
    monkeypatch.setattr(gcp_mod.GCPProvider, "_stage_bundle_to_gcs", lambda *a, **k: ("runs/x/bundle.tar.gz", {}))

    def _fake_run(cmd, **kwargs):
        if cmd[1:4] == ["ai", "custom-jobs", "create"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/r/customJobs/777"}), stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "stream-logs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "describe"]:
            return SimpleNamespace(returncode=0, stdout="JOB_STATE_SUCCEEDED\n", stderr="")
        if cmd[1:3] == ["storage", "cp"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="Object not found")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run)

    dest = str(tmp_path / "artifacts" / "report.json")
    job = JobSpec(
        command="eval",
        local_args=[],
        gpu="L4",
        download_paths=[("artifacts/report.json", dest)],
        env_file=str(tmp_path / "missing.env"),
    )
    with pytest.raises(RuntimeError, match="Failed to download required GCS artifact"):
        GCPProvider().execute_job(job)


def test_modal_volume_matches_local_file_requires_verified_sha256_sidecar(tmp_path):
    """Cached Modal volume files must never match on byte size alone; `.sha256` sidecar must match."""
    import hashlib
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers.modal import _modal_volume_matches_local_file

    local_file = tmp_path / "model.pt"
    payload = b"asyncwatchnet-checkpoint-bytes"
    local_file.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    class _FakeVol:
        def __init__(self, sidecar_bytes: bytes | None):
            self._sidecar = sidecar_bytes

        def listdir(self, _parent: str):
            return [SimpleNamespace(path="weights/model.pt", size=len(payload))]

        def read_file(self, rel: str):
            if rel == "weights/model.pt.sha256" and self._sidecar is not None:
                return [self._sidecar]
            raise FileNotFoundError(rel)

    assert _modal_volume_matches_local_file(_FakeVol(None), "weights/model.pt", str(local_file)) is False
    assert _modal_volume_matches_local_file(_FakeVol(b"0" * 64 + b"  model.pt\n"), "weights/model.pt", str(local_file)) is False
    assert _modal_volume_matches_local_file(_FakeVol(f"{good_sha}  model.pt\n".encode()), "weights/model.pt", str(local_file)) is True


def _install_fake_modal_sdk(monkeypatch):
    """Register a lightweight in-memory fake `modal` SDK in `sys.modules` (zero network/cloud calls)."""
    import contextlib
    import sys
    import types

    class _FakeVol:
        def __init__(self):
            self.reloads = 0
            self.commits = 0

        def reload(self):
            self.reloads += 1

        def commit(self):
            self.commits += 1

        def listdir(self, _p: str):
            return []

    vol = _FakeVol()

    class _FakeImage:
        def apt_install(self, *_a, **_k):
            return self

        def uv_pip_install(self, *_a, **_k):
            return self

        def env(self, *_a, **_k):
            return self

        def add_local_dir(self, *_a, **_k):
            return self

        def add_local_file(self, *_a, **_k):
            return self

        def add_local_python_source(self, *_a, **_k):
            return self

    class _FakeApp:
        def __init__(self, name, image=None):
            self.name = name
            self.image = image

        def function(self, **_kwargs):
            def _decorator(fn):
                fn.remote = fn
                return fn

            return _decorator

        @contextlib.contextmanager
        def run(self):
            yield

    fake_modal = types.ModuleType("modal")
    fake_modal.Image = types.SimpleNamespace(debian_slim=lambda **_k: _FakeImage())
    fake_modal.Volume = types.SimpleNamespace(from_name=lambda *_a, **_k: vol)
    fake_modal.App = _FakeApp
    fake_modal.enable_output = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test1234567890")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-test1234567890")
    return vol


def test_modal_execute_job_commits_volume_in_finally_when_worker_raises(tmp_path, monkeypatch):
    """Modal generic worker must always call `vol.commit()` in `finally` even when CLI raises."""
    from asyncwatchnet.ports.compute import JobSpec

    vol = _install_fake_modal_sdk(monkeypatch)
    monkeypatch.setattr(cli, "main", lambda _argv: (_ for _ in ()).throw(RuntimeError("worker crashed")))

    job = JobSpec(command="train", local_args=[], gpu="L4", env_file=str(tmp_path / "missing.env"))
    with pytest.raises(RuntimeError, match="worker crashed"):
        ModalProvider().execute_job(job)

    assert vol.reloads == 1
    assert vol.commits == 1


def test_modal_execute_job_fails_loudly_when_artifact_download_fails(tmp_path, monkeypatch):
    """ModalProvider.execute_job must raise RuntimeError when a requested download_path fails."""
    from asyncwatchnet.adapters.providers import modal as modal_provider
    from asyncwatchnet.ports.compute import JobSpec

    _install_fake_modal_sdk(monkeypatch)
    monkeypatch.setattr(cli, "main", lambda _argv: 0)
    monkeypatch.setattr(
        modal_provider,
        "_download_from_modal_volume",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("not on volume")),
    )

    dest = str(tmp_path / "out.json")
    job = JobSpec(
        command="eval",
        local_args=[],
        gpu="L4",
        download_paths=[("artifacts/out.json", dest)],
        env_file=str(tmp_path / "missing.env"),
    )
    with pytest.raises(RuntimeError, match="Failed to download required Modal volume artifact"):
        ModalProvider().execute_job(job)


def test_gcp_execute_job_enters_sigterm_guard_before_create_and_sets_timeouts(tmp_path, monkeypatch):
    """GCPProvider.execute_job must enter SIGTERM guard before job creation and bound describe/stream-logs/cancel timeouts."""
    import contextlib
    import json
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers import gcp_vertex as gcp_mod
    from asyncwatchnet.ports.compute import JobSpec

    monkeypatch.setenv("GCP_PROJECT", "proj-test")
    monkeypatch.setenv("GCP_GCS_BUCKET", "bucket-test")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(gcp_mod, "_check_gcloud_authenticated", lambda _: True)
    monkeypatch.setattr(gcp_mod.GCPProvider, "_stage_bundle_to_gcs", lambda *a, **k: ("runs/x/bundle.tar.gz", {}))

    events: list[str] = []
    seen_timeouts: dict[str, object] = {}

    @contextlib.contextmanager
    def _spy_sigterm():
        events.append("sigterm_enter")
        yield
        events.append("sigterm_exit")

    def _fake_run(cmd, **kwargs):
        sub = cmd[3]
        events.append(sub)
        seen_timeouts[sub] = kwargs.get("timeout")
        if sub == "create":
            return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/r/customJobs/42"}), stderr="")
        if sub == "stream-logs":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if sub == "describe":
            return SimpleNamespace(returncode=0, stdout="JOB_STATE_SUCCEEDED\n", stderr="")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod, "_sigterm_to_keyboard_interrupt", _spy_sigterm)
    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run)

    job = JobSpec(command="eval", local_args=[], gpu="L4", timeout_s=1800, env_file=str(tmp_path / "missing.env"))
    assert GCPProvider().execute_job(job) == 0

    assert events.index("sigterm_enter") < events.index("create")
    assert seen_timeouts["stream-logs"] == 1800.0
    assert seen_timeouts["describe"] == 30


def test_gcp_execute_job_retries_spot_preemption_with_bound_and_never_retries_standard(tmp_path, monkeypatch):
    """Spot jobs retry bounded FAILED/EXPIRED preemptions; standard jobs fail immediately without retry."""
    import json
    from types import SimpleNamespace

    from asyncwatchnet.adapters.providers import gcp_vertex as gcp_mod
    from asyncwatchnet.ports.compute import JobSpec

    monkeypatch.setenv("GCP_PROJECT", "proj-test")
    monkeypatch.setenv("GCP_GCS_BUCKET", "bucket-test")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gcloud" if name == "gcloud" else None)
    monkeypatch.setattr(gcp_mod, "_check_gcloud_authenticated", lambda _: True)
    monkeypatch.setattr(gcp_mod.GCPProvider, "_stage_bundle_to_gcs", lambda *a, **k: ("runs/x/bundle.tar.gz", {}))

    # Case 1: Spot job preempted twice (FAILED, EXPIRED) then succeeds on attempt 3
    states = iter(["JOB_STATE_FAILED", "JOB_STATE_EXPIRED", "JOB_STATE_SUCCEEDED"])
    create_count = 0

    def _fake_run_spot(cmd, **_kwargs):
        nonlocal create_count
        if cmd[1:4] == ["ai", "custom-jobs", "create"]:
            create_count += 1
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"name": f"projects/p/locations/r/customJobs/{create_count}"}),
                stderr="",
            )
        if cmd[1:4] == ["ai", "custom-jobs", "stream-logs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "describe"]:
            return SimpleNamespace(returncode=0, stdout=next(states) + "\n", stderr="")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run_spot)
    spot_job = JobSpec(command="train", local_args=[], gpu="L4", spot=True, env_file=str(tmp_path / "missing.env"))
    assert GCPProvider().execute_job(spot_job, max_spot_retries=2) == 0
    assert create_count == 3

    # Case 2: Standard (non-spot) job fails immediately on first FAILED state without retry
    std_creates = 0

    def _fake_run_std(cmd, **_kwargs):
        nonlocal std_creates
        if cmd[1:4] == ["ai", "custom-jobs", "create"]:
            std_creates += 1
            return SimpleNamespace(returncode=0, stdout=json.dumps({"name": "projects/p/locations/r/customJobs/99"}), stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "stream-logs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1:4] == ["ai", "custom-jobs", "describe"]:
            return SimpleNamespace(returncode=0, stdout="JOB_STATE_FAILED\n", stderr="")
        raise AssertionError(f"Unexpected gcloud command: {cmd}")

    monkeypatch.setattr(gcp_mod.subprocess, "run", _fake_run_std)
    std_job = JobSpec(command="train", local_args=[], gpu="L4", spot=False, env_file=str(tmp_path / "missing.env"))
    with pytest.raises(RuntimeError, match="JOB_STATE_FAILED"):
        GCPProvider().execute_job(std_job, max_spot_retries=2)
    assert std_creates == 1


def test_modal_execute_job_skips_downloads_when_worker_returns_nonzero(tmp_path, monkeypatch):
    """ModalProvider.execute_job must not download stale artifacts when remote worker returns rc != 0."""
    from asyncwatchnet.adapters.providers import modal as modal_provider
    from asyncwatchnet.ports.compute import JobSpec

    _install_fake_modal_sdk(monkeypatch)
    monkeypatch.setattr(cli, "main", lambda _argv: 2)

    download_called = False

    def _spy_download(*_a, **_k):
        nonlocal download_called
        download_called = True

    monkeypatch.setattr(modal_provider, "_download_from_modal_volume", _spy_download)

    job = JobSpec(
        command="eval",
        local_args=[],
        gpu="L4",
        download_paths=[("artifacts/out.json", str(tmp_path / "out.json"))],
        env_file=str(tmp_path / "missing.env"),
    )
    assert ModalProvider().execute_job(job) == 2
    assert download_called is False


def test_modal_window_benchmark_and_recalibrate_dynamic_ckpt_sha_and_default_thr(tmp_path, monkeypatch):
    """Window-benchmark and recalibrate derive remote_vol_rel dynamically, verify /vol SHA-256, and default thr=0.60."""
    import inspect

    from asyncwatchnet.adapters.providers import modal as modal_provider

    # Default sqi_fallback_thr must be 0.60
    sig = inspect.signature(modal_provider.run_recalibrate_bestsqi_on_modal)
    assert sig.parameters["sqi_fallback_thr"].default == 0.60

    # Dynamic remote_vol_rel derivation
    assert modal_provider._resolve_modal_checkpoint_vol_rel("weights.v42/custom_v4_2.pt") == (
        "weights_v42",
        "custom_v4_2.pt",
        "weights_v42/custom_v4_2.pt",
    )
    assert modal_provider._resolve_modal_checkpoint_vol_rel("weights.v43/my_v43.pt") == (
        "weights_v43",
        "my_v43.pt",
        "weights_v43/my_v43.pt",
    )
    assert modal_provider._resolve_modal_checkpoint_vol_rel("weights.v44/asyncwatchnet_v4_3_clinical.pt") == (
        "weights_v44",
        "asyncwatchnet_v4_3_clinical.pt",
        "weights_v44/asyncwatchnet_v4_3_clinical.pt",
    )
    assert modal_provider._resolve_modal_volume_subdir("weights.v44", "weights_v43") == "weights_v44"
    assert modal_provider._resolve_modal_volume_subdir("/tmp/run/artifacts_v44", "artifacts") == "artifacts_v44"
    assert modal_provider._resolve_modal_volume_subdir("", "weights_v43") == "weights_v43"

    # In-worker SHA-256 verification fails loudly when /vol checkpoint bytes differ from local checkpoint
    local_ckpt = tmp_path / "custom_v4_2.pt"
    local_ckpt.write_bytes(b"good-local-checkpoint")
    corrupt_vol_ckpt = tmp_path / "corrupt_vol.pt"
    corrupt_vol_ckpt.write_bytes(b"corrupted-volume-bytes")

    _install_fake_modal_sdk(monkeypatch)
    monkeypatch.setattr(modal_provider, "_modal_volume_matches_local_file", lambda *_a, **_k: True)

    real_exists = os.path.exists
    real_open = open

    def _fake_exists(p):
        if str(p) == "/app/weights_v42/custom_v4_2.pt":
            return False
        if str(p) == "/vol/weights_v42/custom_v4_2.pt":
            return True
        return real_exists(p)

    def _fake_open(p, *a, **k):
        if str(p) == "/vol/weights_v42/custom_v4_2.pt":
            return real_open(corrupt_vol_ckpt, *a, **k)
        return real_open(p, *a, **k)

    monkeypatch.setattr(modal_provider.os.path, "exists", _fake_exists)
    monkeypatch.setattr("builtins.open", _fake_open)

    with pytest.raises(RuntimeError, match="SHA mismatch"):
        modal_provider.run_window_benchmark_on_modal(
            checkpoint_path=str(local_ckpt),
            out_artifacts_dir=str(tmp_path / "artifacts"),
            env_file=str(tmp_path / "missing.env"),
        )

    with pytest.raises(RuntimeError, match="SHA mismatch"):
        modal_provider.run_recalibrate_bestsqi_on_modal(
            checkpoint_path=str(local_ckpt),
            out_weights_dir=str(tmp_path / "weights"),
            out_artifacts_dir=str(tmp_path / "artifacts"),
            env_file=str(tmp_path / "missing.env"),
        )


