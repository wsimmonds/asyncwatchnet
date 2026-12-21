"""Google Cloud Platform (Vertex AI Custom Jobs + GCS FUSE persistent cache) compute provider.

Zero extra Python SDK dependencies: orchestrates serverless GPU/CPU batch jobs via the `gcloud` CLI so every
AsyncWatchNet command (`train`, `eval`, `audit`, `ingest`, etc.)
runs identically on GCP without lingering VM billing.

Key properties:
  - **Auto-shutdown guaranteed:** Vertex AI Custom Jobs tear down the GPU immediately upon completion or error.
  - **Persistent GCS FUSE volume (`/gcs/<bucket>`):** PhysioNet/MIMIC caches and per-epoch `.partial_*` checkpoints
    persist across runs and preemptions just like Modal's `/vol` volume.
  - **Spot VM support (`SPOT=1` / `--spot` / `GCP_SPOT=1`):** Cuts A100/H100/L4 GPU spend by ~60-70% while
    relying on per-epoch auto-resume on GCS.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ...ports.compute import (
    JobSpec,
    ProviderConfigError,
    TrainingConfig,
    TrainingProvider,
    is_placeholder_secret,
    load_env_file,
    normalize_gpu_tier,
)

DEFAULT_GCP_REGION = "us-central1"
DEFAULT_GCP_CONTAINER_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime"
DEFAULT_GCP_TIMEOUT_SECONDS = 14400

VERTEX_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "JOB_STATE_PARTIALLY_SUCCEEDED",
    }
)
VERTEX_NON_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_UNSPECIFIED",
        "JOB_STATE_QUEUED",
        "JOB_STATE_PENDING",
        "JOB_STATE_RUNNING",
        "JOB_STATE_CANCELLING",
        "JOB_STATE_PAUSED",
        "JOB_STATE_UPDATING",
    }
)
VERTEX_SPOT_RETRYABLE_STATES = frozenset(
    {
        "JOB_STATE_FAILED",
        "JOB_STATE_EXPIRED",
    }
)


@dataclass(frozen=True)
class GCPMachineSpec:
    """Resolved Vertex AI workerPoolSpec machine & accelerator configuration."""

    machine_type: str
    accelerator_type: Optional[str] = None
    accelerator_count: int = 0


# Logical GPU tier -> Vertex AI machine & accelerator mapping
_GCP_GPU_SPECS: Dict[Optional[str], GCPMachineSpec] = {
    None: GCPMachineSpec(machine_type="n2-standard-16", accelerator_type=None, accelerator_count=0),
    "T4": GCPMachineSpec(machine_type="n1-standard-8", accelerator_type="NVIDIA_TESLA_T4", accelerator_count=1),
    "L4": GCPMachineSpec(machine_type="g2-standard-12", accelerator_type="NVIDIA_L4", accelerator_count=1),
    "A100": GCPMachineSpec(machine_type="a2-highgpu-1g", accelerator_type="NVIDIA_TESLA_A100", accelerator_count=1),
    "A100-80GB": GCPMachineSpec(machine_type="a2-ultragpu-1g", accelerator_type="NVIDIA_A100_80GB", accelerator_count=1),
    "H100": GCPMachineSpec(machine_type="a3-highgpu-1g", accelerator_type="NVIDIA_H100_80GB", accelerator_count=1),
}


def resolve_gcp_machine_spec(gpu: Optional[str], memory_gb: int = 32) -> GCPMachineSpec:
    """Map a normalized logical GPU tier (`CPU`, `T4`, `L4`, `A100`, `A100-80GB`, `H100`) to a Vertex AI machine spec."""
    tier = normalize_gpu_tier(gpu)
    if tier not in _GCP_GPU_SPECS:
        supported = ", ".join(k for k in _GCP_GPU_SPECS if k is not None) + ", CPU"
        hint = (
            " (Note: B200/H200/A10G are Modal tiers; on GCP use A100, A100-80GB, H100, or L4.)"
            if tier in ("B200", "H200", "A10G")
            else ""
        )
        raise ProviderConfigError(
            f"Unsupported GCP GPU tier '{gpu}'. Supported GCP GPU tiers: {supported}.{hint}"
        )
    spec = _GCP_GPU_SPECS[tier]
    # Upgrade L4 host RAM cleanly when training workloads request >= 64 GiB host memory
    if tier == "L4" and int(memory_gb) >= 64:
        return GCPMachineSpec(machine_type="g2-standard-24", accelerator_type="NVIDIA_L4", accelerator_count=1)
    if tier is None and int(memory_gb) >= 64:
        return GCPMachineSpec(machine_type="n2-highmem-16", accelerator_type=None, accelerator_count=0)
    return spec


def _clean_bucket_name(raw_bucket: str) -> str:
    b = str(raw_bucket).strip()
    if b.startswith("gs://"):
        b = b[len("gs://") :]
    return b.strip("/")


def _sanitize_job_display_name(raw: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw).strip("-")
    return (clean or "asyncwatchnet-job")[:100]


def _check_gcloud_authenticated(gcloud_bin: str) -> bool:
    """Return True if gcloud currently has an active authenticated account."""
    try:
        res = subprocess.run(
            [gcloud_bin, "auth", "list", "--filter=status:ACTIVE", "--format=value(account)"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_gcp_env(env_file: str) -> Dict[str, str]:
    """Load `.env` (non-overriding) and extract GCP configuration dictionary."""
    load_env_file(env_file, override=False)
    return {
        "project": os.environ.get("GCP_PROJECT", "").strip() or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip(),
        "region": os.environ.get("GCP_REGION", "").strip() or DEFAULT_GCP_REGION,
        "bucket": _clean_bucket_name(os.environ.get("GCP_GCS_BUCKET", "").strip()),
        "credentials": os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip(),
        "service_account": os.environ.get("GCP_SERVICE_ACCOUNT", "").strip(),
        "container_image": os.environ.get("GCP_CONTAINER_IMAGE", "").strip() or DEFAULT_GCP_CONTAINER_IMAGE,
        "default_gpu": os.environ.get("GCP_GPU", "").strip(),
        "spot_env": os.environ.get("GCP_SPOT", "").strip().lower() in ("1", "true", "yes"),
    }


def _find_repo_root() -> str:
    """Locate repository root containing `pyproject.toml` and `src/asyncwatchnet`."""
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.abspath(os.path.join(here, "..", "..", ".."))
    if os.path.exists(os.path.join(cand, "pyproject.toml")) and os.path.isdir(os.path.join(cand, "src", "asyncwatchnet")):
        return cand
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, "pyproject.toml")) and os.path.isdir(os.path.join(cwd, "src", "asyncwatchnet")):
        return cwd
    raise ProviderConfigError(
        "Could not locate asyncwatchnet repository root (`pyproject.toml` + `src/asyncwatchnet`) to bundle for GCP."
    )


def build_gcp_remote_bootstrap_script(
    bucket: str,
    bundle_rel_path: str,
    command: str,
    remote_local_args: Sequence[str],
    extra_pip: Sequence[str] = ("scipy>=1.14,<2", "pandas>=2.2,<3", "pyarrow>=17.0,<22"),
) -> str:
    """Build deterministic shell bootstrap script executed inside the Vertex AI PyTorch container."""
    gcs_root = f"/gcs/{_clean_bucket_name(bucket)}"
    bundle_fuse = f"{gcs_root}/{bundle_rel_path.lstrip('/')}"
    pip_pkgs = " ".join(shlex.quote(p) for p in extra_pip)
    cmd_args = " ".join(shlex.quote(a) for a in remote_local_args)
    return (
        "set -euo pipefail\n"
        f"echo '[gcp-worker] GCS FUSE root: {gcs_root}'\n"
        "mkdir -p /tmp/awn_work\n"
        f"tar -xzf {shlex.quote(bundle_fuse)} -C /tmp/awn_work\n"
        "cd /tmp/awn_work\n"
        f"python3 -m pip install -q {pip_pkgs}\n"
        "python3 -m pip install -q --no-deps --no-build-isolation -e /tmp/awn_work\n"
        f"mkdir -p {shlex.quote(gcs_root + '/cache')} {shlex.quote(gcs_root + '/artifacts')}\n"
        f"echo '[gcp-worker] Running: asyncwatchnet {command} --provider local {cmd_args}'\n"
        f"exec asyncwatchnet {shlex.quote(command)} --provider local {cmd_args}\n"
    )


def build_vertex_custom_job_config(
    *,
    bucket: str,
    bundle_rel_path: str,
    command: str,
    remote_local_args: Sequence[str],
    gpu: Optional[str],
    memory_gb: int = 32,
    timeout_s: int = DEFAULT_GCP_TIMEOUT_SECONDS,
    spot: bool = False,
    container_image: str = DEFAULT_GCP_CONTAINER_IMAGE,
    service_account: str = "",
) -> Dict[str, Any]:
    """Construct exact Vertex AI `CustomJob` JSON/YAML payload (`jobSpec`) for `gcloud ai custom-jobs create --config`."""
    mspec = resolve_gcp_machine_spec(gpu, memory_gb=memory_gb)
    machine_spec_dict: Dict[str, Any] = {"machineType": mspec.machine_type}
    if mspec.accelerator_type and mspec.accelerator_count > 0:
        machine_spec_dict["acceleratorType"] = mspec.accelerator_type
        machine_spec_dict["acceleratorCount"] = int(mspec.accelerator_count)

    bootstrap = build_gcp_remote_bootstrap_script(
        bucket=bucket,
        bundle_rel_path=bundle_rel_path,
        command=command,
        remote_local_args=remote_local_args,
    )

    spec: Dict[str, Any] = {
        "workerPoolSpecs": [
            {
                "machineSpec": machine_spec_dict,
                "replicaCount": 1,
                "diskSpec": {
                    "bootDiskType": "pd-ssd",
                    "bootDiskSizeGb": 150,
                },
                "containerSpec": {
                    "imageUri": container_image,
                    "command": ["bash", "-lc"],
                    "args": [bootstrap],
                    "env": [
                        {"name": "PYTHONUNBUFFERED", "value": "1"},
                        {"name": "TRITON_DEFAULT_FP_FUSION", "value": "0"},
                    ],
                },
            }
        ],
        "scheduling": {
            "timeout": f"{int(timeout_s)}s",
            "strategy": "SPOT" if spot else "STANDARD",
        },
    }
    if service_account:
        spec["serviceAccount"] = service_account
    return spec


def rewrite_args_for_gcp_fuse(
    local_args: Sequence[str],
    bucket: str,
    uploaded_rel_map: Dict[str, str],
) -> List[str]:
    """Rewrite local `--cache-dir`, `--out-dir`, `--out-weights-dir`, `--weights-dir`, and checkpoint paths to GCS FUSE / workspace paths."""
    gcs_root = f"/gcs/{_clean_bucket_name(bucket)}"
    out: List[str] = []
    i = 0
    args_list = list(local_args)
    while i < len(args_list):
        tok = args_list[i]
        if tok in ("--cache-dir",) and i + 1 < len(args_list):
            out.extend([tok, f"{gcs_root}/cache"])
            i += 2
            continue
        if tok in ("--packed-dir",) and i + 1 < len(args_list):
            out.extend([tok, f"{gcs_root}/cache/mimic_iv_ecg_250hz_5lead"])
            i += 2
            continue
        if tok in ("--out-dir",) and i + 1 < len(args_list):
            out.extend([tok, f"{gcs_root}/artifacts"])
            i += 2
            continue
        if tok in ("--out-weights-dir",) and i + 1 < len(args_list):
            # Map local e.g. `weights.v3` -> `/gcs/<bucket>/weights_v3`
            base = os.path.basename(os.path.normpath(args_list[i + 1])).replace(".", "_")
            out.extend([tok, f"{gcs_root}/{base}"])
            i += 2
            continue
        if tok == "--weights-dir" and i + 1 < len(args_list):
            abs_p = os.path.abspath(args_list[i + 1])
            if abs_p in uploaded_rel_map:
                out.extend([tok, f"/tmp/awn_work/{uploaded_rel_map[abs_p]}"])
            else:
                out.extend([tok, "/tmp/awn_work/weights"])
            i += 2
            continue
        if (tok == "--checkpoint" or tok.endswith("-ckpt")) and i + 1 < len(args_list):
            local_ck = args_list[i + 1]
            abs_ck = os.path.abspath(local_ck)
            # Prefer GCS persistent checkpoint if present, else fall back to uploaded bundle copy
            ck_dir = os.path.basename(os.path.dirname(os.path.normpath(local_ck))).replace(".", "_")
            ck_file = os.path.basename(local_ck)
            if abs_ck in uploaded_rel_map:
                out.extend([tok, f"/tmp/awn_work/{uploaded_rel_map[abs_ck]}"])
            elif ck_dir and ck_file:
                out.extend([tok, f"{gcs_root}/{ck_dir}/{ck_file}"])
            else:
                out.extend([tok, local_ck])
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


@contextlib.contextmanager
def _sigterm_to_keyboard_interrupt() -> Iterator[None]:
    """Convert SIGTERM into KeyboardInterrupt on the main thread so remote jobs are cancelled cleanly."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


def _describe_vertex_job_state(gcloud_bin: str, job_name: str, project: str, region: str) -> str:
    """Query current Vertex AI CustomJob state string via `gcloud ai custom-jobs describe`."""
    try:
        desc = subprocess.run(
            [
                gcloud_bin,
                "ai",
                "custom-jobs",
                "describe",
                job_name,
                f"--project={project}",
                f"--region={region}",
                "--format=value(state)",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ""
    return (getattr(desc, "stdout", "") or "").strip()


def _poll_vertex_job_until_terminal(
    gcloud_bin: str,
    job_name: str,
    project: str,
    region: str,
    *,
    initial_interval_s: float = 5.0,
    max_interval_s: float = 30.0,
    max_wait_s: float = DEFAULT_GCP_TIMEOUT_SECONDS + 300,
) -> str:
    """Poll Vertex AI CustomJob state with bounded backoff until a terminal state is reached."""
    interval_s = max(float(initial_interval_s), 0.0)
    cap_s = max(float(max_interval_s), interval_s)
    deadline = time.monotonic() + max(float(max_wait_s), 1.0)

    while True:
        state = _describe_vertex_job_state(gcloud_bin, job_name, project, region)
        if state in VERTEX_TERMINAL_STATES:
            return state
        if state and state not in VERTEX_NON_TERMINAL_STATES:
            raise RuntimeError(f"Vertex AI job '{job_name}' returned unrecognized state '{state}'.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting for Vertex AI job '{job_name}' to reach a terminal state (last state: '{state or 'UNKNOWN'}')."
            )
        sleep_s = min(interval_s, remaining)
        print(
            f"[asyncwatchnet-gcp] Job '{job_name}' still in non-terminal state '{state or 'UNKNOWN'}'; "
            f"polling again in {sleep_s:.1f}s...",
            flush=True,
        )
        time.sleep(sleep_s)
        interval_s = min(interval_s * 2.0, cap_s) if interval_s > 0 else 0.0


class VertexJobLifecycleState(str, Enum):
    """Explicit lifecycle states for a single Vertex AI CustomJob attempt."""

    IDLE = "idle"
    SUBMITTING = "submitting"
    STREAMING = "streaming"
    POLLING = "polling"
    SUCCEEDED = "succeeded"
    RETRY_SPOT = "retry_spot"
    FAILED = "failed"
    CANCELLED = "cancelled"


def _find_vertex_job_name_by_display_name(
    gcloud_bin: str,
    display_name: str,
    project: str,
    region: str,
) -> Optional[str]:
    """Resolve the newest Vertex AI CustomJob resource name matching a unique `display_name`."""
    try:
        res = subprocess.run(
            [
                gcloud_bin,
                "ai",
                "custom-jobs",
                "list",
                f"--project={project}",
                f"--region={region}",
                f'--filter=displayName="{display_name}" AND state!="JOB_STATE_SUCCEEDED" AND state!="JOB_STATE_FAILED" AND state!="JOB_STATE_CANCELLED" AND state!="JOB_STATE_EXPIRED"',
                "--sort-by=~createTime",
                "--limit=1",
                "--format=value(name)",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(res, "returncode", 1) != 0:
        return None
    lines = [ln.strip() for ln in (getattr(res, "stdout", "") or "").splitlines() if ln.strip()]
    return lines[0] if lines else None


def _cancel_vertex_job(
    gcloud_bin: str,
    job_name: str,
    project: str,
    region: str,
    *,
    reason: str = "Interrupt received",
) -> None:
    """Best-effort cancellation of a running Vertex AI CustomJob to prevent orphaned GPU billing."""
    print(f"[asyncwatchnet-gcp] {reason}; cancelling remote Vertex AI job '{job_name}'...", flush=True)
    try:
        res = subprocess.run(
            [gcloud_bin, "ai", "custom-jobs", "cancel", job_name, f"--project={project}", f"--region={region}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode != 0:
            detail = (getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()
            print(
                f"[asyncwatchnet-gcp] Warning: cancel command exited {res.returncode}: {detail}",
                flush=True,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[asyncwatchnet-gcp] Warning: failed to cancel Vertex AI job '{job_name}': {exc}", flush=True)


class GCPProvider(TrainingProvider):
    """Serverless Google Cloud Vertex AI Custom Job provider with GCS FUSE persistent caching & Spot VM support."""

    name = "gcp"
    description = "Google Cloud Vertex AI Custom Jobs (L4/A100/A100-80GB/H100/CPU, GCS FUSE cache, Spot VMs)"

    def _validate_env_and_cli(self, env_file: str, gpu: Optional[str], memory_gb: int = 32) -> Dict[str, Any]:
        cfg = _resolve_gcp_env(env_file)
        gcloud_bin = shutil.which("gcloud")
        if not gcloud_bin:
            raise ProviderConfigError(
                "GCP provider requires the Google Cloud CLI (`gcloud`), which was not found on PATH.\n"
                "Install it via: `brew install --cask google-cloud-sdk` (macOS) or https://cloud.google.com/sdk/docs/install"
            )

        missing: List[str] = []
        if is_placeholder_secret(cfg["project"]):
            missing.append("GCP_PROJECT=<your-gcp-project-id>")
        if is_placeholder_secret(cfg["bucket"]):
            missing.append("GCP_GCS_BUCKET=<your-gcs-bucket-name>")
        if missing:
            raise ProviderConfigError(
                "GCP compute requires project and GCS bucket configuration in `.env` (or shell environment).\n"
                f"Missing or placeholder values: {', '.join(missing)}\n\n"
                "Quick 3-step GCP setup:\n"
                "  1. Copy template: `cp .env.example .env` and set `GCP_PROJECT`, `GCP_REGION`, and `GCP_GCS_BUCKET`.\n"
                "  2. Create a persistent bucket once: `gcloud storage buckets create gs://<bucket> --location=us-central1`\n"
                "  3. Authenticate via EITHER `gcloud auth login` OR setting `GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json`.\n"
                "  4. Launch: `make train PROVIDER=gcp GPU=A100` (or `GPU=L4 SPOT=1`)."
            )

        cred_path = cfg["credentials"]
        if cred_path:
            if is_placeholder_secret(cred_path) or not os.path.exists(cred_path):
                raise ProviderConfigError(
                    f"GOOGLE_APPLICATION_CREDENTIALS points to '{cred_path}', which does not exist or is a placeholder.\n"
                    "Set it to a valid GCP Service Account JSON key path, or unset it to use `gcloud auth login`."
                )
        elif not _check_gcloud_authenticated(gcloud_bin):
            raise ProviderConfigError(
                "No active GCP authentication found.\n"
                "Either run `gcloud auth login` (and `gcloud auth application-default login`), "
                "or set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json` in `.env`."
            )

        resolved_gpu = gpu if gpu is not None else (cfg["default_gpu"] or None)
        mspec = resolve_gcp_machine_spec(resolved_gpu, memory_gb=memory_gb)
        cfg["gcloud_bin"] = gcloud_bin
        cfg["resolved_gpu"] = normalize_gpu_tier(resolved_gpu)
        cfg["machine_spec"] = mspec
        return cfg

    def validate(self, config: TrainingConfig) -> None:
        self._validate_env_and_cli(config.env_file, gpu=config.gpu, memory_gb=32)

    def _activate_sa_if_configured(self, gcloud_bin: str, cred_path: str) -> None:
        if cred_path:
            subprocess.run(
                [gcloud_bin, "auth", "activate-service-account", f"--key-file={cred_path}"],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )

    def _stage_bundle_to_gcs(
        self,
        gcloud_bin: str,
        bucket: str,
        run_id: str,
        upload_paths: Dict[str, str],
    ) -> Tuple[str, Dict[str, str]]:
        """Package `src/asyncwatchnet`, `pyproject.toml`, and optional weights into a tarball on GCS."""
        repo_root = _find_repo_root()
        bundle_rel = f"runs/{run_id}/bundle.tar.gz"
        uploaded_rel_map: Dict[str, str] = {}

        with tempfile.TemporaryDirectory(prefix="awn_gcp_bundle_") as td:
            tar_path = os.path.join(td, "bundle.tar.gz")
            with tarfile.open(tar_path, "w:gz") as tf:
                for rel in ("pyproject.toml", "README.md", "LICENSE"):
                    p = os.path.join(repo_root, rel)
                    if os.path.exists(p):
                        tf.add(p, arcname=rel)
                src_dir = os.path.join(repo_root, "src", "asyncwatchnet")
                tf.add(
                    src_dir,
                    arcname="src/asyncwatchnet",
                    filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc")) else ti,
                )
                for local_p, arc_rel in upload_paths.items():
                    abs_p = os.path.abspath(local_p)
                    if os.path.exists(abs_p):
                        tf.add(abs_p, arcname=arc_rel)
                        uploaded_rel_map[abs_p] = arc_rel

            gcs_uri = f"gs://{bucket}/{bundle_rel}"
            print(f"[asyncwatchnet-gcp] Uploading workspace bundle -> {gcs_uri}", flush=True)
            subprocess.run([gcloud_bin, "storage", "cp", tar_path, gcs_uri], check=True, timeout=300)
        return bundle_rel, uploaded_rel_map

    def _submit_and_wait_vertex_job(
        self,
        *,
        gcloud_bin: str,
        project: str,
        region: str,
        display_name: str,
        cfg_path: str,
        timeout_s: int,
        use_spot: bool,
        max_spot_retries: int,
    ) -> None:
        """Submit a Vertex AI CustomJob, stream logs with bounded timeout, poll to terminal state, and retry Spot preemptions."""
        max_attempts = (1 + max(int(max_spot_retries), 0)) if use_spot else 1
        with _sigterm_to_keyboard_interrupt():
            for attempt in range(1, max_attempts + 1):
                attempt_display = (
                    display_name
                    if attempt == 1
                    else _sanitize_job_display_name(f"{display_name}-retry{attempt - 1}")
                )
                create_cmd = [
                    gcloud_bin, "ai", "custom-jobs", "create",
                    f"--project={project}",
                    f"--region={region}",
                    f"--display-name={attempt_display}",
                    f"--config={cfg_path}",
                    "--format=json",
                ]
                job_name: Optional[str] = None
                lifecycle_state = VertexJobLifecycleState.SUBMITTING
                try:
                    print(
                        f"[asyncwatchnet-gcp] Submitting Vertex AI CustomJob '{attempt_display}' "
                        f"(attempt {attempt}/{max_attempts})...",
                        flush=True,
                    )
                    res = subprocess.run(create_cmd, capture_output=True, text=True, check=False, timeout=60)
                    if res.returncode != 0:
                        lifecycle_state = VertexJobLifecycleState.FAILED
                        raise ProviderConfigError(f"Failed to submit Vertex AI CustomJob:\n{res.stderr.strip()}")
                    job_meta = json.loads(res.stdout)
                    job_name = job_meta["name"]
                    lifecycle_state = VertexJobLifecycleState.STREAMING
                    print(
                        f"[asyncwatchnet-gcp] Job created: {job_name}\n[asyncwatchnet-gcp] Streaming live logs...",
                        flush=True,
                    )
                    try:
                        subprocess.run(
                            [gcloud_bin, "ai", "custom-jobs", "stream-logs", job_name, f"--project={project}", f"--region={region}"],
                            timeout=max(float(timeout_s), 1.0),
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        print(
                            f"[asyncwatchnet-gcp] Log stream timed out after {timeout_s}s; polling Vertex AI state...",
                            flush=True,
                        )
                    lifecycle_state = VertexJobLifecycleState.POLLING
                    state = _poll_vertex_job_until_terminal(
                        gcloud_bin,
                        job_name,
                        project,
                        region,
                        max_wait_s=float(timeout_s) + 300.0,
                    )
                except (KeyboardInterrupt, TimeoutError, subprocess.TimeoutExpired) as exc:
                    prev_state = lifecycle_state
                    lifecycle_state = VertexJobLifecycleState.CANCELLED
                    cancel_target = job_name
                    if cancel_target is None:
                        cancel_target = _find_vertex_job_name_by_display_name(
                            gcloud_bin, attempt_display, project, region
                        )
                    if cancel_target is not None:
                        reason = (
                            "Interrupt received"
                            if isinstance(exc, KeyboardInterrupt)
                            else f"Timeout during {prev_state.value}"
                        )
                        _cancel_vertex_job(gcloud_bin, cancel_target, project, region, reason=reason)
                    raise

                print(f"[asyncwatchnet-gcp] Terminal Vertex AI job state: {state}", flush=True)
                if state == "JOB_STATE_SUCCEEDED":
                    lifecycle_state = VertexJobLifecycleState.SUCCEEDED
                    return
                if use_spot and state in VERTEX_SPOT_RETRYABLE_STATES and attempt < max_attempts:
                    lifecycle_state = VertexJobLifecycleState.RETRY_SPOT
                    print(
                        f"[asyncwatchnet-gcp] Spot job '{job_name}' ended in '{state}' (possible preemption); "
                        f"resubmitting ({attempt}/{max_attempts - 1})...",
                        flush=True,
                    )
                    continue
                lifecycle_state = VertexJobLifecycleState.FAILED
                raise RuntimeError(f"Vertex AI job '{job_name}' ended in state '{state}'.")

    def execute_job(self, job: JobSpec, *, max_spot_retries: int = 2) -> int:
        cfg = self._validate_env_and_cli(job.env_file, gpu=job.gpu, memory_gb=job.memory_gb)
        gcloud_bin = cfg["gcloud_bin"]
        project = cfg["project"]
        region = cfg["region"]
        bucket = cfg["bucket"]
        use_spot = bool(job.spot or cfg["spot_env"])
        mspec: GCPMachineSpec = cfg["machine_spec"]

        self._activate_sa_if_configured(gcloud_bin, cfg["credentials"])
        unique_suffix = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
        run_id = f"{_sanitize_job_display_name(job.command)}-{unique_suffix}"
        base_display = _sanitize_job_display_name(job.display_name or f"asyncwatchnet-{job.command}")
        display_name = _sanitize_job_display_name(f"{base_display}-{unique_suffix}")

        print(
            f"[asyncwatchnet] provider='gcp' | command='{job.command}' | project='{project}' | region='{region}' | "
            f"machine='{mspec.machine_type}' | gpu='{mspec.accelerator_type or 'CPU'}' | "
            f"strategy='{'SPOT' if use_spot else 'STANDARD'}' | bucket='gs://{bucket}'",
            flush=True,
        )

        bundle_rel, uploaded_rel_map = self._stage_bundle_to_gcs(gcloud_bin, bucket, run_id, job.upload_paths)
        remote_args = rewrite_args_for_gcp_fuse(job.local_args, bucket, uploaded_rel_map)
        job_cfg = build_vertex_custom_job_config(
            bucket=bucket,
            bundle_rel_path=bundle_rel,
            command=job.command,
            remote_local_args=remote_args,
            gpu=cfg["resolved_gpu"],
            memory_gb=job.memory_gb,
            timeout_s=job.timeout_s,
            spot=use_spot,
            container_image=cfg["container_image"],
            service_account=cfg["service_account"],
        )

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(job_cfg, tf, indent=2)
            cfg_path = tf.name

        try:
            self._submit_and_wait_vertex_job(
                gcloud_bin=gcloud_bin,
                project=project,
                region=region,
                display_name=display_name,
                cfg_path=cfg_path,
                timeout_s=job.timeout_s,
                use_spot=use_spot,
                max_spot_retries=max_spot_retries,
            )
        finally:
            if os.path.exists(cfg_path):
                os.remove(cfg_path)

        # Pull requested artifacts/checkpoints back from GCS to local workspace (fail loudly on error)
        for remote_rel, local_dest in job.download_paths:
            gcs_src = f"gs://{bucket}/{remote_rel.lstrip('/')}"
            os.makedirs(os.path.dirname(os.path.abspath(local_dest)), exist_ok=True)
            print(f"[asyncwatchnet-gcp] Downloading {gcs_src} -> {local_dest}", flush=True)
            dl = subprocess.run(
                [gcloud_bin, "storage", "cp", gcs_src, local_dest],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            if dl.returncode != 0:
                detail = (getattr(dl, "stderr", "") or getattr(dl, "stdout", "") or "").strip()
                raise RuntimeError(
                    f"Failed to download required GCS artifact '{gcs_src}' -> '{local_dest}' "
                    f"(exit code {dl.returncode}): {detail}"
                )
        return 0

    def run(self, config: TrainingConfig) -> List[str]:
        """Run v1 8-seed training on GCP Vertex AI via generic `execute_job`."""
        local_args = [
            "--target", config.target,
            "--cache-dir", config.cache_dir,
            "--out-dir", config.out_dir,
        ]
        if not config.resume:
            local_args.append("--no-resume")
        job = JobSpec(
            command="train",
            local_args=local_args,
            gpu=config.gpu or "L4",
            memory_gb=32,
            timeout_s=7200,
            env_file=config.env_file,
            spot=config.spot,
            display_name=f"asyncwatchnet-train-{config.target}",
        )
        self.execute_job(job)
        return [os.path.abspath(config.out_dir)]
