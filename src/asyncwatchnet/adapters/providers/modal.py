"""Modal cloud GPU training provider: cheap CPU cache pre-warm + parallel N-GPU .map() seed fan-out + auto-resume."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import time
from typing import List, Optional

from ...app.runtime import ProgressBar
from ...ports.compute import (
    JobSpec,
    ProviderConfigError,
    TrainingConfig,
    TrainingProvider,
    is_placeholder_secret,
    load_env_file,
    normalize_gpu_tier,
)

_MODAL_SETUP_HELP = """\
Modal training requires API credentials (`MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`).

Quick setup (takes ~30 seconds):
  1. Copy the template environment file:
       cp .env.example .env

  2. Create or copy a Modal token at https://modal.com/settings/tokens
     (or run `uv run --extra modal modal token new`) and fill in `.env`:
       MODAL_TOKEN_ID=ak-...
       MODAL_TOKEN_SECRET=as-...
       MODAL_GPU=L4

  3. Re-run cloud GPU training:
       make train-modal

Tip: You can override the GPU per run, e.g. `make train-modal MODAL_GPU=A10` (or `L4`, `L40S`, `A100`).
     By default training runs on a single GPU; pass `--parallel` (or `make train-modal-parallel`) to fan out seeds across GPUs.
     Already-exported shell env vars or `~/.modal.toml` are also detected automatically.
"""


def _has_modal_toml() -> bool:
    return os.path.exists(os.path.expanduser("~/.modal.toml"))


def _local_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_modal_volume_subdir(local_dir: str, default: str) -> str:
    """Derive a clean single-segment Modal Volume subdirectory name from a local output directory."""
    if not local_dir or not local_dir.strip():
        return default
    base = os.path.basename(os.path.normpath(local_dir.strip()))
    if not base or base in (".", ".."):
        return default
    sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", base.replace(".", "_")).strip("_")
    return sanitized or default


def _resolve_modal_checkpoint_vol_rel(checkpoint_path: str) -> tuple[str, str, str]:
    """Derive `(vol_wdir, ckpt_base, remote_vol_rel)` dynamically from `checkpoint_path`."""
    ckpt_base = os.path.basename(checkpoint_path) if checkpoint_path else "asyncwatchnet_v4_3_clinical.pt"
    parent_base = os.path.basename(os.path.dirname(os.path.normpath(checkpoint_path))) if checkpoint_path else ""
    if parent_base.lower().startswith("weights"):
        vol_wdir = _resolve_modal_volume_subdir(parent_base, "weights_v43")
        return vol_wdir, ckpt_base, f"{vol_wdir}/{ckpt_base}"
    low = ckpt_base.lower()
    if "v4_4" in low or "v44" in low:
        vol_wdir = "weights_v44"
    elif "v4_3" in low or "v43" in low:
        vol_wdir = "weights_v43"
    elif "v4_2" in low or "v42" in low:
        vol_wdir = "weights_v42"
    elif "v4_1" in low or "v41" in low:
        vol_wdir = "weights_v41"
    else:
        vol_wdir = "weights_v4"
    return vol_wdir, ckpt_base, f"{vol_wdir}/{ckpt_base}"


def _read_modal_volume_sha256_sidecar(vol, remote_rel: str) -> Optional[str]:
    """Read `<remote_rel>.sha256` sidecar from Modal Volume and return lowercase 64-hex digest, or None."""
    sidecar_rel = f"{remote_rel.strip('/')}.sha256"
    try:
        raw = b"".join(vol.read_file(sidecar_rel))
    except (OSError, RuntimeError, ValueError, KeyError, FileNotFoundError):
        return None
    except Exception:  # noqa: BLE001
        return None
    tokens = raw.decode("utf-8", errors="replace").strip().split()
    if not tokens:
        return None
    digest = tokens[0].lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return None
    return digest


def _modal_volume_matches_local_file(vol, remote_rel: str, local_path: str) -> bool:
    """Return True only if `remote_rel` exists on `vol` with matching byte size AND verified `.sha256` sidecar."""
    if not local_path or not os.path.isfile(local_path):
        return False
    try:
        local_sz = os.path.getsize(local_path)
        parent = os.path.dirname(remote_rel).strip("/")
        target_rel = remote_rel.strip("/")
        entries = vol.listdir(parent) if parent else vol.listdir("/")
        size_matched = False
        for ent in entries:
            ent_path = str(getattr(ent, "path", "")).strip("/")
            ent_sz = int(getattr(ent, "size", -1))
            if (ent_path == target_rel or os.path.basename(ent_path) == os.path.basename(target_rel)) and ent_sz == local_sz:
                size_matched = True
                break
        if not size_matched:
            return False
        remote_sha = _read_modal_volume_sha256_sidecar(vol, target_rel)
        if remote_sha is None:
            return False
        return remote_sha == _local_file_sha256(local_path).lower()
    except (OSError, RuntimeError, ValueError):
        return False
    except Exception:  # noqa: BLE001
        return False


def _download_from_modal_volume(vol, remote_rel: str, local_dest: str, max_attempts: int = 4) -> str:
    os.makedirs(os.path.dirname(local_dest) or ".", exist_ok=True)
    tmp = f"{local_dest}.part.{os.getpid()}"
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with open(tmp, "wb") as f, ProgressBar(total=0, desc=f"Pull {os.path.basename(local_dest)} from Modal", is_bytes=True) as pbar:
                for chunk in vol.read_file(remote_rel):
                    f.write(chunk)
                    pbar.update(len(chunk))
            os.replace(tmp, local_dest)
            return local_dest
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if os.path.exists(tmp):
                with contextlib.suppress(OSError):
                    os.remove(tmp)
            if attempt < max_attempts:
                wait_s = 2.0 * (2 ** (attempt - 1))
                print(
                    f"[asyncwatchnet-modal] Retry {attempt}/{max_attempts - 1} pulling '{remote_rel}' in {wait_s:.0f}s ({exc})...",
                    flush=True,
                )
                time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def pull_artifacts_from_modal(out_dir: str = "artifacts", env_file: str = ".env") -> List[str]:
    """Pull already-committed `v4.3` remediation/Pareto/baseline/ablation JSON artifacts from Modal Volume (zero GPU)."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_dir, gpu=None, env_file=env_file))
    import modal

    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    vol = modal.Volume.from_name(volume_name, create_if_missing=False)
    candidates = [
        "asyncwatchnet_v4_3_remediation_supplement.json",
        "asyncwatchnet_v4_3_lead_pareto.json",
        "asyncwatchnet_v4_3_external_baselines.json",
        "asyncwatchnet_v4_3_single_factor_ablations.json",
    ]
    pulled: List[str] = []
    for fname in candidates:
        remote_rel = f"artifacts/{fname}"
        local_dest = os.path.join(out_dir, fname)
        try:
            entries = vol.listdir("artifacts")
            if not any(os.path.basename(e.path.rstrip("/")) == fname for e in entries):
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"[note] Could not list /vol/artifacts ({exc}); attempting direct pull", flush=True)
        try:
            _download_from_modal_volume(vol, remote_rel, local_dest)
            pulled.append(local_dest)
            print(f"[OK] Pulled '/vol/{remote_rel}' -> '{local_dest}'", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] '{remote_rel}' not yet on Modal Volume or unreadable ({exc})", flush=True)

    # Also check `/vol/weights_v43_experiments/v43_exp_pareto_*.pt` so partial 1L..5L runs can assemble JSON directly!
    pareto_json = os.path.join(out_dir, "asyncwatchnet_v4_3_lead_pareto.json")
    if pareto_json not in pulled:
        try:
            import json
            import tempfile

            import torch

            w_entries = vol.listdir("weights_v43_experiments")
            pt_names = sorted(
                os.path.basename(e.path.rstrip("/"))
                for e in w_entries
                if os.path.basename(e.path.rstrip("/")).startswith("v43_exp_pareto_")
                and os.path.basename(e.path.rstrip("/")).endswith(".pt")
            )
            if pt_names:
                assembled = {}
                with tempfile.TemporaryDirectory() as td:
                    for ptn in pt_names:
                        loc_pt = os.path.join(td, ptn)
                        _download_from_modal_volume(vol, f"weights_v43_experiments/{ptn}", loc_pt)
                        ck = torch.load(loc_pt, map_location="cpu", weights_only=False)
                        cfg_name = ptn.replace("v43_exp_pareto_", "").replace(".pt", "")
                        if "summary" in ck:
                            summ = dict(ck["summary"])
                            k_str = cfg_name.split("L_", 1)[0]
                            k = int(k_str) if k_str.isdigit() else 0
                            summ["n_sequential_scans"] = 0 if k == 12 else k
                            if 0 < k < 12:
                                summ["est_acquisition_time_sec"] = round(20.0 * k, 1)
                                summ["est_emergency_stemi_completion_prob"] = round(0.754 ** k, 3)
                            assembled[cfg_name] = summ
                if assembled:
                    os.makedirs(out_dir, exist_ok=True)
                    rep = {
                        "suite": "AsyncWatchNet-v4.3 Sequential Lead-Count Stopping-Point Pareto (1L..5L Partial Sweep)",
                        "results": assembled,
                    }
                    with open(pareto_json, "w", encoding="utf-8") as fh:
                        json.dump(rep, fh, indent=2)
                    pulled.append(pareto_json)
                    print(
                        f"[OK] Assembled {len(assembled)} completed Pareto checkpoints ({list(assembled.keys())}) -> '{pareto_json}'",
                        flush=True,
                    )
            else:
                print(
                    "[NOTE] No externally flushed 'weights_v43_experiments/v43_exp_pareto_*.pt' files visible on Modal Volume yet "
                    "(Volume v1 buffers writes inside the running container until vol.commit() on container exit).",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[NOTE] Could not list 'weights_v43_experiments' on Modal Volume yet ({exc}).", flush=True)
    return pulled


class ModalProvider(TrainingProvider):
    name = "modal"
    description = "Modal serverless cloud GPU training with parallel seed fan-out, fused CUDA AdamW, and Volume auto-resume"

    def validate(self, config: TrainingConfig) -> None:
        env_found, _ = load_env_file(config.env_file, override=False)
        token_id = os.environ.get("MODAL_TOKEN_ID")
        token_secret = os.environ.get("MODAL_TOKEN_SECRET")

        has_valid_env_tokens = (not is_placeholder_secret(token_id)) and (not is_placeholder_secret(token_secret))
        if not has_valid_env_tokens and not _has_modal_toml():
            reason = (
                f"No `{config.env_file}` file found and no `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` set in environment."
                if not env_found
                else f"`{config.env_file}` was loaded, but `MODAL_TOKEN_ID` or `MODAL_TOKEN_SECRET` is missing or still set to a placeholder."
            )
            raise ProviderConfigError(f"[modal] {reason}\n\n{_MODAL_SETUP_HELP}")

        try:
            import modal  # noqa: F401
        except ImportError as exc:
            raise ProviderConfigError(
                "[modal] The optional `modal` SDK is not installed in this environment.\n\n"
                "Install it with uv:\n"
                "  uv sync --frozen --extra modal\n"
                "Or simply run:\n"
                "  make train-modal"
            ) from exc

    def run(self, config: TrainingConfig) -> List[str]:
        raise ProviderConfigError("Use `execute_job(JobSpec)` or CLI subcommands (`train`, `eval`, etc.).")

    def execute_job(self, job: JobSpec) -> int:
        """Execute any generic AsyncWatchNet CLI command (`train`, `eval`, `audit`, etc.) on Modal serverless compute."""
        self.validate(TrainingConfig(out_dir="artifacts", gpu=job.gpu, env_file=job.env_file))
        import modal

        resolved_gpu = normalize_gpu_tier(job.gpu)
        volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
        app_name = f"asyncwatchnet-{job.command}"

        img_builder = (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("build-essential")
            .uv_pip_install(
                "torch>=2.6.0,<3",
                "numpy>=2.1,<3",
                "scipy>=1.14,<2",
                "pandas>=2.2,<3",
                "pyarrow>=17.0,<22",
            )
            .env({"TRITON_DEFAULT_FP_FUSION": "0"})
        )
        vol = modal.Volume.from_name(volume_name, create_if_missing=True)
        uploaded_map: dict[str, str] = {}
        for local_p, arc_rel in job.upload_paths.items():
            abs_p = os.path.abspath(local_p)
            if os.path.isdir(abs_p):
                img_builder = img_builder.add_local_dir(abs_p, remote_path=f"/app/{arc_rel}")
                uploaded_map[abs_p] = f"/app/{arc_rel}"
            elif os.path.isfile(abs_p):
                if _modal_volume_matches_local_file(vol, arc_rel, abs_p):
                    print(f"[asyncwatchnet] Reusing '{arc_rel}' already on Modal Volume (0 MB upload)", flush=True)
                    uploaded_map[abs_p] = f"/vol/{arc_rel}"
                else:
                    img_builder = img_builder.add_local_file(abs_p, remote_path=f"/app/{arc_rel}")
                    uploaded_map[abs_p] = f"/app/{arc_rel}"
        image = img_builder.add_local_python_source("asyncwatchnet")

        app = modal.App(app_name, image=image)

        remote_args: List[str] = []
        i = 0
        args_list = list(job.local_args)
        while i < len(args_list):
            tok = args_list[i]
            if tok == "--cache-dir" and i + 1 < len(args_list):
                remote_args.extend([tok, "/vol/cache"])
                i += 2
            elif tok == "--packed-dir" and i + 1 < len(args_list):
                remote_args.extend([tok, "/vol/cache/mimic_iv_ecg_250hz_5lead"])
                i += 2
            elif tok == "--out-dir" and i + 1 < len(args_list):
                remote_args.extend([tok, "/vol/artifacts"])
                i += 2
            elif tok == "--out-weights-dir" and i + 1 < len(args_list):
                base = os.path.basename(os.path.normpath(args_list[i + 1])).replace(".", "_")
                remote_args.extend([tok, f"/vol/{base}"])
                i += 2
            elif tok == "--weights-dir" and i + 1 < len(args_list):
                abs_p = os.path.abspath(args_list[i + 1])
                remote_args.extend([tok, uploaded_map.get(abs_p, "/app/weights")])
                i += 2
            elif (tok == "--checkpoint" or tok.endswith("-ckpt")) and i + 1 < len(args_list):
                abs_ck = os.path.abspath(args_list[i + 1])
                ck_dir = os.path.basename(os.path.dirname(os.path.normpath(args_list[i + 1]))).replace(".", "_")
                ck_file = os.path.basename(args_list[i + 1])
                remote_args.extend([tok, uploaded_map.get(abs_ck, f"/vol/{ck_dir}/{ck_file}")])
                i += 2
            else:
                remote_args.append(tok)
                i += 1

        @app.function(
            gpu=resolved_gpu,
            cpu=float(job.cpu),
            memory=int(job.memory_gb) * 1024,
            volumes={"/vol": vol},
            timeout=int(job.timeout_s),
            serialized=True,
        )
        def _run_generic_modal_worker(cmd_name: str, cli_args: List[str]) -> int:
            from asyncwatchnet.adapters.cli import main as cli_main

            vol.reload()
            try:
                return int(cli_main([cmd_name, "--provider", "local", *cli_args]))
            finally:
                vol.commit()

        with modal.enable_output(), app.run():
            rc = int(_run_generic_modal_worker.remote(job.command, remote_args))

        if rc != 0:
            return rc

        for remote_rel, local_dest in job.download_paths:
            try:
                _download_from_modal_volume(vol, remote_rel, local_dest)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download required Modal volume artifact '{remote_rel}' -> '{local_dest}': {exc}"
                ) from exc
        return rc




def run_mimic_ingest_on_modal(
    out_dir: str,
    env_file: str = ".env",
    num_workers: int = 16,
    max_records: Optional[int] = None,
    overwrite: bool = False,
) -> dict:
    """Download/reuse the 33.80 GiB MIMIC-IV-ECG ZIP on Modal Volume and pack all 10 250 Hz longitudinal folds.

    Runs on a high-CPU container (`cpu=16.0, memory=32768`, zero GPU spend) attached to persistent Volume
    `asyncwatchnet-training` (`/vol`), retaining both:
      - `/vol/cache/mimic_iv_ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip` (33.80 GiB)
      - `/vol/cache/mimic_iv_ecg_250hz_5lead/fold_{0..9}.npy` + `metadata.parquet` (~18.6 GiB)
    and pulling `mimic_iv_ecg_ingest_manifest.json` back to local `out_dir`.
    """
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_dir, env_file=env_file))

    import modal

    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = os.environ.get("MODAL_MIMIC_APP_NAME", "asyncwatchnet-mimic-ingest").strip() or "asyncwatchnet-mimic-ingest"
    timeout_s = int(os.environ.get("MODAL_MIMIC_TIMEOUT_SECONDS", "14400"))
    cpu_cores = float(max(num_workers, 4))

    print(
        f"[asyncwatchnet] provider='modal' | command='ingest-mimic' | cpu={cpu_cores:.0f} cores (0 GPU spend) | "
        f"volume='{volume_name}' -> local manifest='{out_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch>=2.6.0,<3",
            "numpy>=2.1,<3",
            "scipy>=1.14,<2",
            "pandas>=2.2,<3",
            "pyarrow>=17.0,<22",
        )
        .add_local_python_source("asyncwatchnet")
    )

    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    app = modal.App(app_name, image=image)

    @app.function(
        cpu=cpu_cores,
        memory=32768,
        volumes={"/vol": vol},
        timeout=timeout_s,
        retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=5.0),
        serialized=True,
    )
    def _ingest_mimic_worker(workers: int, cap: Optional[int], force_overwrite: bool) -> dict:
        from asyncwatchnet.adapters.cohorts.mimic.ingest import ingest_mimic_iv_ecg_800k

        vol.reload()
        try:
            return ingest_mimic_iv_ecg_800k(
                cache_dir="/vol/cache",
                packed_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                manifest_out_dir="/vol/artifacts",
                num_workers=workers,
                max_records=cap,
                overwrite=force_overwrite,
                on_checkpoint=vol.commit,
            )
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        manifest = _ingest_mimic_worker.remote(num_workers, max_records, overwrite)

    os.makedirs(out_dir, exist_ok=True)
    local_manifest = os.path.join(out_dir, "mimic_iv_ecg_ingest_manifest.json")
    _download_from_modal_volume(vol, "artifacts/mimic_iv_ecg_ingest_manifest.json", local_manifest)
    return manifest


















def run_pack_lat3_on_modal(
    out_dir: str,
    env_file: str = ".env",
    num_workers: int = 16,
    overwrite: bool = False,
) -> dict:
    """Pack `[V4, V5, V6]` sidecars for MIMIC-IV-ECG Folds 0-9 + PTB-XL + Georgia on cheap 16-CPU Modal worker (0 GPU spend)."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_dir, env_file=env_file))

    import modal

    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = os.environ.get("MODAL_LAT3_APP_NAME", "asyncwatchnet-pack-lat3").strip() or "asyncwatchnet-pack-lat3"
    timeout_s = int(os.environ.get("MODAL_LAT3_TIMEOUT_SECONDS", "5400"))

    print(
        f"[asyncwatchnet] provider='modal' | command='pack-lat3' | 16 CPU, 32 GiB RAM (0 GPU spend) | "
        f"workers={num_workers} | volume='{volume_name}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "numpy>=2.1,<3",
            "scipy>=1.14,<2",
            "pandas>=2.2,<3",
            "pyarrow>=17.0,<22",
        )
        .add_local_python_source("asyncwatchnet")
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    app = modal.App(app_name, image=image)

    @app.function(cpu=16.0, memory=32768, volumes={"/vol": vol}, timeout=timeout_s, serialized=True)
    def _pack_lat3_cpu_worker(n_w: int, do_overwrite: bool) -> dict:
        from asyncwatchnet.adapters.cohorts.mimic.ingest import pack_mimic_lat3_sidecars
        from asyncwatchnet.adapters.cohorts.ptbxl import (
            ensure_georgia_10k_8lead_250hz,
            ensure_ptbxl_f9_f10_lat3_250hz,
            ensure_ptbxl_metadata,
            ensure_ptbxl_train_f1_f8_lat3_250hz,
        )

        vol.reload()
        try:
            print("[modal-lat3 1/3] Packing PTB-XL Folds 1-10 [V4, V5, V6] sidecars (direct S3 RAM stream)...", flush=True)
            df = ensure_ptbxl_metadata("/vol/cache")
            ensure_ptbxl_train_f1_f8_lat3_250hz("/vol/cache", df, stream_remote=True)
            vol.commit()
            ensure_ptbxl_f9_f10_lat3_250hz("/vol/cache", df, stream_remote=True)
            vol.commit()

            print("[modal-lat3 2/3] Packing US Georgia 12-Lead 8-lead [I, III, V1..V6] cache...", flush=True)
            ensure_georgia_10k_8lead_250hz("/vol/cache")
            vol.commit()

            print("[modal-lat3 3/3] Packing MIMIC-IV-ECG Folds 0-9 [V4, V5, V6] sidecars from persisted ZIP...", flush=True)
            return pack_mimic_lat3_sidecars(
                cache_dir="/vol/cache",
                packed_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                num_workers=n_w,
                overwrite=do_overwrite,
                on_checkpoint=vol.commit,
            )
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        res = _pack_lat3_cpu_worker.remote(num_workers, overwrite)
    return res
























def run_clinical_eval_on_modal(
    checkpoint_path: str,
    out_artifacts_dir: str,
    gpu: str | None = None,
    env_file: str = ".env",
    mimic_stress_cap: int = 20000,
    run_chapman: bool = True,
    capture_mode: str = "auto",
) -> dict:
    """Run zero-shot clinical Sealed Vault, Causal Minimum-Phase Bode, & Regime-A Audit on Modal GPU."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=gpu, env_file=env_file))

    import modal

    resolved_gpu = (gpu or os.environ.get("MODAL_VAULT_GPU", "")).strip() or "H100"
    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = os.environ.get("MODAL_EVAL_APP_NAME", "asyncwatchnet-eval").strip() or "asyncwatchnet-eval"
    timeout_s = int(os.environ.get("MODAL_VAULT_TIMEOUT_SECONDS", "5400"))

    ckpt_base = os.path.basename(checkpoint_path) if checkpoint_path else "asyncwatchnet_v4_3_clinical.pt"
    print(
        f"[asyncwatchnet] provider='modal' | command='eval' | ckpt='{ckpt_base}' | capture='{capture_mode}' | "
        f"gpu='{resolved_gpu}' (32 GiB RAM) | mimic_cap={mimic_stress_cap:,} | chapman={run_chapman} | "
        f"volume='{volume_name}' -> artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch>=2.6.0,<3",
            "numpy>=2.1,<3",
            "scipy>=1.14,<2",
            "pandas>=2.2,<3",
            "pyarrow>=17.0,<22",
        )
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    vol_wdir, ckpt_base, remote_vol_rel = _resolve_modal_checkpoint_vol_rel(checkpoint_path)
    expected_ckpt_sha = _local_file_sha256(checkpoint_path) if (checkpoint_path and os.path.isfile(checkpoint_path)) else ""
    if _modal_volume_matches_local_file(vol, remote_vol_rel, checkpoint_path):
        print(
            f"[asyncwatchnet] Reusing matching checkpoint already on Modal Volume ('/vol/{remote_vol_rel}', "
            f"sha256={expected_ckpt_sha[:12]}... — 0 MB upload)",
            flush=True,
        )
    elif checkpoint_path and os.path.exists(checkpoint_path):
        image = image.add_local_file(os.path.abspath(checkpoint_path), remote_path=f"/app/{vol_wdir}/{ckpt_base}")
    image = image.add_local_python_source("asyncwatchnet")
    app = modal.App(app_name, image=image)

    @app.function(
        gpu=resolved_gpu,
        cpu=8.0,
        memory=32768,
        volumes={"/vol": vol},
        timeout=timeout_s,
        retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=5.0),
        serialized=True,
    )
    def _eval_v4_gpu_worker(cap_m: int, do_chapman: bool, expected_sha: str, c_base: str, cap_mode: str, v_wdir: str) -> tuple[dict, str]:
        import hashlib

        import torch

        from asyncwatchnet.app.evaluation.vault import run_clinical_validation_suite

        vol.reload()
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if dev.type == "cuda":
                print(f"[modal] Running AsyncWatchNet-v4 validation on GPU: {torch.cuda.get_device_name(0)}", flush=True)

            vol_ckpt = f"/vol/{v_wdir}/{c_base}"
            img_ckpt = f"/app/{v_wdir}/{c_base}"
            ckpt = img_ckpt if os.path.exists(img_ckpt) else vol_ckpt
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"v4 checkpoint not found at {img_ckpt} or {vol_ckpt}")
            if expected_sha and ckpt == vol_ckpt:
                with open(ckpt, "rb") as fh:
                    got_sha = hashlib.sha256(fh.read()).hexdigest()
                if got_sha != expected_sha:
                    raise RuntimeError(f"Modal Volume v4 checkpoint SHA mismatch ({got_sha[:12]} vs {expected_sha[:12]}).")

            rep = run_clinical_validation_suite(
                cache_dir="/vol/cache",
                checkpoint_path=ckpt,
                out_artifacts_dir="/vol/artifacts",
                device=dev,
                packed_mimic_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                mimic_stress_cap=cap_m,
                run_chapman=do_chapman,
                capture_mode=cap_mode,
            )
            return rep, f"artifacts/{rep['json_artifact']}"
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        rep, json_rel = _eval_v4_gpu_worker.remote(mimic_stress_cap, run_chapman, expected_ckpt_sha, ckpt_base, capture_mode, vol_wdir)

    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    if checkpoint_path and not os.path.exists(checkpoint_path):
        _download_from_modal_volume(vol, remote_vol_rel, checkpoint_path)
    return rep









def run_window_benchmark_on_modal(
    checkpoint_path: str,
    out_artifacts_dir: str,
    gpu: str | None = None,
    env_file: str = ".env",
) -> dict:
    """Run 90-second zero-retraining Window-Duration (2.5s/3.33s/5.0s), Best-SQI, & Bradycardia audit on Modal L4."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=gpu, env_file=env_file))

    import modal

    resolved_gpu = (gpu or os.environ.get("MODAL_VAULT_GPU", "")).strip() or "L4"
    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = "asyncwatchnet-window-benchmark"

    print(
        f"[asyncwatchnet] provider='modal' | command='window-benchmark' (2.5s/3.33s/5.0s + Best-SQI + Bradycardia <55 bpm) | "
        f"gpu='{resolved_gpu}' | volume='{volume_name}' -> artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("torch>=2.6.0,<3", "numpy>=2.1,<3", "scipy>=1.14,<2", "pandas>=2.2,<3", "pyarrow>=17.0,<22")
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    _vol_wdir, _ckpt_base, remote_vol_rel = _resolve_modal_checkpoint_vol_rel(checkpoint_path)
    expected_ckpt_sha = _local_file_sha256(checkpoint_path) if (checkpoint_path and os.path.isfile(checkpoint_path)) else ""
    if _modal_volume_matches_local_file(vol, remote_vol_rel, checkpoint_path):
        print(
            f"[asyncwatchnet] Reusing matching checkpoint already on Modal Volume ('/vol/{remote_vol_rel}', "
            f"sha256={expected_ckpt_sha[:12]}... — 0 MB upload)",
            flush=True,
        )
    elif checkpoint_path and os.path.exists(checkpoint_path):
        image = image.add_local_file(os.path.abspath(checkpoint_path), remote_path=f"/app/{remote_vol_rel}")
    image = image.add_local_python_source("asyncwatchnet")
    app = modal.App(app_name, image=image)

    @app.function(gpu=resolved_gpu, cpu=6.0, memory=24576, volumes={"/vol": vol}, timeout=1200, serialized=True)
    def _window_benchmark_worker(rel_ckpt: str, expected_sha: str) -> tuple[dict, str]:
        import hashlib

        import torch

        from asyncwatchnet.app.benchmarks.window_brady import run_window_and_brady_benchmark

        vol.reload()
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            vol_ckpt = f"/vol/{rel_ckpt}"
            img_ckpt = f"/app/{rel_ckpt}"
            ckpt = img_ckpt if os.path.exists(img_ckpt) else vol_ckpt
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"Checkpoint not found at {img_ckpt} or {vol_ckpt}")
            if expected_sha and ckpt == vol_ckpt:
                h = hashlib.sha256()
                with open(ckpt, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                got_sha = h.hexdigest()
                if got_sha != expected_sha:
                    raise RuntimeError(
                        f"Modal Volume checkpoint SHA mismatch ({got_sha[:12]} vs {expected_sha[:12]})."
                    )
            rep = run_window_and_brady_benchmark(
                cache_dir="/vol/cache",
                checkpoint_path=ckpt,
                out_artifacts_dir="/vol/artifacts",
                device=dev,
            )
            return rep, f"artifacts/{rep['json_artifact']}"
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        rep, json_rel = _window_benchmark_worker.remote(remote_vol_rel, expected_ckpt_sha)

    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    return rep


def run_recalibrate_bestsqi_on_modal(
    checkpoint_path: str,
    out_weights_dir: str,
    out_artifacts_dir: str,
    gpu: str | None = None,
    env_file: str = ".env",
    sqi_fallback_thr: float = 0.60,
) -> dict:
    """Zero-retraining Best-SQI (`2.5s -> 5.0s`) Conformal Recalibration on Modal L4 (Vault SEALED)."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=gpu, env_file=env_file))

    import modal

    resolved_gpu = (gpu or os.environ.get("MODAL_VAULT_GPU", "")).strip() or "L4"
    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = "asyncwatchnet-recalibrate"

    print(
        f"[asyncwatchnet] provider='modal' | command='recalibrate' (Best-SQI 2.5s->5.0s, thr={sqi_fallback_thr}; Vault SEALED) | "
        f"gpu='{resolved_gpu}' (32 GiB RAM) | volume='{volume_name}' -> weights='{out_weights_dir}', artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("torch>=2.6.0,<3", "numpy>=2.1,<3", "scipy>=1.14,<2", "pandas>=2.2,<3", "pyarrow>=17.0,<22")
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    vol_wdir, _ckpt_base, remote_vol_rel = _resolve_modal_checkpoint_vol_rel(checkpoint_path)
    expected_ckpt_sha = _local_file_sha256(checkpoint_path) if (checkpoint_path and os.path.isfile(checkpoint_path)) else ""
    if _modal_volume_matches_local_file(vol, remote_vol_rel, checkpoint_path):
        print(
            f"[asyncwatchnet] Reusing matching checkpoint already on Modal Volume ('/vol/{remote_vol_rel}', "
            f"sha256={expected_ckpt_sha[:12]}... — 0 MB upload)",
            flush=True,
        )
    elif checkpoint_path and os.path.exists(checkpoint_path):
        image = image.add_local_file(os.path.abspath(checkpoint_path), remote_path=f"/app/{remote_vol_rel}")
    image = image.add_local_python_source("asyncwatchnet")
    app = modal.App(app_name, image=image)

    @app.function(gpu=resolved_gpu, cpu=8.0, memory=32768, volumes={"/vol": vol}, timeout=2400, serialized=True)
    def _recalibrate_worker(fb_thr: float, rel_ckpt: str, expected_sha: str, v_wdir: str) -> tuple[dict, str, str]:
        import hashlib

        import torch

        from asyncwatchnet.app.calibration.recalibrate import recalibrate_best_sqi

        vol.reload()
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            vol_ckpt = f"/vol/{rel_ckpt}"
            img_ckpt = f"/app/{rel_ckpt}"
            ckpt = img_ckpt if os.path.exists(img_ckpt) else vol_ckpt
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"Checkpoint not found at {img_ckpt} or {vol_ckpt}")
            if expected_sha and ckpt == vol_ckpt:
                h = hashlib.sha256()
                with open(ckpt, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                got_sha = h.hexdigest()
                if got_sha != expected_sha:
                    raise RuntimeError(
                        f"Modal Volume checkpoint SHA mismatch ({got_sha[:12]} vs {expected_sha[:12]})."
                    )
            rep = recalibrate_best_sqi(
                checkpoint_path=ckpt,
                cache_dir="/vol/cache",
                out_weights_dir=f"/vol/{v_wdir}",
                out_artifacts_dir="/vol/artifacts",
                device=dev,
                packed_mimic_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                sqi_fallback_thr=fb_thr,
                on_checkpoint_saved=vol.commit,
            )
            return rep, f"{v_wdir}/{rep['output_checkpoint_filename']}", f"artifacts/{rep['json_artifact']}"
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        rep, ckpt_rel, json_rel = _recalibrate_worker.remote(sqi_fallback_thr, remote_vol_rel, expected_ckpt_sha, vol_wdir)

    os.makedirs(out_weights_dir, exist_ok=True)
    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, ckpt_rel, os.path.join(out_weights_dir, os.path.basename(ckpt_rel)))
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    return rep









def run_manuscript_supplement_on_modal(
    checkpoint_path: str,
    out_artifacts_dir: str,
    gpu: str | None = None,
    env_file: str = ".env",
    n_boot: int = 2000,
    mimic_misplacement_cap: int = 20000,
    run_chapman: bool = True,
) -> dict:
    """Run zero-shot Manuscript Supplement Suite on Modal H100 (0 MB checkpoint upload)."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=gpu, env_file=env_file))

    import modal

    resolved_gpu = (gpu or os.environ.get("MODAL_VAULT_GPU", "")).strip() or "H100"
    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = "asyncwatchnet-eval-supplement"
    timeout_s = int(os.environ.get("MODAL_VAULT_TIMEOUT_SECONDS", "5400"))

    ckpt_base = os.path.basename(checkpoint_path) if checkpoint_path else "asyncwatchnet_v4_3_clinical.pt"
    print(
        f"[asyncwatchnet] provider='modal' | command='eval-supplement' | ckpt='{ckpt_base}' | "
        f"gpu='{resolved_gpu}' (32 GiB RAM) | n_boot={n_boot} | mimic_misp_cap={mimic_misplacement_cap:,} | "
        f"chapman={run_chapman} | volume='{volume_name}' -> artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch>=2.6.0,<3",
            "numpy>=2.1,<3",
            "scipy>=1.14,<2",
            "pandas>=2.2,<3",
            "pyarrow>=17.0,<22",
        )
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    vol_wdir, ckpt_base, remote_vol_rel = _resolve_modal_checkpoint_vol_rel(checkpoint_path)
    expected_ckpt_sha = _local_file_sha256(checkpoint_path) if (checkpoint_path and os.path.isfile(checkpoint_path)) else ""
    if _modal_volume_matches_local_file(vol, remote_vol_rel, checkpoint_path):
        print(
            f"[asyncwatchnet] Reusing matching checkpoint already on Modal Volume ('/vol/{remote_vol_rel}', "
            f"sha256={expected_ckpt_sha[:12]}... — 0 MB upload)",
            flush=True,
        )
    elif checkpoint_path and os.path.exists(checkpoint_path):
        image = image.add_local_file(os.path.abspath(checkpoint_path), remote_path=f"/app/{vol_wdir}/{ckpt_base}")
    image = image.add_local_python_source("asyncwatchnet")
    app = modal.App(app_name, image=image)

    @app.function(
        gpu=resolved_gpu,
        cpu=8.0,
        memory=32768,
        volumes={"/vol": vol},
        timeout=timeout_s,
        retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=5.0),
        serialized=True,
    )
    def _eval_v4_supp_worker(nb: int, m_cap: int, do_chap: bool, expected_sha: str, c_base: str, v_wdir: str) -> tuple[dict, str]:
        import hashlib

        import torch

        from asyncwatchnet.app.evaluation.robustness_audit import run_manuscript_supplement_suite

        vol.reload()
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if dev.type == "cuda":
                print(f"[modal] Running AsyncWatchNet Manuscript Supplement on GPU: {torch.cuda.get_device_name(0)}", flush=True)

            vol_ckpt = f"/vol/{v_wdir}/{c_base}"
            img_ckpt = f"/app/{v_wdir}/{c_base}"
            ckpt = img_ckpt if os.path.exists(img_ckpt) else vol_ckpt
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"v4 checkpoint not found at {img_ckpt} or {vol_ckpt}")
            if expected_sha and ckpt == vol_ckpt:
                with open(ckpt, "rb") as fh:
                    got_sha = hashlib.sha256(fh.read()).hexdigest()
                if got_sha != expected_sha:
                    raise RuntimeError(f"Modal Volume v4 checkpoint SHA mismatch ({got_sha[:12]} vs {expected_sha[:12]}).")

            rep = run_manuscript_supplement_suite(
                cache_dir="/vol/cache",
                checkpoint_path=ckpt,
                out_artifacts_dir="/vol/artifacts",
                device=dev,
                packed_mimic_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                n_boot=nb,
                mimic_misplacement_cap=m_cap,
                run_chapman=do_chap,
            )
            return rep, f"artifacts/{rep['json_artifact']}"
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        rep, json_rel = _eval_v4_supp_worker.remote(n_boot, mimic_misplacement_cap, run_chapman, expected_ckpt_sha, ckpt_base, vol_wdir)

    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    return rep


def run_mimic_census_on_modal(
    out_artifacts_dir: str,
    env_file: str = ".env",
) -> dict:
    """Run CPU-only 800k MIMIC-IV-ECG statement & unique-report census on Modal Volume and pull PHI-free artifacts."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=None, env_file=env_file))

    import modal

    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = "asyncwatchnet-mimic-census"

    print(
        f"[asyncwatchnet] provider='modal' | command='mimic-census' | cpu=4 (16 GiB RAM, no GPU) | "
        f"volume='{volume_name}' -> artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "numpy>=2.1,<3",
            "pandas>=2.2,<3",
            "pyarrow>=17.0,<22",
        )
        .add_local_python_source("asyncwatchnet")
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    app = modal.App(app_name, image=image)

    @app.function(
        cpu=4.0,
        memory=16384,
        volumes={"/vol": vol},
        timeout=900,
        retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=5.0),
        serialized=True,
    )
    def _mimic_census_worker() -> tuple[dict, str, str]:
        from asyncwatchnet.adapters.cohorts.mimic.parser import extract_mimic_report_census

        vol.reload()
        try:
            summary = extract_mimic_report_census(
                packed_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                out_dir="/vol/artifacts",
            )
            return (
                summary,
                f"artifacts/{summary['json_artifact']}",
                f"artifacts/{summary['reports_artifact']}",
            )
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        summary, json_rel, pq_rel = _mimic_census_worker.remote()

    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    _download_from_modal_volume(vol, pq_rel, os.path.join(out_artifacts_dir, os.path.basename(pq_rel)))
    return summary


def run_clinical_train_on_modal(
    out_weights_dir: str,
    out_artifacts_dir: str,
    gpu: str | None = None,
    env_file: str = ".env",
    min_epochs: int = 14,
    max_epochs: int = 28,
    batch_size: int = 0,
    compile_mode: str = "auto",
    mimic_pool_cap: int = 0,
    epoch_sample_budget: int = 0,
    ptbxl_domain_weight: float = 4.0,
    ber_hard_neg_weight: float = 4.5,
    peric_hard_neg_weight: float = 3.5,
    conduction_pos_boost: float = 2.2,
    logit_l2_weight: float = 1.5e-4,
    slab_ab_drop_prob: float = 0.15,
    best_sqi_train_prob: float = 0.70,
    hpf_prob: float = 0.60,
    dry_wander_prob: float = 0.70,
    lead_gain_lo: float = 0.72,
    lead_gain_hi: float = 1.42,
    train_polarity_guard: bool = True,
    split_confounder_head: bool = False,
    resume: bool = True,
) -> dict:
    """Train `AsyncWatchNet-v4.3` 100% FROM SCRATCH on Modal using the verified deterministic MIMIC parser (zero legacy warm-start)."""
    provider = ModalProvider()
    provider.validate(TrainingConfig(out_dir=out_artifacts_dir, gpu=gpu, env_file=env_file))

    import modal

    resolved_gpu = (gpu or os.environ.get("MODAL_V4_GPU", "")).strip() or "B200"
    volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
    app_name = "asyncwatchnet-train"
    timeout_s = int(os.environ.get("MODAL_V4_TIMEOUT_SECONDS", "14400"))
    remote_wdir = _resolve_modal_volume_subdir(out_weights_dir, "weights_v43")
    remote_adir = _resolve_modal_volume_subdir(out_artifacts_dir, "artifacts")

    print(
        f"[asyncwatchnet] provider='modal' | command='train' (FROM SCRATCH; Verified Deterministic MIMIC Parser; Vault SEALED) | "
        f"gpu='{resolved_gpu}' (64 GiB RAM) | epochs=[{min_epochs}..{max_epochs}] | dry_wander={dry_wander_prob} | "
        f"lead_gain=[{lead_gain_lo:.2f}..{lead_gain_hi:.2f}] | volume='{volume_name}' (/vol/{remote_wdir}, /vol/{remote_adir}) -> "
        f"weights='{out_weights_dir}', artifacts='{out_artifacts_dir}'",
        flush=True,
    )

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("torch>=2.6.0,<3", "numpy>=2.1,<3", "scipy>=1.14,<2", "pandas>=2.2,<3", "pyarrow>=17.0,<22")
        .add_local_python_source("asyncwatchnet")
    )
    vol = modal.Volume.from_name(volume_name, create_if_missing=True)
    app = modal.App(app_name, image=image)

    @app.function(
        gpu=resolved_gpu,
        cpu=12.0,
        memory=65536,
        volumes={"/vol": vol},
        timeout=timeout_s,
        retries=modal.Retries(max_retries=2, backoff_coefficient=1.0, initial_delay=5.0),
        serialized=True,
    )
    def _train_v43_gpu_worker(r_wdir: str, r_adir: str) -> tuple[dict, str, str, str, str]:
        import torch

        from asyncwatchnet.app.training.clinical import train_clinical_model

        vol.reload()
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if dev.type == "cuda":
                free_gb, tot_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(dev)]
                print(
                    f"[modal] Allocated GPU for AsyncWatchNet (Clean From-Scratch -> /vol/{r_wdir}): "
                    f"{torch.cuda.get_device_name(0)} ({free_gb:.1f}/{tot_gb:.1f} GiB VRAM free)",
                    flush=True,
                )

            rep = train_clinical_model(
                cache_dir="/vol/cache",
                out_weights_dir=f"/vol/{r_wdir}",
                out_artifacts_dir=f"/vol/{r_adir}",
                device=dev,
                packed_mimic_dir="/vol/cache/mimic_iv_ecg_250hz_5lead",
                min_epochs=min_epochs,
                max_epochs=max_epochs,
                batch_size=batch_size,
                compile_mode=compile_mode,
                mimic_pool_cap=mimic_pool_cap,
                epoch_sample_budget=epoch_sample_budget,
                ptbxl_domain_weight=ptbxl_domain_weight,
                ber_hard_neg_weight=ber_hard_neg_weight,
                peric_hard_neg_weight=peric_hard_neg_weight,
                conduction_pos_boost=conduction_pos_boost,
                logit_l2_weight=logit_l2_weight,
                slab_ab_drop_prob=slab_ab_drop_prob,
                best_sqi_train_prob=best_sqi_train_prob,
                hpf_prob=hpf_prob,
                dry_wander_prob=dry_wander_prob,
                lead_gain_range=(lead_gain_lo, lead_gain_hi),
                train_polarity_guard=train_polarity_guard,
                split_confounder_head=split_confounder_head,
                resume=resume,
                on_checkpoint_saved=vol.commit,
            )
            pg = rep.get("polarity_guard") or {}
            pg_rel = f"{r_wdir}/{pg['checkpoint_filename']}" if pg.get("checkpoint_filename") else ""
            return rep, f"{r_wdir}/{rep['checkpoint_filename']}", f"{r_adir}/{rep['json_artifact']}", f"{r_adir}/{rep['svg_artifact']}", pg_rel
        finally:
            vol.commit()

    with modal.enable_output(), app.run():
        rep, ckpt_rel, json_rel, svg_rel, pg_rel = _train_v43_gpu_worker.remote(remote_wdir, remote_adir)

    os.makedirs(out_weights_dir, exist_ok=True)
    os.makedirs(out_artifacts_dir, exist_ok=True)
    _download_from_modal_volume(vol, ckpt_rel, os.path.join(out_weights_dir, os.path.basename(ckpt_rel)))
    if pg_rel:
        _download_from_modal_volume(vol, pg_rel, os.path.join(out_weights_dir, os.path.basename(pg_rel)))
    _download_from_modal_volume(vol, json_rel, os.path.join(out_artifacts_dir, os.path.basename(json_rel)))
    _download_from_modal_volume(vol, svg_rel, os.path.join(out_artifacts_dir, os.path.basename(svg_rel)))
    return rep
