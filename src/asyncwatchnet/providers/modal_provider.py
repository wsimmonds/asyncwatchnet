"""Modal cloud GPU training provider: cheap CPU cache pre-warm + parallel N-GPU .map() seed fan-out + auto-resume."""

from __future__ import annotations

import os
from typing import List

from ..progress import ProgressBar
from ..train import build_seed_specs
from .base import ProviderConfigError, TrainingConfig, TrainingProvider, is_placeholder_secret, load_env_file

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


def _download_from_modal_volume(vol, remote_rel: str, local_dest: str) -> str:
    os.makedirs(os.path.dirname(local_dest) or ".", exist_ok=True)
    tmp = f"{local_dest}.part.{os.getpid()}"
    with open(tmp, "wb") as f, ProgressBar(total=0, desc=f"Pull {os.path.basename(local_dest)} from Modal", is_bytes=True) as pbar:
        for chunk in vol.read_file(remote_rel):
            f.write(chunk)
            pbar.update(len(chunk))
    os.replace(tmp, local_dest)
    return local_dest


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
        self.validate(config)

        import modal

        gpu = config.gpu or os.environ.get("MODAL_GPU", "L4").strip() or "L4"
        volume_name = os.environ.get("MODAL_VOLUME", "asyncwatchnet-training").strip() or "asyncwatchnet-training"
        app_name = os.environ.get("MODAL_APP_NAME", "asyncwatchnet-train").strip() or "asyncwatchnet-train"
        timeout_s = int(os.environ.get("MODAL_TIMEOUT_SECONDS", "7200"))
        use_parallel = config.parallel or os.environ.get("MODAL_PARALLEL", "").strip().lower() in ("1", "true", "yes")
        specs = build_seed_specs(config.target)
        mode_desc = f"{len(specs)} parallel GPU workers" if use_parallel else "1 GPU (sequential)"

        print(
            f"[asyncwatchnet] provider='modal' | gpu='{gpu}' ({mode_desc}) | "
            f"target='{config.target}' | volume='{volume_name}' -> local out='{config.out_dir}' (resume={config.resume})",
            flush=True,
        )

        image = (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("build-essential")
            .uv_pip_install(
                "torch>=2.6.0,<3",
                "numpy>=2.1,<3",
                "scipy>=1.14,<2",
                "pandas>=2.2,<3",
            )
            .env({"TRITON_DEFAULT_FP_FUSION": "0"})
            .add_local_python_source("asyncwatchnet")
        )

        vol = modal.Volume.from_name(volume_name, create_if_missing=True)
        app = modal.App(app_name, image=image)

        @app.function(cpu=4.0, memory=8192, volumes={"/vol": vol}, timeout=1800, serialized=True)
        def _prepare_dataset_cache() -> None:
            from asyncwatchnet.data import (
                ensure_nstdb_250hz,
                ensure_ptbxl_f9_f10_250hz,
                ensure_ptbxl_metadata,
                ensure_ptbxl_train_f1_f8_250hz,
            )

            print("[modal 1/3] Ensuring PhysioNet PTB-XL + NSTDB caches on persistent Volume (CPU worker)...", flush=True)
            df = ensure_ptbxl_metadata("/vol/cache")
            ensure_ptbxl_train_f1_f8_250hz("/vol/cache", df)
            ensure_ptbxl_f9_f10_250hz("/vol/cache", df)
            ensure_nstdb_250hz("/vol/cache")
            vol.commit()
            print("[modal 1/3] Dataset cache ready and committed to Volume.", flush=True)

        @app.function(gpu=gpu, volumes={"/vol": vol}, timeout=timeout_s, serialized=True)
        def _train_sequential_worker(target: str, resume: bool) -> List[str]:
            import torch
            from asyncwatchnet.train import train_models

            vol.reload()
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if dev.type == "cuda":
                print(f"[modal] Allocated single GPU: {torch.cuda.get_device_name(0)}", flush=True)
            written_paths = train_models(
                target=target,
                cache_dir="/vol/cache",
                out_dir="/vol/weights",
                device=dev,
                resume=resume,
                on_checkpoint_saved=vol.commit,
            )
            vol.commit()
            return [os.path.relpath(p, "/vol") for p in written_paths]

        @app.function(gpu=gpu, volumes={"/vol": vol}, timeout=timeout_s, serialized=True)
        def _train_seed_worker(spec: dict, resume: bool) -> str:
            import torch
            from asyncwatchnet.train import train_single_seed_from_cache

            vol.reload()
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if dev.type == "cuda":
                print(
                    f"[modal worker] {spec['model_name']} seed={spec['seed']} -> {torch.cuda.get_device_name(0)}",
                    flush=True,
                )
            seed_path = train_single_seed_from_cache(
                spec=spec,
                cache_dir="/vol/cache",
                out_dir="/vol/weights",
                device=dev,
                resume=resume,
                on_checkpoint_saved=vol.commit,
            )
            vol.commit()
            return os.path.relpath(seed_path, "/vol")

        @app.function(cpu=2.0, memory=4096, volumes={"/vol": vol}, timeout=300, serialized=True)
        def _assemble_ensembles(target: str) -> List[str]:
            from asyncwatchnet.train import assemble_checkpoints_from_seeds

            vol.reload()
            written = assemble_checkpoints_from_seeds(target=target, out_dir="/vol/weights")
            vol.commit()
            return [os.path.relpath(p, "/vol") for p in written]

        with modal.enable_output(), app.run():
            # Phase 1: Warm PhysioNet cache once on cheap CPU container (zero GPU spend during downloads)
            _prepare_dataset_cache.remote()

            if use_parallel:
                print(f"[modal 2/3] Fanning out {len(specs)} independent seeds in parallel on {gpu} GPUs...", flush=True)
                completed_seeds = list(_train_seed_worker.map(specs, [config.resume] * len(specs)))
                print(f"[modal 2/3] All {len(completed_seeds)} parallel GPU seed jobs finished.", flush=True)
                print("[modal 3/3] Assembling canonical ensemble checkpoints on Volume...", flush=True)
                remote_rel_paths = _assemble_ensembles.remote(config.target)
            else:
                print(f"[modal 2/2] Running sequential training on 1x {gpu} GPU...", flush=True)
                remote_rel_paths = _train_sequential_worker.remote(config.target, config.resume)

        os.makedirs(config.out_dir, exist_ok=True)
        local_paths: List[str] = []
        for rel in remote_rel_paths:
            local_dest = os.path.join(config.out_dir, os.path.basename(rel))
            _download_from_modal_volume(vol, rel, local_dest)
            local_paths.append(local_dest)
        return local_paths
