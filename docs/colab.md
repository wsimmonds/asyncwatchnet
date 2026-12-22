# Running AsyncWatchNet in Google Colab

You can verify the shipped release, reproduce the Salinas-matched case-control virtual trial and zero-shot hospital benchmarks, or retrain `AsyncWatchNet` from scratch directly in Google Colab, with no local GPU or cloud SDK setup required.

| Workflow | Recommended Runtime | Typical Time | Launch |
| :--- | :--- | :---: | :---: |
| **Zero-Shot Reproduction & Virtual Trial** (`verify`, `virtual-trial`, `eval`, `audit`, `window-benchmark`) | Free Colab **T4 GPU** | ~5–15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wsimmonds/smartwatch-cardiac-triage/blob/main/notebooks/colab_reproduce_eval.ipynb) |
| **From-Scratch Training & Full MIMIC-IV-ECG** (`ingest`, `train`, `virtual-trial`, `eval`, `eval-supplement`) | Colab Pro/Pro+ **H100 / A100 + High-RAM** | ≈40–60 min (H100) / ≈1.5–2 h (A100) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wsimmonds/smartwatch-cardiac-triage/blob/main/notebooks/colab_train_full.ipynb) |

---

## Which Notebook Should I Use?

### 1. Zero-Shot Reproduction & Virtual Trial (Free T4)
Use [`notebooks/colab_reproduce_eval.ipynb`](../notebooks/colab_reproduce_eval.ipynb) if you want to verify the shipped frozen weights (`weights/asyncwatchnet_clinical.pt` and `weights/asyncwatchnet_polarity_guard.pt`) and reproduce published tables on open-access hospital cohorts:

- Runs `scripts/verify_release.py` (SHA-256 checksums, CycloneDX SBOM, frozen weight load, full unit test suite).
- Runs `virtual-trial` (Salinas-matched case-control benchmark across PTB-XL Fold 10, US Georgia 10k, and Chapman-Shaoxing 45k under clean leads and simulated Apple Watch S9 +12 dB / +6 dB noise).
- Optionally runs full-archive `eval`, adaptive `audit`, and `window-benchmark` via form checkboxes.
- Toggle `SKIP_CHAPMAN = True` for a ~3-minute quick run on PTB-XL and Georgia only.
- Toggle `INCLUDE_MIMIC = True` (default `False`) to also download and pack **MIMIC-IV-ECG Fold 9** (adds the **33.8 GiB** PhysioNet archive + **≈30 GiB** packed 5-lead/lateral shards, **≈70 GiB peak local disk**, and **+25–45 min** on Colab T4).
- Toggle `CACHE_DATASETS_TO_DRIVE = True` (default `False`) in Cell 3 to save and reuse the compact packed `.npz`/`.csv` dataset caches (and packed MIMIC shards when `INCLUDE_MIMIC = True`, which requires **~30 GB free Google Drive quota**) on Google Drive across Colab sessions without copying raw loose `.dat` files or the 33.8 GiB ZIP.

### 2. From-Scratch Training & Full MIMIC-IV-ECG (Colab Pro/Pro+)
Use [`notebooks/colab_train_full.ipynb`](../notebooks/colab_train_full.ipynb) if you want to retrain the 2-member ensemble and `LeadPolarityGuardNet` from scratch or evaluate MIMIC-IV-ECG Fold 9:

- **Storage split for speed and resilience:** Raw and packed datasets are staged on Colab's fast local SSD (`/content/awn_cache`), while per-epoch `.partial_*` checkpoints, final `.pt` weights, and JSON/SVG reports are written to Google Drive (`/content/drive/MyDrive/asyncwatchnet/`).
- **Disconnect auto-resume:** Because `train` checkpoints after every epoch to Google Drive, re-running Cell 3 with `RESUME = True` continues cleanly from the last completed epoch if Colab disconnects.
- **MIMIC-IV-ECG sizing:** The full MIMIC-IV-ECG archive is 33.8 GiB compressed (≈30 GiB packed with lateral sidecars, ≈70 GiB peak local disk) and requires High-RAM + H100/A100. For a fast end-to-end smoke check, switch `MIMIC_MODE = "ingest_smoke_cap"` (`20,000` records) or set `MIMIC_POOL_CAP = 50000`. Selecting `MIMIC_MODE = "reuse_from_drive"` restores pre-packed shards from `/content/drive/MyDrive/asyncwatchnet/cache/mimic_iv_ecg_250hz_5lead` onto fast local SSD before training (shared with `colab_reproduce_eval.ipynb`).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `No GPU detected` warning in Cell 1 | Default CPU runtime selected | **Runtime → Change runtime type → T4 / L4 / A100 GPU**, then re-run Cell 1. |
| Out of RAM during full MIMIC training | Standard 12.7 GB RAM runtime | Enable **High-RAM** in Colab Pro/Pro+, or set `MIMIC_POOL_CAP = 50000` (or `MIMIC_MODE = "ingest_smoke_cap"`). |
| Session disconnected mid-training | Colab idle/max-duration limit | Reconnect, re-run Cells 1–2, and re-run Cell 3 with `RESUME = True` (resumes from Drive `.partial_*` checkpoints). |
