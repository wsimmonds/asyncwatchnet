# AsyncWatchNet

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/wsimmonds/asyncwatchnet?quickstart=1)

**Author:** William John Simmonds (Independent Researcher, Florianópolis, Brazil) | [william@simmonds.com.br](mailto:william@simmonds.com.br)

> [!WARNING]
> **Retrospective computational validation on de-identified human clinical ECG cohorts; research use only.** This software is **not** cleared or approved by the FDA, EMA, or any regulatory authority for clinical diagnosis or patient triage. Because more than 30% of non-ST-elevation acute coronary syndromes present with a normal initial 12-lead ECG, a *No Acute ECG Ischemia* output must never override persistent symptoms or replace hospital 12-lead evaluation and serial high-sensitivity troponin testing.

Shift-invariant 3-lead smartwatch myocardial infarction (MI) triage (`Lead I`, `Lead III`, two-electrode chest `CR2`) with 2D `(Class × Signal-Quality)` Mondrian split conformal abstention, designed for zero-consumable rapid triage across low-resource clinics, overcrowded emergency/ambulance intake, and symptomatic prehospital care.

## Preprint

Preprint currently under submission to **medRxiv** *(DOI and link to be added upon posting)*.

---

## Quickstart (Docker: 1 Command)

Requires only Docker. Datasets are fetched automatically from PhysioNet S3 on first run and cached locally under `./.cache/`.

```bash
# Run unit tests + SHA-256 checkpoint verification in Docker
make test

# Reproduce PTB-XL Fold 10, smartwatch Bode filters, and matched 250 Hz synchronous controls (~45s once cached)
make reproduce-fast

# Reproduce ALL evidence including the complete 45,150-record Chapman-Shaoxing-Ningbo external cohort
# (automatically renders all 6 Markdown/CSV tables, 4 SVG figures, and traceability_manifest.json -> artifacts/report/)
make reproduce

# Re-render all tables, SVG figures, and traceability manifest from existing artifacts/ JSONs (~1s)
make report
```

To reuse an existing local PhysioNet cache directory:

```bash
make reproduce CACHE_DIR=/path/to/physionet_cache
```

To retrain every model checkpoint from scratch (`PTB-XL Folds 1–8`, early-stopped on `Fold 9`, with automatic per-epoch resume):

```bash
# Immutable CPU Docker training
make train

# Native GPU / Apple Silicon MPS accelerated training
make train-native

# Cloud NVIDIA L4 GPU training on Modal (1x GPU default; see below)
make train-modal
```

---

## Cloud GPU Training (Modal)

Training providers follow a pluggable strategy interface under `src/asyncwatchnet/providers/` (`local`, `modal`, and extensible for future API backends such as Colab).

1. Copy the template environment file and add your Modal API token from [modal.com/settings/tokens](https://modal.com/settings/tokens) (or run `uv run --extra modal modal token new`):

```bash
cp .env.example .env
```

```env
MODAL_TOKEN_ID=ak-...
MODAL_TOKEN_SECRET=as-...
MODAL_GPU=L4
```

2. Launch cloud training (warms PhysioNet once on a cheap CPU worker, runs sequential single-GPU training by default with `torch.compile(reduce-overhead)` CUDA Graphs + fused CUDA `AdamW` + on-device RNG + per-epoch Volume commits, and pulls the finished `.pt` checkpoints into `./weights.retrained/`):

```bash
make train-modal

# Opt-in parallel fan-out across 8 Modal GPUs:
make train-modal-parallel

# Override GPU type per run (T4, L4, A10, L40S, A100), force a clean retrain from Epoch 1, or train a single target:
make train-modal MODAL_GPU=A100
make train-modal MODAL_GPU=A100 NO_RESUME=1
uv run --frozen --extra modal asyncwatchnet train --provider modal --target bipolar --gpu L4
```

If `.env` is missing or still contains placeholder values, the CLI exits immediately with setup instructions before touching any cloud resources.

---

## Native Installation (`uv`: Apple Silicon MPS / NVIDIA CUDA / CPU)

```bash
uv sync --frozen

uv run pytest
uv run asyncwatchnet verify-weights --weights-dir weights
uv run asyncwatchnet reproduce --suite all --cache-dir .cache --weights-dir weights --out-dir artifacts
```

---

## Repository Layout

```text
.
├── .devcontainer/devcontainer.json    # One-click GitHub Codespaces setup (Python 3.12, uv, Docker, Jupyter)
├── Dockerfile                         # Pinned Python 3.12 + uv --frozen non-root container
├── Makefile                           # One-command build, test, verify, reproduce, and train targets
├── pyproject.toml                     # PEP 621 package, uv sources, optional `modal` extra, & CLI
├── uv.lock                            # Cryptographically hashed cross-platform uv lockfile
├── .env.example                       # Template credentials for cloud training providers (Modal)
├── src/asyncwatchnet/
│   ├── models.py                      # AsyncWatchNet, AsyncWatchNetUnipolar, SyncWatchNet, SEResNet1D
│   ├── dsp.py                         # Einthoven CR2/CL2 physics, Beat-SQI, NSTDB noise, Bode filters
│   ├── conformal.py                   # 2D Mondrian conformal bounds, Simel 3-zone LRs, calibration
│   ├── data.py                        # Idempotent PhysioNet S3 downloaders & binary WFDB parsers
│   ├── evaluate.py                    # Deterministic internal, smartwatch, control, and external suites
│   ├── train.py                       # Multi-seed training pipeline with global ETA & auto-resume
│   ├── providers/                     # Strategy pattern compute backends (LocalProvider, ModalProvider)
│   └── cli.py                         # `asyncwatchnet` CLI (`verify-weights`, `reproduce`, `train`)
├── weights/
│   ├── SHA256SUMS                     # Cryptographic manifest verified prior to every run
│   ├── asyncwatchnet_bipolar.pt       # Primary 2-seed AsyncWatchNet (250 Hz, sequential 3.33 s I/III/CR2)
│   ├── asyncwatchnet_unipolar.pt      # 3-seed AsyncWatchNet-Unipolar (250 Hz, 10 s I/III/V2)
│   └── syncwatchnet_control.pt        # Matched-backbone 250 Hz synchronous controls (SyncWatchNet)
├── artifacts/                         # Verified JSON benchmark outputs reproduced by `make reproduce`
├── tests/                             # Physics, architecture decoupling, SHA-256, and Bayes LR unit tests
└── notebooks/                         # Interactive training & ablation notebooks
```

---

## Verified Benchmark Summary

| Evaluation Cohort / Regime | Model | AUROC (95% CI) | AUPRC | Decision Rate | Marginal FA / Miss | $\text{LR}(T^+)$ / $\text{LR}(T^-)$ | $T^-$ NPV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PTB-XL Fold 10** (`N = 2,198`; `404` MI): Sequential `3.33 s` `(I, III, CR2)` | `AsyncWatchNet` | **0.9206** (0.9068–0.9334) | **0.7671** | 72.5% | **4.8% / 6.7%** | **12.9 / 0.097** | **97.86%** |
| **PTB-XL Fold 10**: Acute / Subacute MI (`n = 39` vs `1,794` Non-MI) | `AsyncWatchNet` | **0.9199** | 0.4316 | 73.1% | 4.8% / 5.1% | 12.8 / 0.075 | 99.84% |
| **PTB-XL Fold 10**: Matched `250 Hz` Sync Control on Disjoint Sequential `CR2` | `SyncWatchNet` | 0.7281 | 0.3692 | 44.4% | 28.0% / 3.2% | 2.2 / 0.274 | 94.20% |
| **Smartwatch Bode Filters** (Apple S9, Galaxy 6, Fitbit 2, Withings; `0.122 Hz` masked) | `AsyncWatchNet` | **0.9201–0.9225** | 0.767–0.774 | 66.1%–67.7% | **5.2%–6.8% / 4.7%–5.2%** | 9.9–12.7 / **0.073–0.077** | **98.3%–98.4%** |
| **PTB-XL `0 dB → +9 dB` Repeat Scan** (Symmetric Bonferroni $\alpha_1=\alpha_2=0.025$) | `AsyncWatchNet` | N/A | N/A | 63.0% | 8.3% / **4.5%** | 6.8 / **0.078** | **98.3%** |
| **Chapman–Shaoxing–Ningbo External** (`N = 45,150`; `123` Strict MI): Clean `CR2` | `AsyncWatchNet` | **0.9290** (0.9007–0.9534) | **0.1280** | 73.7% | 7.1% / 8.1% | **11.1 / 0.122** | **99.97%** |
| **Chapman–Shaoxing–Ningbo External** (`N = 45,150`): `+6 dB` Real NSTDB `CR2` | `AsyncWatchNet` | **0.9122** (0.8836–0.9401) | 0.1074 | 62.8% | 5.1% / **4.9%** | **10.9 / 0.084** | **99.98%** |

---

## Locked Checkpoints (`weights/SHA256SUMS`)

| File | Architecture | Input Regime | SHA-256 Digest |
| :--- | :--- | :--- | :--- |
| `weights/asyncwatchnet_bipolar.pt` | `AsyncWatchNet` (2-seed ensemble) | `250 Hz`, `3 × 3.33 s` disjoint `(I, III, CR2)` | `1c5e517142a93d35eb4f38b5396ab46230a4ac2f914f2f8198138910f55139e4` |
| `weights/asyncwatchnet_unipolar.pt` | `AsyncWatchNetUnipolar` (3-seed ensemble) | `250 Hz`, `3 × 10.0 s` `(I, III, V2)` | `d449ab03dbbb75de9e4580df12e79aac3cd08494ccbc6194e591a4a8ebb22123` |
| `weights/syncwatchnet_control.pt` | `SyncWatchNetUnipolar` + `SyncWatchNet` | Matched `250 Hz` early `Conv1d(3, 48)` controls | `70d7762b53d948ea14dabbe0900b60ac2b47f5491bb80f215497df02f48f99d6` |

---

## Open-Access Datasets (PhysioNet)

All datasets are publicly available on PhysioNet and automatically downloaded by `src/asyncwatchnet/data.py` if absent from `--cache-dir`:

1. **PTB-XL v1.0.3** (`21,799` 12-lead ECGs from `18,869` unique patients): `doi:10.13026/kfzx-aw45`
2. **MIT-BIH Noise Stress Test Database v1.0.0** (`em`, `ma`, `bw` ambulatory noise recordings): `doi:10.13026/C2HS3T`
3. **Electrocardiogram-Capable Smartwatches v1.0.1** (METRON PS-440 reference vs. Apple, Samsung, Fitbit, Withings): `doi:10.13026/g59m-vn30`
4. **Chapman–Shaoxing–Ningbo ECG Arrhythmia Database v1.0.0** (`45,152` 12-lead hospital ECGs): `doi:10.13026/wgex-er52`

---

## License & Clinical Disclaimer

All source code, pre-trained model weights, calibration thresholds, and evaluation artifacts in this repository are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).

This software is provided strictly for retrospective computational research and academic validation "AS IS" without warranty of any kind. It is not a cleared or approved medical device and must not be used for unsupervised clinical diagnosis or patient care. Because more than 30% of non-ST-elevation acute coronary syndromes present with a normal initial 12-lead ECG, a *No Acute ECG Ischemia* output cannot replace hospital 12-lead evaluation or serial high-sensitivity cardiac troponin testing in patients with persistent ischemic symptoms.
