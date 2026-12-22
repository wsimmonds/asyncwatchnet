# Smartwatch Cardiac Triage

[![CI](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/ci.yml)
[![Security](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/security.yml/badge.svg)](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/security.yml)
[![CodeQL](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/codeql.yml/badge.svg)](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/wsimmonds/smartwatch-cardiac-triage/badge)](https://scorecard.dev/viewer/?uri=github.com/wsimmonds/smartwatch-cardiac-triage)
[![Core Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/wsimmonds/smartwatch-cardiac-triage/badges/core-coverage.json)](https://github.com/wsimmonds/smartwatch-cardiac-triage/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wsimmonds/smartwatch-cardiac-triage)](https://github.com/wsimmonds/smartwatch-cardiac-triage/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25164134.svg)](https://doi.org/10.5281/zenodo.25164134)
[![Evidence Observatory](https://img.shields.io/badge/Evidence%20Observatory-GitHub%20Pages-0969da)](https://wsimmonds.github.io/smartwatch-cardiac-triage/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Computational research (**AsyncWatchNet**) exploring whether suspected heart attacks could be triaged directly on consumer smartwatches (or future low-cost handheld ECG hardware) in milliseconds, without a cloud server or a 12-lead ECG cart. Track full model evolution (`v2.0 → v4.5`), virtual-trial trends, and cited clinical deployment scenarios on the **[Live Evidence Observatory](https://wsimmonds.github.io/smartwatch-cardiac-triage/)**.

This repository contains retrospective computational research code and simulations, not a clinical tool, medical device, or consumer app. A standard wrist-to-finger smartwatch ECG measures a single voltage difference (Lead I), missing most inferior and anterior heart attacks.

Building on the 3-lead smartwatch protocol of Alonso Salinas et al. (*JACC: Advances*, 2027), AsyncWatchNet investigates whether a small neural network can triage 3 to 4 sequential watch contacts (wrist, lower-left abdomen, and chest, each with a finger on the crown acting as one ECG lead). Each contact requires 2.5 to 5.0 s of clean signal (about 45 to 60 s total including repositioning, or about 55 to 70 s on average when a 4th contact is taken).

> **Computational research only (not clinical validation):** Pre-clinical retrospective software evaluated on derived 12-lead hospital ECGs, simulated smartwatch filters/noise, and open wearable repositories. No prospective trial on live patient-worn acute chest-pain recordings has been performed. Not FDA, EMA, or ANVISA cleared, and not for patient use. Intended only to study symptomatic rapid triage, not asymptomatic screening (where prevalence under 0.5% makes even a 1% to 2% false-positive rate mostly false alarms). A non-alert output never rules out a heart attack or acute coronary syndrome.

| Section | Contents |
| :--- | :--- |
| [Concept Under Study](#concept-under-study) | High-level sequential contact and three-zone triage idea |
| [Model Footprint and Speed](#model-footprint-and-speed) | Headline model size and single-patient CPU latency |
| [Case-Control Virtual Trial](#case-control-virtual-trial-retrospective-simulation) | Simulated benchmark across 4 held-out cohorts |
| [Known Limitations](#known-limitations) | Current constraints and open research directions |
| [Reproduce and Verify](#reproduce-and-verify) | Offline verification, benchmark re-runs, retraining from scratch, and SBOM |
| [Architecture](#architecture) | Documentation and manuscript status |
| [Foundational Work and Thanks](#foundational-work-and-thanks) | Credits to the clinical and engineering teams behind the foundational studies |

## Concept Under Study

AsyncWatchNet tests whether 3 to 4 quick sequential contacts and a tiny offline model can bring rapid cardiac triage anywhere, from a smartwatch on your wrist to low-cost hardware in ambulances, crowded clinics, and regions where 12-lead ECG carts are delayed or scarce. The goal is simple: fast-track unmistakable acute injury, defer uncertain cases to a formal 12-lead ECG, and run in milliseconds with no cloud or specialist required.

## Model Footprint and Speed

Small and fast enough to run directly on a smartwatch or low-cost handheld chip, with no cloud required. Measured on Apple Silicon CPU (full pipeline, batch size 1):

| Model | Size (FP32) | Latency |
| :--- | :---: | :---: |
| **AsyncWatchNet** (ensemble) | 42.0 MB | 13.5 ms (3 contacts), 16.1 ms (4) |
| **LeadPolarityGuardNet** (lead-flip check) | 122 KB | 1.4 ms |

Full parameter counts and single-member timings are in [docs/overview.md](docs/overview.md).

## Case-Control Virtual Trial (Retrospective Simulation)

Retrospective simulation on **derived 12-lead hospital ECGs** (not live patient-worn recordings), evaluated across **200 patient-disjoint draws** matched to the enriched case-control mix of Alonso Salinas et al. (*JACC: Advances*, 2027): **combined acute MI/STEMI + non-STE active ischemia (1:1) vs. pure normals** (not consecutive ED arrival prevalence):

| Held-Out Cohort | Variant | AUROC | 3-Zone Flagged (`T+` or `T?`) | 3-Zone Ctrl FA (`T+`) | **Sens. @ `95.9%` Spec.** | **Sens. @ `94.1%` Spec.** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-IV Fold 9** (Boston, N=309) | Clean Hospital | 0.978 | 96.1% | 0.38% | 88.0% | 91.5% |
|  | Apple Watch S9 (+12 dB) | 0.974 | 96.5% | 0.04% | 86.9% | 90.6% |
| **PTB-XL Fold 10** (Germany, N=100) | Clean Hospital | 0.984 | 95.3% | 0.09% | 87.9% | 92.9% |
|  | Apple Watch S9 (+12 dB) | 0.980 | 94.6% | 0.00% | 88.0% | 91.9% |
| **Georgia G12EC** (Atlanta, N=252) | Clean Hospital | 0.949 | 96.0% | 1.49% | 76.3% | 80.6% |
|  | Apple Watch S9 (+12 dB) | 0.950 | 93.9% | 1.54% | 76.7% | 81.5% |
| **Chapman–Shaoxing** (China, N=309) | Clean Hospital | 0.944 | 94.3% | 0.37% | 70.3% | 77.5% |
|  | Apple Watch S9 (+12 dB) | 0.933 | 95.9% | 0.41% | 69.7% | 75.2% |

*Salinas et al. reader reference (non-equivalent live patient-worn recordings, N=309): **1 blinded cardiologist = `93.2%` sens. @ `95.9%` spec.** | **2 clinical cardiologists = `86.6%` sens. @ `94.1%` spec.***

For heavier `+6 dB` motion-stress rows, `T?` referral rates, protocol details, and disclaimers, see **[docs/overview.md](docs/overview.md)**. For full-archive acute-only results (134,881 ECGs), mimic safety, 4 smartwatch filters, and live human wearable audits, see **[docs/cohorts.md](docs/cohorts.md)**.

## Known Limitations

This is the author's first project of this kind. Whilst best endeavours have been taken throughout, independent clinical and technical feedback is actively sought, and the work is being published in the interests of sharing.

- Timeboxed first proof-of-concept
- Short-window speed trade-off (intentional)
- No personal baseline or over-time evolution
- NSTEMI blind spot and multi-modal sensing (future hypothesis)
- No automatic hardware or firmware change detection
- Derived hospital leads vs. live acute chest pain
- Ventricular bigeminy, trigeminy, and frequent premature beats
- Chest hand-swap detection
- Single-tier Rule-In (`T+`) vs. locked 4-zone high-confidence stratification (`T++ / T+ / T? / T−`, future regulatory & clinical pathway alignment with FDA, EU MDR, MHRA, and ESC/AHA)
- Inter-scan heart-rate drift (`|ΔHR|`) across sequential 45–70 s contacts
- Smartwatch firmware distortion on extreme and subtle ST shifts

For full descriptions, see **[docs/limitations.md](docs/limitations.md)**.

## Reproduce and Verify

### Run in Google Colab

- Zero-shot reproduction & virtual trial (Free T4): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wsimmonds/smartwatch-cardiac-triage/blob/main/notebooks/colab_reproduce_eval.ipynb)
- From-scratch training & full MIMIC-IV-ECG (Colab Pro/Pro+): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wsimmonds/smartwatch-cardiac-triage/blob/main/notebooks/colab_train_full.ipynb)

### Run in GitHub Codespaces / Dev Container

- Pre-configured isolated Python 3.12 + `uv` devcontainer (runs `make verify` automatically on startup; works in GitHub Codespaces or locally via VS Code Dev Containers): [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/wsimmonds/smartwatch-cardiac-triage)

### Run locally (inference via Modal or GCP)

```bash
make verify          # Offline: verify SHA-256 checksums, SBOM, frozen weights, and all unit tests (~20 s)
```

To re-run evaluation or retrain from scratch (defaults to `PROVIDER=local`; set `PROVIDER=modal|gcp` in `.env` or on the command line):

```bash
make ingest          # Download & cache datasets (~60 GB total incl. MIMIC-IV-ECG; ~7 GB without MIMIC)
make virtual-trial   # Salinas-matched case-control virtual trial (4 cohorts x clean + Apple Watch S9 noise)
make eval            # Held-out zero-shot evaluation on frozen checkpoints (77,640 ECGs at default 20k MIMIC cap)
make train           # Retrain ensemble and LeadPolarityGuardNet from scratch
```

For all commands, see **[docs/commands.md](docs/commands.md)**

See **[docs/colab.md](docs/colab.md)** for hardware tiers, runtime estimates, and Google Drive checkpoint persistence.

## Architecture

Full technical specifications — verified directly against `src/asyncwatchnet/` — live under **[docs/architecture/](docs/architecture/README.md)**:

- **[Architecture Overview](docs/architecture/README.md)** — End-to-end pipeline flowchart, system specs at a glance, and why asynchronous modeling beats synthetic 12-lead reconstruction
- **[Signal Physics & Adaptive Capture](docs/architecture/signal-and-capture.md)** — Bipolar `[I, III, CR2]` + `CR4` geometry, 42 Hz FIR harmonization, `2.5 s → 5.0 s` Best-SQI capture, and Beat-SQI floors
- **[Neural Network Architecture](docs/architecture/neural-model.md)** — 4-branch `AsyncWatchNet` topology (`768-D` fusion, 7 clinical heads, exact parameter counts) and standalone `LeadPolarityGuardNet`
- **[Clinical Triage, Calibration & Safety](docs/architecture/triage-and-calibration.md)** — Locked 3-zone Mondrian conformal triage, Regime-A `3→4L` escalation, Stage-2 BER brake, pericarditis interlock, and planned `T++` 4-zone roadmap
- **[Software Architecture & Reproducibility](docs/architecture/software-and-reproducibility.md)** — Hexagonal zero-I/O `core/` boundary, Sealed Test Vault splits, `make verify`, SBOM, and Evidence Observatory

The companion preprint manuscript is being finalized separately.

## Foundational Work and Thanks

This project builds directly on the clinical and biomedical engineering research of Dr. Gonzalo Luis Alonso Salinas, Mauro Buelga Suárez, S. González-Cabeza, Joaquín Recas, Prof. Manuel Blanco-Velasco, and their colleagues:

| Foundational Study | Authors | Venue and Link |
| :--- | :--- | :--- |
| 3-Lead Smartwatch Clinical Trial | G. L. Alonso Salinas, M. Buelga Suárez, J. Aboal Viñas, M. T. López-Lluva, P. Pastor Pueyo, A. Martínez-León, et al. | *JACC: Advances* (2027), [DOI](https://doi.org/10.1016/j.jacadv.2026.103558) |
| Smartwatch Bipolar Chest Polarities | M. Buelga Suárez, C. Plaza-Seco, R. Matía Francés, G. L. Alonso Salinas, M. Blanco-Velasco | *JMIR Cardio* (2026), [DOI](https://doi.org/10.2196/86621) |
| 3-Lead vs. 12-Lead Classification | S. González-Cabeza, M. Sanz-Guerrero, L. Piñuel, M. L. Buelga Suárez, G. L. Alonso Salinas, M. Diaz-Vicente, et al. | *Med Eng Phys* (2025), [DOI](https://doi.org/10.1016/j.medengphy.2025.104419) |
| Smartwatch Simulator Benchmark | J. Recas, M. Buelga Suárez, S. González-Cabeza, M. Sanz-Guerrero, M. Diaz-Vicente, A. Rebolleda Sánchez, et al. | *PhysioNet* [DOI](https://doi.org/10.13026/g59m-vn30), *BSPC* [DOI](https://doi.org/10.1016/j.bspc.2025.109373) |

Open data: thanks to the teams behind PhysioNet (PTB-XL, MIMIC-IV-ECG, Georgia G12EC, Chapman-Shaoxing, MIT-BIH NSTDB) and Zenodo (SJLIFE, WatchMyHeart, wECGdb).

## Use of AI Declaration

Gemini 4 models (Neon, Helium, and Carbon) were used to assist throughout this project, including software engineering, debugging, analysis, and documentation. All code, weights, artifacts, documentation, and reported results are provided strictly for research purposes **"AS IS"**, without warranty, guarantee, representation of accuracy, or liability of any kind, including any implied warranty of merchantability, fitness for a particular purpose, or clinical safety.

License: Apache-2.0 ([LICENSE](LICENSE)).
