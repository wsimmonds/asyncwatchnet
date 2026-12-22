# Software Architecture & Reproducibility

[← Triage & Calibration](triage-and-calibration.md) · [Architecture Overview](README.md)

> **TL;DR:** The codebase follows a **Hexagonal (Ports & Adapters) + Vertical-Slice** architecture where `core/` is strictly **zero-I/O** (enforced by an AST test), every external dataset and cloud provider is isolated behind typed `Protocol` ports, all tests live directly beside the code they verify (`235` passing specs), and every release artifact is protected by SHA-256 checksums, a CycloneDX SBOM, and a deterministic static Evidence Observatory.

---

## 1. Hexagonal & Vertical-Slice Layout

```text
src/asyncwatchnet/
├── core/                  # ZERO-I/O pure math, signal processing, models, triage, metrics
│   ├── signal/            #   42 Hz FIR filters, bipolar derivation, Beat-SQI, 3D-VCG features
│   ├── models/            #   AsyncWatchNetClinical, building blocks, LeadPolarityGuardNet
│   ├── triage/            #   Mondrian conformal calibration, safety interlocks, escalation merge
│   └── metrics/           #   Bootstrap CIs, ROC operating points, likelihood ratios
├── ports/                 # Typed Protocol interfaces (CohortSource, SplitGuard, CheckpointStore,
│                          #   ArtifactSink, TrainingProvider)
├── app/                   # Use-case workflows (each owns its self-registering CLI Command)
│   ├── training/          #   Deterministic training loop & polarity guard trainer
│   ├── calibration/       #   Conformal recalibration & Stage-2 BER differential fitting
│   ├── evaluation/        #   Sealed-vault clinical validation, Salinas virtual trial, wearable audit
│   ├── benchmarks/        #   Window-length & bradycardia stress suites
│   └── evidence/          #   Longitudinal evidence ledger, cited clinical scenarios, static site builder
└── adapters/              # Concrete I/O implementations
    ├── cli/               #   Thin auto-discovering CLI shell (no central god-file)
    ├── cohorts/           #   Isolated per-cohort adapters: ptbxl/, mimic/, georgia/, chapman/,
    │                      #     nstdb/, smartwatches/
    └── providers/         #   Compute backends: local (CPU/MPS/CUDA), Modal, GCP Vertex AI
```

### Architectural Boundaries Enforced by Automated Tests
- **Strict Zero-I/O `core/` boundary:** An AST test (`adapters/test_release_and_runtime.py`) verifies that `core/` never imports `urllib`, `requests`, `subprocess`, `modal`, `google.cloud`, `adapters`, or `app` — guaranteeing that signal processing, model forward passes, and triage logic can run identically on laptops, CI containers, or edge runtimes.
- **Co-located behavior-driven tests:** Every domain slice keeps its `test_*.py` directly beside the module under test (no detached top-level `tests/` folder).
- **Self-registering CLI commands:** Each workflow defines its own `Command` subclass (via `__init_subclass__`) discovered automatically by `adapters/cli/`.

---

## 2. Patient-Disjoint Splits & Sealed Test Vault Governance

Strict anti-leakage boundaries are enforced by `SplitGuard` across all 134,881+ evaluated ECGs:

| Partition | Cohorts | Allowed Use |
| :--- | :--- | :--- |
| **`TRAIN`** | PTB-XL Folds 1–8, MIMIC-IV-ECG Folds 0–7 (patient-disjoint) | Neural network weight optimization |
| **`DEV-SELECT`** | 3-way patient-disjoint subsplit of PTB-XL Fold 9 & MIMIC-IV-ECG Fold 8 | Early stopping, checkpoint selection, logit combiner & Stage-2 BER fitting |
| **`CONFORMAL-CAL`** | Disjoint subsplit of PTB-XL Fold 9 & MIMIC-IV-ECG Fold 8 | Fitting locked 2D `(Class × Beat-SQI)` Mondrian conformal cutoffs |
| **`DEV-EVAL`** | Disjoint subsplit of PTB-XL Fold 9 & MIMIC-IV-ECG Fold 8 | Pre-vault internal sanity verification |
| **`SEALED TEST VAULT`** | PTB-XL Fold 10, MIMIC-IV-ECG Fold 9, Georgia G12EC (unseen), Chapman-Shaoxing (unseen) | **Zero-shot evaluation only** — never used for training, tuning, or threshold fitting |
| **`REAL WEARABLES`** | wECGdb (`n=64` live wearable / `n=92` paired clinical), SJLIFE Apple Watch S7 (`n=243`), WatchMyHeart (`n=184`) | Secondary external live-watch audits |

---

## 3. Reproducibility, Provenance & Supply Chain

| Gate / Artifact | Command / File | What It Verifies |
| :--- | :--- | :--- |
| **Offline full check** | `make verify` | Verifies `SHA256SUMS.txt` on frozen weights + artifacts, runs all `235` unit tests, and checks doc-to-artifact table consistency |
| **Static analysis** | `make lint` | Ruff (`E, F, W, I, B, BLE, C90, SIM, RUF`) across `src/`, `scripts/`, `notebooks/` |
| **SBOM & Security** | `sbom.cdx.json`, `.github/workflows/security.yml`, `scorecard.yml`, `codeql.yml` | CycloneDX 1.5 SBOM from `uv.lock`, CodeQL, OpenSSF Scorecard, SLSA provenance attestations |
| **Model promotion** | `scripts/promote_release.py` | Archives prior model artifacts under `artifacts/archive/<ver>/`, promotes new weights/JSONs, regenerates checksums and docs |
| **Evidence Observatory** | `make evidence`, `.github/workflows/pages.yml` | Deterministically compiles `artifacts/` + `artifacts/archive/*/` into the static GitHub Pages monitoring site (`https://wsimmonds.github.io/smartwatch-cardiac-triage/`) |

---

[← Triage & Calibration](triage-and-calibration.md) · [Architecture Overview](README.md)
