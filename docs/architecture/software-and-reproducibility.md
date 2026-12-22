# Software Architecture & Reproducibility

[← Triage & Calibration](triage-and-calibration.md) · [Architecture Overview](README.md)

The codebase follows a hexagonal (ports and adapters) and vertical-slice layout in which `core/` is strictly zero-I/O and verified by an AST boundary test. All unit tests are co-located beside the modules they verify (`235` passing specs), and release artifacts are protected by SHA-256 checksums, a CycloneDX software bill of materials (SBOM), and a static Evidence Observatory.

---

## 1. Hexagonal & Vertical-Slice Layout

```text
src/asyncwatchnet/
├── core/                  # Zero-I/O pure math, signal processing, models, triage, metrics
│   ├── signal/            #   42 Hz FIR filters, bipolar derivation, Beat-SQI, 3D-VCG features
│   ├── models/            #   AsyncWatchNetClinical, building blocks, LeadPolarityGuardNet
│   ├── triage/            #   Mondrian conformal calibration, safety interlocks, escalation merge
│   └── metrics/           #   Bootstrap CIs, ROC operating points, likelihood ratios
├── ports/                 # Typed Protocol / ABC interfaces (CohortSource, SplitGuard,
│                          #   CheckpointStore, ArtifactSink, TrainingProvider)
├── app/                   # Use-case workflows (each owns its self-registering CLI Command)
│   ├── training/          #   Deterministic training loop & polarity guard trainer
│   ├── calibration/       #   Conformal recalibration, capture fallback, BER veto fitting
│   ├── evaluation/        #   Held-out clinical validation, Salinas virtual trial, wearable audit
│   ├── benchmarks/        #   Window-length & bradycardia stress suites
│   └── evidence/          #   Longitudinal evidence ledger, cited clinical scenarios, site builder
└── adapters/              # Concrete I/O implementations
    ├── cli/               #   Thin auto-discovering CLI shell
    ├── cohorts/           #   Isolated per-cohort adapters: ptbxl/, mimic/, georgia/, chapman/,
    │                      #     nstdb/, smartwatches/
    └── providers/         #   Compute backends: local (CPU/MPS/CUDA), Modal, GCP Vertex AI
```

### Enforced Architectural Boundaries
- **Zero-I/O `core/` boundary:** An AST test (`adapters/test_release_and_runtime.py`) verifies that `core/` never imports `adapters`, `app`, `urllib`, `http`, `requests`, `modal`, or `argparse`. This keeps signal processing, model forward passes, and triage logic portable across laptops, CI containers, and edge runtimes.
- **Co-located behavior-driven tests:** Every domain module keeps its `test_*.py` directly beside the code under test rather than in a detached top-level `tests/` directory.
- **Self-registering CLI commands:** Each workflow defines its own `Command` subclass (via `__init_subclass__`), auto-discovered by `adapters/cli/`.

---

## 2. Patient-Disjoint Splits & Held-Out Test Governance

Strict anti-leakage boundaries are enforced by `SplitGuard` across all `134,881` held-out hospital ECGs and `276` evaluated wearable participants:

| Partition | Cohorts | Allowed Use |
| :--- | :--- | :--- |
| **`TRAIN`** | PTB-XL Folds 1 to 8, MIMIC-IV-ECG Folds 0 to 7 (patient-disjoint) | Neural network weight optimization |
| **`DEV-SELECT`** | Disjoint subsplit of PTB-XL Fold 9 and MIMIC-IV-ECG Fold 8 | Early stopping, checkpoint selection, logit combiner, BER veto, and routing policy |
| **`CONFORMAL-CAL`** | Disjoint subsplit of PTB-XL Fold 9 and MIMIC-IV-ECG Fold 8 | Fitting locked 2D `(Class × Beat-SQI)` Mondrian conformal cutoffs |
| **`DEV-EVAL`** | Disjoint subsplit of PTB-XL Fold 9 and MIMIC-IV-ECG Fold 8 | Pre-release internal verification |
| **Held-Out Test Cohorts** *(Sealed Test Vault)* | PTB-XL Fold 10, MIMIC-IV-ECG Fold 9, Georgia G12EC (unseen), Chapman-Shaoxing (unseen) | Zero-shot evaluation only; excluded from training, tuning, and calibration |
| **Live Wearable Audits** | SJLIFE (`91` participants / `243` pairs), WatchMyHeart (`93` participants / `184` strips), wECGdb (`92` participants / `64` paired wearable) | Secondary external real-human wearable audits |

---

## 3. Reproducibility, Provenance & Supply Chain

| Gate / Artifact | Command / File | What It Verifies |
| :--- | :--- | :--- |
| **Offline full check** | `make verify` | Verifies `SHA256SUMS.txt` on frozen weights and JSON artifacts, checks `sbom.cdx.json`, checks doc-to-artifact consistency, and runs all `235` unit tests |
| **Static analysis** | `make lint` | Ruff (`E, F, W, I, B, BLE, C90, SIM, RUF`) across `src/`, `scripts/`, and `notebooks/` |
| **Type & security checks** | `make typecheck`, `make security` | Static type checking (`ty`) on `core/` and `ports/`, Ruff S-rules, `pip-audit`, and Apache-2.0 license policy |
| **SBOM & CI workflows** | `sbom.cdx.json`, `.github/workflows/security.yml`, `scorecard.yml`, `codeql.yml` | CycloneDX SBOM from `uv.lock`, CodeQL, OpenSSF Scorecard, and SLSA provenance attestations |
| **Model promotion** | `scripts/promote_release.py` | Archives prior artifacts under `artifacts/archive/<ver>/`, promotes new weights/JSONs, and regenerates checksums and docs |
| **Evidence Observatory** | `make evidence`, `.github/workflows/pages.yml` | Deterministically compiles `artifacts/` and `artifacts/archive/*/` into the static GitHub Pages site (`https://wsimmonds.github.io/smartwatch-cardiac-triage/`) |

---

[← Triage & Calibration](triage-and-calibration.md) · [Architecture Overview](README.md)
