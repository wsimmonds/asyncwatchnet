# Architecture Overview

**AsyncWatchNet** is an offline neural triage prototype for sequential dry-contact smartwatch electrocardiograms (ECGs). It analyzes 3 to 4 sequential single-lead strips and assigns each recording to one of three triage zones (`T+` Urgent Alert, `T?` Indeterminate / 12-Lead Referral, or `T−` Low-Probability Non-Alert) on CPU without cloud connectivity or synthetic 12-lead reconstruction.

---

## End-to-End Pipeline

```mermaid
flowchart LR
    A["1. Sequential Watch Capture<br/>3 contacts: I, III, CR2<br/>(2.5 s Best-SQI, 5.0 s fallback)"] --> B["2. Signal Front-End<br/>42 Hz linear-phase FIR<br/>+ Beat-SQI check"]
    B --> C["3. AsyncWatchNet Ensemble<br/>4 parallel branches -> 768-D fusion<br/>-> 7 clinical output heads"]
    C --> D["4. Conformal Triage<br/>Logit combiner + BER veto<br/>+ Pericarditis safety gate"]
    D -->|Decided T+ or T-| E["3-Lead Output<br/>(~41-59% stop at 3 leads)"]
    D -->|Uncertain or mimic ambiguity| F["Optional 4th Contact (CR4)<br/>Adaptive 3-to-4-lead escalation<br/>(~3.4-3.6 leads/patient)"]
    F --> C
    B -.-> G["LeadPolarityGuardNet<br/>(29k params, advisory<br/>swap/inversion check)"]
```

---

## System Specification

| Component | Shipped Value (`v4.5`) | Role |
| :--- | :--- | :--- |
| **Input leads** | `[Lead I, Lead III, CR2]` + optional `CR4` | Covers frontal and precordial walls sequentially with one watch |
| **Capture window** | `2.5 s` Best-SQI (`5.0 s` fallback if SQI thresholds fail) | ~45 to 70 s total contact time; resilient to brief motion bursts |
| **Signal front-end** | `250 Hz`, `42.0 Hz` (`51`-tap) linear-phase FIR + DC removal | Harmonizes passband bandwidth across hospital carts and watches |
| **Neural ensemble** | 2-seed `AsyncWatchNetClinical` (`5.44M` params/seed; `10.87M` total) | `41.9 MiB` (`43.95 MB`) FP32 on disk; ~13.5 to 16.1 ms CPU latency |
| **Feature fusion** | 4 parallel branches (`256 + 192 + 192 + 128 = 768-D`) | Combines raw rhythm, cross-lead interaction, median beats, and 3D VCG |
| **Output heads** | 7 multi-task clinical output heads | Separates acute injury from chronic scar, conduction block, LVH, BER, and pericarditis |
| **Polarity guard** | Standalone `LeadPolarityGuardNet` (`28,979` params; `122 KiB`) | Advisory detection of Lead-I flips and chest hand-swaps (never auto-inverts) |
| **Decision layer** | Locked 2D `(Class × Beat-SQI)` Mondrian conformal triage | Provides finite-sample coverage; routes noisy or ambiguous strips to `T?` |

---

## Why Sequential Modeling Instead of Synthetic 12-Lead Reconstruction?

A consumer smartwatch records one bipolar lead at a time. While the user repositions the watch from wrist (`Lead I`) to abdomen (`Lead III`) to chest (`CR2`/`CR4`), heart rate, beat phase, and respiration change.

Reconstructing a synthetic simultaneous 12-lead ECG from non-simultaneous beats can introduce phase and morphology artifacts under ectopy or heart-rate drift. `AsyncWatchNet` instead processes each lead independently in time and fuses information at two levels:

1. **Learned waveform level:** Per-lead convolutional encoders paired with cross-lead reciprocal attention.
2. **Beat-aligned physiological level:** Per-lead median beats (`800 ms`, QRS-onset anchored) projected algebraically into virtual frontal and precordial views and 3D vectorcardiography (VCG) features.

---

## Specification Pages

Each page below is self-contained and verified against `src/asyncwatchnet/`:

1. **[Signal Physics & Adaptive Capture](signal-and-capture.md):** Bipolar watch lead geometry (`I, III, CR2, CR4`), 42 Hz FIR bandwidth harmonization, `2.5 s -> 5.0 s` Best-SQI capture, and Beat-SQI quality floors.
2. **[Neural Network Architecture](neural-model.md):** Four-branch `AsyncWatchNetClinical` topology, `768-D` fusion, 7 clinical output heads, parameter breakdown, and standalone `LeadPolarityGuardNet`.
3. **[Clinical Triage, Calibration & Safety](triage-and-calibration.md):** Locked 3-zone Mondrian conformal triage (`T+ / T? / T−`), adaptive `3 -> 4`-lead escalation with SQI fallback, conditional BER veto, pericarditis clearance block, and planned 4-zone (`T++`) stratification.
4. **[Software Architecture & Reproducibility](software-and-reproducibility.md):** Hexagonal and vertical-slice package layout (`core/` zero-I/O boundary), patient-disjoint split governance, `make verify`, SBOM, and the Evidence Observatory.

---

> **Pre-clinical research notice:** This specification documents retrospective computational research software only. It is not cleared by the FDA, EMA, MHRA, or ANVISA for clinical diagnosis or patient use. See [Known Limitations](../limitations.md).
