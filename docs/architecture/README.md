# Architecture Overview

> **TL;DR:** **Smartwatch Cardiac Triage (`AsyncWatchNet`)** is a lightweight, offline neural triage system that reads **3 to 4 sequential dry-contact smartwatch ECG strips** (`2.5–5.0 s` each) and outputs a **locked 3-zone clinical triage decision** (`T+` Urgent Alert, `T?` Indeterminate / 12-Lead Referral, or `T−` Low-Probability Non-Alert) in milliseconds on CPU — with zero cloud dependency and without reconstructing a fake simultaneous 12-lead ECG.

---

## End-to-End Pipeline

```mermaid
flowchart LR
    A["1. Sequential Watch Capture<br/>3 contacts: I, III, CR2<br/>(2.5 s Best-SQI, 5.0 s fallback)"] --> B["2. Signal Front-End<br/>42 Hz linear-phase FIR<br/>+ Beat-SQI check"]
    B --> C["3. AsyncWatchNet (2-Seed Ensemble)<br/>4 parallel branches -> 768-D fusion<br/>-> 7 clinical heads"]
    C --> D["4. Locked Conformal Triage<br/>7-head combiner + Stage-2 BER brake<br/>+ Pericarditis interlock"]
    D -->|Decided T+ or T-| E["Final 3-Lead Output<br/>(~50% of patients)"]
    D -->|Uncertain T?| F["Optional 4th Contact (CR4)<br/>Regime-A Escalation<br/>(~3.4-3.6 scans avg)"]
    F --> C
    B -.-> G["LeadPolarityGuardNet<br/>(29K params, advisory<br/>swap/inversion check)"]
```

---

## System Spec at a Glance

| Component | Shipped Value (`model v4.5`) | Why It Matters |
| :--- | :--- | :--- |
| **Input leads** | `[Lead I, Lead III, CR2]` + optional `CR4` | Captures frontal + precordial walls sequentially using one watch |
| **Capture window** | `2.5 s` Best-SQI (`5.0 s` fallback if `min SQI < 0.60`) | ~45–70 s total patient contact time, resilient to motion bursts |
| **Signal front-end** | `250 Hz`, `42.0 Hz` (`51`-tap) linear-phase FIR + DC removal | Strips >42 Hz hospital-cart signatures so watch & hospital inputs align |
| **Neural ensemble** | 2-seed `AsyncWatchNetClinical` (`5.44M` params/seed; `10.87M` total) | `43.95 MB` FP32 on disk; millisecond CPU inference, zero cloud |
| **Feature fusion** | 4 parallel branches (`256 + 192 + 192 + 128 = 768-D`) | Combines raw rhythm, cross-lead reciprocity, aligned beats, and 3D-VCG physics |
| **Output heads** | 7 disentangled clinical heads | Separates acute STEMI/ischemia from scar, BBB, LVH, BER, and pericarditis |
| **Polarity guard** | Standalone `LeadPolarityGuardNet` (`28,979` params; `125.2 KB`) | Advisory detection of Lead-I flips and chest hand-swaps (never auto-inverts) |
| **Decision layer** | Locked 2D `(Class × Beat-SQI)` Mondrian conformal triage | Guarantees finite-sample coverage; routes noisy/ambiguous strips to `T?` |

---

## Why Asynchronous — Not Synthetic 12-Lead?

A consumer smartwatch only records **one lead at a time**. Between moving the watch from wrist (`Lead I`) to abdomen (`Lead III`) to chest (`CR2`/`CR4`), the patient’s heart rate, beat phase, and respiration shift.

Instead of forcing non-simultaneous beats into a synthetic 12-lead ECG (which breaks under ectopy or heart-rate drift), `AsyncWatchNet` processes each lead **independently in time** and fuses them at two levels:
1. **Learned representation level:** per-lead waveform towers + cross-lead reciprocal attention.
2. **Beat-aligned physiological level:** per-lead median beats (`800 ms`, R-peak anchored) projected algebraically into virtual frontal/precordial views and 3D vectorcardiography (VCG) features.

---

## Detailed Specification Pages

Read only the section you need — each page is self-contained and verified directly against `src/asyncwatchnet/`:

1. **[Signal Physics & Adaptive Capture](signal-and-capture.md)** — Bipolar watch lead geometry (`I, III, CR2, CR4`), 42 Hz FIR harmonization, `2.5 s → 5.0 s` Best-SQI capture, and Beat-SQI quality floors.
2. **[Neural Network Architecture](neural-model.md)** — Exact 4-branch `AsyncWatchNet` topology, `768-D` fusion, 7 clinical heads, parameter breakdown, and standalone `LeadPolarityGuardNet`.
3. **[Clinical Triage, Calibration & Safety](triage-and-calibration.md)** — Locked 3-zone Mondrian conformal triage (`T+ / T? / T−`), Regime-A `3→4L` escalation with SQI fallback, Stage-2 BER brake, pericarditis interlock, and planned 4-zone (`T++`) alignment.
4. **[Software Architecture & Reproducibility](software-and-reproducibility.md)** — Hexagonal / vertical-slice package layout (`core/` zero-I/O boundary), Sealed Test Vault governance, `make verify`, SBOM, and the Evidence Observatory.

---

> **Pre-clinical research notice:** This architecture specification documents retrospective computational research software only. It is not cleared by the FDA, EMA, MHRA, or ANVISA for clinical diagnosis or patient use. See [Known Limitations](../limitations.md).
