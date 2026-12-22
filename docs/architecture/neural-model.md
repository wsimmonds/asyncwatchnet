# Neural Network Architecture

[← Signal & Capture](signal-and-capture.md) · [Architecture Overview](README.md) · [Next: Triage & Calibration →](triage-and-calibration.md)

> **TL;DR:** `AsyncWatchNetClinical` is a **2-seed ensemble** (`5.44M` parameters per seed, `10.87M` total, `43.95 MB` FP32) built from **4 parallel feature branches** fused into a **`768-D`** representation feeding **7 disentangled clinical heads**, paired with a decoupled **`29K`-parameter** `LeadPolarityGuardNet`.

---

## 1. Four-Branch Hybrid Topology

Each ensemble member (`core/models/clinical.py`, `core/models/blocks.py`) combines raw temporal deep learning with beat-aligned biophysical and 3D-VCG features:

```mermaid
flowchart TD
    X["Harmonized Leads (42 Hz FIR)<br/>I, III, CR2 (+ optional CR4)"] --> B1
    X --> B3
    X --> B4

    subgraph B1["Branch 1: Per-Lead Waveform Trunk (256-D)"]
        T["4x Single-Lead SE-Inception1D Towers<br/>(t0..t3, 680K params each)<br/>+ 4x Multi-Head AttnPool1D (p0..p3)"]
        T --> TR["Linear(1537 -> 256) + LN + SiLU + Drop(0.25)"]
    end

    T --> B2
    subgraph B2["Branch 2: Reciprocal Cross-Lead Attention (192-D)"]
        R["4-Head Self-Attention over 4 Lead Tokens (384 -> 128-D)<br/>+ RMS Equilibration -> 192-D"]
    end

    subgraph B3["Branch 3: Virtual 8-Lead BeatCNN (192-D)"]
        BC["R-Peak Median Beats (800 ms, 200 samples, anchor=50)<br/>10 Virtual Channels -> BeatCNN + RMS Equilibration -> 192-D"]
    end

    subgraph B4["Branch 4: Biophysical & 3D-VCG Encoder (128-D)"]
        PH["150-D Exact Physics + 28-D Watch 3D-VCG + Gated Driver-Smith<br/>RMSBalancedPhysEncoder (Lead-4 BN-masked) -> 128-D"]
    end

    TR --> FUSE["Concatenate: 256 + 192 + 192 + 128 = 768-D"]
    B2 --> FUSE
    B3 --> FUSE
    B4 --> FUSE

    FUSE --> H["7 Disentangled Clinical Heads<br/>each: Linear(768->128) + LN + SiLU + Drop(0.15) + Linear(128->1)"]
```

*(Note: Internal diagnostic utilities such as `audit_slab_energy` refer to Branches 1–4 as `Slab_A`–`Slab_D` in JSON keys for backward compatibility across archived benchmarks.)*

---

## 2. Exact Parameter Breakdown (Verified from Code)

Measured directly from `AsyncWatchNetClinical(n_heads=7)` (`weights/asyncwatchnet_clinical.pt`, version `4.5.0-deterministic-mimic-clean-7head`):

| Module | Role | Output Dim | Params (1 Seed) |
| :--- | :--- | :---: | ---: |
| `t0` – `t3` (4 towers) | Per-lead `SE-Inception1D` temporal encoders (`stem_short_bn_eps=3e-3`, `deep_se_floor=0.25`) | `192 × T` each | `2,718,544` |
| `p0` – `p3` (4 poolers) | Per-lead `MultiHeadAttnPool1D` (mean + attention pooling) | `384` each | `666,256` |
| `trunk` | Fused waveform projection (`1536 + has_lead4 -> 256`) | `256` | `394,240` |
| `reciprocal` | Cross-lead reciprocal attention (`ReciprocalLeadInteractionBlock`, RMS-equilibrated) | `192` | `725,120` |
| `beat_encoder` | `Virtual8LeadBeatEncoder` over `10` median-beat channels (`200` samples) | `192` | `193,552` |
| `phys_mlp` | `RMSBalancedPhysEncoder` over `150-D` biophysical + 3D-VCG features | `128` | `45,772` |
| `heads` (7 heads) | Independent 2-layer MLPs (`768 -> 128 -> 1` each) | `7` logits | `691,719` |
| **Total (1 seed)** | | **`768-D → 7`** | **`5,435,203`** |
| **Shipped 2-seed ensemble** | Averaged logits across 2 independently seeded models (`43.95 MB` FP32) | **`7` logits** | **`10,870,406`** |

---

## 3. Seven Disentangled Clinical Output Heads

Training a single binary "MI vs. Normal" head causes hospital mimics (old scars, LBBB, LVH, benign early repolarization, pericarditis) to trigger massive false alarms. `AsyncWatchNet` trains **7 explicit heads** (`HEAD_NAMES_7` in `core/models/clinical.py`):

| Index | Head Name | Loss Weight | Clinical Role |
| :---: | :--- | :---: | :--- |
| **0** | `acute_ste` | `1.35` | Primary acute ST-elevation / occlusive MI target |
| **1** | `active_ischemia` | `1.40` | Acute non-STE / territorial ischemia (ST depression, T-wave inversion) |
| **2** | `prior_scar` | `0.85` | Chronic / old myocardial infarction Q-waves (prevents scar false alarms) |
| **3** | `conduction_block` | `0.70` | LBBB, RBBB, paced rhythms, and wide-QRS confounders |
| **4** | `benign_early_repol` | `0.90` | Benign early repolarization (J-point/ST-elevation mimic in young healthy hearts) |
| **5** | `acute_pericarditis` | `0.95` | Diffuse concave ST-elevation / PR-depression (never safely cleared to `T−`) |
| **6** | `lvh_hypertrophy` | `0.75` | Left ventricular hypertrophy with strain (split from `conduction_block` in 7-head schema) |

---

## 4. Key Architectural Invariants

- **Strict 3-Lead / 4-Lead Isolation:** On 3-lead batches (`ALL_3L`), `t3` is bypassed completely, `CR4` is masked out of `reciprocal` attention, and the 31 Lead-4-gated channels in `phys_mlp` are excluded from BatchNorm statistics — guaranteeing zero contamination between 3L and 4L operating modes.
- **RMS Equilibration Across Branches:** Both `beat_encoder` and `phys_mlp` (and `reciprocal`) apply RMS normalization *before* dropout so low-dimensional physics features are never starved by the larger raw-waveform trunk.
- **Modality Dropout (`p = 0.15`):** During training, Branches 1 + 2 (raw waveform) are dropped 15% of the time, forcing the heads to stay accurate using beat-aligned morphology and 3D-VCG physics alone.

---

## 5. Standalone `LeadPolarityGuardNet`

Electrode misplacement (swapping hands on Lead I or using the wrong hand on the chest) can invert ST segments. Rather than coupling polarity detection into the diagnostic model, `LeadPolarityGuardNet` (`core/models/polarity_guard.py`) is a **completely independent** advisory network:

- **Size:** `28,979` parameters (`125.2 KB` FP32 checkpoint at `weights/asyncwatchnet_polarity_guard.pt`).
- **Inputs:** 3-class lightweight 1D CNN + 24-D Einthoven/Wilson physics pre-filter (`Normal`, `Lead-I Inversion`, `Chest Hand-Swap`).
- **Hard safety interlock:** Advisory warning only — it **never automatically sign-inverts** a patient’s ECG waveform (preventing catastrophic false flipping of a true acute STEMI). Outputs are masked to `NaN` whenever Beat-SQI fails.

---

[← Signal & Capture](signal-and-capture.md) · [Architecture Overview](README.md) · [Next: Triage & Calibration →](triage-and-calibration.md)
