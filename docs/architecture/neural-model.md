# Neural Network Architecture

[← Signal & Capture](signal-and-capture.md) · [Architecture Overview](README.md) · [Next: Triage & Calibration →](triage-and-calibration.md)

`AsyncWatchNetClinical` is a 2-seed ensemble of four-branch hybrid networks that fuses learned waveform representations with beat-aligned morphology and vectorcardiography (VCG) features. A separate, decoupled network (`LeadPolarityGuardNet`) provides advisory detection of electrode polarity flips and chest hand-swaps.

---

## 1. Four-Branch Hybrid Topology

Each ensemble member (`core/models/clinical.py`, `core/models/blocks.py`) processes harmonized bipolar leads through four parallel branches into a `768-D` fused representation:

```mermaid
flowchart TD
    X["Harmonized Leads (42 Hz FIR)<br/>I, III, CR2 (+ optional CR4)"] --> B1
    X --> B3
    X --> B4

    subgraph B1["Branch 1: Per-Lead Waveform Trunk (256-D)"]
        T["4x Single-Lead SE-Inception1D Towers<br/>(t0..t3, 680k params each)<br/>+ 4x Multi-Head AttnPool1D (p0..p3)"]
        T --> TR["Linear(1537 -> 256) + LN + SiLU + Drop(0.25)"]
    end

    T --> B2
    subgraph B2["Branch 2: Reciprocal Cross-Lead Attention (192-D)"]
        R["4-Head Self-Attention over 4 Lead Tokens (384 -> 128-D)<br/>+ 6 Pairwise Interactions + RMS Equilibration -> 192-D"]
    end

    subgraph B3["Branch 3: Virtual 8-Lead BeatCNN (192-D)"]
        BC["QRS-Onset Median Beats (800 ms, 200 samples, anchor=50)<br/>10 Virtual Channels -> BeatCNN + RMS Equilibration -> 192-D"]
    end

    subgraph B4["Branch 4: Biophysical & 3D-VCG Encoder (128-D)"]
        PH["150-D Total Features (122-D Morphology/Driver-Smith + 28-D 3D-VCG)<br/>RMSBalancedPhysEncoder (Lead-4 BN-masked) -> 128-D"]
    end

    TR --> FUSE["Concatenate: 256 + 192 + 192 + 128 = 768-D"]
    B2 --> FUSE
    B3 --> FUSE
    B4 --> FUSE

    FUSE --> H["7 Multi-Task Clinical Output Heads<br/>each: Linear(768->128) + LN + SiLU + Drop(0.15) + Linear(128->1)"]
```

*Internal diagnostic utilities such as `audit_slab_energy` retain the legacy JSON keys `Slab_A` through `Slab_D` for Branches 1 through 4 to maintain backward compatibility with archived benchmark files.*

---

## 2. Parameter Breakdown

Measured directly from `AsyncWatchNetClinical(n_heads=7)` (`weights/asyncwatchnet_clinical.pt`, version `4.5.0-deterministic-mimic-clean-7head`):

| Module | Role | Output Dim | Params (1 Seed) |
| :--- | :--- | :---: | ---: |
| `t0` to `t3` (4 towers) | Per-lead anti-aliased `SE-Inception1D` encoders (`stem_short_bn_eps=3e-3`, `deep_se_floor=0.25`) | `192 × T` each | `2,718,544` |
| `p0` to `p3` (4 poolers) | Per-lead `MultiHeadAttnPool1D` concatenated with temporal mean pooling | `384` each | `666,256` |
| `trunk` | Fused waveform projection (`1536 + has_lead4 -> 256`) | `256` | `394,240` |
| `reciprocal` | `ReciprocalLeadInteractionBlock` (4-head self-attention + pairwise interactions, RMS-equilibrated) | `192` | `725,120` |
| `beat_encoder` | `Virtual8LeadBeatEncoder` over `10` median-beat channels (`200` samples) | `192` | `193,552` |
| `phys_mlp` | `RMSBalancedPhysEncoder` over `150-D` biophysical and 3D-VCG features | `128` | `45,772` |
| `heads` (7 heads) | Independent 2-layer MLPs (`768 -> 128 -> 1` each) | `7` logits | `691,719` |
| **Total (1 seed)** | | **`768-D -> 7`** | **`5,435,203`** |
| **Shipped 2-seed ensemble** | Averaged logits across 2 independently seeded models (`41.9 MiB` / `43.95 MB` FP32) | **`7` logits** | **`10,870,406`** |

---

## 3. Seven Multi-Task Clinical Output Heads

Training a single binary myocardial infarction (MI) vs. normal classifier causes common ECG mimics to trigger frequent false alerts. `AsyncWatchNetClinical` uses 7 dedicated output heads (`HEAD_NAMES_7` in `core/models/clinical.py`):

| Index | Head Name | Loss Weight | Clinical Target |
| :---: | :--- | :---: | :--- |
| **0** | `acute_ste` | `1.35` | Acute ST-elevation / occlusive MI |
| **1** | `active_ischemia` | `1.40` | Acute non-ST-elevation / territorial ischemia (ST depression, T-wave inversion) |
| **2** | `prior_scar` | `0.85` | Prior myocardial infarction (chronic Q-wave scar) |
| **3** | `conduction_block` | `0.70` | Left/right bundle branch block (LBBB/RBBB), paced rhythms, wide-QRS confounders |
| **4** | `benign_early_repol` | `0.90` | Benign early repolarization (BER) |
| **5** | `acute_pericarditis` | `0.95` | Acute pericarditis / diffuse concave ST-elevation and PR depression |
| **6** | `lvh_hypertrophy` | `0.75` | Left ventricular hypertrophy (LVH) with strain |

---

## 4. Architectural Invariants

- **Strict 3-lead / 4-lead mode isolation:** On 3-lead batches (`LeadMode.ALL_3L`), tower `t3` is bypassed, `CR4` is masked out of `reciprocal` attention via `key_padding_mask`, and the 31 Lead-4-gated channels in `phys_mlp` are excluded from BatchNorm statistics.
- **Cross-branch RMS equilibration:** `reciprocal`, `beat_encoder`, and `phys_mlp` apply root-mean-square (RMS) normalization before dropout so lower-dimensional beat and physics features are not dominated by the raw waveform trunk.
- **Modality dropout (`p = 0.15`):** During training, Branches 1 and 2 are dropped on 15% of samples, requiring the output heads to remain accurate using beat-aligned morphology and 3D-VCG features alone.

---

## 5. Standalone `LeadPolarityGuardNet`

Electrode misplacement (swapping hands on Lead I or using the wrong hand on the chest) can invert ST segments. Rather than coupling polarity checks into the diagnostic model, `LeadPolarityGuardNet` (`core/models/polarity_guard.py`) runs as an independent advisory network:

| Property | Value |
| :--- | :--- |
| **Parameters / size** | `28,979` parameters (`122 KiB` / `125.2 KB` FP32 at `weights/asyncwatchnet_polarity_guard.pt`) |
| **Architecture** | 3-layer 1D CNN over `[I, III, CR2]` median beats + `24-D` Einthoven and P/QRS/T polarity features |
| **Output classes** | `ok`, `lead_i_inverted`, `chest_hand_swap_or_inverted` (covers `CL2 = CR2 - I` and `-CR2`) |
| **Fallback rule** | Zero-weight deterministic triple-negative Lead-I physics check (`check_lead_polarity_physics`) |

- **Advisory-only safety constraint:** `LeadPolarityGuardNet` prompts the user to verify watch orientation and rescan; it never automatically sign-inverts a waveform, avoiding false inversion of true dextrocardia or acute lateral injury.
- **SQI gating:** Whenever `min(sqi_I, sqi_III, sqi_CR2) < 0.55`, the guard abstains with `PolarityStatus.INSUFFICIENT_SQI`.

---

[← Signal & Capture](signal-and-capture.md) · [Architecture Overview](README.md) · [Next: Triage & Calibration →](triage-and-calibration.md)
