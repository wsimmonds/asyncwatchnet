# Signal Physics & Adaptive Capture

[← Architecture Overview](README.md) · [Next: Neural Network Architecture →](neural-model.md)

`AsyncWatchNet` operates on 3 to 4 sequential bipolar smartwatch leads sampled at `250 Hz`. Every strip passes through a `42.0 Hz` linear-phase finite impulse response (FIR) filter, adaptive `2.5 s -> 5.0 s` window selection, and mandatory beat-consistency signal quality index (Beat-SQI) floors before triage.

---

## 1. Sequential Bipolar Lead Geometry

A smartwatch measures a single potential difference between its back electrode and a finger on the crown. Moving the watch across 3 or 4 body sites produces bipolar leads rather than unipolar Wilson Central Terminal (WCT) leads:

| Contact | Watch Placement | Finger on Crown | Bipolar Lead | Primary Myocardial Wall |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Left wrist | Right finger | **Lead I** (`LA − RA`) | High lateral |
| **2** | Left lower abdomen / thigh | Left finger | **Lead III** (`LL − LA`) | Inferior (with derived Lead II = `I + III`) |
| **3** | 4th ICS, left sternal border | Right finger | **CR2** (`V2 − RA`) | Anteroseptal |
| **4** *(optional)* | 5th ICS, left mid-clavicular line | Right finger | **CR4** (`V4 − RA`) | Anterior / apical (acquired only on escalation) |

*ICS = intercostal space; LA = left arm; LL = left leg; RA = right arm.*

- **Bipolar derivation from hospital 12-lead ECGs:** In `core/signal/dsp.py`, precordial bipolar leads are derived exactly from standard WCT leads via `CR_k = V_k + (2*I + III)/3` (algebraically equivalent to `V_k + (I + II)/3`).
- **Physical millivolts preserved:** Waveforms are never per-strip z-scored, because ST-segment elevation (`>= 0.1` to `0.2 mV`) is an absolute voltage criterion.

---

## 2. 42 Hz Bandwidth Harmonization

Hospital 12-lead ECG carts commonly record up to `150` to `250 Hz`, whereas commercial smartwatches (Apple Watch S9, Samsung Galaxy Watch 6, Fitbit Sense 2, Withings ScanWatch) roll off around `35` to `42 Hz`. Without bandwidth harmonization, convolutional models can overfit to high-frequency noise signatures specific to individual hospital carts.

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Sampling rate (`FS`) | `250 Hz` | `core/signal/dsp.py` |
| Low-pass cutoff (`TRUNK_LPF_CUTOFF_HZ`) | `42.0 Hz` | `core/signal/filters.py` |
| Filter order (`TRUNK_LPF_TAPS`) | `51`-tap Hann-windowed sinc FIR | `core/signal/filters.py` |
| Baseline removal | Per-lead DC mean subtraction | `core/models/clinical.py` |

- **Linear-phase ST preservation:** Symmetric FIR taps avoid phase distortion across the ST-T and QRS passbands, preserving J-point timing and ST-segment morphology.
- **Strict 3-lead mode isolation:** In 3-lead mode (`LeadMode.ALL_3L`), the 4th channel (`CR4`) is zeroed after filtering so no information leaks across modes.

---

## 3. Adaptive `2.5 s -> 5.0 s` Best-SQI Capture

Longer 10-second holds are vulnerable to transient 2 to 3 second wrist-motion artifacts. `AsyncWatchNet` uses a two-stage adaptive window selector (`app/calibration/capture.py`, `BestSQIFallbackConfig.from_checkpoint`):

```mermaid
flowchart TD
    S["Incoming Lead Strip (250 Hz)"] --> W25["1. Scan Rolling 2.5 s Windows<br/>Select highest Beat-SQI slice per lead"]
    W25 --> Q{"Passes 2.5 s gate?<br/>min >= 0.60 and mean >= 0.75 (3L) / 0.82 (4L)"}
    Q -->|Yes| PASS["Use 2.5 s window<br/>(624 samples / lead)"]
    Q -->|No| W50["2. Fallback to 5.0 s Window<br/>(captures >=2 beats in bradycardia<br/>or averages out transient noise)"]
    W50 --> CMP{"5.0 s passes SQI gate?"}
    CMP -->|Yes| USE50["Adopt 5.0 s window<br/>(RESCUED_5_0S_PASSED)"]
    CMP -->|No| KEEP["Route to T? (SQI_FAILED)<br/>Request targeted lead reacquisition"]
```

| Capture Setting | Shipped Value | Notes |
| :--- | :--- | :--- |
| Canonical 3-lead async length (`SEG_LEN`) | `832` samples (`3.33 s`) | Disjoint 3-window slicing of 10 s strips |
| Canonical 4-lead async length (`SEG_LEN_4LEAD`) | `624` samples (`2.50 s`) | Disjoint 4-window slicing of 10 s strips |
| Fallback minimum-lead SQI (`sqi_fallback_thr`) | `0.60` | Loaded from checkpoint metadata |
| Fallback mean SQI (`3L` / `4L`) | `0.75` / `0.82` | Loaded from checkpoint metadata |

---

## 4. Beat-SQI Quality Floors & Targeted Reacquisition

Every active lead is scored for beat-to-beat morphological consistency using an Orphanidou-style correlation index (**Beat-SQI** in `[0, 1]`). A recording must pass both a per-lead floor and a K-scaled strip-mean floor (`core/triage/safety.py`):

| Active Leads (`K`) | Per-Lead Floor (`min`) | Strip Mean Floor (`mean`) | Formula |
| :---: | :---: | :---: | :--- |
| **3 leads** (`I, III, CR2`) | `>= 0.55` | `>= 0.7167` | `max(0.55, (K − 1)/K + 0.05)` |
| **4 leads** (`I, III, CR2, CR4`) | `>= 0.55` | `>= 0.8000` | `max(0.55, (K − 1)/K + 0.05)` |

- **Why the K-scaled mean floor matters:** Requiring `mean >= (K − 1)/K + 0.05` prevents a single flatline or noisy lead from hiding behind 2 or 3 clean leads.
- **Fail-safe handling:** When the quality gate fails, the decision is forced to `T?` (`TriageReason.SQI_FAILED`), and `select_leads_for_reacquisition` identifies the exact failing channel(s) to re-record while keeping verified clean leads cached.

---

[← Architecture Overview](README.md) · [Next: Neural Network Architecture →](neural-model.md)
