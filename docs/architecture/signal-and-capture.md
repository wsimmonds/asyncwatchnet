# Signal Physics & Adaptive Capture

[← Architecture Overview](README.md) · [Next: Neural Network Architecture →](neural-model.md)

> **TL;DR:** `AsyncWatchNet` records **3 to 4 sequential bipolar leads** at `250 Hz`, harmonizes every strip with a `42.0 Hz` linear-phase FIR filter, automatically picks the cleanest `2.5 s` window (falling back to `5.0 s` on noisy or slow-heart-rate strips), and enforces mandatory per-lead and strip-wide **Beat-SQI** quality floors before any triage decision is allowed.

---

## 1. Sequential Bipolar Lead Geometry

A smartwatch measures a single potential difference between its back electrode and the opposite-hand finger on the crown. Moving the watch across 3–4 body positions yields **bipolar leads** (not unipolar Wilson Central Terminal leads):

| Contact | Watch Placement | Finger on Crown | Derived Bipolar Lead | Primary Myocardial Wall |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Left wrist | Right finger | **Lead I** (`LA − RA`) | High lateral |
| **2** | Left lower abdomen / thigh | Right finger | **Lead III** (`LL − LA` / Einthoven) | Inferior (with derived Lead II = `I + III`) |
| **3** | 4th ICS left sternal border | Right finger | **CR2** (`V2 − RA`) | Anteroseptal |
| **4** *(optional)* | 5th ICS left mid-clavicular line | Right finger | **CR4** (`V4 − RA`) | Anterior / apical (escalated only when 3L is `T?`) |

- **Exact bipolar derivation from hospital 12-lead archives:** `CR2 = V2 + (I + II)/3` and `CR4 = V4 + (I + II)/3` (implemented in `core/signal/dsp.py`).
- **True physical millivolts preserved:** Waveforms are **never z-scored** per strip, because ST-segment elevation (`≥ 0.1–0.2 mV`) is an absolute voltage criterion.

---

## 2. Hospital-Invariant 42 Hz Front-End Harmonization

Hospital 12-lead ECG carts sample up to `150–250 Hz`, whereas commercial smartwatches (Apple Watch S9, Samsung Galaxy Watch 6, Fitbit Sense 2, Withings ScanWatch) roll off between `35–42 Hz`. Without harmonization, CNNs can overfit to high-frequency cart noise unique to a single hospital.

- **Filter spec (`core/signal/filters.py`):** `42.0 Hz` cutoff, `51`-tap linear-phase FIR low-pass filter (`TRUNK_LPF_CUTOFF_HZ = 42.0`, `TRUNK_LPF_TAPS = 51`), followed by per-lead DC mean subtraction.
- **Zero-phase distortion:** Symmetric FIR taps preserve exact ST-segment morphology and J-point timing (unlike aggressive causal IIR filters).
- **Strict 3-lead isolation:** In 3-lead mode (`LeadMode.ALL_3L`), the 4th channel (`CR4`) is hard-zeroed after filtering so zero information leaks across modes.

---

## 3. Adaptive `2.5 s → 5.0 s` Best-SQI Capture

Longer 10-second holds are vulnerable to transient 2–3 second wrist-motion bursts. `AsyncWatchNet` uses a two-stage adaptive capture rule (`core/signal/dsp.py`, `app/evaluation/`):

```mermaid
flowchart TD
    S["Incoming Lead Strip (250 Hz)"] --> W25["1. Scan Rolling 2.5 s Windows<br/>Select highest Beat-SQI window"]
    W25 --> Q{"min_lead_sqi >= 0.60?"}
    Q -->|Yes| PASS["Use clean 2.5 s window<br/>(624 samples / lead)"]
    Q -->|No| W50["2. Fallback to 5.0 s Window<br/>(captures >=2 beats in bradycardia<br/>or averages out noise)"]
    W50 --> CMP{"5.0 s passes SQI gate?"}
    CMP -->|Yes| USE50["Adopt 5.0 s window"]
    CMP -->|No| KEEP["Route to T? (SQI_FAILED)<br/>Request targeted lead reacquisition"]
```

- **Configured checkpoint threshold:** `sqi_fallback_thr = 0.60` (read directly from the frozen checkpoint via `BestSQIFallbackConfig.from_checkpoint`).
- **Canonical async lengths:** `SEG_LEN = 832` samples (`3.33 s`) in 3-lead mode; `SEG_LEN_4LEAD = 624` samples (`2.50 s`) in 4-lead mode.

---

## 4. Beat-SQI Quality Floors & Targeted Reacquisition

Every active lead is scored for beat-to-beat morphological consistency (**Beat-SQI** ∈ `[0, 1]`). A strip must pass **both** a per-lead floor and a K-scaled strip-mean floor (`core/triage/safety.py`):

| Active Leads (`K`) | Per-Lead Floor (`min`) | Strip Mean Floor (`mean`) | Formula |
| :---: | :---: | :---: | :--- |
| **3 leads** (`I, III, CR2`) | `≥ 0.55` | `≥ 0.7167` | `max(0.55, (K − 1)/K + 0.05)` |
| **4 leads** (`I, III, CR2, CR4`) | `≥ 0.55` | `≥ 0.8000` | `max(0.55, (K − 1)/K + 0.05)` |

- **Why the K-scaled mean floor?** Requiring `mean ≥ (K − 1)/K + 0.05` mathematically blocks a single dead/flatline lead from hiding behind 2 or 3 clean leads.
- **Fail-safe masking:** If a strip fails the quality check, probabilities are masked to `NaN`, the decision is forced to `T?` (`TriageReason.SQI_FAILED`), and `select_leads_for_reacquisition` identifies the exact failing lead(s) to re-record.

---

[← Architecture Overview](README.md) · [Next: Neural Network Architecture →](neural-model.md)
