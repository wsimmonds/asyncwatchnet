# Concept, Model Footprint, and Virtual Trial Details

Full methodology, measured single-patient benchmarks, disclaimers, and the 12-row Salinas-matched case-control virtual trial tables for `AsyncWatchNet-v4.3`.

> Research status and scope: Pre-clinical retrospective research software only, evaluated on derived hospital ECGs and open wearable repositories. Not FDA, EMA, or ANVISA cleared, and not ready for patient use. Intended only to study symptomatic rapid triage, not asymptomatic or non-emergency screening (where low prevalence under 0.5% means even a 1% to 2% false-positive rate produces mostly false alarms). A non-alert watch output never rules out a heart attack or acute coronary syndrome.

See [README.md](../README.md) for the high-level summary, [docs/cohorts.md](cohorts.md) for full-archive held-out results, and [docs/limitations.md](limitations.md) for known limitations.

## Concept Under Study

1. Three initial contacts (2.5 to 5.0 s of clean signal each; ~45 to 60 s total including repositioning): left wrist with right finger on crown (Lead I), lower-left abdomen with left finger on crown (Lead III), and anterior chest (V2 position) with right finger on crown.
2. Optional 4th chest contact on uncertain scans (~55 to 70 s average total): clear cases stop after 3 contacts. Only uncertain scans add an apical chest contact (V4 position) to check whether an urgent alert is warranted; a calm 4th contact is never allowed to downgrade 3-contact suspicion to a non-alert.
3. Three research triage outputs:
   - Urgent Alert: strong ECG signal of acute heart injury (roughly 6x to 12x higher risk than a typical chest-pain arrival, with roughly half of flagged cases showing acute injury or active ischemia), intended to prioritize an immediate 12-lead ECG.
   - Indeterminate (12-Lead Referral): ambiguous tracing, benign mimic, old scar, or noisy signal, deferring to a formal 12-lead ECG and targeted clinical history.
   - Low-Probability Non-Alert: no ECG-visible acute injury detected on recorded contacts (never rules out acute coronary syndrome if symptoms persist).

## Model Footprint and Speed (Measured, Single-Patient CPU)

Measured on Apple Silicon CPU (batch size 1), including 42 Hz linear-phase filtering, signal-quality checks, median-beat extraction, biophysical features, and neural inference:

| Component | Parameters | Size (FP32 / FP16 / INT8) | Single-Patient Latency |
| :--- | :---: | :---: | :---: |
| AsyncWatchNet-v4.3 (2-Model Ensemble, 7-Head) | 10.87M | 44.0 MB / 21.7 MB / 10.9 MB | 13.5 ms (3 contacts), 16.1 ms (4 contacts) |
| Single Ensemble Member | 5.44M | 21.7 MB / 10.9 MB / 5.4 MB | 6.8 ms (3 contacts) |
| Lead-Flip Detector (LeadPolarityGuardNet) | 29.0k | 125 KB / 58 KB / 29 KB | 1.4 ms |

## Case-Control Virtual Trial (4 Held-Out Cohorts + Simulated Watch Noise)

To compare directly against the class mix of Alonso Salinas et al. (*JACC: Advances*, 2027), we evaluate `AsyncWatchNet-v4.3` (Monotonic 3-to-4-lead protocol) across **200 patient-disjoint draws** per cohort matched to that study's enriched case-control ratio (**38.8% acute STE, 38.8% non-STE active ischemia, 22.3% pure normal**, matching 120 STEMI, 120 NSTEMI, and 69 healthy controls). This is an enriched case-control benchmark, not consecutive emergency-department arrival prevalence (where acute MI is much rarer and most controls are sick non-ACS patients).

Each cohort is tested on the exact same patients across three paired waveform conditions:
- **Clean Hospital (`clean_hospital`)**: derived sequential bipolar watch leads from 12-lead hospital ECGs.
- **Apple Watch S9 +12 dB (`apple_watch_s9_12db`)**: measured Apple Watch Series 9 causal minimum-phase transfer filter + 8.6% sub-0.5 Hz dry-electrode wander + MIT-BIH NSTDB motion noise at +12 dB SNR.
- **Apple Watch S9 +6 dB (`apple_watch_s9_6db`)**: same Apple Watch Series 9 filter and wander under heavier +6 dB motion noise.

How to read the two sets of columns below:
- **3-Zone Triage (primary design):** Policy-configurable clinical triage that routes ambiguous, mimic, or noisy tracings to an **Indeterminate 12-lead referral (`T?`)** instead of forcing a yes/no decision. Alert and non-alert thresholds can be recalibrated to local clinical safety and workload policies (`make recalibrate`).
- **Forced-Binary (reference only):** Collapses the score to a single yes/no cut-off solely to match the fixed binary cardiologist specificity points reported by Alonso Salinas et al.

| Held-Out Cohort (N / Draw) | Waveform Variant | AUROC | 3-Zone Flagged (`T+` or `T?`) | 3-Zone Referral (`T?`) | 3-Zone Control False Alert | Forced-Binary Sens. @ 95.9% Spec. | Forced-Binary Sens. @ 94.1% Spec. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MIMIC-IV Fold 9** (Boston, N=309) | Clean Hospital | 0.978 | 96.3% | 37.8% | 0.24% | 87.7% | 91.6% |
|  | Apple Watch S9 (+12 dB) | 0.974 | 97.2% | 41.4% | 0.03% | 86.6% | 90.4% |
|  | Apple Watch S9 (+6 dB) | 0.968 | 97.2% | 46.0% | 0.30% | 83.2% | 87.6% |
| **PTB-XL Fold 10** (Germany, N=100) | Clean Hospital | 0.983 | 95.6% | 40.0% | 0.00% | 87.6% | 92.5% |
|  | Apple Watch S9 (+12 dB) | 0.980 | 95.4% | 35.4% | 0.00% | 87.0% | 91.7% |
|  | Apple Watch S9 (+6 dB) | 0.970 | 95.5% | 41.6% | 0.43% | 85.1% | 90.1% |
| **Georgia G12EC** (Atlanta, N=252) | Clean Hospital | 0.947 | 95.4% | 36.2% | 1.79% | 75.0% | 80.0% |
|  | Apple Watch S9 (+12 dB) | 0.946 | 94.3% | 36.2% | 1.96% | 75.8% | 80.5% |
|  | Apple Watch S9 (+6 dB) | 0.944 | 97.8% | 41.9% | 2.05% | 74.3% | 79.6% |
| **Chapman–Shaoxing** (China, N=309) | Clean Hospital | 0.938 | 93.6% | 53.3% | 0.57% | 68.2% | 75.4% |
|  | Apple Watch S9 (+12 dB) | 0.927 | 96.2% | 63.4% | 0.54% | 67.0% | 72.7% |
|  | Apple Watch S9 (+6 dB) | 0.910 | 97.4% | 77.1% | 0.28% | 63.4% | 69.2% |

*Each draw combines **both** acute MI/STEMI and non-STE active ischemia in a 1:1 ratio (e.g., PTB-XL Fold 10 uses `39` acute MI + `39` non-STE active ischemia = `78` positives per draw). So `3-Zone Flagged` here reflects **combined ACS**, whereas the archive table in [docs/cohorts.md](cohorts.md) evaluates **acute MI/STEMI only** (e.g., `100.0%` on PTB-XL's `39` acute MIs).*

*Forced-binary reader reference (non-equivalent live patient-worn recordings; Alonso Salinas et al., N=309): 1 blinded cardiologist 93.2% sensitivity at 95.9% specificity; 2 clinical cardiologists 86.6% sensitivity at 94.1% specificity.*
