# Clinical Triage, Calibration & Safety

[← Neural Network Architecture](neural-model.md) · [Architecture Overview](README.md) · [Next: Software & Reproducibility →](software-and-reproducibility.md)

> **TL;DR:** Raw neural network scores are never exposed directly as clinical decisions. `AsyncWatchNet` maps the 7 head logits through a **pericarditis-safe logit combiner**, a **Stage-2 BER differential brake**, and **locked 2D `(Class × Beat-SQI)` Mondrian conformal thresholds** to produce one mutually exclusive triage zone (`T+`, `T?`, or `T−`) with an explicit reason code — escalating from 3 leads to 4 leads (`CR4`) only when 3 leads are uncertain.

---

## 1. Locked Three-Zone Triage State Machine

Every inference produces a single discrete `TriageZone` enum plus a `TriageReason` enum (`core/triage/safety.py`) — never overlapping boolean flags that can contradict each other:

| Zone | Enum Value | Meaning | Intended Workflow Action *(Pre-Clinical Concept)* |
| :---: | :--- | :--- | :--- |
| **`T+`** | `TriageZone.ALERT` | High-probability acute ST-elevation / injury | Priority urgent escalation & immediate 12-lead ECG |
| **`T?`** | `TriageZone.INDETERMINATE` | Ambiguous morphology, mimic conflict, or failed Beat-SQI | Standard 12-lead ECG referral (or targeted lead reacquisition if SQI failed) |
| **`T−`** | `TriageZone.SAFE` | Low-probability / non-alert tier | Standard care pathway — **never rules out ACS or cancels emergency dispatch** |

**Explicit `TriageReason` codes:** `OK`, `SQI_FAILED`, `ACUTE_ALERT`, `BER_VETO_INDET`, `PERICARDITIS_URGENT`, `PERICARDITIS_CONFORMAL_BLOCKED`, `UNCERTAIN_SCORE`, `ACUTE_ALERT_WITH_PERICARDITIS`, `BER_VETO_WITH_PERICARDITIS`.

---

## 2. Multi-Head Combiner & Mimic Safety Interlocks

Before thresholding, the 7 raw head logits pass through three locked post-processing safeguards (calibrated strictly on held-out `DEV-SELECT` / `CONFORMAL-CAL`, never on the Sealed Test Vault):

1. **Pericarditis-Safe Logit Combiner (`apply_logit_combiner`):**
   - Combines `acute_ste` (`H0`) with confounder context (`conduction_block`, `lvh_hypertrophy`, `benign_early_repol`) to suppress mimic false alarms.
   - **Hard constraint:** Weights from `acute_pericarditis` (`H5`) and uncorroborated `prior_scar` (`H2`) are strictly constrained to **zero negative damping** on `H0` — pericarditis can never suppress an acute STEMI alert.
2. **Stage-2 Conditional BER Differential Brake (`VetoMode.CONDITIONAL_BER_VETO`):**
   - Distinguishes benign early repolarization (BER) from focal acute STEMI using a one-sided softplus differential head.
   - **Safety invariant:** A BER veto can downgrade a borderline `T+` alert to **`T?` (`BER_VETO_INDET`)**, but can **never** clear a patient directly to `T−`.
3. **Acute Pericarditis Interlock:**
   - If `p_pericarditis` exceeds its calibrated threshold, `T−` clearance is **hard-blocked** (`PERICARDITIS_CONFORMAL_BLOCKED` / `PERICARDITIS_URGENT`), ensuring acute pericarditis is always flagged for clinical evaluation rather than silently cleared.

---

## 3. 2D `(Class × Beat-SQI)` Mondrian Conformal Calibration

Conformal prediction converts model probabilities into **finite-sample statistical thresholds** stratified by signal quality (`core/triage/conformal.py`):

- **Two SQI strata:** Moderate quality (`0.55 ≤ SQI < 0.85`) and High quality (`SQI ≥ 0.85`, `SQI_MID = 0.85`).
- **Separate upper (`T+`) and lower (`T−`) cutoffs per stratum:** Noisier strips require stronger evidence to trigger `T+` or `T−`, automatically widening the `T?` safety buffer when signal quality drops.
- **Locked before vault evaluation:** All thresholds are frozen inside `weights/asyncwatchnet_clinical.pt` prior to touching any Sealed Test Vault cohort.

---

## 4. Regime-A Adaptive `3 → 4`-Lead Escalation & Fallback

Recording a 4th chest lead (`CR4`) takes an extra ~10–15 seconds. Regime-A only requests `CR4` when 3 leads (`I, III, CR2`) are insufficient:

```mermaid
flowchart LR
    S3["Stage 1: 3-Lead Scan<br/>(I, III, CR2)"] --> G3{"3L Decision"}
    G3 -->|T+ Alert| OUTA["Stop at 3 Leads<br/>Immediate T+"]
    G3 -->|T- Low-Prob| OUTS["Stop at 3 Leads<br/>T- Non-Alert"]
    G3 -->|T? Indeterminate| S4["Stage 2: Acquire 4th Lead (CR4)<br/>Routed 4L Conformal Profile"]
    S4 --> G4{"4L SQI Gate Passes?"}
    G4 -->|Yes| OUT4["Use 4-Lead Triage<br/>(T+, T?, or T-)"]
    G4 -->|No| FB["Total Fallback to S3<br/>Never discard valid 3L state"]
```

- **Average scans:** `~3.4–3.6` leads per patient across held-out hospital cohorts (saving ~40–60% of 4th-lead acquisitions while preserving nearly full 4-lead accuracy).
- **Post-selection calibration:** The routed 4-lead thresholds (`conformal_2d_4lead_routed`) are calibrated specifically on the subset of patients escalated from 3 leads — preventing post-selection coverage drift.
- **Total transition on S4 SQI failure (`merge_s3_s4_escalation`):** If the 4th contact fails Beat-SQI, the state machine cleanly falls back to the valid 3-lead state instead of silently corrupting or discarding it.

---

## 5. Planned Future Evolution: 4-Zone Stratification (`T++`)

The current prototype outputs a single locked `T+` alert tier. Adding a second locked ultra-high-specificity cutoff (**`T++` Critical / High-Confidence**, e.g., `≥ 99.5–99.9%` specificity / high `LR+`) to form a **4-zone action-mapped pathway (`T++ / T+ / T? / T−`)** is a planned future improvement to align with FDA (`21 CFR 870.2230` / CADt), EU MDR, MHRA, and ESC/AHA escalation pathways while keeping `T−` strictly non-rule-out.

---

[← Neural Network Architecture](neural-model.md) · [Architecture Overview](README.md) · [Next: Software & Reproducibility →](software-and-reproducibility.md)
