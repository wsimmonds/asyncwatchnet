# Clinical Triage, Calibration & Safety

[← Neural Network Architecture](neural-model.md) · [Architecture Overview](README.md) · [Next: Software & Reproducibility →](software-and-reproducibility.md)

Raw neural network logits are never exposed directly as clinical decisions. `AsyncWatchNet` maps the 7 head logits through a constrained logit combiner, a conditional benign early repolarization (BER) veto, and locked 2D `(Class × Beat-SQI)` Mondrian conformal thresholds to output one mutually exclusive triage zone (`T+`, `T?`, or `T−`) with an explicit reason code.

---

## 1. Locked Three-Zone Triage State Machine

Every inference emits a single discrete `TriageZone` enum paired with a `TriageReason` enum (`core/triage/safety.py`), rather than independent boolean flags that could contradict each other:

| Zone | Enum Value | Clinical Interpretation | Intended Workflow Action *(Pre-Clinical Concept)* |
| :---: | :--- | :--- | :--- |
| **`T+`** | `TriageZone.ALERT` | High-probability acute ST-elevation or active ischemia | Priority urgent escalation and immediate 12-lead ECG |
| **`T?`** | `TriageZone.INDETERMINATE` | Ambiguous morphology, mimic conflict, or failed Beat-SQI | Standard 12-lead ECG referral (or targeted lead reacquisition if SQI failed) |
| **`T−`** | `TriageZone.SAFE` | Low-probability non-alert tier | Standard care pathway; **never rules out acute coronary syndrome (ACS)** |

**Explicit `TriageReason` values:** `OK`, `SQI_FAILED`, `ACUTE_ALERT`, `BER_VETO_INDET`, `PERICARDITIS_URGENT`, `PERICARDITIS_CONFORMAL_BLOCKED`, `UNCERTAIN_SCORE`, `ACUTE_ALERT_WITH_PERICARDITIS`, and `BER_VETO_WITH_PERICARDITIS`.

---

## 2. Logit Combiner & Mimic Safety Interlocks

Before thresholding, the 7 raw logits pass through three post-processing safeguards calibrated strictly on `DEV-SELECT` and `CONFORMAL-CAL` (never on held-out test cohorts):

1. **Pericarditis-safe logit combiner (`apply_logit_combiner`):**
   - Adjusts `acute_ste` (`H0`) using confounder heads (`conduction_block`, `lvh_hypertrophy`, `benign_early_repol`) to reduce mimic false alerts.
   - **Safety constraint:** Weights from `acute_pericarditis` (`H5`) and uncorroborated `prior_scar` (`H2`) are constrained to `>= 0.0` on `H0`, so pericarditis or unverified scar can never suppress an acute ST-elevation alert.
2. **Conditional BER differential veto (`VetoMode.CONDITIONAL_BER_VETO`):**
   - Separates BER from focal acute ST-elevation myocardial infarction (STEMI) using a one-sided softplus differential score over `H0`, `H1`, and `H4`.
   - **Safety constraint:** A BER veto can downgrade a borderline `T+` alert to `T?` (`BER_VETO_INDET`), but can never clear a patient to `T−`.
3. **Acute pericarditis clearance block (`apply_conformal_triage_peric_aware`):**
   - When `p_pericarditis` exceeds its calibrated threshold, `T−` clearance is blocked (`PERICARDITIS_URGENT` or `PERICARDITIS_CONFORMAL_BLOCKED`) so suspected acute pericarditis is routed for clinical evaluation.

---

## 3. 2D `(Class × Beat-SQI)` Mondrian Conformal Calibration

Conformal prediction converts model probabilities into finite-sample statistical thresholds stratified by signal quality (`core/triage/conformal.py`):

| Beat-SQI Stratum | Range | Behavior |
| :--- | :---: | :--- |
| **Moderate quality** | `0.55 <= mean SQI < 0.85` | Stricter `T+` and `T−` cutoffs; wider `T?` deferral buffer |
| **High quality** | `mean SQI >= 0.85` (`SQI_MID`) | Tighter `T+` and `T−` cutoffs; higher decisive rate |

All conformal thresholds are frozen inside `weights/asyncwatchnet_clinical.pt` prior to evaluating any held-out test cohort.

---

## 4. Adaptive `3 -> 4`-Lead Escalation & Fallback

Acquiring a 4th precordial contact (`CR4`) adds about 10 to 15 seconds. The adaptive escalation workflow (`core/triage/routing.py`) only requests `CR4` when 3 leads (`I, III, CR2`) are uncertain or show mimic ambiguity:

```mermaid
flowchart LR
    S3["Stage 1: 3-Lead Scan<br/>(I, III, CR2)"] --> G3{"3L Routing Check"}
    G3 -->|Decisive T+ or T-| OUT3["Stop at 3 Leads<br/>Use 3L Conformal Output"]
    G3 -->|Uncertain or mimic ambiguity| S4["Stage 2: Acquire 4th Lead (CR4)<br/>Routed 4L Conformal Profile"]
    S4 --> G4{"4L SQI Gate Passes?"}
    G4 -->|Yes| OUT4["Use 4-Lead Triage<br/>(Regime-A or Monotonic M1a)"]
    G4 -->|No| FB["Fallback to S3<br/>(FALLBACK_S3_AFTER_S4_SQI_FAIL)"]
```

- **Two supported escalation policies in `core/triage/routing.py`:**
  - **Adaptive router (`route_3l_to_4l_regime_a`, checkpoint key `routing_policy_regime_a`):** Escalates when 3-lead probabilities fall in the `DEV-SELECT`-frozen uncertainty band or co-occur with BER, scar, or pericarditis ambiguity. Escalated cases use post-selection calibrated 4-lead thresholds (`conformal_2d_4lead_routed`), averaging `3.41` to `3.59` leads per patient across held-out hospital cohorts.
  - **Monotonic step-up (`execute_mechanism_m1_tq_stepup`, M1a):** Escalates 3-lead `T?` cases (and `T+` with `p_pericarditis >= 0.10`) to `CR4`, allowing `T? -> T+` upgrades while forbidding a calm 4th contact from downgrading 3-lead suspicion to `T−`.
- **Total transition on 4-lead SQI failure (`merge_s3_s4_escalation`):** If `CR4` fails the Beat-SQI gate after a valid 3-lead scan, the state machine falls back cleanly to the 3-lead state (`EscalationOutcome.FALLBACK_S3_AFTER_S4_SQI_FAIL`) rather than discarding valid 3-lead evidence.

---

## 5. Planned Future Evolution: Four-Zone Stratification (`T++`)

The current prototype outputs a single locked `T+` alert tier. A planned future extension adds a second high-specificity cutoff (`T++` Critical / High-Confidence) to form a 4-zone pathway (`T++ / T+ / T? / T−`). This structure is intended to align with FDA (`21 CFR 870.2230` / CADt), EU MDR, MHRA, and ESC/AHA escalation pathways while keeping `T−` strictly non-rule-out.

---

[← Neural Network Architecture](neural-model.md) · [Architecture Overview](README.md) · [Next: Software & Reproducibility →](software-and-reproducibility.md)
