# Evaluation Cohorts and Full-Archive Validation

AsyncWatchNet is evaluated strictly on held-out hospital ECG archives excluded from training and calibration (the **Sealed Test Vault**, totaling 134,881 ECGs across four countries), simulated commercial smartwatch hardware and motion noise, and three open real-human wearable ECG repositories (276 evaluated participants across SJLIFE, WatchMyHeart, and wECGdb).

> **Full-archive cohorts vs. Salinas-matched case-control virtual trial:** All-comer hospital ECG archives contain mostly non-ischemic inpatient and outpatient tracings (including prior infarct scars, bundle-branch blocks, hypertrophy, and automated cart-statement noise) with very low acute-MI prevalence. For the enriched case-control virtual trial matching Alonso Salinas et al. (38.8% acute STE, 38.8% non-STE active ischemia, 22.3% pure normal) under clean and simulated Apple Watch Series 9 noise, see the summary in [README.md](../README.md) (`make virtual-trial`).

## Held-Out Hospital Cohorts (134,881 ECGs)

| Cohort | Region, Authors & DOI | Held-Out ECGs | High-Level Description |
| :--- | :--- | :---: | :--- |
| **PTB-XL Fold 10** | Germany (Wagner et al., *Sci Data* 2020, [DOI](https://doi.org/10.1038/s41597-020-0495-6)) | 2,198 | Official 10th stratified fold of the PTB-XL 12-lead ECG database with cardiologist-adjudicated SCP-ECG statements (acute MI vs. chronic scars, ischemia, and normal controls). |
| **MIMIC-IV-ECG Fold 9** | Boston, US (Gow et al., *PhysioNet* 2023, [DOI](https://doi.org/10.13026/4nqg-sb35)) | 77,241 | Patient-disjoint held-out fold of Beth Israel Deaconess Medical Center hospital ECGs labelled via deterministic parsing of automated Marquette 12SL cart statements (with negation guards and secondary-STE exclusions). |
| **Georgia G12EC** | Atlanta, US (Perez Alday et al., *PhysioNet/CinC* 2020, [DOI](https://doi.org/10.1088/1361-6579/abc960)) | 10,292 | Completely unseen US hospital 12-lead archive (zero training exposure) with SNOMED-CT diagnostic codes, evaluated separately for primary ST-elevation (excluding benign early repolarization) and territorial ischemia. |
| **Chapman–Shaoxing** | Eastern China (Zheng et al., *PhysioNet* 2022, [DOI](https://doi.org/10.13026/wgex-er52)) | 45,150 | Completely unseen East Asian hospital 12-lead archive (zero training exposure) with SNOMED-CT labels, testing cross-population generalisation across non-overlapping hospital hardware and demographics. |

### Full-Archive Validation Summary (`make eval`, 7-Head `v4.3`)

*Reported under the monotonic 3-to-4-lead (`best_sqi_2.5s_fb_5s`) protocol; 4-lead AUROCs shown for acute STE (`H0`) and active ischemia (`H1`). The 3-zone columns evaluate **acute MI/STEMI only** on PTB-XL, MIMIC, and Chapman (Georgia has separate rows for ST-Elevation and Territorial Ischemia). For the **combined 1:1 acute MI + non-STE active ischemia** virtual trial, see [README.md](../README.md). Default `make eval` caps MIMIC-IV Fold 9 at 20,000 ECGs (77,640 total evaluated out of 134,881 held-out ECGs).*

| Cohort | Evaluated ECGs | 4L Acute STE / Ischemia AUROC | Endpoint Flagged (`T+` or `T?`) | Urgent Alert Sens. (`T+`) | Control Spec. (`T+`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PTB-XL Fold 10 (Germany) | 2,198 | 0.950 / 0.973 | 100.0% | 61.5% | 98.1% |
| MIMIC-IV Fold 9 (Boston, 20k sample) | 20,000 | 0.912 / 0.916 | 95.8% | 46.2% | 98.2% |
| Georgia G12EC (Atlanta, ST-Elevation) | 10,292 | 0.862 / 0.846 | 90.8% | 45.9% | 94.5% |
| Georgia G12EC (Territorial Ischemia) | 10,292 | 0.705 / 0.938 | 95.9% | 64.4% | 94.5% |
| Chapman–Shaoxing (China) | 45,150 | 0.921 / 0.936 | 99.2% | 58.5% | 94.2% |

*Separate non-combined endpoints in `artifacts/asyncwatchnet_v4_3_clinical_validation.json` (`binary_multi_specificity_sweep`, monotonic `3→4`-lead AUROC): **MIMIC F9** Active Non-STE Ischemia (`H1`, `n=964`) vs. All Controls = `0.972` (Acute MI/STEMI `H0`, `n=1,380` = `0.909`, vs. Pure Normal = `0.966`); **PTB-XL F10** Any Acute Ischemia (`MI/ISC*`, `n=247`) vs. Pure Normal = `0.972` (vs. All Controls = `0.931`); **Georgia 10k** Territorial Non-STE Ischemia (`H1`, `n=1,568`) vs. Pure NSR = `0.972` (Primary STE `H0`, `n=98` = `0.905`).*

## Simulated Smartwatch Hardware & Motion Stress

- **4 Commercial Smartwatch Bode Filters (`ecg-capable-smartwatches`):** Causal minimum-phase transfer functions reconstructed from the open PhysioNet benchtop simulator benchmark published by **J. Recas, M. Buelga Suárez, S. González-Cabeza, M. Sanz-Guerrero, M. Diaz-Vicente, A. Rebolleda Sánchez, L. Piñuel Moreno, and G. L. Alonso Salinas** ([PhysioNet DOI](https://doi.org/10.13026/g59m-vn30); *Biomed Signal Process Control* 2025, [DOI](https://doi.org/10.1016/j.bspc.2025.109373)). The dataset comprises 900 controlled 30 s IEC 60601-2-25 simulator recordings across **Apple Watch Series 9**, **Samsung Galaxy Watch 6**, **Fitbit Sense 2**, and **Withings ScanWatch** against a clinical Philips TC30 reference. *(Note: this PhysioNet release is benchtop simulator data; the group's prospective patient-worn clinical recordings from Alonso Salinas et al., JACC: Advances 2027, and Buelga Suárez et al., JMIR Cardio 2026, are not publicly released.)*
- **MIT-BIH Noise Stress Test Database (`NSTDB`):** Real human electrode-motion (`em`), muscle-artifact (`ma`), and baseline-wander (`bw`) recordings by **G. B. Moody, W. K. Muldrow, and R. G. Mark** (*Comput Cardiol* 1984; PhysioNet), mixed at controlled signal-to-noise ratios (`+12 dB`, `+6 dB`, and `0 dB` intermittent bursts) and paired with empirical sub-0.5 Hz dry-electrode wander (`8.6%` band power).

## Real-Human Wearable External Audits (276 Evaluated Participants)

Because prospective pre-intervention symptomatic smartwatch datasets are not publicly available, real-human wearable audits use three independent open Zenodo repositories:

| Repository | Authors & DOI | Evaluated Sample | Device & Protocol | Role in Validation |
| :--- | :--- | :---: | :--- | :--- |
| **SJLIFE** | O. Akbilgic, I. Karabayir, L. Patterson et al. (USA; [Zenodo DOI](https://doi.org/10.5281/zenodo.16536261), *Data in Brief* 2026) | 91 participants (243 pairs) | Paired clinical 12-lead + live Apple Watch Series 7 | Tests real-world signal-quality pass rate, false-alert control, and undocumented wrist-lead polarity inversions. |
| **WatchMyHeart** | M. Alkhodari & A. H. Khandoker (UAE; [Zenodo DOI](https://doi.org/10.5281/zenodo.20729337)) | 93 participants (184 strips) | 91 Apple Watch Series 7 + 93 Samsung Galaxy Watch 4 | Cross-vendor live dry-electrode signal-quality and specificity check. |
| **wECGdb** | K. Jančiulevičiūtė, D. Sokas, Ž. Abramikas, A. Petrėnas et al. (Lithuania; [Zenodo DOI](https://doi.org/10.5281/zenodo.15235775), *IEEE TBME* / *IEEE JTEHM* 2026) | 92 participants (64 paired wearable) | Sequential wrist-worn dry-electrode ECG (`wI, wIII, wCR3, wCR5`) | Post-catheterisation STEMI vs. healthy control evaluation on real sequential asynchronous wearable captures. |

### Stress & Real-Wearable Summary (`make eval` / `make wearables`)

| Stress / Real-Wearable Check | Result |
| :--- | :--- |
| Heart-Attack Mimic Safety | Acute pericarditis non-alert error 1.54% on MIMIC F9 (0.0% on escalated 4-contact arm; 1.54% fixed 4-lead); benign early repolarization false urgent alerts 2.35% (Georgia) to 4.62% (MIMIC F9) |
| 4 Commercial Smartwatch Filters | 97.4% to 100.0% flagged for follow-up across Apple Watch S9 (`0.933`), Galaxy Watch 6 (`0.937`), Fitbit Sense 2 (`0.928`), and Withings ScanWatch (`0.927`; 4L `H0` AUROC 0.927 to 0.937) |
| PTB-XL F10 Motion-Noise Ladder | 4L `H0` AUROC `0.950` (clean, 100.0% flagged), `0.941` (+12 dB, 100.0%), `0.909` (+6 dB, 94.9%), `0.900` (0 dB, 97.4%), and `0.950` (0 dB 3 s burst, 100.0%) |
| Live Human Wearables | SJLIFE live Apple Watch S7 (`n=243` pairs): `2.5%` urgent false alerts (`6/243`, `85.2%` zone concordance); wECGdb real async wearable (`n=64`): post-catheterization STEMI AUROC **`0.896`** (`88.9%` flagged, `98.0%` all-control spec., `100.0%` healthy spec., `0` Lead-I/chest polarity false warnings) |

## Reproducing These Benchmarks

- `make virtual-trial`: Run the 4-cohort Salinas-matched case-control virtual trial (`clean_hospital`, `apple_watch_s9_12db`, `apple_watch_s9_6db`).
- `make eval`: Run the held-out archive evaluation (77,640 ECGs at default 20k MIMIC cap), 4-watch Bode filter checks, noise ladder, and mimic-safety suite.
- `make wearables`: Run the live human smartwatch and `LeadPolarityGuardNet` audit on SJLIFE, WatchMyHeart, and wECGdb.
- See [commands.md](commands.md) for the complete command reference, including `make audit` and `make eval-supplement`.
