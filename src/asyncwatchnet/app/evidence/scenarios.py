"""Primary-source-cited clinical deployment scenario modeling (US ED, UK NHS 999, LMIC/India EMS).

Computes exact prevalence-weighted per-1,000 patient triage outcomes (T+, T?, T-, PPV, NPV, missed ACS,
false alerts, and sensitivity bounds) across archived model releases using the equal-weighted mean of
the two highest-confidence sealed-vault cohorts (`mimic_f9` + `ptbxl_f10`), ensuring apples-to-apples
comparison across every scenario. All response-time projections are explicitly labeled theoretical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HIGH_CONFIDENCE_COHORTS: tuple[str, ...] = ("mimic_f9", "ptbxl_f10")


@dataclass(frozen=True)
class ClinicalScenarioSpec:
    """Immutable, primary-source-cited epidemiology specification for a deployment setting."""

    scenario_id: str
    name: str
    country: str
    setting: str
    acs_prevalence_base: float
    acs_prevalence_lo: float
    acs_prevalence_hi: float
    noise_context: str
    source_cohorts: tuple[str, ...]
    citation_short: str
    citation_doi_or_url: str
    methodology_note: str
    baseline_wait_min: float | None = None
    peak_wait_min: float | None = None
    priority_wait_min: float | None = None


CLINICAL_SCENARIOS: tuple[ClinicalScenarioSpec, ...] = (
    ClinicalScenarioSpec(
        scenario_id="us_ed_intake",
        name="US Emergency Department Chest-Pain Intake",
        country="USA",
        setting="Consecutive all-comer ED chest-pain arrivals (1,000 patients)",
        acs_prevalence_base=0.051,
        acs_prevalence_lo=0.035,
        acs_prevalence_hi=0.100,
        noise_context="Derived 3->4L Regime-A Adaptive (equal-weighted mean of MIMIC-IV F9 + PTB-XL F10)",
        source_cohorts=HIGH_CONFIDENCE_COHORTS,
        citation_short="Gulati et al., 2021 AHA/ACC Chest Pain Guideline (Circulation 2021): 5.1% ED chest-pain ACS prevalence",
        citation_doi_or_url="https://doi.org/10.1161/CIR.0000000000001029",
        methodology_note=(
            "Prevalence-weighted Bayes projection averaged equally across the two highest-confidence sealed-vault "
            "cohorts (MIMIC-IV Fold 9 + PTB-XL Fold 10; Georgia and Chapman excluded due to noisier automated labels). "
            "Non-ACS denominator reflects real hospital controls (LVH, BBB, old scar, BER, pericarditis, and pure normals)."
        ),
    ),
    ClinicalScenarioSpec(
        scenario_id="uk_nhs_999_home",
        name="UK NHS 999 At-Home Category 2 Dispatch Triage",
        country="UK",
        setting="Symptomatic 999 chest-pain callers awaiting Cat 2 ambulance (~2,000 calls/day in England)",
        acs_prevalence_base=0.080,
        acs_prevalence_lo=0.050,
        acs_prevalence_hi=0.120,
        noise_context="Derived 3->4L Regime-A Adaptive (equal-weighted mean of MIMIC-IV F9 + PTB-XL F10)",
        source_cohorts=HIGH_CONFIDENCE_COHORTS,
        citation_short=(
            "NHS England Ambulance Quality Indicators (2024-2025) & BHF: Cat 2 target 18m / recovery 30m, "
            "actual mean 29-47m (Dec 2024 peak 47m) vs Cat 1 mean ~8m; ~2,000 chest-pain calls/day"
        ),
        citation_doi_or_url="https://www.england.nhs.uk/statistics/statistical-work-areas/ambulance-quality-indicators/",
        methodology_note=(
            "Equal-weighted mean of MIMIC-IV F9 + PTB-XL F10 operating points. Theoretical dispatch-upgrade hypothesis: "
            "T+ alerts upgrade caller from Cat 2 queue (~32m mean, 47m winter peak) toward Cat 1 (~8m). "
            "T- NEVER cancels an ambulance (remains standard Cat 2), preventing false-reassurance dispatch harm."
        ),
        baseline_wait_min=32.0,
        peak_wait_min=47.0,
        priority_wait_min=8.0,
    ),
    ClinicalScenarioSpec(
        scenario_id="lmic_india_ems",
        name="LMIC / India Prehospital & Rural Clinic Rapid Triage",
        country="India (LMIC)",
        setting="Symptomatic acute chest-pain presenters without immediate 12-lead ECG cart",
        acs_prevalence_base=0.120,
        acs_prevalence_lo=0.080,
        acs_prevalence_hi=0.180,
        noise_context="Derived 3->4L Regime-A Adaptive (equal-weighted mean of MIMIC-IV F9 + PTB-XL F10)",
        source_cohorts=HIGH_CONFIDENCE_COHORTS,
        citation_short=(
            "CREATE Registry (Xavier et al., Lancet 2008; n=20,937) & Kerala ACS Registry (Mohanan et al., "
            "Eur Heart J 2013; n=25,748): median symptom-to-door 300-360 min; <5% ambulance arrival"
        ),
        citation_doi_or_url="https://doi.org/10.1016/S0140-6736(08)60623-6",
        methodology_note=(
            "Equal-weighted mean of MIMIC-IV F9 + PTB-XL F10 operating points for apples-to-apples comparison across "
            "all scenarios. Models symptomatic rural-clinic / non-ECG transport presenters where 12-lead carts are "
            "unavailable; both T+ and T? trigger urgent hub transfer / 12-lead confirmation."
        ),
        baseline_wait_min=300.0,
        peak_wait_min=360.0,
        priority_wait_min=None,
    ),
)


def _project_at_prevalence(
    *,
    n_patients: int,
    prev: float,
    ri_sens: float,
    ro_sens: float,
    ro_spec: float,
    ri_spec: float,
) -> dict[str, float]:
    """Exact prevalence-weighted 3-zone triage projection per `n_patients`."""
    n_acs = n_patients * prev
    n_non = n_patients * (1.0 - prev)

    tp_alert = n_acs * ri_sens
    fp_alert = n_non * (1.0 - ri_spec)
    total_alert = tp_alert + fp_alert

    fn_safe = n_acs * (1.0 - ro_sens)
    tn_safe = n_non * ro_spec
    total_safe = fn_safe + tn_safe

    acs_indet = max(0.0, n_acs - tp_alert - fn_safe)
    non_indet = max(0.0, n_non - fp_alert - tn_safe)
    total_indet = acs_indet + non_indet

    ppv_pct = (100.0 * tp_alert / total_alert) if total_alert > 0.0 else 0.0
    npv_pct = (100.0 * tn_safe / total_safe) if total_safe > 0.0 else 100.0

    return {
        "prevalence_pct": round(100.0 * prev, 1),
        "t_plus_total": round(total_alert, 1),
        "t_plus_true_acs": round(tp_alert, 1),
        "t_plus_false_alert": round(fp_alert, 1),
        "t_q_total": round(total_indet, 1),
        "t_q_true_acs": round(acs_indet, 1),
        "t_minus_total": round(total_safe, 1),
        "t_minus_missed_acs": round(fn_safe, 2),
        "ppv_t_plus_pct": round(ppv_pct, 1),
        "npv_t_minus_pct": round(npv_pct, 2),
        "t_plus_share_pct": round(100.0 * total_alert / n_patients, 1),
        "t_minus_share_pct": round(100.0 * total_safe / n_patients, 1),
    }


def _average_projections(projs: list[dict[str, float]]) -> dict[str, float]:
    """Equal-weighted arithmetic mean across cohort projections (preserves exact mass conservation)."""
    keys = projs[0].keys()
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(p[k]) for p in projs]
        dec = 2 if k in ("t_minus_missed_acs", "npv_t_minus_pct") else 1
        out[k] = round(sum(vals) / len(vals), dec)
    return out


def evaluate_scenarios_for_release(record: dict[str, Any], *, n_patients: int = 1000) -> dict[str, Any]:
    """Compute all primary-source-cited deployment scenarios averaged equally over MIMIC F9 + PTB-XL F10."""
    cohorts = (record.get("clinical_eval") or {}).get("cohorts") or {}
    out: dict[str, Any] = {}

    for spec in CLINICAL_SCENARIOS:
        valid_cohorts: list[tuple[str, dict[str, Any]]] = []
        for ck in spec.source_cohorts:
            c = cohorts.get(ck)
            if not isinstance(c, dict):
                continue
            if any(c.get(f) is None for f in ("ri_sens_pct", "cov_pct", "clear_t_minus_pct", "ri_spec_pct")):
                continue
            valid_cohorts.append((ck, c))
        if not valid_cohorts:
            continue

        by_cohort: dict[str, dict[str, float]] = {}
        lo_list: list[dict[str, float]] = []
        hi_list: list[dict[str, float]] = []
        for ck, c in valid_cohorts:
            rates = {
                "n_patients": n_patients,
                "ri_sens": float(c["ri_sens_pct"]) / 100.0,
                "ro_sens": float(c["cov_pct"]) / 100.0,
                "ro_spec": float(c["clear_t_minus_pct"]) / 100.0,
                "ri_spec": float(c["ri_spec_pct"]) / 100.0,
            }
            by_cohort[ck] = _project_at_prevalence(prev=spec.acs_prevalence_base, **rates)
            lo_list.append(_project_at_prevalence(prev=spec.acs_prevalence_lo, **rates))
            hi_list.append(_project_at_prevalence(prev=spec.acs_prevalence_hi, **rates))

        base = _average_projections(list(by_cohort.values()))
        lo = _average_projections(lo_list)
        hi = _average_projections(hi_list)

        response_model: dict[str, Any] | None = None
        if spec.baseline_wait_min is not None and spec.priority_wait_min is not None:
            saved_base = round(spec.baseline_wait_min - spec.priority_wait_min, 1)
            saved_peak = round((spec.peak_wait_min or spec.baseline_wait_min) - spec.priority_wait_min, 1)
            response_model = {
                "theoretical_only": True,
                "baseline_wait_min": spec.baseline_wait_min,
                "peak_wait_min": spec.peak_wait_min,
                "priority_wait_min": spec.priority_wait_min,
                "t_plus_time_saved_mean_min": saved_base,
                "t_plus_time_saved_peak_min": saved_peak,
                "priority_queue_share_pct": base["t_plus_share_pct"],
            }

        out[spec.scenario_id] = {
            "name": spec.name,
            "country": spec.country,
            "setting": spec.setting,
            "source_cohorts": [ck for ck, _ in valid_cohorts],
            "noise_context": spec.noise_context,
            "citation_short": spec.citation_short,
            "citation_doi_or_url": spec.citation_doi_or_url,
            "methodology_note": spec.methodology_note,
            "n_patients": n_patients,
            "base": base,
            "by_cohort": by_cohort,
            "sensitivity_lo": lo,
            "sensitivity_hi": hi,
            "response_time_model": response_model,
        }
    return out
