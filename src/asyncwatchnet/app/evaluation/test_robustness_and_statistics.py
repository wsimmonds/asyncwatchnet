"""Tests for clinical evaluation statistics, exact CIs, calibration, fairness, and DCA."""

from __future__ import annotations

import numpy as np

from asyncwatchnet.app.evaluation.robustness_audit import build_table4_wearable_exact_cis
from asyncwatchnet.core.metrics.statistics import (
    build_exhaustive_100pct_contingency_table,
    clopper_pearson_ci95,
    clopper_pearson_ci95_exact,
    compute_calibration_and_reliability_curve,
    compute_decision_curve_and_workload,
    compute_demographics_and_fairness,
    compute_lrs_and_predictive_values,
    patient_clustered_auroc_ci95,
    patient_clustered_lr_ci95,
    patient_clustered_three_zone_summary,
    safe_three_zone_summary,
    weighted_auroc_exact_ties,
)
from asyncwatchnet.core.triage.conformal import calc_auroc


def test_clopper_pearson_exact_bounds() -> None:
    # 39/39 (PTB-XL acute MI coverage) -> lower 95% exact binomial bound ~90.97%
    lo39, hi39 = clopper_pearson_ci95(39, 39)
    assert 90.5 <= lo39 <= 91.5
    assert hi39 == 100.0

    # 8/9 (wECGdb wearable STEMI coverage) -> [51.75%, 99.72%]
    lo8, hi8 = clopper_pearson_ci95(8, 9)
    assert 51.0 <= lo8 <= 52.5
    assert 99.5 <= hi8 <= 100.0

    # 0/64 -> [0.0%, ~5.6%]
    lo0, hi0 = clopper_pearson_ci95(0, 64)
    assert lo0 == 0.0
    assert 5.0 <= hi0 <= 6.2



def test_weighted_auroc_matches_calc_auroc_with_ties_and_weights() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200)
    # Include deliberate exact score ties
    s = np.round(rng.uniform(0.0, 1.0, size=200), 1)
    assert abs(weighted_auroc_exact_ties(y, s) - calc_auroc(y, s)) < 1e-12

    # Integer weights must match explicit sample replication to machine precision
    w = rng.integers(0, 4, size=200)
    y_rep = np.repeat(y, w)
    s_rep = np.repeat(s, w)
    assert abs(weighted_auroc_exact_ties(y, s, w) - calc_auroc(y_rep, s_rep)) < 1e-12



def test_patient_clustered_auroc_and_three_zone_cis() -> None:
    rng = np.random.default_rng(42)
    n_pat = 60
    # 3 ECGs per patient
    pat_ids = np.repeat(np.arange(n_pat), 3)
    pat_pos = np.arange(n_pat) < 20
    y = np.repeat(pat_pos.astype(np.int64), 3)
    scores = np.where(y == 1, rng.normal(0.75, 0.15, size=len(y)), rng.normal(0.25, 0.15, size=len(y)))

    auc_res = patient_clustered_auroc_ci95(y, scores, cluster_ids=pat_ids, n_boot=400, seed=123)
    assert auc_res["n_clusters"] == n_pat
    assert auc_res["ci95"][0] < auc_res["point"] < auc_res["ci95"][1]

    tri = {
        "pred_alert": scores >= 0.70,
        "pred_safe": scores <= 0.30,
        "pred_indet": (scores > 0.30) & (scores < 0.70),
    }
    z_ac = patient_clustered_three_zone_summary(y == 1, tri, cluster_ids=pat_ids, n_boot=400, seed=123)
    assert z_ac["n"] == 60
    assert z_ac["n_patients"] == 20
    # 3 zones must sum to exactly 100.0%
    tot_pct = z_ac["urgent_t_plus"]["pct"] + z_ac["indet_t_q"]["pct"] + z_ac["safe_t_minus"]["pct"]
    assert abs(tot_pct - 100.0) <= 0.05
    assert abs(z_ac["rule_out_coverage"]["pct"] - (z_ac["urgent_t_plus"]["pct"] + z_ac["indet_t_q"]["pct"])) <= 0.05

    lrs = patient_clustered_lr_ci95(y == 1, y == 0, tri, cluster_ids=pat_ids, n_boot=400, seed=123)
    assert lrs["lr_pos_t_plus"]["point"] > 1.0
    assert lrs["lr_neg_t_minus"]["point"] < 0.5



def test_table4_exact_cis_complete() -> None:
    t4 = build_table4_wearable_exact_cis()
    assert t4["sjlife_watchmyheart_rolling_sqi_pass"]["pct"] == 100.0
    assert t4["wecgdb_wearable_n64_stemi_cov"]["ci95_exact_binomial"][0] > 50.0
    assert t4["polarity_guard_wecgdb_lead_i_recall"]["count"] == 63



def test_clopper_pearson_and_small_event_ci_fixes() -> None:
    # 123/123 exact 95% lower bound is 97.0454% -> 1-decimal rounded must be 97.0%, NOT 97.1%
    lo_123, hi_123 = clopper_pearson_ci95_exact(123, 123, decimals=4)
    assert abs(lo_123 - 97.0454) < 0.01
    assert round(lo_123, 1) == 97.0
    assert hi_123 == 100.0

    # 29/30 across 19 patient clusters: upper bound must be < 100.0% (82.78% - 99.92%)
    tri = {
        "pred_alert": np.array([True] * 20 + [False] * 10),
        "pred_indet": np.array([False] * 20 + [True] * 9 + [False]),
        "pred_safe": np.array([False] * 29 + [True]),
    }
    clusters = np.array([i % 19 for i in range(30)], dtype=np.int64)
    res = safe_three_zone_summary(np.ones(30, dtype=bool), tri, cluster_ids=clusters, n_boot=500)
    cov_ci = res["rule_out_coverage"]["ci95_4dec"]
    assert res["rule_out_coverage"]["ci95_method"] == "clopper_pearson_exact"
    assert cov_ci[1] < 99.95  # strictly < 100.0%
    assert 82.7 <= cov_ci[0] <= 82.9



def test_contingency_100pct_calibration_fairness_and_dca() -> None:
    n = 100
    ac = np.zeros(n, dtype=bool)
    ac[:10] = True
    isch = np.zeros(n, dtype=bool)
    isch[10:25] = True
    ctrl = np.zeros(n, dtype=bool)
    ctrl[25:] = True

    tri = {
        "pred_alert": np.array([True] * 8 + [False] * 2 + [True] * 5 + [False] * 10 + [True] * 2 + [False] * 73),
        "pred_safe": np.array([False] * 9 + [True] * 1 + [False] * 15 + [False] * 22 + [True] * 53),
    }
    tri["pred_indet"] = (~tri["pred_alert"]) & (~tri["pred_safe"])

    ct = build_exhaustive_100pct_contingency_table(
        n, [("acute", ac), ("nonste_isch", isch), ("controls", ctrl)], tri, ac, ac | isch
    )
    assert ct["exact_100pct_partition"] is True
    assert ct["sum_of_strata_verified"] == 100
    assert ct["operational_full_cohort_ppv_acute_ste_pct"] == round(100.0 * 8 / 15, 2)
    assert ct["operational_full_cohort_ppv_any_acute_or_isch_pct"] == round(100.0 * 13 / 15, 2)

    lrs = compute_lrs_and_predictive_values(ac, ctrl, tri, n_boot=200)
    assert "point_4dec" in lrs["lr_neg_t_minus"]
    assert "prevalence_5pct" in lrs["bayes_standardized_predictive_values"]

    probs = np.linspace(0.95, 0.02, n)
    cal = compute_calibration_and_reliability_curve(ac[ac | ctrl].astype(np.int64), probs[ac | ctrl])
    assert "ece_10bin" in cal and "brier" in cal and len(cal["reliability_bins"]) > 0

    age = np.linspace(35.0, 82.0, n)
    sex = np.array([i % 2 for i in range(n)], dtype=np.int64)
    p6 = np.column_stack([probs] * 6)
    fair = compute_demographics_and_fairness(age, sex, ac, ctrl, p6, tri)
    assert fair["demographics"]["female_n"] == 50
    assert "female" in fair["subgroup_fairness"] and "young_male_lt_50" in fair["subgroup_fairness"]

    dca = compute_decision_curve_and_workload(ac, ctrl, probs, {"m1a": tri})
    assert len(dca["dca_curve"]) == 10
    assert "prevalence_5pct" in dca["per_1000_symptomatic_encounters"]["m1a"]

