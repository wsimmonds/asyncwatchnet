"""Unit tests for 2D Mondrian conformal bounds and Bayes' rule consistency of 3-zone Simel likelihood ratios."""

from __future__ import annotations

import math

import numpy as np

from asyncwatchnet.conformal import calc_auprc, calc_auroc, evaluate_three_zone, finite_sample_quantile


def test_three_zone_simel_lr_satisfies_bayes_rule_identically():
    """Across Alert (T+), Abstain (T?), and Low-Risk (T-), Prior_Odds * LR(T^z) must equal Posterior_Odds(D+ | T^z)."""
    rng = np.random.default_rng(123)
    y = np.array([1] * 200 + [0] * 600, dtype=np.int64)
    probs = np.concatenate([rng.beta(3.5, 2.0, size=200), rng.beta(2.0, 3.5, size=600)]).astype(np.float32)
    sqis = rng.uniform(0.65, 0.98, size=800).astype(np.float32)

    p_safe = {0: 0.30, 1: 0.22}
    p_alert = {0: 0.78, 1: 0.75}
    res = evaluate_three_zone(y, probs, sqis, p_safe, p_alert)
    c = res["counts"]

    prior_odds = res["n_pos"] / float(res["n_neg"])
    assert math.isclose(prior_odds * res["lr_pos"], c["tp"] / float(c["fp"]), rel_tol=1e-3)
    assert math.isclose(prior_odds * res["lr_abst"], c["abst_pos"] / float(c["abst_neg"]), rel_tol=1e-3)
    assert math.isclose(prior_odds * res["lr_neg"], c["fn"] / float(c["tn"]), rel_tol=1e-3)

    # Low-risk NPV must equal 1 / (1 + Prior_Odds * LR(T-))
    bayes_npv = 100.0 / (1.0 + prior_odds * res["lr_neg"])
    assert math.isclose(bayes_npv, res["npv_pct"], abs_tol=0.05)


def test_finite_sample_quantile_and_ranking_metrics():
    scores = np.arange(1, 101, dtype=np.float64) / 100.0
    # n=100, alpha=0.05 -> ceil(101 * 0.95) = ceil(95.95) = 96th order statistic = 0.96
    assert math.isclose(finite_sample_quantile(scores, 0.05), 0.96, abs_tol=1e-9)

    y = np.array([0, 0, 1, 1], dtype=np.int64)
    s_perfect = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    assert calc_auroc(y, s_perfect) == 1.0
    assert calc_auprc(y, s_perfect) == 1.0
