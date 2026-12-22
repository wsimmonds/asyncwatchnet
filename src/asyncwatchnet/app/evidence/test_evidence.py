"""Behavior-driven unit tests for the Clinical Evidence Observatory ledger, safety gates, and static builder."""

from __future__ import annotations

import json
from pathlib import Path

from asyncwatchnet.app.evidence import (
    GateStatus,
    build_evidence_ledger,
    build_evidence_site,
    compute_release_diff,
    evaluate_safety_gates,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_clinical_eval_payload(
    *,
    sha: str,
    ptb_ad: float,
    ptb_4l: float,
    mim_ad: float,
    mim_cov: float = 95.5,
    peric_safe: float = 1.5,
    norm_fa: float = 0.2,
    apple_bode: float = 0.94,
) -> dict:
    return {
        "checkpoint_sha256": sha,
        "slab_energy_audit": {
            "Slab_A_Trunk_256": {"h0_proj_pct": 40.0},
            "Slab_D_PhysVCG_128": {"h0_proj_pct": 25.0},
        },
        "cohorts": {
            "ptbxl_f10": {
                "always_3l": {"acute_h0_auroc": ptb_ad - 0.01},
                "always_4l": {"acute_h0_auroc": ptb_4l},
                "regime_a_adaptive": {
                    "acute_h0_auroc": ptb_ad,
                    "avg_scans": 3.45,
                    "acute_cov_pct": 100.0,
                    "rule_out_spec_pct": 68.0,
                    "pure_normal_safe_pct": 81.0,
                    "pure_normal_fa_pct": norm_fa,
                    "rule_in_sens_pct": 61.5,
                    "rule_in_spec_pct": 98.0,
                },
                "escalation_rate_pct": 45.0,
            },
            "mimic_f9": {
                "always_3l": {"acute_h0_auroc": mim_ad - 0.005},
                "always_4l": {"acute_h0_auroc": mim_ad + 0.003},
                "regime_a_adaptive": {
                    "acute_h0_auroc": mim_ad,
                    "avg_scans": 3.55,
                    "acute_cov_pct": mim_cov,
                    "rule_out_spec_pct": 65.0,
                    "pure_normal_safe_pct": 85.0,
                    "pure_normal_fa_pct": norm_fa,
                    "ste_vs_ber_auroc": 0.89,
                    "ber_fa_pct": 4.8,
                    "pericarditis_safe_clearance_pct": peric_safe,
                },
                "escalation_rate_pct": 55.0,
            },
        },
        "causal_smartwatch_bode_ptbxl_f10": {
            "applewatch_serie9": {
                "display_name": "Apple Watch S9",
                "results": {
                    "always_4l": {"acute_h0_auroc": apple_bode, "acute_cov_pct": 100.0},
                    "regime_a_adaptive": {"acute_h0_auroc": apple_bode - 0.004},
                },
            }
        },
        "motion_noise_ladder_ptbxl_f10": {
            "clean": {
                "always_4l": {"acute_h0_auroc": ptb_4l},
                "regime_a_adaptive": {"acute_h0_auroc": ptb_ad, "acute_cov_pct": 100.0, "rule_in_sens_pct": 61.5},
            }
        },
    }


def test_ledger_discovers_legacy_and_canonical_archives_and_derives_release_urls(tmp_path: Path) -> None:
    """Ledger must handle legacy v4_3 filenames, canonical archives, active artifacts, and dynamic release URLs."""
    # Legacy v4.3 archive (only 2 JSONs -> legacy_partial=True)
    _write_json(
        tmp_path / "artifacts" / "archive" / "v4.3" / "asyncwatchnet_v4_3_clinical_validation.json",
        _make_clinical_eval_payload(sha="aaa1111111111111", ptb_ad=0.941, ptb_4l=0.946, mim_ad=0.905, apple_bode=0.930),
    )
    _write_json(
        tmp_path / "artifacts" / "archive" / "v4.3" / "asyncwatchnet_v4_3_deveval_report.json",
        {"checkpoint_sha256": "aaa1111111111111", "polarity_guard": {"deveval_metrics": {"acute_stemi_false_warn_pct": 1.1}}},
    )

    # Current v4.5 active artifacts
    _write_json(
        tmp_path / "artifacts" / "asyncwatchnet_clinical_validation.json",
        _make_clinical_eval_payload(sha="bbb2222222222222", ptb_ad=0.949, ptb_4l=0.955, mim_ad=0.914, apple_bode=0.944),
    )
    _write_json(
        tmp_path / "artifacts" / "asyncwatchnet_deveval_report.json",
        {"checkpoint_sha256": "bbb2222222222222", "polarity_guard": {"deveval_metrics": {"acute_stemi_false_warn_pct": 0.72}}},
    )
    _write_json(
        tmp_path / "artifacts" / "asyncwatchnet_real_wearable_and_polarity_guard_audit.json",
        {"checkpoints": {"model": {"version": "4.5.0-deterministic-mimic-clean-7head", "sha256_prefix": "bbb222222222"}}},
    )

    ledger = build_evidence_ledger(tmp_path, repo_slug="acme/ecg-watch")
    tags = [r["release_tag"] for r in ledger["releases"]]
    assert tags == ["v4.3", "v4.5"]
    assert ledger["releases"][0]["legacy_partial"] is True
    assert ledger["releases"][1]["is_current"] is True
    assert ledger["releases"][1]["release_url"] == "https://github.com/acme/ecg-watch/releases/tag/v4.5"
    assert ledger["releases"][1]["safety_gates"]["overall"] == GateStatus.PASS.value

    diff = ledger["release_diffs"]["v4.5"]
    assert diff["from_tag"] == "v4.3" and diff["to_tag"] == "v4.5"
    assert len(diff["wins"]) >= 3
    assert diff["watch_items"] == []


def test_safety_gates_flag_pericarditis_leak_and_coverage_drop() -> None:
    """Safety gates must return FAIL when pericarditis safe clearance or coverage breaches clinical bounds."""
    bad_record = {
        "clinical_eval": {
            "cohorts": {
                "ptbxl_f10": {"cov_pct": 92.0, "norm_fa_pct": 0.2},
                "mimic_f9": {"cov_pct": 95.1, "peric_safe_pct": 4.2, "norm_fa_pct": 0.8},
            }
        },
        "wearables": {"pg_stemi_false_warn_pct": 0.9},
    }
    res = evaluate_safety_gates(bad_record)
    assert res["overall"] == GateStatus.FAIL.value
    failed_ids = {c["id"] for c in res["checks"] if c["status"] == GateStatus.FAIL.value}
    assert {"ptbxl_cov", "peric_safe", "mimic_norm_fa"} <= failed_ids


def test_compute_release_diff_ranks_regressions_into_watch_items() -> None:
    """Material drops in AUROC or Bode retention must surface under watch_items."""
    prev = {
        "release_tag": "v4.4",
        "clinical_eval": _make_clinical_eval_payload(sha="aaa", ptb_ad=0.950, ptb_4l=0.955, mim_ad=0.915, apple_bode=0.945),
    }
    curr = {
        "release_tag": "v4.5",
        "clinical_eval": _make_clinical_eval_payload(sha="bbb", ptb_ad=0.940, ptb_4l=0.944, mim_ad=0.915, apple_bode=0.935),
    }
    # Normalize via ledger helpers for exact schema match
    from asyncwatchnet.app.evidence.ledger import _extract_clinical_eval

    prev["clinical_eval"] = _extract_clinical_eval(prev["clinical_eval"])
    curr["clinical_eval"] = _extract_clinical_eval(curr["clinical_eval"])
    diff = compute_release_diff(prev, curr)
    assert len(diff["watch_items"]) >= 2
    assert any("Apple Watch S9" in item["label"] for item in diff["watch_items"])


def test_build_evidence_site_is_deterministic_and_writes_complete_bundle(tmp_path: Path) -> None:
    """build_evidence_site must emit index.html, CSS, JS, and byte-identical evidence.json on repeat builds."""
    _write_json(
        tmp_path / "artifacts" / "asyncwatchnet_clinical_validation.json",
        _make_clinical_eval_payload(sha="ccc3333333333333", ptb_ad=0.948, ptb_4l=0.954, mim_ad=0.914),
    )
    _write_json(
        tmp_path / "artifacts" / "asyncwatchnet_real_wearable_and_polarity_guard_audit.json",
        {"checkpoints": {"model": {"version": "4.5.0-test", "sha256_prefix": "ccc333333333"}}},
    )

    out1 = tmp_path / "site1"
    out2 = tmp_path / "site2"
    s1 = build_evidence_site(tmp_path, out1, repo_slug="wsimmonds/smartwatch-cardiac-triage")
    s2 = build_evidence_site(tmp_path, out2, repo_slug="wsimmonds/smartwatch-cardiac-triage")

    assert s1["n_releases"] == 1 and s2["n_releases"] == 1
    for rel in ("index.html", "assets/styles.css", "assets/app.js", "data/evidence.json"):
        p1, p2 = out1 / rel, out2 / rel
        assert p1.is_file() and p2.is_file()
        assert p1.read_bytes() == p2.read_bytes()


def test_clinical_scenarios_conserve_patient_mass_and_compute_uk_response_model() -> None:
    """Per-1,000 scenario projections must conserve T+ + T? + T- == 1000, bound PPV/NPV, and flag theoretical RT."""
    from asyncwatchnet.app.evidence import evaluate_scenarios_for_release
    from asyncwatchnet.app.evidence.ledger import _extract_clinical_eval

    raw_cv = _make_clinical_eval_payload(sha="ddd", ptb_ad=0.948, ptb_4l=0.954, mim_ad=0.914, mim_cov=95.1)
    raw_cv["cohorts"]["mimic_f9"]["regime_a_adaptive"]["rule_in_sens_pct"] = 45.7
    raw_cv["cohorts"]["mimic_f9"]["regime_a_adaptive"]["rule_in_spec_pct"] = 98.12
    rec = {"clinical_eval": _extract_clinical_eval(raw_cv)}

    scenarios = evaluate_scenarios_for_release(rec, n_patients=1000)
    assert {"us_ed_intake", "uk_nhs_999_home", "lmic_india_ems"} <= set(scenarios.keys())

    for s in scenarios.values():
        b = s["base"]
        assert s["source_cohorts"] == ["mimic_f9", "ptbxl_f10"]
        assert set(s["by_cohort"].keys()) == {"mimic_f9", "ptbxl_f10"}
        total = b["t_plus_total"] + b["t_q_total"] + b["t_minus_total"]
        assert abs(total - 1000.0) <= 0.3
        expected_clear = round(0.5 * (s["by_cohort"]["mimic_f9"]["t_minus_total"] + s["by_cohort"]["ptbxl_f10"]["t_minus_total"]), 1)
        assert abs(b["t_minus_total"] - expected_clear) <= 0.11
        assert 0.0 <= b["ppv_t_plus_pct"] <= 100.0
        assert 95.0 <= b["npv_t_minus_pct"] <= 100.0
        assert s["citation_doi_or_url"].startswith("https://")

    uk = scenarios["uk_nhs_999_home"]
    rt = uk["response_time_model"]
    assert rt is not None and rt["theoretical_only"] is True
    assert rt["t_plus_time_saved_mean_min"] == 24.0
    assert rt["t_plus_time_saved_peak_min"] == 39.0


def test_extract_clinical_eval_populates_empirical_operating_points() -> None:
    """Operating points must preserve exact empirical ROC and multi-specificity sweep tiers without interpolation."""
    from asyncwatchnet.app.evidence.ledger import _extract_clinical_eval

    raw_cv = _make_clinical_eval_payload(sha="eee", ptb_ad=0.948, ptb_4l=0.954, mim_ad=0.914)
    raw_cv["cohorts"]["mimic_f9"]["regime_a_adaptive"].update(
        {
            "roc_sens_at_spec_98_pct": 42.97,
            "roc_spec_at_sens_95_pct": 65.42,
            "roc_spec_at_sens_90_pct": 74.44,
        }
    )
    raw_cv["binary_multi_specificity_sweep"] = [
        {
            "task": "MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls",
            "regime_a_adaptive": {
                "tiers": {
                    "95.9%": {"sens_pct": 54.1, "actual_spec_pct": 95.9},
                    "99.9%": {"sens_pct": 6.9, "actual_spec_pct": 99.9},
                }
            },
        }
    ]
    ext = _extract_clinical_eval(raw_cv)
    assert ext is not None
    op = ext["cohorts"]["mimic_f9"]["operating_points"]
    assert op["rule_in_tiers"]["98.0"] == {"spec_pct": 98.0, "sens_pct": 42.97}
    assert op["rule_in_tiers"]["95.9"] == {"spec_pct": 95.9, "sens_pct": 54.1}
    assert op["rule_in_tiers"]["99.9"] == {"spec_pct": 99.9, "sens_pct": 6.9}
    assert op["rule_out_tiers"]["sens_95"] == {"sens_pct": 95.0, "spec_pct": 65.42}
    assert op["rule_out_tiers"]["sens_90"] == {"sens_pct": 90.0, "spec_pct": 74.44}
    anchors = op["roc_anchors"]
    assert anchors[0] == [0.0, 0.0] and anchors[-1] == [100.0, 100.0]
    assert len(anchors) >= 6
    assert all(anchors[i][0] < anchors[i + 1][0] and anchors[i][1] <= anchors[i + 1][1] for i in range(len(anchors) - 1))


