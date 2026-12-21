#!/usr/bin/env python3
"""Verify artifact checkpoint SHAs and published Markdown numbers against JSON artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

MODEL_WEIGHT_REL = Path("weights.v43/asyncwatchnet_v4_3_clinical.pt")
GUARD_WEIGHT_REL = Path("weights.v43/asyncwatchnet_polarity_guard.pt")

MODEL_INDEPENDENT_ARTIFACTS = frozenset(
    {
        "asyncwatchnet_v4_3_lead_pareto_devselect_1to5L.json",
        "asyncwatchnet_v4_3_watch_st_step_time_domain_audit.json",
    }
)

VT_COHORT_MAP = {
    "MIMIC-IV Fold 9": "mimic_f9_boston",
    "PTB-XL Fold 10": "ptbxl_germany",
    "Georgia G12EC": "georgia_atlanta",
    "Chapman\u2013Shaoxing": "chapman_china",
    "Chapman-Shaoxing": "chapman_china",
}
VT_VARIANT_MAP = {
    "Clean Hospital": "clean_hospital",
    "Apple Watch S9 (+12 dB)": "apple_watch_s9_12db",
    "Apple Watch S9 (+6 dB)": "apple_watch_s9_6db",
}
COHORT_ARCHIVE_MAP = {
    "PTB-XL Fold 10 (Germany)": "ptbxl_f10",
    "MIMIC-IV Fold 9 (Boston, 20k sample)": "mimic_f9",
    "Georgia G12EC (Atlanta, ST-Elevation)": "georgia_10k",
    "Georgia G12EC (Territorial Ischemia)": "georgia_10k_terr_isch",
    "Chapman\u2013Shaoxing (China)": "chapman_45k",
    "Chapman-Shaoxing (China)": "chapman_45k",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_md(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _parse_table_rows(text: str, header_prefix: str) -> list[list[str]]:
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith(header_prefix)), None)
    if start is None:
        raise AssertionError(f"Could not find table header starting with {header_prefix!r}")
    rows: list[list[str]] = []
    for ln in lines[start + 2 :]:
        if not ln.strip().startswith("|"):
            break
        cells = [_strip_md(c) for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def _expect_equal(errors: list[str], label: str, actual: str, expected: str) -> None:
    if actual != expected:
        errors.append(f"{label}: doc={actual!r} != json={expected!r}")


def _expect_contains(errors: list[str], label: str, haystack: str, needle: str) -> None:
    if needle not in haystack:
        errors.append(f"{label}: expected {needle!r} in {haystack!r}")


def check_artifact_checkpoint_shas(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    model_sha = _sha256(root / MODEL_WEIGHT_REL)
    guard_sha = _sha256(root / GUARD_WEIGHT_REL)

    for path in sorted((root / "artifacts").glob("*.json")):
        if path.name in MODEL_INDEPENDENT_ARTIFACTS:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        sha = data.get("checkpoint_sha256")
        if isinstance(sha, str) and sha:
            if len(sha) < 12 or not model_sha.startswith(sha):
                errors.append(f"artifacts/{path.name}: checkpoint_sha256={sha!r} != {model_sha[:16]}...")
            continue

        cp = data.get("checkpoints")
        if isinstance(cp, dict) and isinstance(cp.get("model"), dict):
            m_pref = str(cp["model"].get("sha256_prefix", ""))
            if len(m_pref) < 12 or not model_sha.startswith(m_pref):
                errors.append(f"artifacts/{path.name}: checkpoints.model.sha256_prefix={m_pref!r} != {model_sha[:16]}...")
            if isinstance(cp.get("polarity_guard"), dict):
                g_pref = str(cp["polarity_guard"].get("sha256_prefix", ""))
                if g_pref and (len(g_pref) < 12 or not guard_sha.startswith(g_pref)):
                    errors.append(
                        f"artifacts/{path.name}: checkpoints.polarity_guard.sha256_prefix={g_pref!r} != {guard_sha[:16]}..."
                    )
            continue

        errors.append(f"artifacts/{path.name}: missing checkpoint_sha256 metadata")

    return errors, notes


def check_readme_virtual_trial(root: Path, vt: dict) -> list[str]:
    errors: list[str] = []
    text = (root / "README.md").read_text(encoding="utf-8")
    rows = _parse_table_rows(text, "| Held-Out Cohort | Variant |")
    if len(rows) != 8:
        return [f"README.md virtual trial table: expected 8 rows, found {len(rows)}"]

    current_cohort = ""
    for row in rows:
        cohort_cell, variant_cell, auroc, flagged, fa, s959, s941 = row
        if cohort_cell:
            current_cohort = next((v for k, v in VT_COHORT_MAP.items() if k in cohort_cell), "")
        variant_key = VT_VARIANT_MAP.get(variant_cell, "")
        if not current_cohort or not variant_key:
            errors.append(f"README.md virtual trial row unrecognized: {cohort_cell!r} / {variant_cell!r}")
            continue
        mono = vt["cohorts"][current_cohort]["variants"][variant_key]["monotonic_3to4l"]
        bx, tz = mono["binary_exact"], mono["three_zone"]
        tag = f"README.md [{current_cohort} / {variant_key}]"
        _expect_equal(errors, f"{tag} AUROC", auroc, f"{bx['auroc']['mean']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{tz['acs_non_missed_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl FA", fa, f"{tz['ctrl_fa_pct']['mean']:.2f}%")
        _expect_equal(errors, f"{tag} Sens@95.9%", s959, f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Sens@94.1%", s941, f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}%")
    return errors


def check_overview_virtual_trial(root: Path, vt: dict) -> list[str]:
    errors: list[str] = []
    text = (root / "docs/overview.md").read_text(encoding="utf-8")
    rows = _parse_table_rows(text, "| Held-Out Cohort (N / Draw) | Waveform Variant |")
    if len(rows) != 12:
        return [f"docs/overview.md virtual trial table: expected 12 rows, found {len(rows)}"]

    current_cohort = ""
    for row in rows:
        cohort_cell, variant_cell, auroc, flagged, tq, fa, s959, s941 = row
        if cohort_cell:
            current_cohort = next((v for k, v in VT_COHORT_MAP.items() if k in cohort_cell), "")
        variant_key = VT_VARIANT_MAP.get(variant_cell, "")
        if not current_cohort or not variant_key:
            errors.append(f"docs/overview.md virtual trial row unrecognized: {cohort_cell!r} / {variant_cell!r}")
            continue
        mono = vt["cohorts"][current_cohort]["variants"][variant_key]["monotonic_3to4l"]
        bx, tz = mono["binary_exact"], mono["three_zone"]
        tag = f"docs/overview.md [{current_cohort} / {variant_key}]"
        _expect_equal(errors, f"{tag} AUROC", auroc, f"{bx['auroc']['mean']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{tz['acs_non_missed_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} T?", tq, f"{tz['overall_t_q_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl FA", fa, f"{tz['ctrl_fa_pct']['mean']:.2f}%")
        _expect_equal(errors, f"{tag} Sens@95.9%", s959, f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Sens@94.1%", s941, f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}%")
    return errors


def _sweep_auroc(cv: dict, task_prefix: str) -> float:
    for entry in cv["binary_multi_specificity_sweep"]:
        if entry["task"].startswith(task_prefix):
            return float(entry["regime_a_adaptive"]["auroc"])
    raise AssertionError(f"Sweep task not found: {task_prefix!r}")


def _check_cohorts_archive_table(text: str, cv: dict) -> list[str]:
    errors: list[str] = []
    rows = _parse_table_rows(text, "| Cohort | Evaluated ECGs |")
    if len(rows) != 5:
        return [f"docs/cohorts.md archive table: expected 5 rows, found {len(rows)}"]

    for cohort_cell, n_eval, auroc_pair, flagged, ri_sens, ri_spec in rows:
        key = COHORT_ARCHIVE_MAP.get(cohort_cell, "")
        if not key:
            errors.append(f"docs/cohorts.md archive row unrecognized: {cohort_cell!r}")
            continue
        cd = cv["cohorts"][key]
        ra, a4 = cd["regime_a_adaptive"], cd["always_4l"]
        tag = f"docs/cohorts.md [{key}]"
        _expect_equal(errors, f"{tag} Evaluated ECGs", n_eval, f"{ra['n_total']:,}")
        _expect_equal(errors, f"{tag} 4L AUROC", auroc_pair, f"{a4['acute_h0_auroc']:.3f} / {a4['acute_h1_auroc']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{ra['acute_cov_pct']:.1f}%")
        _expect_equal(errors, f"{tag} Urgent Sens", ri_sens, f"{ra['rule_in_sens_pct']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl Spec", ri_spec, f"{ra['rule_in_spec_pct']:.1f}%")
    return errors


def _check_cohorts_stress_and_footnote(text: str, cv: dict, rw: dict) -> list[str]:
    errors: list[str] = []

    # Separate non-combined endpoint footnote
    footnote_checks = [
        ("MIMIC F9 H1 vs All Ctrls", f"{_sweep_auroc(cv, 'MIMIC F9: Active Non-STE Isch (H1) vs All Ctrls'):.3f}"),
        ("MIMIC F9 H0 vs All Ctrls", f"{_sweep_auroc(cv, 'MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls'):.3f}"),
        ("MIMIC F9 H0 vs Pure Normal", f"{_sweep_auroc(cv, 'MIMIC F9: Acute MI / STEMI (H0) vs Pure Normal'):.3f}"),
        ("PTB-XL F10 Any Isch vs Pure Normal", f"{_sweep_auroc(cv, 'PTB-XL F10: Any Acute Isch (MI/ISC*) vs Pure Normal'):.3f}"),
        ("PTB-XL F10 Any Isch vs All Ctrls", f"{_sweep_auroc(cv, 'PTB-XL F10: Any Acute Isch (MI/ISC*) vs All Ctrls'):.3f}"),
        ("Georgia H1 vs Pure NSR", f"{_sweep_auroc(cv, 'Georgia 10k: Terr Non-STE Isch (H1) vs Pure NSR'):.3f}"),
        ("Georgia H0 vs Pure NSR", f"{_sweep_auroc(cv, 'Georgia 10k: Primary STE (non-BER, H0) vs Pure NSR'):.3f}"),
    ]
    footnote_line = next((ln for ln in text.splitlines() if "Separate non-combined endpoints" in ln), "")
    for label, val in footnote_checks:
        _expect_contains(errors, f"docs/cohorts.md footnote ({label})", footnote_line, f"`{val}`")

    # Stress & Real-Wearable Summary table
    rows = {r[0]: r[1] for r in _parse_table_rows(text, "| Stress / Real-Wearable Check | Result |")}
    if len(rows) != 4:
        errors.append(f"docs/cohorts.md stress table: expected 4 rows, found {len(rows)}")
        return errors

    mimic = cv["cohorts"]["mimic_f9"]
    mimic_line = rows.get("Heart-Attack Mimic Safety", "")
    _expect_contains(errors, "Mimic peric RA", mimic_line, f"{mimic['regime_a_adaptive']['pericarditis_safe_clearance_pct']:.2f}%")
    _expect_contains(errors, "Mimic peric 4L", mimic_line, f"{mimic['always_4l']['pericarditis_safe_clearance_pct']:.2f}%")
    _expect_contains(errors, "Mimic peric esc", mimic_line, f"{mimic['regime_a_escalated_4l_arm']['pericarditis_safe_clearance_pct']:.1f}%")
    _expect_contains(errors, "Georgia BER FA", mimic_line, f"{cv['cohorts']['georgia_10k']['regime_a_adaptive']['ber_fa_pct']:.2f}%")
    _expect_contains(errors, "MIMIC BER FA", mimic_line, f"{mimic['regime_a_adaptive']['ber_fa_pct']:.2f}%")

    bode = cv["causal_smartwatch_bode_ptbxl_f10"]
    bode_line = rows.get("4 Commercial Smartwatch Filters", "")
    for key, label in (
        ("applewatch_serie9", "Apple Watch S9"),
        ("samsunggalaxy6", "Galaxy Watch 6"),
        ("fitbitsense2", "Fitbit Sense 2"),
        ("withingsscanwatch", "Withings ScanWatch"),
    ):
        _expect_contains(errors, f"Bode {label}", bode_line, f"{bode[key]['results']['always_4l']['acute_h0_auroc']:.3f}")

    noise = cv["motion_noise_ladder_ptbxl_f10"]
    noise_line = rows.get("PTB-XL F10 Motion-Noise Ladder", "")
    for key in ("clean", "snr_12db", "snr_6db", "snr_0db", "burst_0dB_3s"):
        _expect_contains(errors, f"Noise {key} AUROC", noise_line, f"{noise[key]['always_4l']['acute_h0_auroc']:.3f}")
        _expect_contains(errors, f"Noise {key} Cov", noise_line, f"{noise[key]['regime_a_adaptive']['acute_cov_pct']:.1f}%")

    sj = rw["sjlife_live_apple_watch_s7_n243"]
    we = rw["wecgdb_real_ami_wearable"]["real_async_wearable_wi_wiii_wcr3_wcr5_n64"]
    wear_line = rows.get("Live Human Wearables", "")
    _expect_contains(errors, "SJLIFE alert%", wear_line, f"{sj['apple_alert_pct']:.1f}%")
    _expect_contains(errors, "SJLIFE alert count", wear_line, f"{sj['apple_alert_count'][0]}/{sj['apple_alert_count'][1]}")
    _expect_contains(errors, "SJLIFE concordance%", wear_line, f"{sj['zone_concordance_pct']:.1f}%")
    _expect_contains(errors, "wECGdb AUROC", wear_line, f"{we['stemi_uni_auroc']:.3f}")
    _expect_contains(errors, "wECGdb flagged%", wear_line, f"{we['stemi_cov_pct']:.1f}%")
    _expect_contains(errors, "wECGdb ctrl spec%", wear_line, f"{we['ctrl_tplus_spec_pct']:.1f}%")
    _expect_contains(errors, "wECGdb healthy spec%", wear_line, f"{we['hlth_tplus_spec_pct']:.1f}%")
    return errors


def check_cohorts_doc(root: Path, cv: dict, rw: dict) -> list[str]:
    text = (root / "docs/cohorts.md").read_text(encoding="utf-8")
    return _check_cohorts_archive_table(text, cv) + _check_cohorts_stress_and_footnote(text, cv, rw)


def verify_all(root: Path, *, check_commands_doc: bool = True) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []

    sha_errs, sha_notes = check_artifact_checkpoint_shas(root)
    errors.extend(sha_errs)
    notes.extend(sha_notes)

    vt = json.loads((root / "artifacts/asyncwatchnet_v4_3_salinas_virtual_trial.json").read_text(encoding="utf-8"))
    cv = json.loads((root / "artifacts/asyncwatchnet_v4_3_clinical_validation.json").read_text(encoding="utf-8"))
    rw = json.loads(
        (root / "artifacts/asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json").read_text(encoding="utf-8")
    )

    errors.extend(check_readme_virtual_trial(root, vt))
    errors.extend(check_overview_virtual_trial(root, vt))
    errors.extend(check_cohorts_doc(root, cv, rw))

    if check_commands_doc:
        rc = subprocess.call(  # noqa: S603
            [sys.executable, str(root / "scripts/generate_commands_doc.py"), "--check"],
            cwd=str(root),
        )
        if rc != 0:
            errors.append("docs/commands.md is out of date (run `make docs`)")

    return errors, notes


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errors, notes = verify_all(root)
    for note in notes:
        print(f"[NOTE] {note}")
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print("[OK] Verified artifact checkpoint SHAs, doc numbers (README/overview/cohorts), and commands.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
