#!/usr/bin/env python3
"""Promote a candidate AsyncWatchNet checkpoint + artifacts, archive previous JSONs, and update Markdown tables.

Strictly local file operations + optional `make` eval steps; NEVER runs `git add`, `git commit`, or `git push`.

Example:
    uv run --frozen python scripts/promote_release.py \\
        --weights-dir weights.v44 \\
        --out-dir artifacts_v44 \\
        --archive-label v4.3 \\
        --provider modal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MODEL_FILENAME = "asyncwatchnet_v4_3_clinical.pt"
GUARD_FILENAME = "asyncwatchnet_polarity_guard.pt"
CANONICAL_WEIGHTS_DIR = Path("weights.v43")
CANONICAL_ARTIFACTS_DIR = Path("artifacts")

MODEL_INDEPENDENT_ARTIFACTS: tuple[str, ...] = (
    "asyncwatchnet_v4_3_lead_pareto_devselect_1to5L.json",
    "asyncwatchnet_v4_3_watch_st_step_time_domain_audit.json",
)

# Ordered list of (artifact_filename, make_target_or_None, uses_provider)
MODEL_DEPENDENT_ARTIFACTS: tuple[tuple[str, str | None, bool], ...] = (
    ("asyncwatchnet_v4_3_deveval_report.json", None, False),
    ("asyncwatchnet_v4_3_salinas_virtual_trial.json", "virtual-trial", True),
    ("asyncwatchnet_v4_3_clinical_validation.json", "eval", True),
    ("asyncwatchnet_v4_3_manuscript_supplement.json", "eval-supplement", True),
    ("asyncwatchnet_v4_3_remediation_supplement.json", "audit", True),
    ("asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json", "wearables", False),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_matches_sha(artifact_path: Path, model_sha: str, guard_sha: str | None) -> bool:
    """Return True iff `artifact_path` exists and its embedded checkpoint SHA matches `model_sha` (and guard if present)."""
    if not artifact_path.is_file():
        return False
    try:
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False

    sha = data.get("checkpoint_sha256")
    if isinstance(sha, str) and len(sha) >= 12:
        return model_sha.startswith(sha)

    cp = data.get("checkpoints")
    if isinstance(cp, dict) and isinstance(cp.get("model"), dict):
        m_pref = str(cp["model"].get("sha256_prefix", ""))
        if len(m_pref) < 12 or not model_sha.startswith(m_pref):
            return False
        if guard_sha and isinstance(cp.get("polarity_guard"), dict):
            g_pref = str(cp["polarity_guard"].get("sha256_prefix", ""))
            if g_pref and (len(g_pref) < 12 or not guard_sha.startswith(g_pref)):
                return False
        return True
    return False


def _replace_markdown_table(text: str, header_prefix: str, new_body_lines: list[str]) -> str:
    """Replace only the body rows of the Markdown table whose header starts with `header_prefix`."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith(header_prefix)), None)
    if start is None:
        raise ValueError(f"Table header not found: {header_prefix!r}")
    body_start = start + 2
    body_end = body_start
    while body_end < len(lines) and lines[body_end].strip().startswith("|"):
        body_end += 1
    updated = lines[:body_start] + new_body_lines + lines[body_end:]
    trailing_nl = "\n" if text.endswith("\n") else ""
    return "\n".join(updated) + trailing_nl


def _render_readme_virtual_trial_rows(vt: dict[str, Any]) -> list[str]:
    specs = (
        ("mimic_f9_boston", "**MIMIC-IV Fold 9** (Boston, N=309)"),
        ("ptbxl_germany", "**PTB-XL Fold 10** (Germany, N=100)"),
        ("georgia_atlanta", "**Georgia G12EC** (Atlanta, N=252)"),
        ("chapman_china", "**Chapman\u2013Shaoxing** (China, N=309)"),
    )
    rows: list[str] = []
    for cohort_key, cohort_label in specs:
        for idx, (var_key, var_label) in enumerate(
            (("clean_hospital", "Clean Hospital"), ("apple_watch_s9_12db", "Apple Watch S9 (+12 dB)"))
        ):
            mono = vt["cohorts"][cohort_key]["variants"][var_key]["monotonic_3to4l"]
            bx, tz = mono["binary_exact"], mono["three_zone"]
            c_cell = cohort_label if idx == 0 else ""
            rows.append(
                f"| {c_cell} | {var_label} | {bx['auroc']['mean']:.3f} | "
                f"{tz['acs_non_missed_pct']['mean']:.1f}% | {tz['ctrl_fa_pct']['mean']:.2f}% | "
                f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}% | {bx['sens_at_94_1_spec_pct']['mean']:.1f}% |"
            )
    return rows


def _render_overview_virtual_trial_rows(vt: dict[str, Any]) -> list[str]:
    specs = (
        ("mimic_f9_boston", "**MIMIC-IV Fold 9** (Boston, N=309)"),
        ("ptbxl_germany", "**PTB-XL Fold 10** (Germany, N=100)"),
        ("georgia_atlanta", "**Georgia G12EC** (Atlanta, N=252)"),
        ("chapman_china", "**Chapman\u2013Shaoxing** (China, N=309)"),
    )
    variants = (
        ("clean_hospital", "Clean Hospital"),
        ("apple_watch_s9_12db", "Apple Watch S9 (+12 dB)"),
        ("apple_watch_s9_6db", "Apple Watch S9 (+6 dB)"),
    )
    rows: list[str] = []
    for cohort_key, cohort_label in specs:
        for idx, (var_key, var_label) in enumerate(variants):
            mono = vt["cohorts"][cohort_key]["variants"][var_key]["monotonic_3to4l"]
            bx, tz = mono["binary_exact"], mono["three_zone"]
            c_cell = cohort_label if idx == 0 else ""
            rows.append(
                f"| {c_cell} | {var_label} | {bx['auroc']['mean']:.3f} | "
                f"{tz['acs_non_missed_pct']['mean']:.1f}% | {tz['overall_t_q_pct']['mean']:.1f}% | "
                f"{tz['ctrl_fa_pct']['mean']:.2f}% | {bx['sens_at_95_9_spec_pct']['mean']:.1f}% | "
                f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}% |"
            )
    return rows


def _sweep_auroc(cv: dict[str, Any], task_prefix: str) -> float:
    for entry in cv["binary_multi_specificity_sweep"]:
        if entry["task"].startswith(task_prefix):
            return float(entry["regime_a_adaptive"]["auroc"])
    raise ValueError(f"Sweep task not found: {task_prefix!r}")


def _render_cohorts_archive_rows(cv: dict[str, Any]) -> list[str]:
    specs = (
        ("ptbxl_f10", "PTB-XL Fold 10 (Germany)"),
        ("mimic_f9", "MIMIC-IV Fold 9 (Boston, 20k sample)"),
        ("georgia_10k", "Georgia G12EC (Atlanta, ST-Elevation)"),
        ("georgia_10k_terr_isch", "Georgia G12EC (Territorial Ischemia)"),
        ("chapman_45k", "Chapman\u2013Shaoxing (China)"),
    )
    rows: list[str] = []
    for key, label in specs:
        cd = cv["cohorts"][key]
        ra, a4 = cd["regime_a_adaptive"], cd["always_4l"]
        rows.append(
            f"| {label} | {ra['n_total']:,} | {a4['acute_h0_auroc']:.3f} / {a4['acute_h1_auroc']:.3f} | "
            f"{ra['acute_cov_pct']:.1f}% | {ra['rule_in_sens_pct']:.1f}% | {ra['rule_in_spec_pct']:.1f}% |"
        )
    return rows


def _render_cohorts_footnote(cv: dict[str, Any]) -> str:
    m_h1 = _sweep_auroc(cv, "MIMIC F9: Active Non-STE Isch (H1) vs All Ctrls")
    m_h0 = _sweep_auroc(cv, "MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls")
    m_h0_pn = _sweep_auroc(cv, "MIMIC F9: Acute MI / STEMI (H0) vs Pure Normal")
    p_pn = _sweep_auroc(cv, "PTB-XL F10: Any Acute Isch (MI/ISC*) vs Pure Normal")
    p_all = _sweep_auroc(cv, "PTB-XL F10: Any Acute Isch (MI/ISC*) vs All Ctrls")
    g_h1 = _sweep_auroc(cv, "Georgia 10k: Terr Non-STE Isch (H1) vs Pure NSR")
    g_h0 = _sweep_auroc(cv, "Georgia 10k: Primary STE (non-BER, H0) vs Pure NSR")
    return (
        "*Separate non-combined endpoints in `artifacts/asyncwatchnet_v4_3_clinical_validation.json` "
        "(`binary_multi_specificity_sweep`, monotonic `3\u21924`-lead AUROC): "
        f"**MIMIC F9** Active Non-STE Ischemia (`H1`, `n=964`) vs. All Controls = `{m_h1:.3f}` "
        f"(Acute MI/STEMI `H0`, `n=1,380` = `{m_h0:.3f}`, vs. Pure Normal = `{m_h0_pn:.3f}`); "
        f"**PTB-XL F10** Any Acute Ischemia (`MI/ISC*`, `n=247`) vs. Pure Normal = `{p_pn:.3f}` "
        f"(vs. All Controls = `{p_all:.3f}`); "
        f"**Georgia 10k** Territorial Non-STE Ischemia (`H1`, `n=1,568`) vs. Pure NSR = `{g_h1:.3f}` "
        f"(Primary STE `H0`, `n=98` = `{g_h0:.3f}`).*"
    )


def _render_cohorts_stress_rows(cv: dict[str, Any], rw: dict[str, Any]) -> list[str]:
    mimic = cv["cohorts"]["mimic_f9"]
    georgia = cv["cohorts"]["georgia_10k"]
    bode = cv["causal_smartwatch_bode_ptbxl_f10"]
    b_aw = bode["applewatch_serie9"]["results"]
    b_gw = bode["samsunggalaxy6"]["results"]
    b_fb = bode["fitbitsense2"]["results"]
    b_wi = bode["withingsscanwatch"]["results"]
    b_aucs = [
        b_aw["always_4l"]["acute_h0_auroc"],
        b_gw["always_4l"]["acute_h0_auroc"],
        b_fb["always_4l"]["acute_h0_auroc"],
        b_wi["always_4l"]["acute_h0_auroc"],
    ]
    b_covs = [
        b_aw["regime_a_adaptive"]["acute_cov_pct"],
        b_gw["regime_a_adaptive"]["acute_cov_pct"],
        b_fb["regime_a_adaptive"]["acute_cov_pct"],
        b_wi["regime_a_adaptive"]["acute_cov_pct"],
    ]

    noise = cv["motion_noise_ladder_ptbxl_f10"]
    sj = rw["sjlife_live_apple_watch_s7_n243"]
    we = rw["wecgdb_real_ami_wearable"]["real_async_wearable_wi_wiii_wcr3_wcr5_n64"]
    pg_fw = int(we.get("polarity_guard_false_warnings", 0))

    return [
        (
            "| Heart-Attack Mimic Safety | "
            f"Acute pericarditis non-alert error {mimic['regime_a_adaptive']['pericarditis_safe_clearance_pct']:.2f}% on MIMIC F9 "
            f"({mimic['regime_a_escalated_4l_arm']['pericarditis_safe_clearance_pct']:.1f}% on escalated 4-contact arm; "
            f"{mimic['always_4l']['pericarditis_safe_clearance_pct']:.2f}% fixed 4-lead); "
            f"benign early repolarization false urgent alerts {georgia['regime_a_adaptive']['ber_fa_pct']:.2f}% (Georgia) "
            f"to {mimic['regime_a_adaptive']['ber_fa_pct']:.2f}% (MIMIC F9) |"
        ),
        (
            "| 4 Commercial Smartwatch Filters | "
            f"{min(b_covs):.1f}% to {max(b_covs):.1f}% flagged for follow-up across "
            f"Apple Watch S9 (`{b_aucs[0]:.3f}`), Galaxy Watch 6 (`{b_aucs[1]:.3f}`), "
            f"Fitbit Sense 2 (`{b_aucs[2]:.3f}`), and Withings ScanWatch (`{b_aucs[3]:.3f}`; "
            f"4L `H0` AUROC {min(b_aucs):.3f} to {max(b_aucs):.3f}) |"
        ),
        (
            "| PTB-XL F10 Motion-Noise Ladder | "
            f"4L `H0` AUROC `{noise['clean']['always_4l']['acute_h0_auroc']:.3f}` "
            f"(clean, {noise['clean']['regime_a_adaptive']['acute_cov_pct']:.1f}% flagged), "
            f"`{noise['snr_12db']['always_4l']['acute_h0_auroc']:.3f}` "
            f"(+12 dB, {noise['snr_12db']['regime_a_adaptive']['acute_cov_pct']:.1f}%), "
            f"`{noise['snr_6db']['always_4l']['acute_h0_auroc']:.3f}` "
            f"(+6 dB, {noise['snr_6db']['regime_a_adaptive']['acute_cov_pct']:.1f}%), "
            f"`{noise['snr_0db']['always_4l']['acute_h0_auroc']:.3f}` "
            f"(0 dB, {noise['snr_0db']['regime_a_adaptive']['acute_cov_pct']:.1f}%), and "
            f"`{noise['burst_0dB_3s']['always_4l']['acute_h0_auroc']:.3f}` "
            f"(0 dB 3 s burst, {noise['burst_0dB_3s']['regime_a_adaptive']['acute_cov_pct']:.1f}%) |"
        ),
        (
            "| Live Human Wearables | "
            f"SJLIFE live Apple Watch S7 (`n={sj['apple_alert_count'][1]}` pairs): "
            f"`{sj['apple_alert_pct']:.1f}%` urgent false alerts "
            f"(`{sj['apple_alert_count'][0]}/{sj['apple_alert_count'][1]}`, "
            f"`{sj['zone_concordance_pct']:.1f}%` zone concordance); "
            f"wECGdb real async wearable (`n=64`): post-catheterization STEMI AUROC **`{we['stemi_uni_auroc']:.3f}`** "
            f"(`{we['stemi_cov_pct']:.1f}%` flagged, `{we['ctrl_tplus_spec_pct']:.1f}%` all-control spec., "
            f"`{we['hlth_tplus_spec_pct']:.1f}%` healthy spec., `{pg_fw}` Lead-I/chest polarity false warnings) |"
        ),
    ]


def update_published_docs(root: Path, vt: dict[str, Any], cv: dict[str, Any], rw: dict[str, Any], *, dry_run: bool) -> None:
    """Update README.md, docs/overview.md, and docs/cohorts.md tables from promoted JSON artifacts."""
    readme_p = root / "README.md"
    readme_new = _replace_markdown_table(
        readme_p.read_text(encoding="utf-8"),
        "| Held-Out Cohort | Variant |",
        _render_readme_virtual_trial_rows(vt),
    )

    overview_p = root / "docs" / "overview.md"
    overview_new = _replace_markdown_table(
        overview_p.read_text(encoding="utf-8"),
        "| Held-Out Cohort (N / Draw) | Waveform Variant |",
        _render_overview_virtual_trial_rows(vt),
    )

    cohorts_p = root / "docs" / "cohorts.md"
    cohorts_text = cohorts_p.read_text(encoding="utf-8")
    cohorts_text = _replace_markdown_table(
        cohorts_text,
        "| Cohort | Evaluated ECGs |",
        _render_cohorts_archive_rows(cv),
    )
    cohorts_lines = cohorts_text.splitlines()
    fn_idx = next((i for i, ln in enumerate(cohorts_lines) if "Separate non-combined endpoints" in ln), None)
    if fn_idx is None:
        raise ValueError("Could not find 'Separate non-combined endpoints' footnote in docs/cohorts.md")
    cohorts_lines[fn_idx] = _render_cohorts_footnote(cv)
    cohorts_text = "\n".join(cohorts_lines) + ("\n" if cohorts_text.endswith("\n") else "")
    cohorts_new = _replace_markdown_table(
        cohorts_text,
        "| Stress / Real-Wearable Check | Result |",
        _render_cohorts_stress_rows(cv, rw),
    )

    if dry_run:
        print("[dry-run] Would update README.md, docs/overview.md, and docs/cohorts.md")
        return
    readme_p.write_text(readme_new, encoding="utf-8")
    overview_p.write_text(overview_new, encoding="utf-8")
    cohorts_p.write_text(cohorts_new, encoding="utf-8")
    print("[OK] Updated README.md, docs/overview.md, and docs/cohorts.md")


def regenerate_sha256sums(root: Path, *, dry_run: bool) -> None:
    """Regenerate SHA256SUMS.txt for the 2 canonical weights + all top-level artifacts/*.json."""
    rel_paths = [
        CANONICAL_WEIGHTS_DIR / GUARD_FILENAME,
        CANONICAL_WEIGHTS_DIR / MODEL_FILENAME,
        *sorted((root / CANONICAL_ARTIFACTS_DIR).glob("*.json")),
    ]
    lines: list[str] = []
    for p in rel_paths:
        abs_p = p if p.is_absolute() else (root / p)
        rel_s = abs_p.relative_to(root).as_posix()
        lines.append(f"{_sha256(abs_p)}  {rel_s}")
    content = "\n".join(lines) + "\n"
    if dry_run:
        print(f"[dry-run] Would write {len(lines)} entries to SHA256SUMS.txt")
        return
    (root / "SHA256SUMS.txt").write_text(content, encoding="utf-8")
    print(f"[OK] Regenerated SHA256SUMS.txt ({len(lines)} entries)")


def _run_missing_evals(
    root: Path,
    weights_dir: Path,
    out_dir: Path,
    model_sha: str,
    guard_sha: str | None,
    *,
    provider: str,
    gpu: str | None,
    run_missing: bool,
    dry_run: bool,
) -> None:
    missing: list[tuple[str, str | None, bool]] = []
    for fname, make_target, uses_provider in MODEL_DEPENDENT_ARTIFACTS:
        if not _artifact_matches_sha(out_dir / fname, model_sha, guard_sha):
            missing.append((fname, make_target, uses_provider))

    if not missing:
        print(f"[OK] All {len(MODEL_DEPENDENT_ARTIFACTS)} model-dependent artifacts already present & SHA-verified in {out_dir}")
        return

    for fname, make_target, uses_provider in missing:
        if make_target is None:
            raise FileNotFoundError(
                f"Required training report '{out_dir / fname}' is missing or has mismatched SHA for {weights_dir / MODEL_FILENAME}."
            )
        if not run_missing:
            raise FileNotFoundError(
                f"Missing or stale artifact '{out_dir / fname}' (re-run without --no-run-missing or run `make {make_target}`)."
            )
        cmd = ["make", make_target, f"WEIGHTS_DIR={weights_dir}", f"OUT_DIR={out_dir}"]
        if uses_provider:
            cmd.append(f"PROVIDER={provider}")
            if gpu:
                cmd.append(f"GPU={gpu}")
        print(f"[run] {' '.join(cmd)}", flush=True)
        if not dry_run:
            subprocess.run(cmd, cwd=str(root), check=True)  # noqa: S603
            if not _artifact_matches_sha(out_dir / fname, model_sha, guard_sha):
                raise RuntimeError(
                    f"Artifact '{out_dir / fname}' still does not match candidate SHA {model_sha[:12]} after `make {make_target}`."
                )


def promote_release(
    root: Path,
    *,
    weights_dir: Path,
    out_dir: Path,
    archive_label: str,
    provider: str = "modal",
    gpu: str | None = None,
    run_missing: bool = True,
    force_archive: bool = False,
    dry_run: bool = False,
    verify: bool = True,
) -> int:
    cand_model = weights_dir / MODEL_FILENAME
    if not cand_model.is_file():
        raise FileNotFoundError(f"Candidate clinical checkpoint not found: {cand_model}")
    cand_guard = weights_dir / GUARD_FILENAME
    model_sha = _sha256(cand_model)
    guard_sha = _sha256(cand_guard) if cand_guard.is_file() else None

    print(f"[promote] Candidate model: {cand_model} (sha256={model_sha[:12]}...)")
    if guard_sha:
        print(f"[promote] Candidate guard: {cand_guard} (sha256={guard_sha[:12]}...)")

    # 1. Run any missing/stale evaluation targets
    _run_missing_evals(
        root,
        weights_dir,
        out_dir,
        model_sha,
        guard_sha,
        provider=provider,
        gpu=gpu,
        run_missing=run_missing,
        dry_run=dry_run,
    )

    # 2. Archive previous model-dependent JSONs into artifacts/archive/<archive_label>/
    archive_dir = root / CANONICAL_ARTIFACTS_DIR / "archive" / archive_label
    if archive_dir.exists() and not force_archive:
        raise FileExistsError(
            f"Archive directory already exists: {archive_dir} (pass --force-archive or choose a new --archive-label)."
        )
    if dry_run:
        print(f"[dry-run] Would archive {len(MODEL_DEPENDENT_ARTIFACTS)} JSONs -> {archive_dir}")
    else:
        archive_dir.mkdir(parents=True, exist_ok=True)
        for fname, _, _ in MODEL_DEPENDENT_ARTIFACTS:
            src_old = root / CANONICAL_ARTIFACTS_DIR / fname
            if src_old.is_file():
                shutil.copy2(src_old, archive_dir / fname)
        print(f"[OK] Archived previous JSON artifacts -> {archive_dir.relative_to(root)}")

    # 3. Promote candidate weights & JSONs into canonical paths
    if dry_run:
        print(f"[dry-run] Would promote weights -> {CANONICAL_WEIGHTS_DIR} and JSONs -> {CANONICAL_ARTIFACTS_DIR}")
    else:
        dst_w = root / CANONICAL_WEIGHTS_DIR
        dst_w.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_model, dst_w / MODEL_FILENAME)
        if cand_guard.is_file():
            shutil.copy2(cand_guard, dst_w / GUARD_FILENAME)
        dst_a = root / CANONICAL_ARTIFACTS_DIR
        dst_a.mkdir(parents=True, exist_ok=True)
        for fname, _, _ in MODEL_DEPENDENT_ARTIFACTS:
            shutil.copy2(out_dir / fname, dst_a / fname)
        print(f"[OK] Promoted weights -> {CANONICAL_WEIGHTS_DIR}/ and {len(MODEL_DEPENDENT_ARTIFACTS)} JSONs -> {CANONICAL_ARTIFACTS_DIR}/")

    # 4. Auto-update published Markdown docs from the promoted JSONs
    if not dry_run:
        vt = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_v4_3_salinas_virtual_trial.json").read_text(encoding="utf-8"))
        cv = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_v4_3_clinical_validation.json").read_text(encoding="utf-8"))
        rw = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_v4_3_real_wearable_and_polarity_guard_audit.json").read_text(encoding="utf-8"))
        update_published_docs(root, vt, cv, rw, dry_run=False)
    else:
        print("[dry-run] Would update README.md, docs/overview.md, and docs/cohorts.md from promoted JSONs")

    # 5. Regenerate SHA256SUMS.txt
    regenerate_sha256sums(root, dry_run=dry_run)

    # 6. Run release verification (SHA-256, SBOM, verify_docs, pytest)
    if verify and not dry_run:
        print("[verify] Running scripts/verify_release.py ...", flush=True)
        rc = subprocess.call([sys.executable, str(root / "scripts" / "verify_release.py")], cwd=str(root))  # noqa: S603
        if rc != 0:
            return rc
    print("\n[DONE] Promotion complete (no git commit or push performed). Review `git status` and `git diff` before committing.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Promote candidate AsyncWatchNet weights/artifacts, archive old JSONs, and update Markdown tables."
    )
    p.add_argument("--weights-dir", required=True, help="Candidate weights directory (e.g., weights.v44).")
    p.add_argument("--out-dir", required=True, help="Candidate artifacts directory (e.g., artifacts_v44).")
    p.add_argument("--archive-label", required=True, help="Subfolder name under artifacts/archive/ for previous JSONs (e.g., v4.3).")
    p.add_argument("--provider", default="modal", choices=("modal", "local", "gcp"), help="Compute provider for missing GPU eval targets.")
    p.add_argument("--gpu", default=None, help="Optional GPU override for missing eval targets (e.g., H100, B200).")
    p.add_argument("--no-run-missing", action="store_true", help="Fail instead of running missing evaluation targets.")
    p.add_argument("--force-archive", action="store_true", help="Allow overwriting an existing artifacts/archive/<label> directory.")
    p.add_argument("--skip-verify", action="store_true", help="Skip running scripts/verify_release.py at the end.")
    p.add_argument("--dry-run", action="store_true", help="Preview all actions without modifying any files or running commands.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    wdir = Path(args.weights_dir)
    if not wdir.is_absolute():
        wdir = root / wdir
    odir = Path(args.out_dir)
    if not odir.is_absolute():
        odir = root / odir
    return promote_release(
        root,
        weights_dir=wdir,
        out_dir=odir,
        archive_label=args.archive_label,
        provider=args.provider,
        gpu=args.gpu,
        run_missing=not args.no_run_missing,
        force_archive=bool(args.force_archive),
        dry_run=bool(args.dry_run),
        verify=not args.skip_verify,
    )


if __name__ == "__main__":
    raise SystemExit(main())
