"""Append-only evidence ledger extractor, safety-gate evaluator, and automated release-diff engine."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .scenarios import evaluate_scenarios_for_release

DEFAULT_REPO_SLUG = "wsimmonds/smartwatch-cardiac-triage"

# Canonical benchmark suffix -> logical benchmark key
BENCHMARK_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("deveval_report.json", "deveval"),
    ("salinas_virtual_trial.json", "virtual_trial"),
    ("clinical_validation.json", "clinical_eval"),
    ("real_wearable_and_polarity_guard_audit.json", "wearables"),
    ("manuscript_supplement.json", "manuscript_supplement"),
    ("remediation_supplement.json", "remediation_supplement"),
)


class GateStatus(str, Enum):
    """Discrete clinical safety gate status."""

    PASS = "PASS"  # noqa: S105
    WARN = "WARN"
    FAIL = "FAIL"


def _parse_version_key(tag: str) -> tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", tag)]
    return tuple(nums) if nums else (0,)


def _find_benchmark_file(directory: Path, suffix: str) -> Path | None:
    """Locate either canonical `asyncwatchnet_<suffix>` or legacy `asyncwatchnet_v*_<suffix>`."""
    canonical = directory / f"asyncwatchnet_{suffix}"
    if canonical.is_file():
        return canonical
    matches = sorted(directory.glob(f"asyncwatchnet_*_{suffix}"))
    return matches[0] if matches else None


def _load_json_safe(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _infer_release_tag(
    directory: Path,
    *,
    is_current: bool,
    wearables: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return `(short_tag, raw_version_str)` without requiring pre-published URLs."""
    if manifest and isinstance(manifest.get("release_tag"), str):
        raw = str(manifest.get("model_version", manifest["release_tag"]))
        return manifest["release_tag"], raw

    raw_ver = ""
    if wearables:
        raw_ver = str(((wearables.get("checkpoints") or {}).get("model") or {}).get("version", ""))

    if not is_current:
        tag = directory.name
        if not tag.startswith("v") and re.match(r"^\d+", tag):
            tag = f"v{tag}"
        return tag, raw_ver or tag

    m = re.match(r"^(\d+\.\d+)", raw_ver)
    if m:
        return f"v{m.group(1)}", raw_ver
    return "current", raw_ver or "current"


def _extract_virtual_trial(vt: dict[str, Any] | None) -> dict[str, Any] | None:
    if not vt or not isinstance(vt.get("cohorts"), dict):
        return None
    out: dict[str, Any] = {}
    for cohort_key, c_obj in vt["cohorts"].items():
        variants = c_obj.get("variants") if isinstance(c_obj, dict) else None
        if not isinstance(variants, dict):
            continue
        out[cohort_key] = {}
        for var_key, arms in variants.items():
            if not isinstance(arms, dict):
                continue
            out[cohort_key][var_key] = {}
            for arm_key in ("always_3l", "monotonic_3to4l", "fixed_4l"):
                arm = arms.get(arm_key)
                if not isinstance(arm, dict):
                    continue
                bx = arm.get("binary_exact") or {}
                tz = arm.get("three_zone") or {}
                out[cohort_key][var_key][arm_key] = {
                    "auroc": _mean_of(bx.get("auroc")),
                    "auroc_ci95": _ci_of(bx.get("auroc")),
                    "sens_95_9": _mean_of(bx.get("sens_at_95_9_spec_pct")),
                    "sens_94_1": _mean_of(bx.get("sens_at_94_1_spec_pct")),
                    "cov": _mean_of(tz.get("acs_non_missed_pct")),
                    "tq": _mean_of(tz.get("overall_t_q_pct")),
                    "fa": _mean_of(tz.get("ctrl_fa_pct")),
                    "ctrl_t_minus": _mean_of(tz.get("ctrl_t_minus_pct")),
                }
    return out


def _mean_of(node: Any) -> float | None:
    if isinstance(node, dict) and node.get("mean") is not None:
        return round(float(node["mean"]), 4)
    if isinstance(node, (int, float)):
        return round(float(node), 4)
    return None


def _ci_of(node: Any) -> list[float] | None:
    if isinstance(node, dict) and isinstance(node.get("ci95"), list) and len(node["ci95"]) == 2:
        return [round(float(node["ci95"][0]), 4), round(float(node["ci95"][1]), 4)]
    return None


_SWEEP_TASK_TO_COHORT: dict[str, str] = {
    "PTB-XL F10: Acute MI (H0) vs All Ctrls": "ptbxl_f10",
    "MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls": "mimic_f9",
}


def _extract_operating_points(
    c_key: str,
    ra: dict[str, Any],
    sweep_by_cohort: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Extract exact empirical Rule-In and Rule-Out operating points (zero interpolation)."""
    ri_tiers: dict[str, dict[str, float]] = {}
    for spec_key, field in (
        ("99.0", "roc_sens_at_spec_99_pct"),
        ("98.0", "roc_sens_at_spec_98_pct"),
        ("95.0", "roc_sens_at_spec_95_pct"),
        ("90.0", "roc_sens_at_spec_90_pct"),
    ):
        val = ra.get(field)
        if val is not None:
            ri_tiers[spec_key] = {"spec_pct": float(spec_key), "sens_pct": round(float(val), 2)}

    sweep_tiers = sweep_by_cohort.get(c_key) or {}
    for tier_lbl, t_obj in sweep_tiers.items():
        if not isinstance(t_obj, dict) or t_obj.get("sens_pct") is None:
            continue
        clean_key = str(tier_lbl).rstrip("%")
        actual_spec = t_obj.get("actual_spec_pct")
        ri_tiers[clean_key] = {
            "spec_pct": round(float(actual_spec if actual_spec is not None else clean_key), 2),
            "sens_pct": round(float(t_obj["sens_pct"]), 2),
        }

    ro_tiers: dict[str, dict[str, float]] = {}
    if ra.get("roc_spec_at_sens_95_pct") is not None:
        ro_tiers["sens_95"] = {"sens_pct": 95.0, "spec_pct": round(float(ra["roc_spec_at_sens_95_pct"]), 2)}
    if ra.get("roc_spec_at_sens_90_pct") is not None:
        ro_tiers["sens_90"] = {"sens_pct": 90.0, "spec_pct": round(float(ra["roc_spec_at_sens_90_pct"]), 2)}
    if ra.get("roc_youden_sens_pct") is not None and ra.get("roc_youden_spec_pct") is not None:
        ro_tiers["youden"] = {
            "sens_pct": round(float(ra["roc_youden_sens_pct"]), 2),
            "spec_pct": round(float(ra["roc_youden_spec_pct"]), 2),
        }

    # Build sorted, monotonic empirical ROC anchor polygon [[fpr_pct, tpr_pct], ...]
    raw_pts: list[tuple[float, float]] = [(0.0, 0.0), (100.0, 100.0)]
    for t in ri_tiers.values():
        raw_pts.append((round(100.0 - t["spec_pct"], 2), round(t["sens_pct"], 2)))
    for t in ro_tiers.values():
        raw_pts.append((round(100.0 - t["spec_pct"], 2), round(t["sens_pct"], 2)))
    if ra.get("rule_in_spec_pct") is not None and ra.get("rule_in_sens_pct") is not None:
        raw_pts.append((round(100.0 - float(ra["rule_in_spec_pct"]), 2), round(float(ra["rule_in_sens_pct"]), 2)))
    if ra.get("rule_out_spec_pct") is not None and ra.get("acute_cov_pct") is not None:
        raw_pts.append((round(100.0 - float(ra["rule_out_spec_pct"]), 2), round(float(ra["acute_cov_pct"]), 2)))

    raw_pts.sort(key=lambda pt: (pt[0], pt[1]))
    roc_anchors: list[list[float]] = []
    max_tpr = 0.0
    for fpr, tpr in raw_pts:
        fpr_c = max(0.0, min(100.0, fpr))
        tpr_c = max(max_tpr, min(100.0, tpr))
        if roc_anchors and abs(fpr_c - roc_anchors[-1][0]) < 0.02:
            roc_anchors[-1][1] = max(roc_anchors[-1][1], tpr_c)
        else:
            roc_anchors.append([round(fpr_c, 2), round(tpr_c, 2)])
        max_tpr = max(max_tpr, tpr_c)

    return {"rule_in_tiers": ri_tiers, "rule_out_tiers": ro_tiers, "roc_anchors": roc_anchors}


def _extract_clinical_eval(cv: dict[str, Any] | None) -> dict[str, Any] | None:
    if not cv or not isinstance(cv.get("cohorts"), dict):
        return None
    sweep_by_cohort: dict[str, dict[str, Any]] = {}
    raw_sweep = cv.get("binary_multi_specificity_sweep")
    if isinstance(raw_sweep, list):
        for item in raw_sweep:
            if not isinstance(item, dict):
                continue
            ck = _SWEEP_TASK_TO_COHORT.get(str(item.get("task", "")))
            if ck:
                ra_sweep = item.get("regime_a_adaptive") or {}
                tiers = ra_sweep.get("tiers")
                if isinstance(tiers, dict):
                    sweep_by_cohort[ck] = tiers

    cohorts: dict[str, Any] = {}
    for c_key, c_obj in cv["cohorts"].items():
        if not isinstance(c_obj, dict):
            continue
        ak = "acute_h1_auroc" if c_key == "georgia_10k_terr_isch" else "acute_h0_auroc"
        a3 = c_obj.get("always_3l") or {}
        a4 = c_obj.get("always_4l") or {}
        ra = c_obj.get("regime_a_adaptive") or {}
        cohorts[c_key] = {
            "auroc_3l": a3.get(ak),
            "auroc_adaptive": ra.get(ak),
            "auroc_4l": a4.get(ak),
            "avg_scans": ra.get("avg_scans"),
            "esc_pct": c_obj.get("escalation_rate_pct"),
            "cov_pct": ra.get("acute_cov_pct"),
            "clear_t_minus_pct": ra.get("rule_out_spec_pct"),
            "norm_t_minus_pct": ra.get("pure_normal_safe_pct"),
            "norm_fa_pct": ra.get("pure_normal_fa_pct"),
            "ri_sens_pct": ra.get("rule_in_sens_pct"),
            "ri_spec_pct": ra.get("rule_in_spec_pct"),
            "ber_auroc": ra.get("ste_vs_ber_auroc"),
            "ber_fa_pct": ra.get("ber_fa_pct"),
            "scar_diag_auroc": ra.get("acute_vs_scar_diag_auroc"),
            "peric_safe_pct": ra.get("pericarditis_safe_clearance_pct"),
            "peric_urgent_pct": ra.get("pericarditis_urgent_flag_pct"),
            "operating_points": _extract_operating_points(c_key, ra, sweep_by_cohort),
        }

    bode: dict[str, Any] = {}
    raw_bode = cv.get("causal_smartwatch_bode_ptbxl_f10") or {}
    if isinstance(raw_bode, dict):
        for k, v in raw_bode.items():
            if not isinstance(v, dict):
                continue
            inner = v.get("results", v)
            label = str(v.get("display_name", "0.5 Hz Causal IIR" if k == "causal_05hz_butterworth_iir" else k))
            a4_node = (inner.get("always_4l") or {}) if isinstance(inner, dict) else {}
            ra_node = (inner.get("regime_a_adaptive") or {}) if isinstance(inner, dict) else {}
            bode[k] = {
                "label": label,
                "auroc_4l": a4_node.get("acute_h0_auroc"),
                "auroc_adaptive": ra_node.get("acute_h0_auroc"),
                "cov_4l_pct": a4_node.get("acute_cov_pct"),
            }

    ladder: dict[str, Any] = {}
    raw_ladder = cv.get("motion_noise_ladder_ptbxl_f10") or {}
    if isinstance(raw_ladder, dict):
        for k, v in raw_ladder.items():
            if not isinstance(v, dict):
                continue
            a4_node = v.get("always_4l") or {}
            ra_node = v.get("regime_a_adaptive") or {}
            ladder[k] = {
                "auroc_4l": a4_node.get("acute_h0_auroc"),
                "auroc_adaptive": ra_node.get("acute_h0_auroc"),
                "cov_pct": ra_node.get("acute_cov_pct"),
                "ri_sens_pct": ra_node.get("rule_in_sens_pct"),
            }

    return {
        "cohorts": cohorts,
        "watch_bode": bode,
        "motion_ladder": ladder,
        "slab_energy": cv.get("slab_energy_audit") or {},
    }


def _extract_wearables(rw: dict[str, Any] | None, dev: dict[str, Any] | None) -> dict[str, Any] | None:
    if not rw and not dev:
        return None
    out: dict[str, Any] = {}
    if rw:
        sj = rw.get("sjlife_live_apple_watch_s7_n243") or {}
        if sj:
            out["sjlife_concordance_pct"] = sj.get("zone_concordance_pct")
            out["sjlife_apple_safe_pct"] = sj.get("apple_safe_pct")
            out["sjlife_apple_alert_pct"] = sj.get("apple_alert_pct")
        pg_rw = rw.get("polarity_guard_audit") or {}
        if pg_rw:
            out["pg_real_fp_pct"] = pg_rw.get("sjlife_apple_false_warn_pct")
    if dev:
        pg = (dev.get("polarity_guard") or {}).get("deveval_metrics") or {}
        if pg:
            out["pg_lead_i_auroc"] = pg.get("lead_i_inversion_auroc")
            out["pg_chest_swap_sens_pct"] = pg.get("chest_hand_swap_sens_pct")
            out["pg_stemi_false_warn_pct"] = pg.get("acute_stemi_false_warn_pct")
    return out or None


def _extract_release_record(
    directory: Path,
    *,
    is_current: bool,
    repo_slug: str,
) -> dict[str, Any] | None:
    manifest = _load_json_safe(directory / "manifest.json")
    loaded: dict[str, dict[str, Any] | None] = {}
    file_mtimes: list[float] = []
    for suffix, key in BENCHMARK_SUFFIXES:
        fpath = _find_benchmark_file(directory, suffix)
        loaded[key] = _load_json_safe(fpath)
        if fpath is not None and fpath.is_file():
            file_mtimes.append(fpath.stat().st_mtime)

    present = [k for k, v in loaded.items() if v is not None]
    if not present:
        return None

    tag, raw_ver = _infer_release_tag(
        directory, is_current=is_current, wearables=loaded["wearables"], manifest=manifest
    )
    cv = loaded["clinical_eval"]
    dev = loaded["deveval"]
    rw = loaded["wearables"]
    vt = loaded["virtual_trial"]

    ckpt_sha = (
        (manifest or {}).get("model_sha256")
        or (cv or {}).get("checkpoint_sha256")
        or (dev or {}).get("checkpoint_sha256")
        or (vt or {}).get("checkpoint_sha256")
        or ""
    )
    guard_sha = (
        (manifest or {}).get("guard_sha256")
        or ((dev or {}).get("polarity_guard") or {}).get("checkpoint_sha256")
        or (((rw or {}).get("checkpoints") or {}).get("polarity_guard") or {}).get("sha256_prefix")
        or ""
    )

    date_str = str((manifest or {}).get("date") or "")
    if not date_str and file_mtimes:
        date_str = datetime.fromtimestamp(max(file_mtimes), tz=timezone.utc).strftime("%Y-%m-%d")

    release_url = f"https://github.com/{repo_slug}/releases/tag/{tag}"
    record: dict[str, Any] = {
        "release_tag": tag,
        "model_version": raw_ver,
        "date": date_str,
        "git_commit": str((manifest or {}).get("git_commit") or ""),
        "summary": str((manifest or {}).get("summary") or ""),
        "is_current": is_current,
        "legacy_partial": len(present) < 4,
        "benchmarks_present": present,
        "checkpoint_sha256": str(ckpt_sha),
        "guard_sha256": str(guard_sha),
        "release_url": release_url,
        "virtual_trial": _extract_virtual_trial(vt),
        "clinical_eval": _extract_clinical_eval(cv),
        "wearables": _extract_wearables(rw, dev),
    }
    record["safety_gates"] = evaluate_safety_gates(record)
    record["scenarios"] = evaluate_scenarios_for_release(record)
    return record


def evaluate_safety_gates(record: dict[str, Any]) -> dict[str, Any]:
    """Evaluate hard clinical safety invariants on a normalized release record."""
    checks: list[dict[str, Any]] = []

    def _add(gate_id: str, label: str, value: float | None, op: str, threshold: float, unit: str = "%") -> None:
        if value is None:
            checks.append({"id": gate_id, "label": label, "value": None, "threshold": f"{op} {threshold}{unit}", "status": GateStatus.WARN.value})
            return
        ok = (value >= threshold) if op == ">=" else (value <= threshold)
        checks.append(
            {
                "id": gate_id,
                "label": label,
                "value": round(float(value), 2),
                "threshold": f"{op} {threshold}{unit}",
                "status": GateStatus.PASS.value if ok else GateStatus.FAIL.value,
            }
        )

    ce = (record.get("clinical_eval") or {}).get("cohorts") or {}
    ptb = ce.get("ptbxl_f10") or {}
    mim = ce.get("mimic_f9") or {}
    wr = record.get("wearables") or {}

    _add("ptbxl_cov", "PTB-XL F10 Regime-A Coverage", ptb.get("cov_pct"), ">=", 95.0)
    _add("mimic_cov", "MIMIC F9 Regime-A Coverage", mim.get("cov_pct"), ">=", 94.5)
    _add("peric_safe", "MIMIC F9 Pericarditis Safe T-", mim.get("peric_safe_pct"), "<=", 2.5)
    _add("ptbxl_norm_fa", "PTB-XL F10 Pure Normal T+ FA", ptb.get("norm_fa_pct"), "<=", 0.5)
    _add("mimic_norm_fa", "MIMIC F9 Pure Normal T+ FA", mim.get("norm_fa_pct"), "<=", 0.5)
    _add("pg_stemi_fw", "PolarityGuard Acute STEMI False-Warn", wr.get("pg_stemi_false_warn_pct"), "<=", 2.0)

    statuses = {c["status"] for c in checks}
    if GateStatus.FAIL.value in statuses:
        overall = GateStatus.FAIL.value
    elif GateStatus.WARN.value in statuses:
        overall = GateStatus.WARN.value
    else:
        overall = GateStatus.PASS.value
    return {"overall": overall, "checks": checks}


def compute_release_diff(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, Any]:
    """Compute structured wins, watch items, and key metric deltas between two releases."""
    items: list[dict[str, Any]] = []

    def _record_delta(
        label: str,
        category: str,
        v_prev: float | None,
        v_curr: float | None,
        *,
        higher_is_better: bool = True,
        unit: str = "",
        material_thr: float = 0.003,
        scale: float = 1.0,
    ) -> None:
        if v_prev is None or v_curr is None:
            return
        delta = float(v_curr) - float(v_prev)
        if abs(delta) < material_thr:
            return
        good = (delta > 0) if higher_is_better else (delta < 0)
        items.append(
            {
                "label": label,
                "category": category,
                "prev": round(float(v_prev), 4),
                "curr": round(float(v_curr), 4),
                "delta": round(delta, 4),
                "unit": unit,
                "direction": "win" if good else "watch",
                "score": abs(delta) * scale,
            }
        )

    # 1. Sealed-vault clinical eval (Adaptive + 4L + Clear T- + BER + Bode)
    c_prev = (prev.get("clinical_eval") or {}).get("cohorts") or {}
    c_curr = (curr.get("clinical_eval") or {}).get("cohorts") or {}
    cohort_names = {
        "ptbxl_f10": "PTB-XL F10",
        "georgia_10k": "Georgia 10k STE",
        "georgia_10k_terr_isch": "Georgia 10k Terr-Isch",
        "mimic_f9": "MIMIC F9",
        "chapman_45k": "Chapman 45k",
    }
    for ck, cname in cohort_names.items():
        p_c, n_c = c_prev.get(ck) or {}, c_curr.get(ck) or {}
        _record_delta(f"{cname} Adaptive (3→4L) AUROC", "Sealed Eval", p_c.get("auroc_adaptive"), n_c.get("auroc_adaptive"), material_thr=0.0025, scale=100.0)
        _record_delta(f"{cname} 4L AUROC", "Sealed Eval", p_c.get("auroc_4l"), n_c.get("auroc_4l"), material_thr=0.0025, scale=100.0)
        _record_delta(f"{cname} Pure-Normal Clear T-", "Triage", p_c.get("norm_t_minus_pct"), n_c.get("norm_t_minus_pct"), unit=" pp", material_thr=1.5, scale=0.35)
        _record_delta(f"{cname} BER Stage-2 AUROC", "Mimic Safety", p_c.get("ber_auroc"), n_c.get("ber_auroc"), material_thr=0.01, scale=60.0)

    b_prev = (prev.get("clinical_eval") or {}).get("watch_bode") or {}
    b_curr = (curr.get("clinical_eval") or {}).get("watch_bode") or {}
    for bk, b_obj in b_curr.items():
        bp = b_prev.get(bk) or {}
        _record_delta(f"{b_obj.get('label', bk)} Bode 4L AUROC", "Smartwatch Bode", bp.get("auroc_4l"), b_obj.get("auroc_4l"), material_thr=0.004, scale=90.0)

    # 2. Virtual trial monotonic 3->4L highlights
    vt_prev = prev.get("virtual_trial") or {}
    vt_curr = curr.get("virtual_trial") or {}
    for ck, v_map in vt_curr.items():
        for vk in ("clean_hospital", "apple_watch_s9_12db", "apple_watch_s9_6db"):
            pm = ((vt_prev.get(ck) or {}).get(vk) or {}).get("monotonic_3to4l") or {}
            nm = (v_map.get(vk) or {}).get("monotonic_3to4l") or {}
            _record_delta(
                f"Virtual Trial {ck} [{vk}] Sens@95.9%",
                "Virtual Trial",
                pm.get("sens_95_9"),
                nm.get("sens_95_9"),
                unit=" pp",
                material_thr=1.2,
                scale=0.5,
            )

    wins = sorted([x for x in items if x["direction"] == "win"], key=lambda x: x["score"], reverse=True)[:8]
    watches = sorted([x for x in items if x["direction"] == "watch"], key=lambda x: x["score"], reverse=True)[:8]
    return {
        "from_tag": prev["release_tag"],
        "to_tag": curr["release_tag"],
        "wins": wins,
        "watch_items": watches,
    }


def build_evidence_ledger(
    root: Path,
    *,
    repo_slug: str = DEFAULT_REPO_SLUG,
) -> dict[str, Any]:
    """Scan `artifacts/archive/*/` and active `artifacts/` into a chronologically sorted ledger."""
    artifacts_dir = root / "artifacts"
    archive_dir = artifacts_dir / "archive"
    releases: list[dict[str, Any]] = []

    if archive_dir.is_dir():
        for sub in sorted(archive_dir.iterdir()):
            if sub.is_dir() and not sub.name.startswith("."):
                rec = _extract_release_record(sub, is_current=False, repo_slug=repo_slug)
                if rec is not None:
                    releases.append(rec)

    current_rec = _extract_release_record(artifacts_dir, is_current=True, repo_slug=repo_slug)
    if current_rec is not None:
        # Avoid duplicate if current release tag is already archived with identical SHA
        dup = any(
            r["release_tag"] == current_rec["release_tag"]
            and r["checkpoint_sha256"]
            and r["checkpoint_sha256"] == current_rec["checkpoint_sha256"]
            for r in releases
        )
        if not dup:
            releases.append(current_rec)

    releases.sort(key=lambda r: (_parse_version_key(r["release_tag"]), r["release_tag"]))

    diffs: dict[str, dict[str, Any]] = {}
    for idx in range(1, len(releases)):
        prev_r, curr_r = releases[idx - 1], releases[idx]
        diffs[curr_r["release_tag"]] = compute_release_diff(prev_r, curr_r)

    return {
        "schema_version": "asyncwatchnet_evidence_ledger_v1",
        "repo_slug": repo_slug,
        "releases": releases,
        "release_diffs": diffs,
    }
