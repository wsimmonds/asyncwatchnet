"""Unit tests verifying 100% programmatic table, SVG figure, and traceability-manifest generation."""

from __future__ import annotations

import json
import os

from asyncwatchnet.report import _resolve_path, _sha256_file, generate_all_report_outputs


def test_report_generation_and_full_traceability_manifest(tmp_path):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    artifacts_dir = os.path.join(repo_root, "artifacts")
    out_dir = str(tmp_path / "report")

    manifest = generate_all_report_outputs(artifacts_dir, out_dir)

    assert manifest["traced_metric_count"] >= 150
    assert os.path.exists(os.path.join(out_dir, "traceability_manifest.json"))
    assert os.path.exists(os.path.join(out_dir, manifest["consolidated_tables_markdown"]))
    html_path = os.path.join(out_dir, manifest["report_html"])
    assert os.path.exists(html_path) and os.path.getsize(html_path) > 5000
    html_txt = open(html_path).read()
    for token in (
        "Table 1.",
        "Table 6.",
        "fig1_lead_and_async_collapse.svg",
        "fig3_conformal_repeat_and_external_45k.svg",
        "fig4_roc_curves_and_fpr_parity.svg",
    ):
        assert token in html_txt

    # Verify all 6 tables (MD + CSV) and 3 SVG figures + HTML atlas exist and are non-empty
    for slug, files in manifest["generated_tables"].items():
        for fmt in ("markdown", "csv"):
            pth = os.path.join(out_dir, files[fmt])
            assert os.path.exists(pth) and os.path.getsize(pth) > 100, f"Missing/empty {slug}.{fmt}"

    for key, rel in manifest["generated_figures"].items():
        pth = os.path.join(out_dir, rel)
        assert os.path.exists(pth) and os.path.getsize(pth) > 500, f"Missing/empty figure {key}"
        if rel.endswith(".svg"):
            txt = open(pth).read()
            assert "<svg" in txt and "</svg>" in txt

    # Verify every artifact SHA-256 and every single ledger (artifact, json_path) -> value resolves identically
    loaded = {}
    for fname, recorded_sha in manifest["artifact_sha256"].items():
        ap = os.path.join(artifacts_dir, fname)
        assert _sha256_file(ap) == recorded_sha
        with open(ap) as f:
            loaded[fname] = json.load(f)

    for entry in manifest["traceability_ledger"]:
        resolved = _resolve_path(loaded[entry["artifact"]], entry["json_path"])
        assert resolved == entry["value"], f"Traceability mismatch for {entry['target']}"
