"""Contract tests for scripts/verify_docs.py (artifact SHA parity & doc-number consistency)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_verify_docs():
    spec = importlib.util.spec_from_file_location("verify_docs", REPO_ROOT / "scripts" / "verify_docs.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stage_minimal_repo(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "weights.v43").mkdir()
    shutil.copy2(REPO_ROOT / "README.md", tmp_path / "README.md")
    for doc_name in ("overview.md", "cohorts.md"):
        shutil.copy2(REPO_ROOT / "docs" / doc_name, tmp_path / "docs" / doc_name)
    for w_name in ("asyncwatchnet_v4_3_clinical.pt", "asyncwatchnet_polarity_guard.pt"):
        shutil.copy2(REPO_ROOT / "weights.v43" / w_name, tmp_path / "weights.v43" / w_name)
    for art in (REPO_ROOT / "artifacts").glob("*.json"):
        shutil.copy2(art, tmp_path / "artifacts" / art.name)
    return tmp_path


def test_verify_docs_passes_on_real_repo() -> None:
    vd = _load_verify_docs()
    errors, _notes = vd.verify_all(REPO_ROOT, check_commands_doc=False)
    assert errors == []


def test_verify_docs_flags_stale_artifact_sha(tmp_path: Path) -> None:
    vd = _load_verify_docs()
    root = _stage_minimal_repo(tmp_path)
    cv_path = root / "artifacts" / "asyncwatchnet_v4_3_clinical_validation.json"
    data = json.loads(cv_path.read_text(encoding="utf-8"))
    data["checkpoint_sha256"] = "0000000000000000deadbeef"
    cv_path.write_text(json.dumps(data), encoding="utf-8")

    errors, _ = vd.verify_all(root, check_commands_doc=False)
    assert any("checkpoint_sha256" in e for e in errors)


def test_verify_docs_flags_drifted_readme_number(tmp_path: Path) -> None:
    vd = _load_verify_docs()
    root = _stage_minimal_repo(tmp_path)
    vt = json.loads((root / "artifacts" / "asyncwatchnet_v4_3_salinas_virtual_trial.json").read_text(encoding="utf-8"))
    cur_auc = f"{vt['cohorts']['mimic_f9_boston']['variants']['clean_hospital']['monotonic_3to4l']['binary_exact']['auroc']['mean']:.3f}"
    readme = root / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace(f"| {cur_auc} |", "| 0.999 |", 1), encoding="utf-8")

    errors, _ = vd.verify_all(root, check_commands_doc=False)
    assert any("README.md [mimic_f9_boston / clean_hospital] AUROC" in e for e in errors)


def _load_promote_release():
    spec = importlib.util.spec_from_file_location("promote_release", REPO_ROOT / "scripts" / "promote_release.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_promote_release_updates_docs_archives_old_jsons_and_passes_verify_docs(tmp_path: Path) -> None:
    """Promoting candidate weights/JSONs must archive old JSONs, rewrite all doc tables cleanly, and pass verify_docs."""
    import pytest

    vd = _load_verify_docs()
    pr = _load_promote_release()
    root = _stage_minimal_repo(tmp_path)

    vt = json.loads((root / "artifacts" / "asyncwatchnet_v4_3_salinas_virtual_trial.json").read_text(encoding="utf-8"))
    cv = json.loads((root / "artifacts" / "asyncwatchnet_v4_3_clinical_validation.json").read_text(encoding="utf-8"))
    cur_vt_auc = f"{vt['cohorts']['mimic_f9_boston']['variants']['clean_hospital']['monotonic_3to4l']['binary_exact']['auroc']['mean']:.3f}"
    ptb4 = cv["cohorts"]["ptbxl_f10"]["always_4l"]
    cur_ptb_pair = f"{ptb4['acute_h0_auroc']:.3f} / {ptb4['acute_h1_auroc']:.3f}"

    # Deliberately drift README.md, docs/overview.md, and docs/cohorts.md so we prove update_published_docs repairs them
    (root / "README.md").write_text(
        (root / "README.md").read_text(encoding="utf-8").replace(f"| {cur_vt_auc} |", "| 0.111 |", 1),
        encoding="utf-8",
    )
    (root / "docs" / "overview.md").write_text(
        (root / "docs" / "overview.md").read_text(encoding="utf-8").replace(f"| {cur_vt_auc} |", "| 0.111 |", 1),
        encoding="utf-8",
    )
    (root / "docs" / "cohorts.md").write_text(
        (root / "docs" / "cohorts.md").read_text(encoding="utf-8").replace(f"| {cur_ptb_pair} |", "| 0.111 / 0.222 |", 1),
        encoding="utf-8",
    )

    cand_w = root / "weights.cand"
    cand_a = root / "artifacts_cand"
    shutil.copytree(root / "weights.v43", cand_w)
    shutil.copytree(root / "artifacts", cand_a)

    rc = pr.promote_release(
        root,
        weights_dir=cand_w,
        out_dir=cand_a,
        archive_label="v4.3",
        run_missing=False,
        verify=False,
    )
    assert rc == 0

    # Previous model-dependent JSONs were archived into artifacts/archive/v4.3/
    archive_dir = root / "artifacts" / "archive" / "v4.3"
    assert archive_dir.is_dir()
    for fname, _, _ in pr.MODEL_DEPENDENT_ARTIFACTS:
        assert (archive_dir / fname).is_file()

    # SHA256SUMS.txt regenerated with 10 entries (2 weights + 8 top-level JSONs)
    sums_lines = [ln for ln in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sums_lines) == 10

    # All drifted Markdown tables were regenerated to exact verify_docs parity
    errors, _ = vd.verify_all(root, check_commands_doc=False)
    assert errors == []

    # Re-promoting with the same archive_label must fail loudly unless --force-archive is passed
    with pytest.raises(FileExistsError):
        pr.promote_release(root, weights_dir=cand_w, out_dir=cand_a, archive_label="v4.3", run_missing=False, verify=False)

