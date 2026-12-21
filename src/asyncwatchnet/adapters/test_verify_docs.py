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
    readme = root / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace("| 0.979 |", "| 0.999 |", 1), encoding="utf-8")

    errors, _ = vd.verify_all(root, check_commands_doc=False)
    assert any("README.md [mimic_f9_boston / clean_hospital] AUROC" in e for e in errors)
