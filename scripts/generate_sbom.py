#!/usr/bin/env python3
"""Generate a deterministic CycloneDX 1.5 JSON SBOM (`sbom.cdx.json`) from `uv.lock`."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tomllib
from datetime import datetime, timezone
from typing import Any, Dict, List


def generate_cyclonedx_sbom(repo_root: str) -> Dict[str, Any]:
    with open(os.path.join(repo_root, "pyproject.toml"), "rb") as fh:
        pkg_version = str(tomllib.load(fh)["project"]["version"])
    lock_path = os.path.join(repo_root, "uv.lock")
    with open(lock_path, "rb") as fh:
        lock_bytes = fh.read()
    lock_data = tomllib.loads(lock_bytes.decode("utf-8"))
    lock_sha = hashlib.sha256(lock_bytes).hexdigest()

    components: List[Dict[str, Any]] = []
    for pkg in sorted(lock_data.get("package", []), key=lambda p: (str(p.get("name", "")), str(p.get("version", "")))):
        name = str(pkg.get("name", ""))
        version = str(pkg.get("version", ""))
        if not name or name == "asyncwatchnet":
            continue
        hashes: List[Dict[str, str]] = []
        sdist = pkg.get("sdist")
        if isinstance(sdist, dict) and isinstance(sdist.get("hash"), str) and sdist["hash"].startswith("sha256:"):
            hashes.append({"alg": "SHA-256", "content": sdist["hash"].split(":", 1)[1]})
        else:
            for wh in pkg.get("wheels", []) or []:
                if isinstance(wh, dict) and isinstance(wh.get("hash"), str) and wh["hash"].startswith("sha256:"):
                    hashes.append({"alg": "SHA-256", "content": wh["hash"].split(":", 1)[1]})
                    break
        comp: Dict[str, Any] = {
            "type": "library",
            "bom-ref": f"pkg:pypi/{name}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:pypi/{name}@{version}",
        }
        if hashes:
            comp["hashes"] = hashes
        components.append(comp)

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "component": {
                "type": "application",
                "name": "asyncwatchnet",
                "version": pkg_version,
                "description": "Pre-clinical research software for automated acute myocardial injury triage from sequential smartwatch ECGs.",
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "hashes": [{"alg": "SHA-256", "content": lock_sha}],
            },
        },
        "components": components,
    }


def _strip_timestamp(sbom: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = copy.deepcopy(sbom)
    meta = cleaned.get("metadata")
    if isinstance(meta, dict):
        meta.pop("timestamp", None)
    return cleaned


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify sbom.cdx.json against pyproject.toml and uv.lock.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if sbom.cdx.json is stale.")
    args = parser.parse_args(argv)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sbom = generate_cyclonedx_sbom(repo_root)
    out_path = os.path.join(repo_root, "sbom.cdx.json")

    if args.check:
        if not os.path.exists(out_path):
            print(f"[FAIL] {out_path} does not exist. Run `make sbom`.", file=sys.stderr)
            return 1
        with open(out_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if _strip_timestamp(existing) != _strip_timestamp(sbom):
            print("[FAIL] sbom.cdx.json is out of date with pyproject.toml / uv.lock. Run `make sbom`.", file=sys.stderr)
            return 1
        ver = sbom["metadata"]["component"]["version"]
        print(f"[OK] Verified CycloneDX {sbom.get('specVersion')} SBOM (v{ver}, {len(sbom['components'])} pinned packages match uv.lock)")
        return 0

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(sbom, fh, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote CycloneDX 1.5 SBOM ({len(sbom['components'])} components) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
