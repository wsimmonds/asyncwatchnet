#!/usr/bin/env python3
"""Verify that all installed Python dependencies use Apache-2.0-compatible licenses.

Reads installed wheel metadata via stdlib `importlib.metadata` (zero extra dependencies,
offline-capable, identical locally, in Docker, and in GitHub Actions).
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import re
import sys
from typing import Any, Dict, List, Tuple

# Explicit SPDX / classifier tokens permitted for Apache-2.0 distribution
ALLOWED_LICENSE_TOKENS = frozenset(
    {
        "0BSD",
        "APACHE-2.0",
        "APACHE 2.0",
        "APACHE SOFTWARE LICENSE",
        "BSD",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "BSD LICENSE",
        "BSL-1.0",
        "CC0-1.0",
        "ISC",
        "LLVM-EXCEPTION",
        "MIT",
        "MIT LICENSE",
        "MPL-2.0",
        "MOZILLA PUBLIC LICENSE 2.0 (MPL 2.0)",
        "PSF-2.0",
        "PYTHON SOFTWARE FOUNDATION LICENSE",
        "ZLIB",
    }
)

# Hard-blocked copyleft / non-permissive markers
DENIED_SUBSTRINGS = (
    "AGPL",
    "GPL",
    "SSPL",
    "BUSL",
    "PROPRIETARY",
    "UNKNOWN",
)

_SPDX_SPLIT_RE = re.compile(r"\s+(?:AND|OR|WITH)\s+", re.IGNORECASE)


_CLASSIFIER_CANONICAL = {
    "APACHE SOFTWARE LICENSE": "APACHE-2.0",
    "APACHE 2.0": "APACHE-2.0",
    "APACHE-2.0 LICENSE": "APACHE-2.0",
    "BSD LICENSE": "BSD",
    "BSD 3-CLAUSE LICENSE": "BSD-3-CLAUSE",
    "BSD 2-CLAUSE LICENSE": "BSD-2-CLAUSE",
    "MIT LICENSE": "MIT",
    "THE MIT LICENSE (MIT)": "MIT",
    "MOZILLA PUBLIC LICENSE 2.0 (MPL 2.0)": "MPL-2.0",
    "PYTHON SOFTWARE FOUNDATION LICENSE": "PSF-2.0",
}


def _normalize_token(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip()).upper()
    if s in _CLASSIFIER_CANONICAL:
        return _CLASSIFIER_CANONICAL[s]
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    s = re.sub(r"^THE\s+", "", s)
    s = re.sub(r"\s+LICENSE$", "", s)
    if s in ("BSD 3-CLAUSE", "3-CLAUSE BSD"):
        return "BSD-3-CLAUSE"
    if s in ("BSD 2-CLAUSE", "2-CLAUSE BSD"):
        return "BSD-2-CLAUSE"
    if s == "APACHE 2.0":
        return "APACHE-2.0"
    return s


def _extract_license_tokens(dist: importlib_metadata.Distribution) -> Tuple[str, List[str]]:
    """Return `(display_license, normalized_tokens)` from PEP 639 expression, classifiers, or License header."""
    expr = (dist.metadata.get("License-Expression") or "").strip()
    if expr:
        parts = [_normalize_token(p) for p in _SPDX_SPLIT_RE.split(expr) if p.strip()]
        return expr, parts

    classifiers = [
        c.split("::")[-1].strip()
        for c in (dist.metadata.get_all("Classifier") or [])
        if c.startswith("License ::") and not c.endswith("OSI Approved")
    ]
    if classifiers:
        return "; ".join(classifiers), [_normalize_token(c) for c in classifiers]

    raw_lic = (dist.metadata.get("License") or "").strip()
    if raw_lic:
        first_line = raw_lic.splitlines()[0].strip()
        parts = [_normalize_token(p) for p in _SPDX_SPLIT_RE.split(first_line) if p.strip()]
        return first_line[:80], parts

    return "UNKNOWN", ["UNKNOWN"]


def _is_token_allowed(token: str) -> bool:
    if any(bad in token for bad in DENIED_SUBSTRINGS):
        return False
    return token in ALLOWED_LICENSE_TOKENS


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify installed Python dependency licenses.")
    parser.add_argument("--list", "-v", action="store_true", help="Print every package and its resolved license.")
    parser.add_argument("--json", dest="json_out", default="", help="Optional path to write JSON license report.")
    args = parser.parse_args(argv)

    dists = sorted(
        importlib_metadata.distributions(),
        key=lambda d: (d.metadata.get("Name") or "").lower(),
    )
    records: List[Dict[str, Any]] = []
    violations: List[Tuple[str, str, str]] = []

    for dist in dists:
        name = dist.metadata.get("Name") or "<unnamed>"
        version = dist.version
        display, tokens = _extract_license_tokens(dist)
        bad = [t for t in tokens if not _is_token_allowed(t)]
        ok = bool(tokens) and not bad
        records.append(
            {
                "name": name,
                "version": version,
                "license": display,
                "normalized": tokens,
                "approved": ok,
            }
        )
        if not ok:
            violations.append((f"{name}=={version}", display, ", ".join(bad) or "missing"))

    if args.list:
        for rec in records:
            tag = "OK  " if rec["approved"] else "FAIL"
            print(f"  [{tag}] {rec['name']:24s} {rec['version']:12s} {rec['license']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"total": len(records), "violations": len(violations), "packages": records}, fh, indent=2)
            fh.write("\n")

    checked = len(records)
    if violations:
        print(f"[FAIL] License policy violations found ({len(violations)}/{checked} packages):", file=sys.stderr)
        for pkg, disp, reason in violations:
            print(f"  - {pkg}: {disp!r} (unapproved: {reason})", file=sys.stderr)
        return 1

    print(f"[OK] Verified licenses for {checked}/{checked} installed packages (all Apache-2.0 compatible)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
