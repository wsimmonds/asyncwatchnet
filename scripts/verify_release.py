#!/usr/bin/env python3
"""One-command release self-verification: SHA-256 manifest, SBOM, checkpoint load, and unit tests."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    # 1. Verify SHA256SUMS.txt
    sums_path = os.path.join(root, "SHA256SUMS.txt")
    checked = 0
    with open(sums_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split(None, 1)
            rel = rel.strip()
            h = hashlib.sha256()
            with open(os.path.join(root, rel), "rb") as bf:
                for chunk in iter(lambda: bf.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != expected:
                print(f"[FAIL] SHA-256 mismatch: {rel}", file=sys.stderr)
                return 1
            checked += 1
    print(f"[OK] Verified {checked}/{checked} SHA-256 checksums (weights + JSON artifacts)")

    # 2. Verify CycloneDX SBOM freshness against pyproject.toml and uv.lock
    rc = subprocess.call([sys.executable, os.path.join(root, "scripts", "generate_sbom.py"), "--check"])  # noqa: S603
    if rc != 0:
        return rc

    # 3. Verify artifact checkpoint SHAs, published doc numbers, and commands.md
    rc = subprocess.call([sys.executable, os.path.join(root, "scripts", "verify_docs.py")])  # noqa: S603
    if rc != 0:
        return rc

    # 4. Run offline pytest suite (includes frozen v4.3 ensemble deserialization)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-q"])
    if rc != 0:
        return rc
    print("[OK] All AsyncWatchNet-v4.3 release checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
