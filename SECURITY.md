# Security Policy

## Supported Versions

Security fixes and dependency updates are maintained on the latest `0.1.x` release line on `main`.

| Version | Supported |
| :--- | :---: |
| `0.1.x` (`main`) | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using GitHub Security Advisories:

- https://github.com/wsimmonds/smartwatch-cardiac-triage/security/advisories/new

When reporting, please include:

- The affected file, command, workflow, or dependency version.
- Steps to reproduce or a minimal proof of concept.
- Potential impact (for example, arbitrary code execution, unsafe checkpoint deserialization, supply-chain tampering, or credential leakage).

This is an independent research repository maintained on a best-effort basis. You can expect an initial acknowledgement within 7 days and coordinated disclosure once a fix or mitigation is ready.

## Supply-Chain & Artifact Verification

Every release and pull request is checked with:

- `make verify`: verifies SHA-256 checksums of shipped weights and JSON artifacts (`SHA256SUMS.txt`), CycloneDX 1.5 SBOM freshness (`sbom.cdx.json`), documentation parity, and the unit test suite.
- `make security`: runs Apache-2.0 license policy verification, Ruff SAST checks, and hash-verified `pip-audit` CVE scanning.
- GitHub Actions CI: runs CodeQL (Python + Actions), OpenSSF Scorecard, dependency review on pull requests, and SLSA build provenance attestations on published releases (verifiable via `gh attestation verify <file> -R wsimmonds/smartwatch-cardiac-triage`).

## Research Scope Disclaimer

AsyncWatchNet is retrospective computational research software, not a cleared or approved medical device. Clinical, physiological, or modeling limitations should be reported as normal GitHub issues rather than security advisories.
