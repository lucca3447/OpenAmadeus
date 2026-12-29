# Code Signing Policy

OpenAmadeus is a free, open-source project licensed under the [GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE).

## Signing Scope

To protect Windows users against binary tampering and SmartScreen warnings, OpenAmadeus intends to sign official Windows releases through the **SignPath Foundation** open-source code signing program (free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/)).

- **Signed artifacts (first-party only):**
  - The Windows x64 NSIS installer (`OpenAmadeus-Setup-<version>-win-x64.exe`) built in GitHub Actions via [`.github/workflows/release.yml`](.github/workflows/release.yml).
  - First-party OpenAmadeus desktop executables packaged inside that installer.
- **Explicitly out of scope (never signed by OpenAmadeus):**
  - On-demand neural model weights downloaded by the user via Model Hub (which are instead verified with commit-pinned SHA-40 URLs and fail-closed SHA-256 digests).
  - Optional third-party local runtimes or GPU/vision packages installed into user data directories.
  - User-supplied Bring-Your-Own-Model (BYOM) avatars, sprites, audio samples, or third-party runtimes.

## Build Reproducibility & Supply-Chain Controls

Every official Windows installer is produced exclusively by automated GitHub Actions CI from tagged commits on `main`:

1. **Pinned CI & Dependencies:** All GitHub Actions workflows are pinned to full 40-character commit SHAs. The bundled Python 3.12 CPU sidecar is installed with `--require-hashes --no-deps` from `server/requirements-desktop.txt`.
2. **Automated Security Gate:** Release builds are gated on Trivy (`HIGH` and `CRITICAL` fixable vulnerabilities and secrets) before any installer is built or published.
3. **Verifiable Integrity:** Every release publishes `SHA256SUMS.txt` alongside a GitHub Build Provenance Attestation (`actions/attest-build-provenance`) so users can verify the installer even before or alongside Authenticode signature verification.

## Team Roles & Approval Governance

- **Maintainers / Committers:** Project maintainers with write access to `lucca3447/OpenAmadeus` review and merge pull requests into `main`.
- **Release Approvers:** Only tagged releases built from `main` in GitHub Actions are eligible for release publication and signing approval. Draft releases are inspected manually before publishing.

## Privacy & Security

- This application does not collect telemetry or transfer user data to OpenAmadeus servers. See [PRIVACY.md](PRIVACY.md) for the full local-first privacy policy.
- To report a security vulnerability or suspicious release artifact, follow [SECURITY.md](SECURITY.md).
- For third-party open-source attributions and license notices, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
