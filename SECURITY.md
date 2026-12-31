# Security Policy

## Supported Versions

OpenAmadeus is pre-`1.0.0`. Security fixes are provided only for the **latest `0.10.x` minor release**.

| Version | Supported |
| :--- | :---: |
| `0.10.x` (latest) | Yes |
| `< 0.10.0` | No |

## Reporting a Vulnerability

**Please do not open a public GitHub Issue for security vulnerabilities.**

Report vulnerabilities through **GitHub Private Vulnerability Reporting**:

- Open a draft advisory at: <https://github.com/lucca3447/OpenAmadeus/security/advisories/new>

If you include the following details, triage will be faster:

- Affected version / commit hash and runtime mode (Electron desktop, web dev, or Docker)
- Component involved (e.g., FastAPI endpoint, SSRF guard, CSRF origin guard, MCP client, Model Hub, Electron IPC, or backup restore)
- Clear reproduction steps or a minimal proof of concept
- Potential impact and any suggested mitigation

## Response Expectations

As a community-maintained open-source project, security reports are handled on a **best-effort basis**:

- **Acknowledgment:** Best-effort within **7 days** (no strict SLA).
- **Coordination:** We will confirm whether the report is reproducible, discuss scope/severity in the private advisory, and coordinate a fix before public disclosure.

## Security Areas of Note

If you are auditing OpenAmadeus, the primary trust boundaries include:

- **SSRF & Download Guards:** `server/app/core/ssrf.py` and the allowlisted Model Hub downloader (`server/app/services/model_hub.py`).
- **Local HTTP / WebSocket & CSRF Protections:** Origin, `Sec-Fetch-Site`, and content-type checks in `server/main.py`, plus loopback-only host/origin enforcement and KWS frame/session bounds on `WS /api/voice/ws` (`server/app/services/voice_duplex.py`). Keep the backend bound to `127.0.0.1` unless intentionally placed behind proper access controls.
- **Unified GPU Worker (`server/gpu_worker/`):** Loopback `127.0.0.1` default, mandatory `Authorization: Bearer` (`hmac.compare_digest`) on HTTP & WebSocket routes, and ephemeral client-side `#token=` extraction into `sessionStorage` (zero tokens in query strings or logs).
- **Pinned Sidecar & Opt-In Manifests:** Hash-pinned Python 3.12 desktop lockfile (`server/requirements-desktop.txt`, enforced with `--require-hashes --no-deps`), multi-arch hash-pinned opt-in vision lockfiles (`server/requirements-vision-optin.txt` + `server/requirements-vision-mediapipe.txt`, enforced with `--require-hashes --no-deps --only-binary :all:`), and commit-pinned GPU requirements (`server/requirements-qwen-gpu.txt`, `--index-strategy first-index`).
- **MCP Tool Execution:** Fail-closed JSON-RPC 2.0 client and single-use SQLite HITL approval flow in `server/app/services/mcp/`.
- **Backup & Import Paths:** Archive extraction and validation in `server/app/api/v1/endpoints/setup.py` and sprite imports in `server/app/api/v1/endpoints/sprites.py`.
- **Electron IPC & Subprocesses:** Sandboxed preload bridge (`electron/preload.ts`) and environment sanitization when spawning local sidecar/Model Hub processes.
- **Privacy & Secret Handling:** API keys (`server/.env` / UI settings), vision consent gates, secret redaction, and sensitive-window masking.

## Out of Scope

- Issues in third-party hosted LLM, STT, or TTS APIs outside this repository
- User-supplied local models, custom avatar packs, or manually edited `mcp_servers.json` entries
- Vulnerabilities requiring physical access to an already-compromised local machine without demonstrating a privilege/sandbox bypass in OpenAmadeus
