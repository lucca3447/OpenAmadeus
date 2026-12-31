# Contributing to OpenAmadeus

Contributions, bug reports, docs fixes, translations, and OSI-clean Model Hub packs are welcome. By participating, you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). For security issues, **do not open a public issue** — follow [SECURITY.md](SECURITY.md).

## Licensing (Inbound = Outbound)

OpenAmadeus is licensed under **[`AGPL-3.0-or-later`](LICENSE)**. No CLA or DCO sign-off is required; by submitting a pull request you agree your contribution is licensed under `AGPL-3.0-or-later`.

## Two-Layer Architecture & Hard Guardrails

OpenAmadeus enforces a strict split so CPU-only laptops stay lightweight and supply-chain-clean:

1. **Desktop Core (`src/`, `electron/`, `server/app/`):** `AGPL-3.0-or-later`, Python 3.12 CPU-only sidecar, **0 GB extra neural VRAM** default Avatar Studio.
   - `server/requirements-desktop.txt` and `server/requirements-vision-optin.txt` are SHA-256 hash-pinned lockfiles and must contain **zero `torch` and zero `grpcio`**.
2. **Isolated GPU Worker (`server/gpu_worker/`):** Optional PyTorch/CUDA microservice (local `DATA_DIR/venvs/gpu_worker` or 3-cell Google Colab notebook) protected by mandatory `Authorization: Bearer` (`hmac.compare_digest`).

Additional rules:
- **OSI-clean repository:** Never commit copyrighted *Steins;Gate* assets, extracted sprites, voice weights, or proprietary Live2D SDK binaries (`live2dcubismcore.min.js`).
- **Fail-closed packs:** Every Model Hub download must be commit-pinned with SHA-256 verification and **zero `pickle`**.
- **No secrets or local state:** Never commit `.env`, API keys, Bearer tokens (never pass tokens in query strings or logs), `server/data/`, `server/weights/`, or `*.db*`.

## Minimal Local Setup

Requirements: **Node.js 22+** and **Python 3.12+** ([`uv`](https://docs.astral.sh/uv/) recommended).

```bash
# 1. Frontend & Electron dependencies
npm install

# 2. Backend CPU sidecar environment
cd server
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
```

See folder guides before diving in: [`src/README.md`](src/README.md) · [`electron/README.md`](electron/README.md) · [`server/README.md`](server/README.md) · [`server/gpu_worker/README.md`](server/gpu_worker/README.md) · [`notebooks/README.md`](notebooks/README.md) · [`docs/README.md`](docs/README.md).

## Validation Before Opening a PR

Run the checks matching what you touched (these mirror [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
# Frontend, Electron & production bundle
npm run typecheck
npm run test:frontend
npx vite build
npm run build:electron   # when changing electron/

# Backend unit suite (run from server/ with .venv active)
AMADEUS_EMBEDDING_MODEL=minilm python -m unittest discover -s tests

# Offline eval gates (16/16 — run when changing RAG, memory, prompts, or MCP)
AMADEUS_EMBEDDING_MODEL=minilm python server/scripts/run_evals.py --offline --no-save

# Optional lint check
ruff check server
```

## PR Checklist

- [ ] **4-language parity:** Updated `src/i18n/{en,pt,ja,zh}.ts` together when adding/changing UI strings (`i18n.check.ts` passes).
- [ ] **Pack safety:** Any Model Hub pack is commit-pinned, SHA-256 verified (*fail-closed*), and loads with zero `pickle`.
- [ ] **Desktop lockfiles clean:** Zero `torch`, zero `grpcio` added to `server/requirements-desktop.txt` or `server/requirements-vision-optin.txt`.
- [ ] **Asset & secret hygiene:** Zero copyrighted media, private notes, API keys, or tokens in commits, logs, or query strings.
- [ ] **Hardware tier noted:** Mention which tier you tested (CPU-only, local NVIDIA GPU, or Colab GPU Worker).

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) (`feat(voice): ...`, `fix(model-hub): ...`, `docs(readme): ...`).

## High-Impact Areas Open for Contributors

- **macOS & Linux packaging:** Electron builds, native audio/sensor adapters, and cross-platform sidecar packaging.
- **OSI-clean Model Hub packs:** Community-licensed voices, STT/turn models, `.vrma` motion clips, and open-license `.vrm` demo avatars.
- **Automated tests & evals:** Frontend `*.check.ts` coverage, backend edge-case unit tests, and multilingual eval scenarios.
- **Translations & docs:** Polishing `pt`, `en`, `ja`, and `zh` UI wording, persona nuances, and contributor guides.
