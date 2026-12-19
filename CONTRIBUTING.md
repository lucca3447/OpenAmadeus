# Contributing to OpenAmadeus

Thank you for your interest in contributing to **OpenAmadeus Companion**! Contributions, bug reports, docs fixes, and voice/UI improvements are welcome.

By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security issue, please follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Licensing (Inbound = Outbound)

OpenAmadeus is licensed under the **[GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE)**.

No CLA or DCO (`Signed-off-by`) sign-off is required. By submitting a pull request, you agree that your contribution will be licensed under `AGPL-3.0-or-later` and that you have the right to submit it.

## Project Guardrails

Please keep these constraints in mind when proposing changes or new dependencies:

- **OSI-compatible dependencies only:** Do not add dependencies with non-OSI or incompatible licenses.
- **No copyrighted third-party assets:** Never commit commercial *Steins;Gate* game assets, extracted sprites, proprietary runtime binaries, or voice weights to the repository.
- **3-tier hardware guarantee:** Keep the default visual stage at **0 GB VRAM** and keep the packaged desktop sidecar in **Python 3.12 CPU-only** (no PyTorch in `server/requirements.txt` or `server/requirements-desktop.txt`).
- **No secrets or local state:** Never commit `.env` files, API keys, `server/data/`, `server/weights/`, databases (`*.db*`), or model weights.

## Getting Started

1. Fork `https://github.com/lucca3447/OpenAmadeus` and clone your fork.
2. Follow the native setup steps in [README.md](README.md#prerequisites--quick-start) (Node.js 18+/22 recommended and Python 3.12+).
3. Create a branch from `main` using a descriptive prefix:
   - `feat/<topic>` for new features
   - `fix/<topic>` for bug fixes
   - `docs/<topic>` for documentation
   - `refactor/<topic>`, `test/<topic>`, or `chore/<topic>` as appropriate

## Commit Conventions

Keep commits focused and atomic using [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). Examples from this repository:

- `feat(voice): ...`
- `feat(model-hub): ...`
- `feat(desktop): ...`
- `feat(sensors): ...`
- `fix(deps): ...`
- `fix(tests): ...`
- `refactor(avatar): ...`
- `chore(runtime): ...`
- `docs(readme): ...`

## Verification Before Opening a Pull Request

Run the checks relevant to your change (these mirror [.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
# Frontend & Electron
npm run typecheck
npm run test:frontend
npm run build
npm run build:electron   # when changing electron/

# Backend (with server/.venv active)
python -m unittest discover -s server/tests -p "test_*.py"

# Optional Python lint check (configured in server/pyproject.toml; not yet run in CI)
ruff check server

# Offline eval gates (when changing RAG, prompts, memory, or MCP tooling)
python server/scripts/run_evals.py --offline

# Docker frontend check (when changing Dockerfile or frontend build config)
docker build -f Dockerfile -t openamadeus-frontend:ci .
```

## Opening Pull Requests & Issues

- **Bug reports:** Include your OS, runtime mode (Electron desktop / web dev / Docker), Python & Node versions, active LLM/voice tier, and minimal steps to reproduce.
- **Pull requests:** Keep changes scoped to one logical topic, summarize *why* the change is needed, and list which checks you ran. If your change affects voice, vision, or desktop behavior, mention which hardware tier you tested (CPU-only, local NVIDIA GPU, or Colab tunnel).
- **Roadmap:** Check [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md) for current scope and recent releases.
