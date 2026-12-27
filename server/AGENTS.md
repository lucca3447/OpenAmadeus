# Backend Rules (`server/`)

- Runtime: FastAPI (`main.py`), Python 3.12+, native venv is primary:
  - `server/.venv` (core FastAPI, `sqlite-vec`, Edge/Kokoro/`sherpa-onnx`, tests; legacy `server/rvc_env` still auto-detected).
  - `server/.venv-qwen` (optional local Qwen3-TTS GPU worker with `transformers==5.15.1`; override via `QWEN_PYTHON`).
  - `server/.venv-rvc` (optional isolated RVC worker; override via `RVC_PYTHON`).
- Test runner & isolation:
  - Official runner is `unittest` (portable across venvs via `sys.executable`).
  - Run targeted tests **without `-v`** to keep output compact:
    - From `server/`: `.\.venv\Scripts\python.exe -m unittest tests.<module>` (or active venv `python -m unittest tests.<module>`; legacy `.\rvc_env\Scripts\python.exe`)
    - From repo root: `python -m unittest discover -s server/tests -p "test_<name>.py"`
  - Always isolate SQLite/`sqlite-vec`/files with temporary `AMADEUS_DATA_DIR`; never write to `server/data/` during tests.
  - `tests/test_rvc_hubert.py` covers optional `torch`/`transformers` paths and skips cleanly when absent.
  - Optional static check (when `ruff` is installed): `ruff check app tests` from `server/`.
- Security & architecture invariants (never weaken):
  - SSRF checks in `app/core/ssrf.py` for remote Qwen URLs and HTTP MCP transports.
  - HTTPS allowlist in `app/core/media_policy.py` for `web_media`.
  - MCP policy is fail-closed: mutating tools require atomic single-use HITL approval unless explicitly allowlisted.
  - Preserve KV Prefix Cache layout in `app/services/llm/prompts.py` (static `CoreMemory` prefix before dynamic turn context).
  - Use `logging.getLogger(__name__)` instead of `print(...)` for runtime diagnostics in `app/`.
