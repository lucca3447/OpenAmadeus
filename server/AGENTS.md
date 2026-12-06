# Backend Rules (`server/`)

- Runtime: FastAPI (`main.py`), Python 3.10+, native venv (`server/rvc_env` on Windows or active venv) is primary.
- Test runner & isolation:
  - Official runner is `unittest` (portable across venvs via `sys.executable`).
  - Run targeted tests **without `-v`** to keep output compact:
    - From `server/`: `.\rvc_env\Scripts\python.exe -m unittest tests.<module>` (or `python -m unittest tests.<module>`)
    - From repo root: `.\server\rvc_env\Scripts\python.exe -m unittest discover -s server/tests -p "test_<name>.py"`
  - Always isolate SQLite/ChromaDB/files with temporary `AMADEUS_DATA_DIR`; never write to `server/data/` during tests.
  - `tests/test_rvc_hubert.py` covers optional `torch`/`transformers` paths and skips cleanly when absent.
  - Optional static check (when `ruff` is installed): `ruff check app tests` from `server/`.
- Security & architecture invariants (never weaken):
  - SSRF checks in `app/core/ssrf.py` for remote Qwen URLs and HTTP MCP transports.
  - HTTPS allowlist in `app/core/media_policy.py` for `web_media`.
  - MCP policy is fail-closed: mutating tools require atomic single-use HITL approval unless explicitly allowlisted.
  - Preserve KV Prefix Cache layout in `app/services/llm/prompts.py` (static `CoreMemory` prefix before dynamic turn context).
  - Use `logging.getLogger(__name__)` instead of `print(...)` for runtime diagnostics in `app/`.
