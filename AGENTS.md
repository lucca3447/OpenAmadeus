# OpenAmadeus Agent Rules

## Token & Execution Guardrails

- Read only explicit files or direct symbol hits; never read/grep `node_modules/`, `server/.venv*/`, `server/rvc_env/`, `server/qwen_env/`, `venv/`, `.venv*/`, `dist/`, `dist-electron/`, `release/`, `build/`, `server/data/`, `server/weights/`, `public/`, `assets/`, `scratch/`, `videosteste/`, `logs/`, `server/training/*.jsonl`, `*.db*`, `*.sqlite*`, `*.pth`, `*.safetensors`, `*.onnx`, `*.wav`, or lockfiles.
- Native execution is primary (`README.md`); Docker is optional CPU/Cloud only.
- Run targeted checks only by default (full suite only when requested):
  - Frontend: `npm run typecheck` and `npm run test:frontend`
  - Backend: `python -m unittest <module>` (canonical venv: `server/.venv`, legacy fallback: `server/rvc_env`; omit `-v` to keep stdout compact).
- When `context-mode` MCP is connected, route verbose outputs (full `unittest`/`npm` runs, build logs, large `git diff`/`log`, `run_evals.py`, `benchmark_amadeus.py`) through `ctx_execute` printing only summaries or failing tracebacks, and use `ctx_index` + `ctx_search` instead of reading large docs/logs in full.
- If a fix fails twice, STOP and report the root cause instead of looping.
- Load subtree rules when editing inside [`src/AGENTS.md`](src/AGENTS.md) or [`server/AGENTS.md`](server/AGENTS.md).

## Repository Map

- `src/App.tsx`: Top-level UI shell and turn orchestration.
- `src/hooks/`: Focused state hooks (`usePersistedSettings`, `useToolApprovals`, `useIdleInitiative`, `useVoiceInput`, `useModalDialog`).
- `src/components/`: HUD, modals (`SettingsModal`, `MemoryInspectorModal`, `settings/`).
- `src/services/`: Backend HTTP/SSE (`backendService`), audio/VAD (`speechService`, `speech/`, `speechDsp`, `vadGate`), parsers (`frontendParsers`), model catalog/key test (`llmCatalog`), session cache (`sessionCache`).
- `src/i18n*`: Trilingual UI strings (`pt`, `en`, `ja`).
- `server/app/api/v1/endpoints/`: FastAPI routes (`chat`, `voice`, `memory`, `tools`, `health`, `persona`).
- `server/app/db/`: SQLite+FTS5+ChromaDB store (`memory_store`, `cognitive_store`, `approval_store`, `temporal_backend`).
- `server/app/services/llm/`: Orchestration (`orchestrator`, `prompts`, `providers`, `streaming`, `sentence_stream`, `background`).
- `server/app/services/mcp/`: Fail-closed MCP client/runner (`mcp_client`, `tool_runner`, `approval_copy`).
- `server/app/services/`: Voice cascade (`voice_service`, `qwen_tts/`, `rvc/`, `kokoro_tts/`), `affect_engine`, `cognitive_worker`, `turn_detector`, `filler_service`, `metrics`.
- `server/app/core/`: Config, lifespan, SSRF guard (`ssrf.py`), HTTPS media allowlist (`media_policy.py`).
- `server/tests/` & `server/scripts/`: `unittest` suite, MCP first-party servers, evals (`run_evals.py`), benchmarks (`benchmark_amadeus.py`).

## Engineering Style (Ponytail)

- Solve completely with the least new code; deletion beats addition.
- Before editing: map full scope (callers, tests, fixtures, config, exports) and user/data risks. Skip unrequested features and name them in 1 line.
- Reuse order: existing codebase > stdlib/platform (unless house pattern exists) > installed dep > readable one-liner > minimum working code. Never add a dep for a few lines.
- No unsolicited abstractions, wrappers, configs, conversions, or "for later" boilerplate. Keep existing layers/conventions; on equal-size options, prefer edge-case correctness.
- Bugfixes: grep every caller first; fix root cause once in shared code. Preserve validation and error handling when moving/merging code.
- Checks & comments: add 1 small test or assert check for non-trivial new logic (none for trivial edits). Comment only non-obvious _why_ (1 line); mark shortcuts as `shortcut: <limit>, <when to upgrade>`.
- Never cut: trust-boundary validation, data-loss error handling, security, accessibility, hardware calibration, or explicit user asks.
- End replies with 1–2 lines: what you skipped/didn't check, and any risk to know.
```[cite: 1]
