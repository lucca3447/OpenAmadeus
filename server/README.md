# OpenAmadeus Backend (`v0.10.5`)

Python **FastAPI** backend for OpenAmadeus. Handles multilingual (**PT-BR / EN / JA / `zh-CN`**) chat and SSE streaming, loopback full-duplex voice WebSockets (`WS /api/voice/ws`), **Mind v2** single-file ACID memory (`amadeus.db` schema v3), ALMA affect modeling, multi-provider LLM routing with VRAM envelopes, `sherpa-onnx` local speech, `MotionBroker` speech-to-face routing, CPU perception, Kreuzberg document intake, avatar asset management, approval-gated MCP tools, desktop sensors, and the SHA-256 verified Model Hub.

> Optional PyTorch/CUDA workloads (`Qwen3-TTS`, GPU `face3d`, `rag_gpu`, `DuplexTurn Small`, BYO-NIM gRPC) live in the isolated **[`gpu_worker/`](gpu_worker/README.md)** microservice — never in the CPU desktop sidecar lockfiles.

---

## Architecture & Runtime Flows

### 1. Chat, Mind v2 Recall & Affect Pipeline
```text
POST /api/chat/stream (clientTimezone + persona_id)
  → HybridSearchMixin (amadeus.db WAL + FTS5/trigram CJK + sqlite-vec dynamic dim)
  → CSR/PPR associative graph + ACT-R/Flashbulb scoring
  → Optional reranker_service (hs-rerank-1 CPU ONNX or local rag_gpu, 120 ms fail-open timeout)
  → Reconsider v2 etiquette gate + ALMA 3-scale affect + ZifaMem prompt hygiene (no raw PAD floats)
  → LLM Orchestrator (voice slot vs. background cognitive_worker slot, VRAM envelopes E0/E1-A–E1-D–E3)
  → SSE tokens + scoped micro-fillers → CognitiveWorker (two-mode sleep-time consolidation)
```

- **VRAM Envelopes (`app/services/vram_profile.py`):** Coordinates `cpu_only` (`E0`), `6gb`–`12gb` (`E1-A`–`E1-D`, including single-slot `E1-A` cognitive deferral and `llama.cpp` KV-cache flags such as `--cache-reuse 256`, `-np 1`, `--no-mmproj`), `16gb`, and `24gb_plus` (`E3`). Active state is surfaced via `GET /api/health` (`activeSubprofile`).
- **Dynamic `sqlite-vec` Dimensions (`app/db/schema.py` & `memory_store.py`):** Atomic `recreate_vec_tables(conn, dim)` with `.pre-<model>.bak` backup and boot-time anti-downgrade guard while a local GPU worker warms up.

### 2. Full-Duplex Voice & `MotionBroker` Pipeline
```text
WS /api/voice/ws (loopback-only)
  → Silero VAD + DuplexTurn Nano (CPU ONNX, 14 langs) or optional DuplexTurn Small (16 GB+ local, 80 ms fail-open)
  → SttRouter (Parakeet TDT 0.6B v3 | Moonshine Base EN | faster-whisper) + KWS Zipformer
  → TTS Cascade:
      1. Unified GPU Worker :8005 (Qwen3-TTS 1.7B SFT default — local CUDA or Colab tunnel)
      2. Kyutai Pocket TTS EN (sherpa-onnx CPU INT8, ADR-02 consent gated)
      3. Kokoro ONNX 82M (offline PT/EN/JA/ZH)
      4. Microsoft Edge-TTS (cloud fallback, optional RVC v2)
      5. Browser Web Speech API
  → MotionBroker (app/services/motion_broker.py):
      streams ARKit-52 from GPU face3d (LAM WS /v1/motion/ws) or falls back cleanly to wav2arkit_cpu ONNX
```

### 3. Desktop Sensors, Perception & MCP
- **Sensors (`app/services/sensors/`):** Fullscreen game detection (Win32 `SHQueryUserNotificationState` → pauses proactive checks & releases local VRAM), music metadata (SMTC / MPRIS / `media-control`), Pomodoro quiet gating.
- **CPU Perception & Docs:** `dxcam` / `windows-cap` + `uiautomation` + `Windows.Media.Ocr` (opt-in `RapidOCR` / `YuNet` + `MediaPipe FaceLandmarker`), and `kreuzberg` 88-format document extraction with secret redaction.
- **MCP (`app/services/mcp/`):** Fail-closed JSON-RPC 2.0 client (`lab_notes`, allowlisted `web_media`) with atomic single-use SQLite HITL approval cards, plus opt-in `amadeus-mcp` server (`scripts/amadeus_mcp_server.py`).

---

## Setup & Dependency Manifests

**Requirements:** Python **3.12+** (`uv` recommended)

```powershell
# Windows (PowerShell)
cd server
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

```bash
# Linux / macOS
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

| Manifest | Purpose |
| :--- | :--- |
| `requirements.txt` | Core CPU dev/runtime deps (**zero PyTorch, zero `grpcio`**). |
| `requirements-desktop.in` → `requirements-desktop.txt` | Hash-pinned Python 3.12 desktop sidecar lockfile (`--require-hashes --no-deps`). **Keep free of `torch`/`grpcio`.** |
| `requirements-vision-optin.in` → `requirements-vision-optin.txt` + `requirements-vision-mediapipe.txt` | Multi-arch hash-pinned opt-in CPU vision packs installed on demand by Model Hub. |
| `requirements-qwen-gpu.txt` / `requirements-qwen.txt` | Legacy Qwen CUDA pins kept for backwards compatibility; prefer `gpu_worker/requirements-*.txt`. |

---

## Optional Packs & Unified GPU Worker

- **Model Hub:** All packs use commit-pinned URLs with fail-closed SHA-256 verification into `AMADEUS_WEIGHTS_DIR` (`server/weights`). Optional `HF_ENDPOINT` HTTPS mirrors follow 3-layer fail-closed validation (ADR-08).
- **Recommended GPU Path:** Open `notebooks/Amadeus_GPU_Worker_Colab.ipynb` (3 cells) or install via in-app **Model Hub** (`DATA_DIR/venvs/gpu_worker`). For manual local setup, see **[`gpu_worker/README.md`](gpu_worker/README.md)**.
- **Kurisu RVC v2 (Optional):** Place external checkpoints from [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC) under `server/weights/kurisu_rvc/` (`KurisuRVCv147.pth`, `.index`) and `server/weights/models/` (`hubert_base.pt`, `rmvpe.pt`).

---

## Main API Endpoints (`/api`)

| Group | Routes | Purpose |
| :--- | :--- | :--- |
| **Health & Metrics** | `GET /health`, `GET /metrics`, `POST /metrics/reset` | Boot state, `activeSubprofile` VRAM telemetry, provider checks, latency waterfalls |
| **Chat & LLM Registry** | `POST /chat`, `POST /chat/stream`, `GET /llm/status`, `POST /llm/catalog`, `POST /llm/local/discover`, `POST /llm/test`, `POST /llm/vram-profile` | Streaming chat, Connection Registry, local discovery, VRAM envelopes |
| **Memory & Affect** | `/core-memory`, `/persona-memory/{persona_id}`, `/memories`, `GET /memories/export`, `/affect`, `/sessions` | Mind v2 inspection, editing, reset, and bitemporal export (`MEMORY.md`, Obsidian `.zip`, Anki `.tsv`, JSON) |
| **Personas & Cards** | `GET /personas`, `POST /personas/import`, `GET /personas/{persona_id}`, `/export`, `/avatar`, `DELETE` | Multilingual persona JSONs & Character Cards V2/V3 (`.png`/`.charx`) |
| **Voice, KWS & Worker** | `WS /voice/ws`, `POST /tts`, `POST /voice/transcribe`, `GET /voice/status`, `POST /voice/ping`, `POST /gpu-worker/config`, `POST /voice/turn-check` | Full-duplex voice WS, synthesis, multi-engine STT, GPU worker bridging |
| **Model Hub** | `GET /voice/hub/catalog`, `PUT /voice/hub/mirror`, `POST /voice/hub/install/{id}`, `/repair/{id}`, `/cancel/{job}`, `DELETE /weights/{id}` | SHA-256 pack lifecycle, smart bundle recommendation, mirror config |
| **Avatars** | `/sprites/*`, `/avatars/live2d/*`, `/avatars/vrm/*`, `/avatars/vrm/motion/status`, `/assets/*` | Steam `chara.mpk`/custom sprites + `.depth.png`, Live2D sandbox, VRM/VRMA & `MotionBroker` |
| **Vision & Docs** | `GET /vision/status`, `POST /vision/local/*`, `GET /vision/active-window`, `POST /vision/extract-document` | CPU perception, local VLM tests, Kreuzberg extraction |
| **Sensors & Setup** | `GET /sensors/context`, `POST /sensors/release-vram`, `GET /setup/status`, `PUT /setup/storage`, `/backup`, `/restore` | Game mode auto-pause, media metadata, storage config, `.zip` backup/restore |
| **Tools (MCP)** | `GET /tools`, `/tools/approvals/*`, `GET`/`POST /mcp-server/config`, `GET /mcp-server/events` | MCP tool registry, atomic HITL approvals, `amadeus-mcp` SSE bridge |

---

## Where to Edit When Adding X

| Task | Files to Touch |
| :--- | :--- |
| **Add an API route** | `app/schemas/` (Pydantic contract) → `app/api/v1/endpoints/<area>.py` → register router in `app/api/v1/router.py` → add `tests/test_<area>.py`. |
| **Add a Model Hub pack** | Add commit-pinned SHA-256 entry in `app/services/model_hub.py` (never `pickle`) → `tests/test_model_hub.py` → add `title`/`desc` in all 4 `src/i18n/*.ts`. |
| **Add a Mind v2 / RAG eval** | Add scenario JSON under `evals/` or `scripts/mind_v2_benchmark.json` → wire suite in `scripts/run_evals.py`. |
| **Add an MCP server** | Document entry in `mcp_servers.example.json` → confirm fail-closed HITL copy in `app/services/mcp/approval_copy.py`. |
| **Add a GPU workload** | Implement inside `gpu_worker/modules/` (see [`gpu_worker/README.md`](gpu_worker/README.md)) — never add `torch`/`grpcio` to desktop manifests. |

---

## Testing & Benchmarks

Run from `server/` with `.venv` active:

```bash
# Unit & integration suite
AMADEUS_EMBEDDING_MODEL=minilm python -m unittest discover -s tests

# Offline golden evaluation suites (16/16; --no-save skips writing report files)
AMADEUS_EMBEDDING_MODEL=minilm python scripts/run_evals.py --offline --no-save

# Unified E2E benchmark (offline, optional hardware gate, or live)
python scripts/benchmark_amadeus.py --offline
python scripts/benchmark_amadeus.py --offline --hardware-gate t1   # t1 | t2 | t5 | t6
```
