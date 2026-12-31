# OpenAmadeus Backend (`v0.10.5`)

Python **FastAPI** backend for OpenAmadeus. It handles multilingual (**PT-BR / EN / JA / `zh-CN`**) chat and SSE streaming, loopback full-duplex voice WebSockets (`WS /api/voice/ws`), **Mind v2** single-file ACID memory (`amadeus.db` schema v3, dynamic `sqlite-vec` dimensions, `hs-rerank-1` CPU / `rag_gpu` reranking, bitemporal export `MEMORY.md` / Obsidian `.zip` / Anki `.tsv` / JSON) and ALMA v2 affect modeling, multi-provider LLM routing with voice/cognitive slot separation and VRAM envelopes (`E0` / `E1-A`–`E1-D`–`E3`), `sherpa-onnx` local speech (STT, KWS, Pocket TTS EN), `DuplexTurn Nano` (and optional `DuplexTurn Small` GPU), CPU `wav2arkit_cpu` ARKit-52 + `MotionBroker` (bridging optional GPU `face3d` LAM), CPU screen/camera perception, Kreuzberg document extraction, Live2D/VRM/Sprite asset management, approval-gated MCP tools, desktop sensors, and the SHA-256 verified Model Hub with fail-closed `HF_ENDPOINT` mirror support.

> Optional PyTorch/CUDA workloads (Qwen3-TTS, GPU `face3d`, `rag_gpu`, `DuplexTurn Small`, BYO-NIM gRPC) live in the isolated **[`server/gpu_worker/`](gpu_worker/README.md)** microservice — never in the desktop sidecar lockfiles.

---

## How It Works

```text
Frontend / Electron App
        │
        ▼
FastAPI Server (:8000)
   ├── Chat, Streaming & Full-Duplex Voice (REST/SSE + loopback WS /api/voice/ws)
   ├── Memory & Affect (Single-file SQLite WAL + FTS5 + sqlite-vec, multilingual-e5-small / all-MiniLM-L6-v2,
   │                    typed MemGuard, CSR/PPR graph, ACT-R/Flashbulb rerank, ALMA + ZifaMem, per-persona isolation)
   ├── AI Providers (Connection Registry: Gemini, Groq, OpenRouter, DeepSeek, Mistral,
   │                 Ollama, LM Studio, llama.cpp, Custom OpenAI-Compatible, Offline Simulator; voice/cognitive slot split)
   ├── Optional Tools (Fail-closed MCP client with HITL approval cards + opt-in amadeus-mcp server)
   ├── CPU Perception (0 GB VRAM: dxcam/UIA/WinRT OCR + opt-in RapidOCR/YuNet/MediaPipe), Kreuzberg Docs, Avatars & Sensors
   └── Speech Pipeline
         ├── STT & KWS: Parakeet TDT 0.6B v3, Moonshine Base EN, faster-whisper, KWS Zipformer (sherpa-onnx) + DuplexTurn Nano
         └── TTS Cascade:
               1. Qwen3-TTS 1.7B (isolated local CUDA 12.8 worker :8005 or Google Colab tunnel)
               2. Kyutai Pocket TTS EN (sherpa-onnx CPU INT8, ADR-02 consent gated)
               3. Kokoro ONNX 82M (offline CPU/GPU)
               4. Microsoft Edge-TTS (free cloud TTS, optional RVC v2)
               5. Browser Web Speech API (client-side fallback)
```

---

## Setup & Run

**Requirements:** Python **3.12+**

```powershell
# Windows (PowerShell)
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

```bash
# Linux / macOS
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Interactive API docs are available at `http://localhost:8000/docs`.

### Dependency Manifests

- `server/requirements.txt` — Core CPU dev/runtime dependencies (no PyTorch).
- `server/requirements-desktop.in` → `server/requirements-desktop.txt` — SHA-256 hash-pinned Python 3.12 desktop sidecar lockfile (`--require-hashes --no-deps`).
- `server/requirements-vision-optin.in` → `server/requirements-vision-optin.txt` + `server/requirements-vision-mediapipe.txt` — Multi-arch Python 3.12 SHA-256 hash-pinned lockfiles (`--require-hashes --no-deps --only-binary :all:`, constrained to `requirements-desktop.txt`) for opt-in local CPU vision packs (`rapidocr_ppocrv5`, `camera_local_telemetry`) installed on demand by Model Hub.
- `server/requirements-qwen-gpu.txt` — Optional isolated CUDA 12.8 (`cu128`, `transformers==5.15.1`) worker dependencies installed by Model Hub under `--index-strategy first-index`.
- `server/requirements-qwen.txt` — Manual local Qwen3-TTS worker requirements; delegates core CUDA 12.8 pins to `-r requirements-qwen-gpu.txt` and adds `httpx` + `pycloudflared`.

---

## Optional Speech & Vision Packs (Model Hub)

All Model Hub packs use commit-pinned URLs with fail-closed SHA-256 verification and are downloaded on demand into `AMADEUS_WEIGHTS_DIR` (`server/weights` by default). An optional `HF_ENDPOINT` HTTPS mirror can be configured via environment variable or `PUT /api/voice/hub/mirror` with 3-layer fail-closed HTTPS, SSRF, and SHA-256 validation (ADR-08).

### Local CPU Speech Suite (`sherpa-onnx` & `DuplexTurn Nano`)

- **Parakeet TDT 0.6B v3 INT8 (`parakeet_tdt_v3_int8`):** High-accuracy PT/EN local CPU STT (`CC-BY-4.0`).
- **Moonshine Base EN INT8 (`moonshine_base_en_int8`):** Low-latency local English CPU STT (`MIT`).
- **Local Whisper (`whisper_local`):** Commit-pinned `Systran/faster-whisper-small` (`MIT`, JA/ZH primary & universal fallback).
- **Wake Word KWS (`kws_zipformer_en_int8`):** 1-thread local CPU keyword spotting via `sherpa-onnx` (official `k2-fsa` archive, SHA-256 verified).
- **DuplexTurn Nano (`duplex_turn_nano`):** 14-language semantic end-of-utterance turn detector (`Apache-2.0`, CPU ONNX INT8; legacy local Smart Turn v3 supported when pre-installed).
- **Kyutai Pocket TTS EN (`pocket_tts_en_int8`):** Offline CPU English TTS via `sherpa-onnx` with Kokoro RAM mutual exclusion and ADR-02 voice consent.
- **Kokoro ONNX & Edge-TTS:** Offline multilingual **Kokoro-82M** (`pt`, `en`, `ja`, `zh`; [hexgrad/kokoro](https://github.com/hexgrad/kokoro)) via Model Hub, and zero-setup cloud **Edge-TTS** fallback (`pt-BR`, `en-US`, `ja-JP`, `zh-CN`).

### Qwen3-TTS 1.7B (JA / EN / PT-BR / ZH-CN & Hybrid `zh-CN` Subtitles + JA Audio)

- **Recommended (no local GPU):** Open `notebooks/Amadeus_GPU_Worker_Colab.ipynb` in Google Colab, run its 3 cells, and paste the printed `https://...#token=...` link in **Settings → Voice** (Bearer token is stored in memory / `POST /api/gpu-worker/config`, never in query strings).
- **Local NVIDIA GPU (`:8005`, CUDA 12.8):** Install through the in-app **Model Hub** (uses `requirements-qwen-gpu.txt` with automatic integrity/Python-version checks and 1-click repair). To set it up manually in an isolated virtual environment:
  ```powershell
  # Windows (PowerShell)
  cd server
  python -m venv .venv-qwen
  .\.venv-qwen\Scripts\Activate.ps1
  pip install -r requirements-qwen.txt
  python -m app.services.qwen_tts.qwen_worker
  ```
- Weights download from commit-pinned [lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) with `validate_weight_filename_safe` and LFS SHA-256 verification into `server/weights/qwen3/`.

### Kurisu RVC v2 (Optional Timbre Conversion)

External checkpoint: [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC). Expected layout:

```text
server/weights/
├── kurisu_rvc/
│   ├── KurisuRVCv147.pth
│   └── KurisuRVCv147.index
└── models/
    ├── hubert_base.pt
    └── rmvpe.pt
```

---

## Main API Endpoints

All routes are served under `/api`:

| Group | Routes | Purpose |
| :--- | :--- | :--- |
| **Health & Metrics** | `GET /health`, `GET /metrics`, `POST /metrics/reset` | Server status, `activeSubprofile` VRAM telemetry, provider checks, and latency metrics |
| **Chat & LLM Registry** | `POST /chat`, `POST /chat/stream`, `GET /llm/status`, `POST /llm/catalog`, `POST /llm/local/discover`, `POST /llm/test`, `POST /llm/vram-profile` | Streaming chat, Connection Registry, local model discovery, and VRAM envelopes (`E0` / `E1-A`–`E1-D`–`E3`) |
| **Memory & Affect** | `/core-memory`, `/persona-memory/{persona_id}`, `/memories`, `GET /memories/export`, `/affect`, `/sessions` | Inspect, edit, reset, or export (`MEMORY.md`, Obsidian `.zip`, Anki `.tsv`, JSON; `include_history`) memories, sessions, and ALMA affect state |
| **Personas & Cards** | `GET /personas`, `POST /personas/import`, `GET /personas/{persona_id}`, `GET /personas/{persona_id}/export`, `GET /personas/{persona_id}/avatar`, `DELETE /personas/{persona_id}` | List, inspect, and import/export Character Cards V2/V3 (`.png`/`.charx`) |
| **Voice, KWS & STT** | `WS /voice/ws`, `POST /tts`, `POST /voice/transcribe`, `GET /voice/status`, `POST /voice/ping`, `POST /voice/unload`, `GET /voice/models`, `POST /voice/turn-check`, `GET /voice/filler`, `POST /voice/filler/warm` | Full-duplex voice WebSocket, synthesis, multi-engine STT, KWS, turn detection, and scoped fillers |
| **Model Hub** | `GET /voice/hub/catalog`, `PUT /voice/hub/mirror`, `POST /voice/hub/install/{item_id}`, `POST /voice/hub/repair/{item_id}`, `POST /voice/hub/cancel/{job_id}`, `DELETE /voice/hub/weights/{item_id}`, `GET /voice/hub/jobs/{job_id}/events` | Install, repair, cancel, monitor, remove optional packs, and configure fail-closed `HF_ENDPOINT` mirror |
| **Avatars (Sprites / Live2D / VRM)** | `/sprites/*`, `/avatars/live2d/*`, `/avatars/vrm/*`, `/assets/sprites/*`, `/assets/live2d/*`, `/assets/vrm/*`, `/assets/models/*` | Local sprite packs + `.depth.png` cache, sandboxed Live2D runtime/models, 3D VRM/VRMA assets, and lip-sync ONNX models |
| **Vision & Kreuzberg Docs** | `GET /vision/status`, `POST /vision/local/models`, `POST /vision/local/test`, `GET /vision/active-window`, `POST /vision/extract-document` *(alias: `/vision/extract-pdf`)* | CPU screen/camera perception, local VLM checks, and Kreuzberg multi-format document extraction |
| **Desktop Sensors & Setup** | `GET /sensors/context`, `POST /sensors/release-vram`, `GET /setup/status`, `PUT /setup/storage`, `GET /setup/backup`, `POST /setup/restore` | Music metadata, fullscreen game detection, VRAM release, storage config, and single-file `.zip` backup/restore |
| **Tools (MCP) & Bridge** | `GET /tools`, `/tools/approvals/*`, `GET`/`POST /mcp-server/config`, `GET /mcp-server/events` | Registered MCP tools, atomic HITL approval flow, and opt-in `amadeus-mcp` SSE bridge |

---

## Testing & Benchmarks

Run from `server/` with `.venv` active:

```bash
# Unit & integration tests
python -m unittest discover -s tests -p "test_*.py"

# Offline golden evaluation suites (16/16; add --no-save to skip report files)
AMADEUS_EMBEDDING_MODEL=minilm python scripts/run_evals.py --offline --no-save

# Offline latency & health benchmark (writes reports to server/data/benchmarks/)
python scripts/benchmark_amadeus.py --offline
python scripts/benchmark_amadeus.py --offline --hardware-gate t1   # t1 | t2 | t5 | t6

# Live end-to-end benchmark (real API key + optional Qwen3-TTS URL)
python scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"
```
