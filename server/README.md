# OpenAmadeus Backend (`v0.6.3`)

Python **FastAPI** backend for OpenAmadeus. It handles chat and streaming, local memory and mood tracking, multi-provider AI routing, voice synthesis and transcription, screen/camera helpers, approval-gated MCP tools, desktop sensors, sprite imports, and the Model Hub.

---

## How It Works

```text
Frontend / Electron App
        │
        ▼
FastAPI Server (:8000)
   ├── Chat & Memory (SQLite + ChromaDB, per-persona isolation)
   ├── AI Providers (Gemini, Groq, OpenRouter, Offline Simulator)
   ├── Optional Tools (MCP with user approval cards)
   ├── Vision, Sprites, Setup & Backup, Desktop Sensors
   └── Voice Pipeline
         1. Qwen3-TTS 1.7B (local GPU :8005 or Google Colab tunnel)
         2. Kokoro ONNX 82M (offline CPU/GPU)
         3. Microsoft Edge-TTS (free cloud TTS, optional RVC v2)
         4. Browser Web Speech API (client-side fallback)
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

---

## Optional Voice Models

### Qwen3-TTS 1.7B (JA / EN / PT-BR)

- **Recommended (no local GPU):** Open `notebooks/Amadeus_Qwen3_TTS_Colab.ipynb` in Google Colab, run all cells, and set the tunnel URL in **Settings → Voice** (or `QWEN_REMOTE_URL` in `server/.env`).
- **Local NVIDIA GPU (`:8005`):** Install through the in-app **Model Hub** (includes automatic integrity/Python-version checks and 1-click repair). To set it up manually in an isolated virtual environment:
  ```powershell
  # Windows (PowerShell)
  cd server
  python -m venv .venv-qwen
  .\.venv-qwen\Scripts\Activate.ps1
  pip install -r requirements-qwen.txt
  python -m app.services.qwen_tts.qwen_worker
  ```
- Weights download automatically from [lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) into the Hugging Face cache (or place a manual clone under `server/weights/kurisu_qwen3/`).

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

### Kokoro ONNX & Edge-TTS

- **Kokoro-82M:** Lightweight offline neural TTS ([hexgrad/kokoro](https://github.com/hexgrad/kokoro)), installable from the Model Hub.
- **Edge-TTS:** Zero-setup cloud neural TTS fallback.

---

## Main API Endpoints

All routes are served under `/api`:

| Group | Routes | Purpose |
| :--- | :--- | :--- |
| **Health & Metrics** | `GET /health`, `GET /metrics`, `POST /metrics/reset` | Server status, provider checks, and latency metrics |
| **Chat** | `POST /chat`, `POST /chat/stream` | Single-turn and streaming SSE chat responses |
| **Memory & Mood** | `/core-memory`, `/persona-memory/{persona_id}`, `/memories`, `/affect`, `/sessions` | Inspect, edit, or reset memories, sessions, and mood state |
| **Personas** | `GET /personas`, `GET /personas/{persona_id}` | List and inspect available personas |
| **Voice & STT** | `POST /tts`, `POST /voice/transcribe`, `GET /voice/status`, `POST /voice/ping`, `POST /voice/unload`, `GET /voice/models`, `POST /voice/turn-check`, `GET /voice/filler` | Speech synthesis, Whisper transcription, engine status, unloading, turn detection, and fillers |
| **Model Hub** | `GET /voice/hub/catalog`, `POST /voice/hub/install/{item_id}`, `POST /voice/hub/repair/{item_id}`, `POST /voice/hub/cancel/{job_id}`, `DELETE /voice/hub/weights/{item_id}`, `GET /voice/hub/jobs/{job_id}/events` | Install, repair, cancel, monitor, and remove optional voice/STT models |
| **Desktop Sensors** | `GET /sensors/context`, `POST /sensors/release-vram` | Music playback metadata, fullscreen game detection, and VRAM release |
| **Vision** | `GET /vision/status`, `POST /vision/local/models`, `POST /vision/local/test`, `GET /vision/active-window`, `POST /vision/extract-pdf` | Local VLM checks, active window detection, and PDF text extraction |
| **Tools (MCP)** | `GET /tools`, `GET /tools/approvals`, `POST /tools/approvals/{approval_id}/approve`, `POST /tools/approvals/{approval_id}/reject` | Registered tools and user approval flow |
| **Sprites** | `GET /sprites/status`, `POST /sprites/import/*`, `POST /sprites/packs/active`, `GET /sprites/template`, `GET /assets/sprites/{pack_id}/{filename}` | Local sprite import and custom pack management |
| **Setup & Backup** | `GET /setup/status`, `PUT /setup/storage`, `GET /setup/backup`, `POST /setup/restore` | Storage settings and `.zip` backup/restore |

---

## Testing & Benchmarks

Run from `server/` with `.venv` active:

```bash
# Unit & integration tests
python -m unittest discover -s tests -p "test_*.py"

# Offline evaluation checks
python scripts/run_evals.py --offline

# Offline latency & health benchmark (writes reports to server/data/benchmarks/)
python scripts/benchmark_amadeus.py --offline

# Live end-to-end benchmark (real API key + optional Qwen3-TTS URL)
python scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"
```
