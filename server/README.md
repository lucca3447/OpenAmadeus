# 🧠 OpenAmadeus Backend Core (`v0.4.0`)

High-performance Python backend server for the **Amadeus System**, orchestrating a **Cognitive Core** (RAM Core Memory, Sleep-Time Consolidation, Bitemporal SQLite + FTS5/ChromaDB Hybrid RRF recall, ACT-R Beliefs, and continuous 3D PAD + Rapport affect), **fail-closed First-Party MCP agentic tools** (`lab_notes` + HTTPS-allowlisted `web_media`), **Smart Turn v3** CPU ONNX turn detection, multi-provider LLM routing, and a 4-stage neural voice cascade with CUDA Graphs acceleration.

---

## ⚡ Architecture Overview & Voice Cascade

The backend operates as a decoupled, fault-tolerant multi-service pipeline:

```text
[ Frontend Client (React 19 / TypeScript / Vite) ]
       │ HTTP /api/chat & /api/tts (Streaming PCM16 / WAV / MP3)
       ▼
[ FastAPI Core Server (:8000) ] ──── (Hybrid RAG: ChromaDB + SQLite)
       │
       ├──► Stage 1: Kurisu Qwen3-TTS 1.7B (:8005 or Colab Cloudflare Tunnel)
       │         ├── Accelerated via faster-qwen3-tts (Static KV Cache + CUDA Graphs)
       │         ├── Latency: ~391 ms TTFA | Speed: 1.92x RTF (NVIDIA L4)
       │         ├── Output: Raw PCM16 streaming (audio/L16;rate=24000)
       │         └── DSP: 120-sample (5 ms) C0 boundary continuity ramp + text sanitization
       │
       ├──► Stage 2: Kokoro-TTS 82M (Local Offline CPU/GPU)
       │         ├── Model: Kokoro-82M (lang_code='p', voice='pf_dora')
       │         ├── Latency: ~80–150 ms | Footprint: ~350 MB RAM/VRAM
       │         └── Optional: Morph speech timbre with Kurisu RVC v2
       │
       ├──► Stage 3: Microsoft Edge-TTS (Universal Zero-Setup Cloud CPU)
       │         ├── Voices: pt-BR-FranciscaNeural, ja-JP-NanamiNeural
       │         ├── Footprint: 0 MB local weights, runs on ANY hardware
       │         └── Optional: Morph speech timbre with Kurisu RVC v2
       │
       └──► Stage 4: Browser Web Speech API Fallback
                 └── Automatic client-side fallback with syllable lip-sync
```

### Key Subsystems:
1. **FastAPI Core Gateway (`:8000`)**:
   - **Cognitive Core & Bitemporal Hybrid RAG (`memory_store.py`, `cognitive/`)**: Persistent **SQLite (WAL + FTS5)** + **ChromaDB** fused with Reciprocal Rank Fusion (`R@1=1.00`), non-destructive bitemporal history (`valid_from`/`valid_to`), ACT-R/Ebbinghaus confidence-weighted Beliefs, RAM-resident 4-block Core Memory (`0 ms` KV-prefix injection), Sleep-Time Consolidation (`CognitiveWorker`), optional Graphiti HTTP bridge, 154 trilingual ChatML exemplars, and a deterministic *Steins;Gate* Lorebook.
   - **3D Continuous Affect Engine (`affect_engine.py`)**: Persistent Pleasure / Arousal / Dominance + Rapport state mapped across 22 canonical expressions with optional bounded prosody modulation.
   - **Fail-Closed MCP Client & First-Party Servers (`services/mcp/`, `core/media_policy.py`)**: Zero-dependency JSON-RPC 2.0 `stdio` & SSRF-guarded HTTP client (with optional `allowed_http_hosts`), bounded `max_steps=3` tool loop, atomic single-use SQLite HITL approvals, local `lab_notes`, and HTTPS-allowlisted `web_media` (`search_wikipedia`, `search_youtube`, `search_music`, `open_media_url` with hybrid HITL/auto-open policy).
   - **Multi-Provider LLM Orchestrator (`services/llm/`)**: Dynamic routing & `.env` failover across **Google Gemini** (`gemini-2.5-flash`, Gemini 3 `thoughtSignature` support), **Groq Cloud LPU**, **OpenRouter Free Tier**, and a local deterministic **Heuristic Offline Simulator**.
   - **Voice, Smart Turn v3 & Micro-Fillers (`voice_service.py`, `turn_detector.py`, `filler_service.py`)**: 4-stage voice fallback cascade, pure-NumPy Whisper log-mel + CPU ONNX `SmartTurnDetector`, and opt-in timbre-isolated disk-cached micro-fillers.

---

## 🎙️ Neural Voice Models & Asset Setup

### 1. Kurisu Qwen3-TTS 1.7B Multilingual — JA / EN / PT-BR (End-to-End Neural Streaming)
* **Hugging Face Repository (Official `v0.3.0`)**: [lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) (extends [starrydark/Makise_Kurisu_Qwen3_TTS](https://huggingface.co/starrydark/Makise_Kurisu_Qwen3_TTS) JA/EN base synthesis with Brazilian Portuguese via bilingual-replay LoRA)
* **Acceleration Engine**: [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (CUDA Graphs + Static KV Cache).
* **Automatic Download**: Weights (~3.8 GB) download automatically on first startup via Hugging Face Hub into `~/.cache/huggingface/hub/`.
* **Manual Offline Clone (Optional)**:
  `server/weights/kurisu_qwen3/` takes precedence over Hugging Face:
  ```bash
  git lfs install
  git clone https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added server/weights/kurisu_qwen3
  ```

### 2. Kurisu RVC v2 (Timbre Morphing)
* **Hugging Face Repository**: [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC)
* **Voice Reference**: Makise Kurisu canonical voice timbre.
* **Weights Directory Layout**:
  ```text
  server/
  └── weights/
      ├── kurisu_rvc/
      │   ├── KurisuRVCv147.pth
      │   └── KurisuRVCv147.index
      └── models/
          ├── hubert_base.pt
          └── rmvpe.pt
  ```

### 3. Kokoro-TTS 82M & Microsoft Edge-TTS
* **Kokoro-TTS**: 82M open-weight model ([hexgrad/kokoro](https://github.com/hexgrad/kokoro)), providing instant offline synthesis.
* **Edge-TTS**: Zero configuration required, 100% free cloud neural synthesis.

---

## 🛠️ Installation & Execution

### 1. Core Server Setup (Universal — Any Machine)

```powershell
# Windows (PowerShell):
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py  # or: python -m uvicorn main:app --reload --port 8000

# Linux / macOS:
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py  # or: python -m uvicorn main:app --reload --port 8000
```
Interactive OpenAPI / Swagger docs are available at `http://localhost:8000/docs`.

---

### 2. Real-Time Qwen3-TTS Execution

#### Option A: Google Colab Remote GPU Worker (Recommended)
1. Open `notebooks/Amadeus_Qwen3_TTS_Colab.ipynb` in Google Colab (select **NVIDIA L4** or **A100**).
2. Run all cells to install pinned dependencies (`transformers==5.15.1`, `faster-qwen3-tts`), capture CUDA Graphs, and expose the Cloudflare Tunnel URL.
3. Configure the public URL in OpenAmadeus Settings (⚙️) or set `QWEN_REMOTE_URL` in `server/.env`.

#### Option B: Local NVIDIA GPU Worker (`:8005`)
> Isolated in `.venv-qwen` because `faster-qwen3-tts` pins `transformers==5.15.1` (override via `QWEN_PYTHON`; optional isolated RVC via `.venv-rvc` or `RVC_PYTHON`).
```powershell
# Windows (PowerShell):
cd server
python -m venv .venv-qwen
.\.venv-qwen\Scripts\Activate.ps1
pip install -r requirements-qwen.txt
python -m app.services.qwen_tts.qwen_worker

# Linux:
cd server
python3 -m venv .venv-qwen
source .venv-qwen/bin/activate
pip install -r requirements-qwen.txt
python -m app.services.qwen_tts.qwen_worker
```

---

## 📡 Key REST Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Core gateway health, uptime, ChromaDB vector count, `.env` provider detection, and subsystem status |
| `/api/metrics` | `GET` | Rolling (`p50`/`p95`) chat/RAG/LLM/TTS/Cognitive/MCP/Smart-Turn latency telemetry and counters |
| `/api/metrics/reset` | `POST` | Resets in-memory runtime metrics counters and rolling buffers |
| `/api/chat` | `POST` | Turn execution with Hybrid RAG, PAD affect, bounded MCP tool loop, and per-turn `metrics` |
| `/api/chat/stream` | `POST` | Sentence-level SSE streaming (`meta` -> `tool_status` / `tool_approval_required` -> `sentence*` -> `done`) |
| `/api/tts` | `POST` | Universal speech synthesis (`audio/L16;rate=24000` PCM stream, `audio/wav`, or `audio/mpeg`) emitting `X-TTS-*` headers |
| `/api/voice/turn-check` | `POST` | Smart Turn v3 CPU ONNX semantic end-of-turn check on trailing 16 kHz PCM16 audio (`<= 8 s`) |
| `/api/voice/filler` | `GET` / `POST /warm` | Timbre-isolated disk-cached vocal micro-fillers (`204` on miss) |
| `/api/voice/status` | `GET` | Real-time diagnostics across Remote Qwen3, Local Qwen3 (`:8005`), Kokoro, RVC v2, and Smart Turn v3 |
| `/api/voice/ping` | `POST` | Probes Qwen3-TTS worker `/health` and measures round-trip latency + VRAM |
| `/api/voice/models` | `GET` | Lists discovered RVC checkpoints, Kokoro voices, and Edge-TTS voices |
| `/api/core-memory` | `GET` / `PUT` / `DELETE` | RAM-resident 4-block Core Memory inspection and editing |
| `/api/affect` | `GET` / `POST /reset` | 3D PAD + Rapport affective state readout and recalibration |
| `/api/tools` | `GET` | Lists connected MCP servers and registered tools with policy risk levels |
| `/api/tools/approvals` | `GET` / `POST /{id}/approve` / `POST /{id}/reject` | Atomic single-use SQLite HITL approval queue with natural confirmation |
| `/api/memories` | `GET` / `POST` / `DELETE` | Bitemporal episodic memory & Beliefs inspection and management |
| `/api/sessions` | `GET` / `POST` / `DELETE` | Conversation session persistence and history retrieval |

---

## 🧪 Automated Testing, Evals & Benchmarks

Execute the backend test suite (`142` tests):
```bash
python -m unittest discover -s tests -p "test_*.py"
```

Run automated offline evaluation gates (`server/evals/golden_dataset.json`):
```bash
python scripts/run_evals.py --offline
```

Run the unified latency & functioning benchmark CLI (writes JSON + Markdown reports to `server/data/benchmarks/`):
```bash
# Deterministic offline suite (health, RAG p50/p95 & hit rate, offline chat/SSE, metrics API)
python scripts/benchmark_amadeus.py --offline

# Live E2E suite (cold vs. warm LLM + remote/local Qwen3-TTS streaming, acoustic DSP & barge-in)
python scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"
```
