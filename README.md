# OpenAmadeus Companion

A full-stack, modular **trilingual (Japanese / English / Brazilian Portuguese)** multimodal conversational AI runtime inspired by the **Amadeus System** from *Steins;Gate 0*. It features a **Cognitive Core** (RAM Core Memory, asynchronous Sleep-Time Consolidation, bitemporal SQLite + FTS5/ChromaDB Hybrid RRF recall, ACT-R Beliefs, and a 3D PAD + Rapport affective engine), **fail-closed First-Party MCP agentic tools** (local Lab Notes + allowlisted HTTPS Wikipedia, YouTube & Music search/open with HITL approvals), **Smart Turn v3** CPU ONNX semantic end-of-turn detection, interactive visual novel sprite animations (with a copyright-safe procedural holographic silhouette fallback), F1/F2 spectral formant lip-sync, Silero neural VAD, real-time HTML5 Canvas oscilloscope telemetry, ultra-low-latency neural voice cloning (**Kurisu Qwen3-TTS Multilingual with CUDA Graphs**, **Kokoro-TTS 82M**, **Microsoft Edge-TTS**, and **Kurisu RVC v2**), and fault-tolerant multi-provider LLM orchestration.

[![Version](https://img.shields.io/badge/version-0.6.0-blue.svg)](https://semver.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0.html)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qwen3-TTS](https://img.shields.io/badge/Qwen3--TTS-JA_%7C_EN_%7C_PTBR_1.7B-624AFF)](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added)
[![Faster-Qwen3-TTS](https://img.shields.io/badge/CUDA_Graphs-~391ms_TTFA-00C853)](https://github.com/andimarafioti/faster-qwen3-tts)
[![Silero VAD](https://img.shields.io/badge/Silero_VAD-ONNX_Web-0097A7)](https://github.com/snakers4/silero-vad)
[![Kokoro-TTS](https://img.shields.io/badge/Kokoro--TTS-82M_Offline-FF9800)](https://github.com/hexgrad/kokoro)
[![Kurisu-RVC](https://img.shields.io/badge/RVC_v2-Kurisu--RVC-FF6B6B)](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_RAG-orange)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

## 📸 Interface & Demonstrations

| Conversational HUD & Active Sprite | Immersive Japanese Visual Novel Call Mode |
| :---: | :---: |
| ![Chat Interface - Workbench HUD](docs/screenshots/01_workbench_terminal_hud.png)<br><sub>*Workbench HUD showing decoupled UI & Conversation languages (`UI: EN` / `TALK: PT` / `JP VOICE`), Silero VAD badge, and audio-reactive Kurisu sprite*</sub> | ![Visual Novel Call Mode (JA)](docs/screenshots/02_call_mode_visual_novel.png)<br><sub>*Full-screen Visual Novel call mode in Japanese (`UI: JA` / `対話: JA`) with Silero VAD listening and canonical dialogue cadence*</sub> |

| Cortex & Trilingual Synaptic Inspector (JA / EN / PT) | Multilingual Voice & Neural TTS Settings |
| :---: | :---: |
| ![Cortex & Synaptic Inspector](docs/screenshots/03_cortex_synaptic_inspector.png)<br><sub>*Japanese UI Synaptic Inspector displaying ChromaDB vector memories with trilingual JA/EN/PT retrieval tags and SQLite session counts*</sub> | ![System Settings Modal](docs/screenshots/06_settings_neural_voice_tts.png)<br><sub>*Independent Interface vs. Conversation language controls, Japanese Voice + Translated Subtitles toggle, and Qwen3-TTS 1.7B streaming*</sub> |

<p align="center">
  <img src="docs/screenshots/05_settings_llm_credentials.png" alt="Cortex LLM Credentials & Impatience Telemetry" width="760">
  <br>
  <em>Cortex Configuration Modal — Multi-provider LLM routing (Groq, Gemini, OpenRouter), strict model pinning, and 2-stage contextual impatience telemetry.</em>
</p>

## 🔬 Overview

**OpenAmadeus Companion** ([lucca3447/OpenAmadeus](https://github.com/lucca3447/OpenAmadeus)) recreates the digitalized persona and consciousness of the neuroscientist character **Makise Kurisu**  using strict natural language system directives, episodic semantic memory retrieval, and synchronized audiovisual rendering.

### Core Highlights

- **Turnkey Desktop Shell (Electron), 1-Click Voice/STT Hub & VN Sprite Studio (`v0.6.0`)**: Windows desktop shell (`electron/` + `electron-builder`) with managed Python sidecar (`uv.exe` bootstrap, `AMADEUS_PARENT_PID` watchdog + `taskkill /T /F` for zero orphan GPU processes), loopback `same-site` UI server, System Tray, Always-on-Top Floating Mascot with click-through watchdog, native screen capture (`desktopCapturer`), and Global Push-to-Talk (`Ctrl+Shift+Space`); 4-step First-Run Onboarding Wizard, System Doctor, and SQLite/ChromaDB `.zip` Backup/Restore; 1-click **Voice & STT Model Hub** (trilingual CPU **Kokoro ONNX**, offline CPU **faster-whisper**, unified `.venv-gpu` for **Qwen3-TTS + RVC v2**, mutual VRAM unload, Colab circuit-breaker, and custom weights disk picker); and legal pure-Python **VN Sprite Studio** extracting all 174 canonical `CRS_J*` sprites directly from your local Steam *STEINS;GATE 0* `chara.mpk` (~9s, ~19.6 MB), plus Custom Avatar Packs with downloadable `.zip` template and Amadeus Hologram v2.
- **3-Tier Multimodal Vision (Screen + Camera + Files) & Privacy-First Co-Pilot (`v0.5.0`)**: Live Screen (`getDisplayMedia`) and Webcam (`getUserMedia`) perception in both Workbench and Visual Novel Call Mode, `Ctrl+V` / Drag & Drop images, code, and PDFs (`pypdf`), auto-promoted Cloud Vision (`Gemini Flash`, `Groq Llama 4 Scout`, `OpenRouter Gemma 4`) + 100% private Local VLM via **Ollama / LM Studio**, first-time per-provider Cloud consent gate, automatic secret redaction, sensitive-window auto-pause, and opt-in Canvas-Diff Proactive Co-Pilot (`[NO_COMMENT]`).
- **Cognitive Core, Bitemporal Hybrid RAG & 3D PAD Affect Engine (`v0.4.0`)**: RAM-resident 4-block Core Memory (`0 ms` KV-prefix injection), Sleep-Time Consolidation (`CognitiveWorker`), SQLite FTS5 + ChromaDB Reciprocal Rank Fusion, ACT-R/Ebbinghaus Beliefs, optional Graphiti bridge, and continuous 3D **PAD + Rapport** emotional continuity with toggleable HUD visibility.
- **Fail-Closed MCP Agentic Tooling & Safe `web_media` Server (`server/app/services/mcp/`)**: Zero-dependency JSON-RPC 2.0 `stdio` & SSRF-guarded Streamable HTTP client (`allowed_http_hosts`), atomic SQLite HITL approval cards, local `lab_notes`, and first-party HTTPS-allowlisted `web_media` (`search_wikipedia`, `search_youtube`, `search_music`, `open_media_url` with hybrid HITL/auto-open toggle).
- **Smart Turn v3 Semantic End-of-Turn & Opt-In Cached Micro-Fillers**: Pure-NumPy Whisper log-mel + CPU ONNX `pipecat-ai/smart-turn-v3` holding mid-sentence pauses in Hands-Free VAD (`POST /api/voice/turn-check`) plus timbre-isolated disk-cached micro-fillers (`Setup → VOICE`, default OFF).
- **4-Stage Universal Voice Engine Cascade (`server/app/services/voice_service.py`)**:
- **Real-Time PCM16 Streaming & Web Audio DSP Chain**
- **Visual State Machine, F1/F2 Formant Lip-Sync & Audio-Reactive HUD**
- **Neural Silero VAD, Hands-Free Voice Call & Real Barge-In (`src/services/speechService.ts`)**:
- **Trilingual Experience (PT-BR / EN / JA) & Canonical Japanese Voice Mode (`canonicalJpVoice`)**:
- **Temporal Hiatus Telemetry ($\Delta t$), Live Call Greeting & End-of-Call Summarization**:
- **Dynamic Few-Shot RAG, Canonical Lorebook & Episodic Memory (`server/training/` & [ChromaDB](https://www.trychroma.com/))**:
- **Multi-Provider LLM Orchestration (`server/app/services/llm/`)**:

## 💻 Universal Hardware Compatibility & Benchmarks

OpenAmadeus scales from CPU-only laptops to local NVIDIA GPUs and free/low-cost Google Colab workers:

| Tier / Engine | Execution Mode | Hardware / VRAM | First Audio (TTFA) | Speed (RTF) | Notes & Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Edge-TTS** *(Universal)* | Cloud Neural Stream | **Any PC / Laptop (0 GB VRAM)** | ~400–900 ms | > 3.00x | Zero downloads required; works out-of-the-box on Windows, macOS, and Linux |
| **Tier 2: Kokoro-TTS 82M** *(Offline)* | Local CPU / GPU | **CPU or GPU (~350 MB RAM/VRAM)** | ~80–300 ms | > 2.50x | 100% offline PT-BR synthesis (`pf_dora`), zero cloud dependency |
| **Tier 3: Kokoro / Edge + RVC v2** | Local Timbre Morph | **NVIDIA GPU (~2–4 GB VRAM FP16)** | ~800–1,500 ms | ~1.50x | Converts Kokoro or Edge speech into Kurisu's canonical acoustic timbre (`KurisuRVCv147`) |
| **Tier 4: Qwen3-TTS (`faster`)** | **Streaming PCM16 (CUDA Graphs)** | **Colab L4/A100 or Local GPU (~4–6 GB VRAM)** | **~391 ms** | **1.92x** *(L4)* | End-to-end Kurisu synthesis with natural sighs, calibrated cadence, and pure-weight SFT stability |
| **Tier 4 (Legacy): Qwen3-TTS (`stock`)** | Batch WAV (Dynamic Cache) | NVIDIA GPU (~6 GB VRAM) | ~14,000–20,000 ms | ~0.44x | Fallback batch mode when `faster-qwen3-tts` is disabled (`QWEN_BACKEND=stock`) |

### 📈 Measured Performance, Evals & Optimization Gains (`v0.3.2` → `v0.4.0`)

Empirical runtime measurements collected with OpenAmadeus' built-in telemetry (`/api/metrics`), [server/scripts/benchmark_amadeus.py](server/scripts/benchmark_amadeus.py), and [server/scripts/run_evals.py](server/scripts/run_evals.py):

#### `v0.4.0` Automated Eval Gates & Test Suite (`feat/v040-cognitive-core`)

| Gate / Suite | Status | Measured Result |
| :--- | :--- | :--- |
| **Backend Automated Tests (`unittest`)** | **PASS** | **`142/142`** passing (`~46–50 s`) covering Cognitive Core, Bitemporal FTS5+RRF, PAD Affect, MCP/HITL, `web_media`, Smart Turn v3 & Voice Resilience |
| **Offline RAG Hybrid Eval (`rag_retrieval`)** | **PASS** | **`R@1 = 1.00`**, **`R@K = 1.00`**, **`MRR = 1.00`**, **`FP_Rej = 1.00`** (`~20.5 ms` avg; up from `R@1 = 0.83` vector-only baseline) |
| **Lorebook / Hygiene / MCP Safety / Cognitive** | **PASS** | Lorebook **`6/6`**, Hygiene **`8/8`**, MCP Safety **`7/7`**, Cognitive Consolidation **`5/5`** (`0` regressions vs. baseline) |
| **Offline Benchmark (`benchmark_amadeus.py`)** | **PASS (`5/5`)** | RAG uncached `p50 = 16.8 ms`, RAG cached `p50 = 9.3 ms`, `/api/chat` `p50 = 39.7 ms`, `/api/chat/stream` `p50 = 39.9 ms` |

#### Persistent ONNX, Non-Blocking RAG & Honest Uncached Benchmarks (`v0.3.2` → `v0.3.3`)

| Metric | Before (`v0.3.2`) | After (`v0.3.3`) | Measured Gain |
| :--- | ---: | ---: | :--- |
| **Gateway `/api/health` (`p50` / `p95`)** | `20.2 / 135.3 ms` | **`7.9 / 11.0 ms`** | **`2.6×` faster `p50`**, `12.3×` lower `p95` |
| **ONNX Warm-up (`onnx_warmup_ms`)** | `37,427.6 ms` *(1st probe)* | **`204.5 ms`** | Persistent `ONNXMiniLM_L6_V2` session kept warm in RAM |
| **RAG Uncached Query (`rag_cold_query_ms`, `p50` / `p95`)** | `389.6 / 28,170.6 ms` | **`9.7 / 13.4 ms`** | **`40×` faster `p50`** (single-query dynamic padding + zero `collection.get()`) |
| **RAG Cached Query (`rag_cached_ms`, LRU hit, `p50` / `p95`)** | *—* | **`5.1 / 5.4 ms`** | Sub-6 ms HNSW lookup on repeated prompts |
| **Offline `/api/chat` (`100%` uncached, `p50` / `p95`)** | `96.7 / 448.5 ms` *(with LRU hits)* | **`34.6 / 39.2 ms`** | Measured on unique uncached utterances (`_embed_cache.clear()`) |
| **Offline `/api/chat/stream` (`100%` uncached, `p50` / `p95`)** | `87.7 / 420.2 ms` *(with LRU hits)* | **`35.4 / 38.9 ms`** | Non-blocking `asyncio.to_thread` + single SQLite connection per turn |
| **Backend Unit Tests (`88` tests)** | `71.66 s` | **`21.06 s`** | **`3.4×` faster** full suite |

#### Cold-Start & Backend Pipeline (`v0.3.1` → `v0.3.2`)

| Metric | Before (`v0.3.1`) | After (`v0.3.2`) | Measured Gain |
| :--- | ---: | ---: | :--- |
| **First Turn (`Cold` end-to-end, live)** | `29,353 ms` | **`2,016–2,971 ms`** | **~10×–14.5× faster** (background ONNX warm-up eliminates ~27.7 s stall) |
| **LLM Model Discovery (`GET /models`, warm `p50`)** | `365–432 ms` | **`0 ms`** | **Eliminated** (10-min TTL cache + keep-alive `httpx` client) |
| **RAG ONNX Embeddings per Turn** | `4×` | **`1×`** | **-75% CPU** (LRU single-embedding reuse across canonical, learned & 154 exemplars) |
| **Offline `/api/chat` (`p50`)** | `369.2 ms` | **`96.7 ms`** | **`3.8×` faster** |
| **Offline `/api/chat/stream` (`p50`)** | `693.6 ms` | **`87.7 ms`** | **`7.9×` faster** |

#### Live Pipeline Breakdown (`v0.3.2`, Groq LPU + Remote Colab Qwen3-TTS Tunnel, `cuda:0` 4,247 MB VRAM)

| Stage / Test Case | First Byte / TTFA | Speed / Duration | Reliability & DSP Notes |
| :--- | :--- | :--- | :--- |
| **Gateway `/api/health`** | `4.3 ms` (`p50: 5.9 ms`) | — | Fast `SELECT COUNT(*)` SQLite + ChromaDB probe |
| **Qwen3-TTS Stream — PT-BR (`tsundere`)** | **`826.5 ms`** | **`1.52×`** (`5.76 s` audio in `3.78 s`) | `6.8×` lower TTFA than batch WAV (`5,599.6 ms`, `0.90×`) |
| **Qwen3-TTS Stream — EN (`analytical`)** | **`810.4 ms`** | **`1.46×`** (`4.24 s` audio in `2.91 s`) | Clean F0 (`273 / 389 Hz`), zero truncations |
| **Qwen3-TTS Stream — JA (`annoyed`)** | **`1,422.2 ms`** | **`1.12×`** (`3.52 s` audio in `3.15 s`) | High-energy expressiveness (`F0 462 / 600 Hz`) |
| **Live Multi-Turn Session (`5–12` turns)** | `LLM 1st Sent p50: ~1,946–2,016 ms` | `TTS TTFB p50: 854–1,335 ms` (`1.5×–1.6×`) | `Discovery p50: 0 ms` • `0` PCM underruns • `0` errors/fallbacks |
| **Barge-In / Mid-Stream Abort** | Immediate cancel | Instant recovery | `PASS` — worker `/health` stays `ready` after mid-stream disconnect |

> Reproduce locally via `python server/scripts/benchmark_amadeus.py --offline` / `--live` or inspect live per-turn waterfalls in **Setup → SYSTEM**.

## 🏛️ System Architecture & DSP Pipeline

```mermaid
flowchart TD
    subgraph Client["Frontend — React 19 / TypeScript / Vite (:5173)"]
        UI["HUD, ChatFeedStream, SettingsModal & Trilingual i18n (PT/EN/JA)"]
        SpriteEngine["AmadeusSpriteView (174 Sprite Pack / F1-F2 Formant Lip-Sync / Hologram)"]
        Oscilloscope["AudioOscilloscope (HTML5 Canvas FFT)"]
        MicVAD["Silero VAD v5 (@ricky0123/vad-web ONNX) + Groq Whisper STT"]
        Reader["speechService.ts: PCM16 Stream Reader + SentenceSpeaker"]
        DSP["Web Audio DSP: Jitter (+240ms) -> Make-up Gain (1.65x) -> Compressor (-20dB) -> AnalyserNode"]
        UI --> Reader
        MicVAD --> UI
        Reader --> DSP
        DSP --> SpriteEngine
        DSP --> Oscilloscope
    end

    subgraph Server["Backend — FastAPI Core Gateway (:8000)"]
        Router["API v1 Router (/chat, /chat/stream, /tts, /memories, /sessions)"]
        Orchestrator["Multi-Provider LLM Orchestrator + Trilingual Lorebook"]
        EmotionParser["Emotion Tag Parser, SentenceStream & clean_text_for_tts"]
        VoiceManager["voice_service.py (4-Stage Fallback Controller)"]
        Router --> Orchestrator
        Router --> VoiceManager
        Orchestrator --> EmotionParser
        EmotionParser --> VoiceManager
        VoiceManager -- "StreamingResponse (audio/L16, WAV, MP3)" --> Reader
    end

    subgraph VoiceEngines["Modular Voice Synthesis Engines"]
        QwenWorker["Kurisu Qwen3-TTS Multilingual (JA/EN/PT-BR, :8005 or Colab) — FasterQwen3TTS + C0 Ramp"]
        KokoroEngine["Kokoro-TTS 82M (lang_code='p', voice='pf_dora')"]
        EdgeTTS["Microsoft Edge-TTS (pt-BR / en-US / ja-JP)"]
        RVCWorker["Kurisu RVC v2 Pipeline (KurisuRVCv147 + HuBERT/JP-HuBERT + RMVPE)"]
        VoiceManager --> QwenWorker
        VoiceManager --> KokoroEngine
        VoiceManager --> EdgeTTS
        KokoroEngine -. "use_rvc=True" .-> RVCWorker
        EdgeTTS -. "use_rvc=True" .-> RVCWorker
        QwenWorker -- "audio/L16;rate=24000 (PCM Stream)" --> VoiceManager
        RVCWorker -- "audio/wav" --> VoiceManager
        KokoroEngine -- "audio/wav" --> VoiceManager
        EdgeTTS -- "audio/mpeg" --> VoiceManager
    end

    subgraph Persistence["Hybrid Memory & Fine-Tuning Layer"]
        SQLite[("SQLite: amadeus.db + End-of-Call Summaries")]
        ChromaDB[("ChromaDB: memory_db + 154 Trilingual Few-Shot Dialogues")]
    end

    subgraph ExternalLLMs["LLM Inference Providers"]
        Gemini["Google Gemini 2.5 Flash"]
        Groq["Groq LPU (Llama 3.3 70B / Qwen 3.8)"]
        OpenRouter["OpenRouter Free Tier (Gemma 4 / Nemotron)"]
        OfflineSim["Local Heuristic Offline Simulator"]
    end

    UI -- "POST /api/chat & /api/tts" --> Router
    Orchestrator <--> SQLite
    Orchestrator <--> ChromaDB
    Orchestrator --> Gemini
    Orchestrator --> Groq
    Orchestrator --> OpenRouter
    Orchestrator --> OfflineSim
```

## 🎙️ Neural Voice Models & Asset Setup

Switch between voice engines dynamically at runtime via the in-app **Settings Modal (⚙️)**:

### 1. Kurisu Qwen3-TTS 1.7B Multilingual — JA / EN / PT-BR (End-to-End Neural Streaming)
- **Hugging Face Checkpoint (Official `v0.3.0`)**: [lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) — extends `starrydark/Makise_Kurisu_Qwen3_TTS` / [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (native Japanese & English) by adding Brazilian Portuguese (`vn_only ep2` bilingual-replay LoRA via [notebooks/Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb](notebooks/Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb)), keeping speaker ID `kurisu` intact across all 3 languages.
- **Acceleration Runtime**: [andimarafioti/faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (captures the 28-layer Talker and 15-step Code Predictor into static-cache CUDA Graphs, cutting per-step latency from ~330 ms to ~54 ms).
- **Automatic Weight Caching**: Weights (~3.8 GB) are downloaded automatically on first startup into `~/.cache/huggingface/hub/` (controlled by `QWEN_MODEL_ID`).
- **Manual Offline Clone (Optional)**:
  `server/weights/kurisu_qwen3/` overrides the Hugging Face download when present:
  ```bash
  git lfs install
  git clone https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added server/weights/kurisu_qwen3
  ```

### 2. Kurisu RVC v2 (Retrieval-based Voice Conversion)
- **Hugging Face Checkpoint**: [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC) (`KurisuRVCv147.pth` + `KurisuRVCv147.index`).
- **Pipeline Features**: Supports configurable consonant `protect` (`rvcProtect`), RMS envelope matching, and auto-detection of Japanese HuBERT (`yky-h/japanese-hubert-base`) checkpoints via `transformers`.
- **Directory Layout**: Place `KurisuRVCv147.pth` and `KurisuRVCv147.index` inside `server/weights/kurisu_rvc/`:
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

### 3. Visual Novel Sprite Pack Setup (Optional)
To respect intellectual property, commercial *Steins;Gate* game assets are not distributed in this repository. OpenAmadeus includes a fully functional **procedural holographic silhouette** (`AmadeusSpriteView.tsx`) out of the box, requiring zero external assets.

If you wish to enable the authentic 174-sprite visual novel expressions locally:
- **Method A (Official Steam Extraction)**: Extract `chara.mpk` from your purchased Steam/GOG copy of *Steins;Gate 0* using open-source extraction tools such as [GARbro](https://github.com/morkt/GARbro).
- **Method B (Community Preservation Reference)**: Consult the educational sprite sheet archive on [The Spriters Resource (Asset #108143)](https://www.spriters-resource.com/pc_computer/steinsgate0/asset/108143/).

To automatically unpack and verify your assets into `public/assets/sprites/kurisu/`, run:
```bash
# Automated import from a downloaded .zip or folder:
python scripts/setup_sprites.py --import "path/to/archive.zip"

# Or verify existing assets in public/assets/sprites/kurisu/:
python scripts/setup_sprites.py
```


## 🚀 Quick Start Guide (Native — Recommended)

> **Recommended:** Running OpenAmadeus natively is the primary, best-supported setup — especially for local NVIDIA GPU workloads (Qwen3-TTS, RVC v2, and local LLMs) with zero container passthrough overhead. Docker is available below only as an optional CPU/Cloud-mode convenience.

### Prerequisites
- **Node.js**: v18.0.0+ (v20+ recommended)
- **Python**: 3.10+
- **GPU (Optional)**: NVIDIA GPU (CUDA 12.4+) or a Google Colab session (L4/A100 recommended).

### Step 1: Launch Frontend (`:5173`)

```bash
npm install   # postinstall automatically copies Silero VAD ONNX & WASM assets to public/vad/
npm run dev
```
The visual novel interface will be live at **`http://localhost:5173`**.

### Step 2: Launch Core [FastAPI](https://fastapi.tiangolo.com/) Backend (`:8000`)

```powershell
# Windows (PowerShell):
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000  # or: python main.py

# Linux / macOS:
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000  # or: python main.py
```
Interactive Swagger API documentation is available at **`http://localhost:8000/docs`**.

### Step 3: Enable Real-Time Kurisu Qwen3-TTS (Google Colab or Local GPU)

#### Option A: Remote Google Colab GPU Worker (Recommended — Zero Local VRAM Needed)
1. Upload or open `notebooks/Amadeus_Qwen3_TTS_Colab.ipynb` in Google Colab and select the **NVIDIA L4** (best cost/latency ratio) or **A100** runtime.
2. Execute the cells. The notebook automatically installs `sox`, pins `transformers==5.15.1`, installs [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts), captures CUDA Graphs, warms up the Mimi audio decoder, and prints a public **Cloudflare Tunnel URL** (`https://*.trycloudflare.com`).
3. Open **Settings (⚙️)** in OpenAmadeus, select **Qwen3-TTS (Remote Colab)**, and paste the tunnel URL (or set `QWEN_REMOTE_URL` in `server/.env`).

#### Option B: Local NVIDIA GPU Worker (`:8005`)
> Uses a separate `.venv-qwen` because `faster-qwen3-tts` pins `transformers==5.15.1` (`requirements-qwen.txt`).
```powershell
cd server
python -m venv .venv-qwen
.\.venv-qwen\Scripts\Activate.ps1  # Linux/macOS: source .venv-qwen/bin/activate

# Install CUDA PyTorch + pinned Qwen3-TTS streaming dependencies
pip uninstall -y qwen-tts
pip install -r requirements-qwen.txt

# Launch worker (auto-detected by FastAPI on port 8005 if server/.venv-qwen exists; override via QWEN_PYTHON)
python -m app.services.qwen_tts.qwen_worker
```

## 🧠 Kurisu Fine-Tuning & Dynamic Few-Shot RAG Pack (`server/training/`)

The `server/training/` directory ships with a complete persona alignment toolkit:
- **Automatic Dynamic Few-Shot RAG (Zero Setup)**: On startup, `memory_store.py` indexes `kurisu_finetuning_dataset_enhanced.jsonl` (**154 curated PT-BR / EN / JA ChatML dialogue exemplars** with `<!--emotion:...-->`, `<!--pose:...-->`, `<!--camera:...-->`, and `<!--remember:...-->` tags) into [ChromaDB](https://www.trychroma.com/) with hash-based auto-resync, injecting the most semantically relevant canon responses in the active language into every LLM prompt.

<p align="center">
  <img src="docs/screenshots/04_cortex_memory_injection.png" alt="Synaptic Memory Block Injection" width="880">
  <br>
  <em>Cortex Synaptic Injector — Injecting structured episodic memories into ChromaDB with cognitive domains, emotional valence, and lexical triggers.</em>
</p>
- **Local Ollama Model Creation**:
  ```bash
  cd server/training
  ollama create amadeus-kurisu -f Modelfile
  ollama run amadeus-kurisu
  ```
- **15-Minute Unsloth LoRA Fine-Tuning**: Use `server/training/unsloth_finetuning.py` on a free Google Colab T4 GPU to train and export custom GGUF weights.

## 🐳 Docker Deployment (Optional — CPU / Cloud Mode)

> **Optional alternative:** Docker is provided only as a convenience for **CPU / Zero-VRAM** setups (`amadeus-frontend` on Nginx `:5173` + `amadeus-backend` on [FastAPI](https://fastapi.tiangolo.com/) `:8000` with SQLite, ChromaDB, Cloud LLMs, Remote Colab Qwen3-TTS, and Edge-TTS). For local GPU acceleration (Qwen3-TTS / RVC v2), use the **Native Quick Start** above.

```bash
docker compose up --build -d
```

## ⚙️ Configuration & REST API Reference

### LLM Providers (Configurable in Settings ⚙️ or Environment)

| Provider | Key Format | Supported / Default Models | Dashboard |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `AIzaSy...` | `gemini-2.5-flash`, `gemini-1.5-flash` | `aistudio.google.com` |
| **Groq Cloud LPU** | `gsk_...` | `llama-3.3-70b-versatile`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b` | `console.groq.com` |
| **OpenRouter** | `sk-or-...` | `google/gemma-4-31b-it:free`, `nvidia/nemotron-3.5-lightning:free` | `openrouter.ai` |
| **Offline Simulator** | *None* | Deterministic Heuristic Persona Simulator | *100% Offline* |

### Primary Backend Endpoints (`http://localhost:8000`)

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Core gateway health, uptime, ChromaDB vector count, `.env` provider detection, and subsystem status |
| `/api/metrics` | `GET` | Rolling (`p50`/`p95`) chat/RAG/LLM/TTS/Cognitive/MCP/Smart-Turn latency telemetry and reliability counters |
| `/api/metrics/reset` | `POST` | Resets in-memory runtime metrics counters and rolling buffers (useful between benchmark runs) |
| `/api/chat` | `POST` | Conversational turn execution with Hybrid RAG, PAD affect, bounded MCP tool loop, and per-turn `metrics` |
| `/api/chat/stream` | `POST` | Sentence-level SSE streaming (`meta` -> `tool_status` / `tool_approval_required` -> `sentence*` -> `done`) |
| `/api/tts` | `POST` | Universal speech synthesis (`audio/L16;rate=24000` PCM stream, `audio/wav`, or `audio/mpeg`) emitting `X-TTS-*` headers |
| `/api/voice/turn-check` | `POST` | Smart Turn v3 CPU ONNX semantic end-of-turn classification on trailing 16 kHz PCM16 audio (`<= 8 s`) |
| `/api/voice/filler` | `GET` / `POST /warm` | Timbre-isolated disk-cached vocal micro-fillers (`204` on cache miss; opt-in via `Setup → VOICE`) |
| `/api/voice/status` | `GET` | Real-time diagnostics across Remote Qwen3, Local Qwen3 (`:8005`), Kokoro, RVC v2, and Smart Turn v3 |
| `/api/voice/ping` | `POST` | Probes Qwen3-TTS worker `/health` and measures round-trip latency + allocated VRAM |
| `/api/voice/models` | `GET` | Lists discovered RVC checkpoints, Kokoro voices (`pf_dora`), and Edge-TTS voices |
| `/api/core-memory` | `GET` / `PUT` / `DELETE` | RAM-resident 4-block Core Memory inspection and manual editing |
| `/api/affect` | `GET` / `POST /reset` | Continuous 3D PAD + Rapport affective state readout and PAD recalibration |
| `/api/tools` | `GET` | Lists connected MCP servers and registered tools with `read_only` / `mutating` / `blocked` policy levels |
| `/api/tools/approvals` | `GET` / `POST /{id}/approve` / `POST /{id}/reject` | Atomic single-use SQLite HITL approval queue with natural spoken confirmation |
| `/api/memories` | `GET` / `POST` / `DELETE` | Bitemporal episodic memory & Beliefs inspection and management (SQLite FTS5 + ChromaDB) |
| `/api/sessions` | `GET` / `POST` / `DELETE` | Conversation session persistence and history retrieval |
| `/api/vision/status` | `GET` | Reports vision limits, `pypdf` & window-sensor availability, and `.env` Cloud vision providers |
| `/api/vision/local/models` | `POST` | SSRF-guarded model discovery for local Ollama / LM Studio OpenAI-compatible VLM endpoints |
| `/api/vision/local/test` | `POST` | 1-click 1×1 PNG multimodal probe verifying local VLM image inference & latency |
| `/api/vision/active-window` | `GET` | Opt-in Tier-3 active window title readout (automatically masks sensitive windows to `null`) |
| `/api/vision/extract-pdf` | `POST` | Bounded pure-Python `pypdf` text extraction with automatic secret redaction for all 3 tiers |

### 👁️ 1-Minute Vision Setup (Cloud Zero-Setup or 100% Private Local Ollama)
1. **Option A — Zero-Setup Cloud (Default):** If you already have a free **Gemini**, **Groq**, or **OpenRouter** key configured, click the **Screen** or **Camera** button in the chat bar (or paste a screenshot with `Ctrl+V`). OpenAmadeus asks for explicit first-time consent per Cloud provider and automatically routes only visual turns to a vision-capable model while keeping your fast text model intact.
2. **Option B — 100% Private Local VLM (Ollama / LM Studio):**
   ```bash
   ollama pull qwen2.5vl:7b   # or: ollama pull gemma3:4b (lighter ~4 GB VRAM)
   ```
   Open **Setup → VISION**, select **Local VLM**, click **Detect Models**, and click **Test Vision** — no frames ever leave your machine.

## 📁 Repository Structure

```text
OpenAmadeus/
├── notebooks/
│   ├── Amadeus_Qwen3_TTS_Colab.ipynb      # Remote Colab GPU worker (FasterQwen3TTS + Cloudflare Tunnel)
│   ├── Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb  # LoRA training notebook adding PT-BR while preserving JA/EN
│   └── spike_faster_qwen3.py              # TTFA/RTF benchmark & audio parity validation script
├── public/
│   ├── amadeus-icon.svg                   # Application vector emblem
│   ├── vad/                               # Local Silero VAD ONNX & ONNX Runtime WASM assets (postinstall)
│   └── assets/sprites/kurisu/             # Local destination for optional 174 sprite PNGs (gitignored)
├── scripts/
│   ├── copy-vad-assets.mjs                # Copies @ricky0123/vad-web & onnxruntime-web files to public/vad/
│   ├── eval_emotion_fidelity.py           # Emotion/tag fidelity evaluation helper
│   ├── optimize_sprites.py                # Sprite image optimizer
│   └── setup_sprites.py                   # Sprite asset pack validator and directory initializer
├── server/                                # FastAPI Python Backend
│   ├── app/
│   │   ├── api/v1/endpoints/              # Modular route handlers (chat, voice, memory, persona, tools, health)
│   │   ├── core/                          # config.py, media_policy.py (HTTPS allowlist), and FastAPI lifespan
│   │   ├── db/                            # Hybrid SQLite (bitemporal/FTS5/Core Memory/PAD/HITL) + ChromaDB (memory_store.py)
│   │   ├── schemas/                       # Pydantic request/response contracts (chat, memory, tools, voice)
│   │   └── services/
│   │       ├── cognitive/                 # Sleep-time consolidation worker & structured background LLM runner
│   │       ├── llm/                       # Multi-provider orchestrator, Lorebook, SentenceStream (gemini, groq, openrouter)
│   │       ├── mcp/                       # Zero-dep JSON-RPC 2.0 client (stdio + HTTP SSRF/host allowlist) & HITL tool_runner
│   │       ├── qwen_tts/                  # qwen_worker.py, qwen_manager.py, emotion_mapper.py (21 empirical targets)
│   │       ├── kokoro_tts/                # kokoro_manager.py (82M PT-BR local synthesis)
│   │       ├── rvc/                       # rvc_manager.py, rvc_worker.py, pipeline.py & lib/ (HuBERT, RMVPE, PureTorchIndex)
│   │       ├── affect_engine.py           # Continuous 3D PAD + Rapport affective engine & 22-emotion mapping
│   │       ├── turn_detector.py           # Smart Turn v3 pure-NumPy Whisper log-mel + CPU ONNX end-of-turn detector
│   │       ├── filler_service.py          # Timbre-isolated disk-cached vocal micro-fillers
│   │       ├── voice_service.py           # 4-stage voice cascade & trilingual clean_text_for_tts sanitizer
│   │       ├── emotion_service.py         # Sentiment/pose/camera parsing & trilingual shift inference
│   │       ├── metrics.py                 # In-memory rolling latency/reliability registry (chat/TTS/cognitive/MCP/turn)
│   │       └── offline_simulator.py       # Zero-internet trilingual heuristic dialogue fallback
│   ├── evals/                             # Golden evaluation dataset (golden_dataset.json)
│   ├── personas/                          # Persona definitions, languageProfiles & canonical memories (kurisu.json)
│   ├── scripts/                           # First-party MCP servers (mcp_lab_notes_server.py, mcp_web_media_server.py), run_evals.py, benchmark_amadeus.py
│   ├── training/                          # 154-pair PT/EN/JA ChatML dataset, Unsloth LoRA script, Ollama Modelfile
│   ├── tests/                             # 142 backend unit/integration tests (cognitive, bitemporal, affect, MCP, web_media, smart_turn, voice)
│   ├── weights/                           # Local model directory (kurisu_rvc/, kurisu_qwen3/, smart_turn/, models/)
│   ├── mcp_servers.example.json           # Opt-in first-party MCP server config template (copy to mcp_servers.json)
│   ├── main.py                            # FastAPI gateway entry point
│   ├── remote_worker.py                   # Standalone remote worker runner
│   ├── requirements.txt                   # Universal CPU backend dependencies
│   └── requirements-qwen.txt              # GPU worker dependencies (faster-qwen3-tts, transformers==5.15.1)
├── src/                                   # React 19 + TypeScript + Vite Frontend
│   ├── components/                        # AmadeusSpriteView, AudioOscilloscope, SettingsModal, etc.
│   ├── data/personas/                     # Frontend persona metadata (kurisu.ts)
│   ├── services/                          # speechService.ts (Silero VAD + F1/F2 Lip-Sync + PCM16 DSP), vadGate, aiService, memoryService
│   ├── types/                             # TypeScript domain contracts (amadeus.ts)
│   ├── i18n.ts                            # Complete PT-BR / EN / JA UI translation dictionary
│   ├── App.tsx                            # Main visual novel & call state orchestrator
│   └── main.tsx                           # React DOM entry point
├── docker-compose.yml                     # Full-stack multi-container orchestration
├── Dockerfile                             # Multi-stage frontend production build
└── package.json                           # Frontend dependencies and build scripts
```

## 🧪 Testing, Latency Telemetry & Benchmarking

Live runtime diagnostics are available directly in the UI (**click the TTFA latency pill in the top bar** or open **Setup → SYSTEM**) showing the per-turn waterfall (`STT` → `RAG` → `Model Discovery` → `LLM TTFT / 1st Sentence` → `TTS TTFB`), rolling `p50`/`p95` stats, PCM underrun counts, and cold vs. warm averages.

<p align="center">
  <img src="docs/screenshots/07_settings_live_telemetry_diagnostics.png" alt="Live Latency Telemetry & Diagnostics Panel" width="760">
  <br>
  <em>Setup → SYSTEM (native &lt;dialog&gt; modal) — Live Latency Telemetry &amp; Diagnostics (p50/p95 percentiles, cold vs. warm averages, 1-click subsystem probes) paired with the Active Runtime Stack ledger for v0.3.3.</em>
</p>

Run the automated test and benchmark suites before submitting pull requests:

```bash
# 1. Backend unit & integration tests (142 tests: Cognitive Core, Bitemporal RAG, PAD, MCP/web_media, Smart Turn, Voice)
python -m unittest discover -s server/tests -p "test_*.py"

# 2. Automated offline eval gates & baseline regression diff
python server/scripts/run_evals.py --offline

# 3. Frontend TypeScript strict type-checking and production build verification
npx tsc --noEmit
npm run build

# 4. Unified E2E latency & functioning benchmark (deterministic offline — zero API cost)
python server/scripts/benchmark_amadeus.py --offline

# 5. Live E2E benchmark (real LLM cold vs. warm + Colab/local Qwen3-TTS streaming, DSP & barge-in)
python server/scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"
```

Timestamped JSON and Markdown benchmark reports are saved automatically to `server/data/benchmarks/`.

## 🗺️ Roadmap

OpenAmadeus follows [Semantic Versioning 2.0.0](https://semver.org/) (`MAJOR.MINOR.PATCH`) under a strict **3-Tier Execution Triad** (Free Cloud / Local Mainstream 8–12GB GPU / Local Ultra-Lightweight CPU).

For the complete granular evolution timeline, technical milestones, and architectural decisions from `v0.1.0` through `v1.0.0`, see **[docs/ROADMAP.md](docs/ROADMAP.md)**.

## 🤝 Contributing, Versioning & Commit Standards

Contributions, bug reports, and acoustic calibration improvements are welcome!

1. **Versioning**: This project adheres to [Semantic Versioning 2.0.0](https://semver.org/) (`MAJOR.MINOR.PATCH`).
2. **Branching**: Create a feature branch from `main` (e.g., `feat/faster-qwen3-tts` or `feat/emotion-calibration`).
3. **Commit Format**: Use **atomic commits** following the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification:
   - `feat(qwen-tts): ...` for synthesis worker, CUDA Graph runtime, and boundary DSP features
   - `feat(voice): ...` for fallback orchestration, text sanitization, and `emotion_mapper.py` tuning
   - `feat(frontend): ...` for UI components, Web Audio API DSP, and lip-sync updates
   - `chore(colab): ...` for notebook and remote worker tooling
   - `test(voice): ...` for unit and integration tests
4. **Verification**: Ensure all Python unit tests and `npx tsc --noEmit` pass cleanly before opening a Pull Request.

## 🙏 Credits & Third-Party References

OpenAmadeus builds upon the following open-source libraries, pre-trained weights, and research works:

### Voice Synthesis & Voice Conversion
- **[lucca3447 / Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added)**: Multilingual Makise Kurisu 1.7B voice checkpoint extending upstream JA/EN synthesis with Brazilian Portuguese (`vn_only ep2` bilingual-replay LoRA), preserving studio-grade vocal identity across **JA, EN, and PT-BR**.
- **[QwenLM / Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)** *(Apache-2.0)*: Base 1.7B speech synthesis architecture and 12 Hz discrete speech tokenizer by The Qwen Team, Alibaba Cloud.
- **[starrydark / Makise_Kurisu_Qwen3_TTS](https://huggingface.co/starrydark/Makise_Kurisu_Qwen3_TTS)**: Upstream Makise Kurisu 1.7B SFT checkpoint used as our fine-tuning base.
- **[andimarafioti / faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)** *(Apache-2.0)*: Real-time Qwen3-TTS inference runtime using static KV cache and CUDA Graphs (`Marafioti, A., 2026`).
- **[RVC-Project / Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)** *(MIT)*: Open-source Retrieval-based Voice Conversion architecture (`SynthesizerTrnMs768NSFsid` inference pipeline).
- **[FrancescoCaracciolo / Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC)**: Pre-trained Makise Kurisu RVC v2 voice model (`KurisuRVCv147.pth` & `KurisuRVCv147.index`).
- **[Dream-High / RMVPE](https://github.com/Dream-High/RMVPE)** *(Apache-2.0)*: Robust vocal pitch estimation (`Wei et al., 2023, "RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music", arXiv:2306.15412`).
- **[rinna / japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base)** *(via [yky-h/japanese-hubert-base](https://huggingface.co/yky-h/japanese-hubert-base))*: Japanese HuBERT acoustic feature extractor (`Sawada et al., PACLIC 2024, "Release of Pre-Trained Models for the Japanese Language"`).
- **[hexgrad / Kokoro-82M](https://github.com/hexgrad/kokoro)** *(Apache-2.0)*: Lightweight 82M-parameter open-weight multilingual neural TTS engine.
- **[rany2 / edge-tts](https://github.com/rany2/edge-tts)** *(LGPL-3.0)* & Microsoft Azure Neural TTS: Zero-setup cloud neural speech synthesis.

### Voice Activity Detection (VAD), Audio & RAG
- **[snakers4 / silero-vad](https://github.com/snakers4/silero-vad)** *(MIT)*: Pre-trained enterprise-grade Silero VAD v5 neural speech detector (`Silero Team, 2024, "Silero VAD: pre-trained enterprise-grade Voice Activity Detector (VAD), Number Detector and Language Classifier"`).
- **[pipecat-ai / smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3)** *(BSD-2-Clause)*: Lightweight (~8.7 MB CPU ONNX) Whisper-encoder semantic end-of-turn detector powering natural Hands-Free pause holding.
- **[ricky0123 / vad](https://github.com/ricky0123/vad) (`@ricky0123/vad-web`)** *(ISC)*: Browser AudioWorklet / MicVAD wrapper running Silero VAD locally in WebAssembly.
- **[microsoft / onnxruntime](https://github.com/microsoft/onnxruntime) (`onnxruntime-web`)** *(MIT)*: In-browser WebAssembly / SIMD neural inference runtime powering Silero VAD.
- **[chroma-core / chroma](https://github.com/chroma-core/chroma)** *(Apache-2.0)*: Open-source vector database powering dynamic few-shot & episodic RAG.

## ⚖️ Legal Disclaimer & Intellectual Property Notice

> **Non-Commercial Project:**  
> **OpenAmadeus Companion** is an independent, non-commercial open-source research and educational tribute project inspired by *Steins;Gate 0*. It is free, non-monetized, and open to the community for exploring human-computer interaction and multimodal conversational agents under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html).
> 
> **Trademarks & Copyrights:**  
> All characters, names, lore, and visual assets related to *STEINS;GATE* (including *Makise Kurisu*, *Amadeus System*, *Viktor Chondria University*, and *Lab 304*) are registered trademarks and copyrighted properties of **MAGES. Inc. / 5pb. / Chiyomaru Studio / KADOKAWA**. This project is not affiliated with, endorsed by, or sponsored by these entities.
> 
> **Voice Models & Attribution:**  
> The community acoustic models (RVC v2 and Qwen3-TTS) are hosted externally on Hugging Face by independent researchers. They represent experimental synthetic voice emulation and are neither officially endorsed by nor affiliated with the original voice cast or copyright holders.
> 
> **Asset Distribution Policy:**  
> To respect copyright boundaries, **no commercial game assets or sprite images are bundled or tracked in this Git repository**. The engine functions natively with a stylized procedural holographic silhouette. Users wishing to apply local character sprites do so privately on their own machines (`python scripts/setup_sprites.py`).
> 
> **Notice & Takedown:**  
> If you are a copyright holder and believe any material exceeds fair use or infringes your rights, please open an Issue for prompt resolution or removal.
