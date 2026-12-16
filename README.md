<p align="center">
  <img src="docs/brand/openamadeus-banner-crt.png" alt="OpenAmadeus — Analog CRT Identity" width="100%">
</p>

# OpenAmadeus Companion

A full-stack, modular **trilingual (Japanese / English / Brazilian Portuguese)** multimodal conversational AI runtime & Windows desktop companion inspired by the **Amadeus System** from *Steins;Gate 0*. It features **3 canon-scoped personas** (`amadeus_kurisu`, `makise_kurisu`, `amadeus_real`) with isolated memory, a **Cognitive Core** (RAM Core Memory, asynchronous Sleep-Time Consolidation, bitemporal SQLite + FTS5/ChromaDB Hybrid RRF recall, ACT-R Beliefs, and a 3D PAD + Rapport affective engine), **3-Tier Multimodal Vision** (Screen, Webcam, PDFs & Local VLM), **fail-closed First-Party MCP agentic tools** (local Lab Notes + allowlisted HTTPS Wikipedia, YouTube & Music search/open with HITL approvals), **Smart Turn v3** CPU ONNX semantic end-of-turn detection, **Electron Desktop Shell** (System Tray, Always-on-Top Floating Companion & Global PTT), **1-Click Model Hub**, **pure-Python VN Sprite Studio** (with procedural Amadeus Hologram v2 fallback), F1/F2 spectral formant lip-sync, Silero neural VAD, real-time HTML5 Canvas oscilloscope telemetry, ultra-low-latency neural speech synthesis (**Kurisu Qwen3-TTS Multilingual with CUDA Graphs**, trilingual **Kokoro ONNX 82M**, **Microsoft Edge-TTS**, and **Kurisu RVC v2**), offline **faster-whisper** CPU STT, and fault-tolerant multi-provider LLM orchestration.

[![Version](https://img.shields.io/badge/version-0.6.0-blue.svg)](https://semver.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0.html)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qwen3-TTS](https://img.shields.io/badge/Qwen3--TTS-JA_%7C_EN_%7C_PTBR_1.7B-624AFF)](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added)
[![Faster-Qwen3-TTS](https://img.shields.io/badge/CUDA_Graphs-~391ms_TTFA-00C853)](https://github.com/andimarafioti/faster-qwen3-tts)
[![Silero VAD](https://img.shields.io/badge/Silero_VAD-ONNX_Web-0097A7)](https://github.com/snakers4/silero-vad)
[![Kokoro-TTS](https://img.shields.io/badge/Kokoro_ONNX-82M_PT%7CEN%7CJA-FF9800)](https://github.com/thewh1teagle/kokoro-onnx)
[![Electron](https://img.shields.io/badge/Desktop-Electron_Windows-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/)
[![Kurisu-RVC](https://img.shields.io/badge/RVC_v2-Kurisu--RVC-FF6B6B)](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_RAG-orange)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

## 📸 Interface & Demonstrations

| Neural Workbench HUD & 3D PAD Continuity | Electron Floating Companion (Always-on-Top Overlay) |
| :---: | :---: |
| ![Workbench HUD](docs/screenshots/01_workbench_terminal_hud.png)<br><sub>*Workbench HUD showing `AMADEUS [KURISU]`, live `PAD` & `Rapport` telemetry, `Companion` quick toggle, Screen/Camera/Attach controls, and audio-reactive sprite*</sub> | ![Floating Companion Overlay](docs/screenshots/02_floating_mascot_overlay.png)<br><sub>*Transparent Always-on-Top Floating Companion (`Ctrl+Shift+M`) reacting visually on screen with compact quick-chat controls*</sub> |

| Visual Novel Call Mode + Live Camera PiP | VN Sprite Studio & Electron Desktop Shell |
| :---: | :---: |
| ![VN Call Mode & Live Vision](docs/screenshots/03_call_mode_vision_pip.png)<br><sub>*Full-screen Visual Novel call mode with `Vision LIVE` webcam PiP (`CAM`), real-time object recognition, and synchronized sprite expressions*</sub> | ![VN Sprite Studio & Display Settings](docs/screenshots/07_settings_display_sprite_studio.png)<br><sub>*Pure-Python VN Sprite Studio with 1-click Steam `chara.mpk` extraction (`174/174`), Custom Pack hot-reload, and Electron Desktop Shell toggles*</sub> |

| 3-Persona Cortex & Deep Reasoning | Trilingual Voice & 1-Click Model Hub |
| :---: | :---: |
| ![Cortex Personas & Credentials](docs/screenshots/05_settings_cortex_personas.png)<br><sub>*Setup → CORTEX featuring 3 isolated personas (`Amadeus [Kurisu]`, `Makise Kurisu`, `OpenAmadeus`), Deep Reasoning, Subtext Beat, and multi-provider key routing*</sub> | ![Voice & 1-Click Model Hub](docs/screenshots/06_settings_voice_model_hub.png)<br><sub>*Independent UI/Conversation language selectors, Japanese Voice + Subtitles, and the hardware-aware 1-Click Voice & STT Model Hub (`Kokoro ONNX`, `Smart Turn`, `RVC`, `Qwen3-TTS`)*</sub> |

## 🔬 Overview

**OpenAmadeus Companion** ([lucca3447/OpenAmadeus](https://github.com/lucca3447/OpenAmadeus)) recreates the digitalized persona and consciousness of the neuroscientist **Makise Kurisu** (alongside her human *Steins;Gate* persona and a grounded real-world *OpenAmadeus* companion mode) using strict natural language system directives, bitemporal episodic memory retrieval, multimodal perception, and synchronized audiovisual rendering.

### Core Highlights

- **Turnkey Desktop Shell (Electron), 1-Click Model Hub & VN Sprite Studio (`v0.6.0`)**: Windows desktop shell (`electron/` + `electron-builder.yml`) bundling a relocatable CPU-only Python sidecar (`run_sidecar.py` with Win32 Job Object `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `stdin` EOF watcher, and `taskkill /F /T` cleanup, plus bundled `uv.exe`), loopback static UI server (`staticServer.ts`), CRT System Tray (`trayIcon.ts`), live `DesktopLogViewer`, always-on-top **Floating Companion** (`Ctrl+Shift+M`, `FloatingCompanionApp.tsx`), native screen/window capture picker (`desktopCapturer`), Global Push-to-Talk (`Ctrl+Shift+Space`), and GitHub Releases update notifier (`updateChecker.ts`); 4-step First-Run Onboarding Wizard, System Doctor, and SQLite/ChromaDB `.zip` Backup/Restore; 1-click **Model Hub** (`model_hub.py`: trilingual CPU **Kokoro ONNX**, offline CPU **faster-whisper**, and on-demand CUDA **Qwen3-TTS GPU** installed into `<AMADEUS_DATA_DIR>/venvs/qwen3`, with automatic engine unload on switch and custom weights disk picker); and legal pure-Python **VN Sprite Studio** extracting all 174 canonical `CRS_J*` sprites directly from your local Steam *STEINS;GATE 0* `chara.mpk`, plus Custom Avatar Packs with downloadable `.zip` template and Amadeus Hologram v2.
- **3 Canon-Scoped Personas & Isolated Memory (`server/personas/`)**: Switch seamlessly in **Setup → CÓRTEX** (or Onboarding) between **`amadeus_kurisu`** (SG0 AI backup at Viktor Chondria Lab 304), **`makise_kurisu`** (human LabMem 004 from *Steins;Gate*), and **`amadeus_real`** (open-source local AI companion grounded in the real world), each with isolated SQLite/ChromaDB memories, sessions, PAD affect, and persona-scoped exemplar retrieval (plus `server/scripts/mine_vn_exemplars.py` for optional local VN script mining).
- **3-Tier Multimodal Vision (Screen + Camera + Files) & Privacy-First Co-Pilot (`v0.5.0`)**: Live Screen (`getDisplayMedia` / Electron `desktopCapturer`) and Webcam (`getUserMedia`) perception in both Workbench and Visual Novel Call Mode, `Ctrl+V` / Drag & Drop images, code, and PDFs (`pypdf`), auto-promoted Cloud Vision (`Gemini Flash`, `Groq Llama 4 Scout`, `OpenRouter Gemma 4`) + 100% private Local VLM via **Ollama / LM Studio**, first-time per-provider Cloud consent gate, automatic secret redaction, sensitive-window auto-pause, and opt-in Canvas-Diff Proactive Co-Pilot (`[NO_COMMENT]`).
- **Cognitive Core, Bitemporal Hybrid RAG & 3D PAD Affect Engine (`v0.4.0`)**: RAM-resident 4-block Core Memory (`0 ms` KV-prefix injection) + per-persona diary blocks, Sleep-Time Consolidation (`CognitiveWorker`), SQLite FTS5 + ChromaDB Reciprocal Rank Fusion, ACT-R/Ebbinghaus Beliefs, optional Graphiti bridge, and continuous 3D **PAD + Rapport** emotional continuity with toggleable HUD visibility.
- **Fail-Closed MCP Agentic Tooling & Safe `web_media` Server (`server/app/services/mcp/`)**: Zero-dependency JSON-RPC 2.0 `stdio` & SSRF-guarded Streamable HTTP client (`allowed_http_hosts`), atomic SQLite HITL approval cards, local `lab_notes`, and first-party HTTPS-allowlisted `web_media` (`search_wikipedia`, `search_youtube`, `search_music`, `open_media_url` with hybrid HITL/auto-open toggle).
- **Smart Turn v3 Semantic End-of-Turn & Opt-In Cached Micro-Fillers**: Pure-NumPy Whisper log-mel + CPU ONNX `pipecat-ai/smart-turn-v3` holding mid-sentence pauses in Hands-Free VAD (`POST /api/voice/turn-check`) plus timbre-isolated disk-cached micro-fillers (`Setup → VOICE`, default OFF).
- **4-Stage Universal Voice Engine Cascade (`server/app/services/voice_service.py`)**: Automatic runtime cascade across **Kurisu Qwen3-TTS 1.7B** (Colab or local GPU), trilingual **Kokoro ONNX 82M** (CPU offline), **Microsoft Edge-TTS** (optional **Kurisu RVC v2** timbre morphing), and browser **Web Speech API**, with configurable strict-mode lock.
- **Real-Time PCM16 Streaming & Web Audio DSP Chain (`src/services/speech/`)**: Gapless `audio/L16;rate=24000` streaming with server-side $C^0$ boundary continuity ramps, jitter buffering, make-up gain, dynamic compression, and live HTML5 Canvas FFT oscilloscope visualization (`AudioOscilloscope.tsx`).
- **Visual State Machine, F1/F2 Formant Lip-Sync & Audio-Reactive HUD (`AmadeusSpriteView.tsx`)**: Synchronized mid-speech pose/expression/camera shifts (`default`, `crossed_arms`, `thinking`, `angry`, `backview` across `closeup`/`medium`/`full`), autonomous blinking, and real-time `F1/F2` formant mouth-frame animation.
- **Neural Silero VAD, Offline Whisper STT, Hands-Free Call & Real Barge-In (`src/services/speechService.ts`)**: Local ONNX `@ricky0123/vad-web` speech gating paired with **Groq Whisper** or offline CPU **faster-whisper** (`POST /api/voice/transcribe`), plus instant voice barge-in cancelling active LLM & TTS streams.
- **Trilingual Experience (`PT-BR` / `EN` / `JA`) & Canonical Japanese Voice Mode (`canonicalJpVoice`)**: Decoupled UI language (`src/i18n/`) vs. conversation language, with single-pass `<!--ja:...-->` Japanese dubbing and translated subtitles.
- **Temporal Hiatus Telemetry ($\Delta t$), Live Call Greeting & End-of-Call Summarization**: Circadian time-of-day grounding, hiatus duration awareness across sessions, and single-pass sleep-time call summaries stored in SQLite/ChromaDB.
- **Dynamic Few-Shot RAG, Canonical Lorebook & Episodic Memory (`server/training/` & [ChromaDB](https://www.trychroma.com/))**: Persona-scoped curated PT/EN/JA exemplars (`exemplars_<persona>.jsonl` + 154-pair enhanced pack) and deterministic *Steins;Gate* Lorebook injection with zero runtime overhead.
- **Multi-Provider LLM Orchestration (`server/app/services/llm/`)**: KV-prefix-optimized prompts, sentence-level SSE streaming (`SentenceStream`), `.env` cross-provider failover across **Google Gemini**, **Groq LPU**, **OpenRouter Free Tier**, and a deterministic **Offline Simulator**, plus **Deep Reasoning** (`enableReasoning`) and **Subtext** (`enableSubtext`) toggles in `Setup → CÓRTEX`.

## 💻 Universal Hardware Compatibility & Benchmarks

OpenAmadeus scales from CPU-only laptops to local NVIDIA GPUs and free/low-cost Google Colab workers:

| Tier / Engine | Execution Mode | Hardware / VRAM | First Audio (TTFA) | Speed (RTF) | Notes & Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Edge-TTS** *(Universal)* | Cloud Neural Stream | **Any PC / Laptop (0 GB VRAM)** | ~400–900 ms | > 3.00x | Zero downloads required; works out-of-the-box on Windows, macOS, and Linux |
| **Tier 2: Kokoro ONNX 82M** *(Offline)* | Local CPU / GPU | **CPU or GPU (~350 MB RAM/VRAM)** | ~80–300 ms | > 2.50x | 100% offline trilingual synthesis (`pt` `pf_dora` / `en` `af_heart` / `ja` `jf_alpha`) via `kokoro-onnx` |
| **Tier 3: Kokoro / Edge + RVC v2** | Local Timbre Morph | **NVIDIA GPU (~2–4 GB VRAM FP16)** | ~800–1,500 ms | ~1.50x | Converts Kokoro or Edge speech into Kurisu's canonical acoustic timbre (`KurisuRVCv147`) |
| **Tier 4: Qwen3-TTS (`faster`)** | **Streaming PCM16 (CUDA Graphs)** | **Colab L4/A100 or Local GPU (~4–6 GB VRAM)** | **~391 ms** | **1.92x** *(L4)* | End-to-end Kurisu synthesis with natural sighs, calibrated cadence, and pure-weight SFT stability |
| **Tier 4 (Legacy): Qwen3-TTS (`stock`)** | Batch WAV (Dynamic Cache) | NVIDIA GPU (~6 GB VRAM) | ~14,000–20,000 ms | ~0.44x | Fallback batch mode when `faster-qwen3-tts` is disabled (`QWEN_BACKEND=stock`) |

> **Offline Speech-to-Text (STT):** In addition to **Groq Whisper** (`whisper-large-v3-turbo`), OpenAmadeus supports 100% offline CPU speech recognition via **faster-whisper** (INT8 `small`, `POST /api/voice/transcribe`), installable in 1 click from the **Model Hub** (`Setup → WHISPER` or Onboarding Step 3).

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
    subgraph Desktop["Desktop Shell - Electron Windows"]
        Tray["System Tray, Global PTT, Floating Companion"]
        Sidecar["Managed Python Sidecar + Job Object Cleanup"]
    end

    subgraph Client["Frontend - React 19 / TypeScript / Vite"]
        UI["HUD, Onboarding, 6-Tab Setup, FloatingCompanionApp"]
        SpriteEngine["AmadeusSpriteView - 174 Sprites / Custom Packs / Hologram v2"]
        Oscilloscope["AudioOscilloscope - HTML5 Canvas FFT"]
        MicVAD["Silero VAD v5 + Groq / Local faster-whisper STT"]
        VisionClient["Screen / Camera / PDF + Canvas-Diff Co-Pilot"]
        Reader["PCM16 Stream Reader + SentenceSpeaker"]
        DSP["Web Audio DSP: Jitter -> Gain -> Compressor -> AnalyserNode"]
        UI --> Reader
        MicVAD --> UI
        VisionClient --> UI
        Reader --> DSP
        DSP --> SpriteEngine
        DSP --> Oscilloscope
    end

    subgraph Server["Backend - FastAPI Core Gateway :8000"]
        Router["API v1 Router - chat, voice, hub, vision, sprites, setup"]
        Orchestrator["Multi-Provider LLM + 3 Personas + Lorebook"]
        Cognitive["CognitiveWorker + 3D PAD Affect + MCP/HITL Tools"]
        EmotionParser["Emotion Tags, SentenceStream & Smart Turn v3"]
        VoiceManager["voice_service.py - 4-Stage Cascade + Model Hub"]
        Router --> Orchestrator
        Router --> VoiceManager
        Orchestrator --> Cognitive
        Orchestrator --> EmotionParser
        EmotionParser --> VoiceManager
        VoiceManager -- "audio/L16, WAV, MP3" --> Reader
    end

    subgraph VoiceEngines["Modular Voice & STT Engines"]
        QwenWorker["Kurisu Qwen3-TTS 1.7B - :8005 or Colab"]
        KokoroEngine["Kokoro ONNX 82M - PT / EN / JA CPU"]
        EdgeTTS["Microsoft Edge-TTS - pt-BR / en-US / ja-JP"]
        RVCWorker["Kurisu RVC v2 Pipeline - HuBERT + RMVPE"]
        VoiceManager --> QwenWorker
        VoiceManager --> KokoroEngine
        VoiceManager --> EdgeTTS
        KokoroEngine -. "use_rvc=True" .-> RVCWorker
        EdgeTTS -. "use_rvc=True" .-> RVCWorker
    end

    subgraph Persistence["Hybrid Memory & Persona Isolation"]
        SQLite[("SQLite WAL + FTS5 + CoreMemory + Beliefs")]
        ChromaDB[("ChromaDB: Episodic RAG + Persona Exemplars")]
    end

    subgraph ExternalLLMs["LLM & Vision Inference"]
        Gemini["Google Gemini Flash"]
        Groq["Groq LPU - Text & Llama 4 Vision"]
        OpenRouter["OpenRouter Free Tier"]
        LocalVLM["Local Ollama / LM Studio VLM"]
        OfflineSim["Offline Heuristic Simulator"]
    end

    Tray --> UI
    Sidecar --> Router
    UI -- "REST / SSE" --> Router
    Orchestrator <--> SQLite
    Orchestrator <--> ChromaDB
    Cognitive <--> SQLite
    Orchestrator --> Gemini
    Orchestrator --> Groq
    Orchestrator --> OpenRouter
    Orchestrator --> LocalVLM
    Orchestrator --> OfflineSim
```

## 🎙️ Neural Voice Models & Asset Setup

The easiest way to provision supported voice and speech-recognition packages is through the built-in **1-Click Model Hub** inside **Setup → VOICE** / **Setup → WHISPER** (or during the **First-Run Onboarding Wizard**), which lets you pick a custom weights folder (`AMADEUS_WEIGHTS_DIR`) and installs `kokoro_onnx` (trilingual CPU), `whisper_local` (`faster-whisper` CPU), or `qwen3-tts-gpu` (isolated CUDA venv via `uv` + `server/requirements-qwen-gpu.txt` after GPU/VRAM/disk preflight checks).

For manual setup or offline pre-seeding:

### 1. Kurisu Qwen3-TTS 1.7B Multilingual — JA / EN / PT-BR (End-to-End Neural Streaming)
- **Hugging Face Checkpoint (Official `v0.3.0`)**: [lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) — extends `starrydark/Makise_Kurisu_Qwen3_TTS` / [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (native Japanese & English) by adding Brazilian Portuguese (`vn_only ep2` bilingual-replay LoRA via [notebooks/Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb](notebooks/Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb)), keeping speaker ID `kurisu` intact across all 3 languages.
- **Acceleration Runtime**: [andimarafioti/faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (captures the 28-layer Talker and 15-step Code Predictor into static-cache CUDA Graphs, cutting per-step latency from ~330 ms to ~54 ms).
- **Automatic Weight Caching**: Weights (~3.8 GB) are downloaded automatically on first startup into `~/.cache/huggingface/hub/` (controlled by `QWEN_MODEL_ID`).
- **Manual Offline Download (Optional)**:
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

### 3. Visual Novel Sprite Studio & Avatar Packs (Optional)
To respect intellectual property, commercial *Steins;Gate* game assets are not distributed in this repository. OpenAmadeus includes a fully functional **procedural Amadeus Hologram v2** (`AmadeusSpriteView.tsx`) out of the box, requiring zero external assets.

If you wish to enable the authentic 174-sprite visual novel expressions or a custom avatar pack locally, open **Setup → DISPLAY** (or **Onboarding Step 4**):
- **Method A (1-Click Steam Extraction — Recommended):** Automatically locates your local Steam *STEINS;GATE 0* `USRDIR/chara.mpk` and runs the pure-Python streaming MPK v2 + `.lay` compositor (~9s, ~19.6 MB optimized PNGs) with zero external tools.
- **Method B (Drag & Drop / Local Path / Custom Packs):** Drag & drop `chara.mpk`, a `.zip` sprite archive, or a Custom Avatar Pack (`manifest.json` — downloadable via the in-app `amadeus_custom_avatar_template.zip` button) with instant hot-reload. You can also consult [The Spriters Resource (Asset #108143)](https://www.spriters-resource.com/pc_computer/steinsgate0/asset/108143/) as a community preservation reference.
- **CLI Verification / Import (Optional):**
  ```bash
  python scripts/setup_sprites.py --import "path/to/archive.zip"
  python scripts/setup_sprites.py
  ```


## 🚀 Quick Start Guide (Native — Recommended)

> **Recommended:** Running OpenAmadeus natively is the primary, best-supported setup — especially for local NVIDIA GPU workloads (Qwen3-TTS, RVC v2, and local VLMs) with zero container passthrough overhead. Docker is available below only as an optional CPU/Cloud-mode convenience.

### Prerequisites
- **Node.js**: v18.0.0+ (v20+ / v22 recommended)
- **Python**: 3.10+
- **GPU (Optional)**: NVIDIA GPU (CUDA 12.4+) or a Google Colab session (L4/A100 recommended).

### Option 1: Turnkey Desktop App (Electron — Windows)
1. Install frontend dependencies (which also copies Silero VAD ONNX & WASM assets to `public/vad/`) and set up `server/.venv`:
   ```powershell
   npm install
   cd server
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   cd ..
   ```
2. Launch the full Electron desktop shell (Vite + managed FastAPI sidecar + System Tray + Floating Companion `Ctrl+Shift+M` + Global PTT `Ctrl+Shift+Space`):
   ```powershell
   npm run dev:electron
   ```
   > **Local Production Preview:** Run `npm run start:electron` to build `dist/` + `dist-electron/` and launch Electron against the bundled static server.
   > **Windows Installer Build:** Run `npm run dist:win:dir` (unpacked directory under `release/`) or `npm run dist:win` (NSIS installer `OpenAmadeus-Setup-0.6.0-win-x64.exe` under `release/`).

### Option 2: Web Dev Mode (Frontend + FastAPI Separately)

#### Step 1: Launch Frontend (`:5173`)

```bash
npm install   # postinstall automatically copies Silero VAD ONNX & WASM assets to public/vad/
npm run dev
```
The visual novel interface will be live at **`http://localhost:5173`**.

#### Step 2: Launch Core [FastAPI](https://fastapi.tiangolo.com/) Backend (`:8000`)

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

#### Step 3: Enable Real-Time Kurisu Qwen3-TTS (Google Colab or Local GPU)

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

## 🧠 Persona Alignment, Few-Shot RAG & VN Exemplar Mining (`server/training/`)

The `server/training/` directory ships with a complete persona alignment toolkit across the 3 active personas:
- **Automatic Per-Persona Dynamic Few-Shot RAG (Zero Setup)**: On startup, `lifespan.py` and `memory_store.py` index curated trilingual (`PT-BR` / `EN` / `JA`) ChatML exemplars (`exemplars_amadeus_kurisu.jsonl`, `exemplars_makise_kurisu.jsonl`, `exemplars_amadeus_real.jsonl`, plus the 154-pair `kurisu_finetuning_dataset_enhanced.jsonl` reference pack) into [ChromaDB](https://www.trychroma.com/) with hash-based auto-resync, injecting the most semantically relevant canon responses in the active language and persona into every LLM prompt.
- **Optional Local VN Script Miner (`server/scripts/mine_vn_exemplars.py`)**: If you own Committee of Zero `sc3tools` VN script dumps locally under `server/training/vn_scripts/sg0/` or `sg1/`, you can mine stratified, anti-cliché `exemplars_*_local.jsonl` files that coexist seamlessly with the curated packs via `source_tag`.

<p align="center">
  <img src="docs/screenshots/04_cortex_synaptic_inspector.png" alt="Synaptic Inspector — Core Memory, Beliefs & Active Synapses" width="840">
  <br>
  <em>Synaptic Inspector — Unified ChromaDB + SQLite memory explorer with RAM Blocks, Bitemporal Beliefs, Core Memory, Learned memories, and live Active Synapse recall highlights.</em>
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
| `/api/personas` | `GET` / `GET /{id}` | Lists active canon-scoped personas (`amadeus_kurisu`, `makise_kurisu`, `amadeus_real`) and profiles |
| `/api/setup/status` | `GET` | Hardware probe (GPU/VRAM, disk space, `uv.exe`), System Doctor checks, and sprite status |
| `/api/setup/storage` | `PUT` | Relocates `AMADEUS_WEIGHTS_DIR` to a custom drive/directory via `storage_config.json` |
| `/api/setup/backup` | `GET` | Exports an atomic `.zip` snapshot of SQLite (`amadeus.db`), ChromaDB (`memory_db/`), and storage config |
| `/api/setup/restore` | `POST` | Restores a validated `.zip` backup (zip-slip & SQLite magic-byte guarded, `<= 250 MB`) |
| `/api/voice/hub/catalog` | `GET` | Lists the 3-item Model Hub catalog (`kokoro_onnx`, `qwen3-tts-gpu`, `whisper_local`) with hardware compatibility and install state |
| `/api/voice/hub/install/{id}` | `POST` | Starts an atomic `.part` download / `uv` venv install job with SSE progress (`/api/voice/hub/jobs/{id}/events`) |
| `/api/voice/hub/cancel/{id}` | `POST` | Cancels an in-flight Hub download/install job |
| `/api/voice/hub/weights/{id}` | `DELETE` | Deletes downloaded Hub model weights (and isolated `qwen3` venv) to reclaim disk space |
| `/api/voice/unload` | `POST` | Proactively unloads inactive local TTS engines (Qwen3 VRAM / Kokoro RAM) on engine switch |
| `/api/voice/transcribe` | `POST` | Offline CPU speech-to-text via `faster-whisper` INT8 (`<= 10 MB` audio) |
| `/api/sprites/status` | `GET` | Reports extracted Kurisu sprite count (`0/174`), Steam `chara.mpk` detection, and Custom Packs |
| `/api/sprites/import/*` | `POST` | Extracts sprites from detected Steam `chara.mpk` (`/steam`), local path (`/path`), or upload (`/upload`) + SSE events |
| `/api/sprites/packs/active` | `POST` | Hot-swaps active visual pack (`hologram`, `kurisu`, or custom pack ID) |
| `/api/sprites/template` | `GET` | Downloads `amadeus_custom_avatar_template.zip` starter template for Custom Avatar Packs |
| `/api/assets/sprites/{pack_id}/{filename}` | `GET` | Serves extracted or custom sprite pack images directly from the backend |
| `/api/core-memory` | `GET` / `PUT` / `DELETE` | RAM-resident 4-block Core Memory inspection and manual editing |
| `/api/persona-memory/{persona_id}` | `PUT` / `DELETE` | Per-persona diary block editing and deletion |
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
├── build/                                 # Staged relocatable Python + uv.exe sidecar runtime (gitignored)
├── build-resources/                       # Electron installer & app icons (icon.ico, icon.png)
├── docs/                                  # Brand assets, screenshots, and roadmap (ROADMAP.md)
├── electron/                              # Electron Windows Desktop Shell (v0.6.0)
│   ├── main.ts                            # Window lifecycle, tray, Companion window, desktopCapturer, global shortcuts
│   ├── preload.ts                         # Sandboxed IPC contextBridge (window.amadeusDesktop)
│   ├── sidecarManager.ts                  # Managed Python FastAPI sidecar lifecycle & taskkill tree cleanup
│   ├── sidecarConfig.ts                   # Relocatable Python/uv path resolution, env isolation & port picker
│   ├── staticServer.ts                    # Loopback static UI server for packaged builds
│   ├── trayIcon.ts                        # Pure-Node zlib 05 Wide Counter CRT tray icon generator
│   ├── updateChecker.ts                   # Lightweight GitHub Releases SemVer update checker
│   └── logger.ts                          # Circular-buffer FileLogger & LogBatcher (800 entries, 120 ms flush)
├── notebooks/
│   ├── Amadeus_Qwen3_TTS_Colab.ipynb      # Remote Colab GPU worker (FasterQwen3TTS + Cloudflare Tunnel)
│   ├── Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb  # LoRA training notebook adding PT-BR while preserving JA/EN
│   └── spike_faster_qwen3.py              # TTFA/RTF benchmark & audio parity validation script
├── public/
│   ├── amadeus-icon.svg                   # Application vector emblem
│   ├── vad/                               # Local Silero VAD ONNX & ONNX Runtime WASM assets (postinstall)
│   └── assets/sprites/kurisu/             # Legacy/optional local sprite PNGs (gitignored)
├── scripts/
│   ├── dev-electron.mjs                   # Builds Electron main + launches Vite + Desktop window
│   ├── build-sidecar.mjs                  # Stages relocatable CPU Python + uv.exe into build/sidecar-runtime
│   ├── generate-app-icon.mjs              # Generates Electron build-resources/icon.ico & icon.png
│   ├── copy-vad-assets.mjs                # Copies @ricky0123/vad-web & onnxruntime-web files to public/vad/
│   ├── eval_emotion_fidelity.py           # Emotion/tag fidelity evaluation helper
│   ├── optimize_sprites.py                # Sprite image optimizer
│   └── setup_sprites.py                   # Sprite asset pack validator and directory initializer
├── server/                                # FastAPI Python Backend
│   ├── app/
│   │   ├── api/v1/endpoints/              # chat, voice, model_hub, sprites, setup, vision, memory, persona, tools, health
│   │   ├── core/                          # config.py, ssrf.py, media_policy.py, and FastAPI lifespan
│   │   ├── db/                            # Hybrid SQLite (bitemporal/FTS5/Core Memory/PAD/HITL) + ChromaDB (memory_store.py)
│   │   ├── schemas/                       # Pydantic request/response contracts (chat, cognitive, memory, tools, voice)
│   │   └── services/
│   │       ├── cognitive/                 # Sleep-time consolidation worker & structured background LLM runner
│   │       ├── llm/                       # Multi-provider orchestrator, Lorebook, SentenceStream (gemini, groq, openrouter)
│   │       ├── mcp/                       # Zero-dep JSON-RPC 2.0 client (stdio + HTTP SSRF/host allowlist) & HITL tool_runner
│   │       ├── qwen_tts/                  # qwen_worker.py, qwen_manager.py, emotion_mapper.py (21 empirical targets)
│   │       ├── kokoro_tts/                # kokoro_manager.py (trilingual PT/EN/JA kokoro-onnx CPU synthesis)
│   │       ├── rvc/                       # rvc_manager.py, rvc_worker.py, pipeline.py & lib/ (HuBERT, RMVPE)
│   │       ├── sprites/                   # mpk_reader.py, lay_compositor.py, steam_locator.py, sprite_manager.py
│   │       ├── vision/                    # local_vlm.py, pdf_extract.py, privacy.py, window_sensor.py
│   │       ├── model_hub.py               # 1-Click Model Hub (kokoro_onnx, qwen3-tts-gpu, whisper_local)
│   │       ├── local_stt.py               # Offline CPU faster-whisper speech-to-text service
│   │       ├── system_probe.py            # Hardware GPU/VRAM, disk space, uv.exe & System Doctor diagnostics
│   │       ├── affect_engine.py           # Continuous 3D PAD + Rapport affective engine & 22-emotion mapping
│   │       ├── turn_detector.py           # Smart Turn v3 pure-NumPy Whisper log-mel + CPU ONNX end-of-turn detector
│   │       ├── filler_service.py          # Timbre-isolated disk-cached vocal micro-fillers
│   │       ├── voice_service.py           # 4-stage voice cascade & trilingual clean_text_for_tts sanitizer
│   │       ├── emotion_service.py         # Sentiment/pose/camera parsing & trilingual shift inference
│   │       ├── metrics.py                 # In-memory rolling latency/reliability registry (chat/TTS/cognitive/MCP/turn)
│   │       └── offline_simulator.py       # Zero-internet trilingual heuristic dialogue fallback
│   ├── evals/                             # Golden evaluation dataset (golden_dataset.json)
│   ├── personas/                          # 3 active personas (amadeus_kurisu, makise_kurisu, amadeus_real)
│   ├── scripts/                           # MCP servers, mine_vn_exemplars.py, run_evals.py, benchmark_amadeus.py
│   ├── training/                          # Per-persona PT/EN/JA exemplar packs, 154-pair enhanced pack, Unsloth & Modelfile
│   ├── tests/                             # Backend unittest suite (Cognitive, Bitemporal, Vision, Model Hub, Sprites, Setup)
│   ├── weights/                           # Local model directory (overridable via AMADEUS_WEIGHTS_DIR)
│   ├── mcp_servers.example.json           # Opt-in first-party MCP server config template (copy to mcp_servers.json)
│   ├── main.py                            # FastAPI gateway entry point
│   ├── run_sidecar.py                     # Desktop sidecar runner (Win32 Job Object + stdin EOF shutdown)
│   ├── remote_worker.py                   # Standalone remote worker runner
│   ├── requirements.txt                   # Universal CPU backend dependencies
│   ├── requirements-desktop.txt           # Relocatable desktop CPU sidecar dependencies
│   ├── requirements-qwen.txt              # Manual local Qwen3-TTS worker dependencies
│   └── requirements-qwen-gpu.txt          # On-demand GPU Model Hub dependencies (qwen3-tts-gpu)
├── src/                                   # React 19 + TypeScript + Vite Frontend
│   ├── components/                        # OnboardingWizard, FloatingCompanionApp, OpenAmadeusBrand, SettingsModal, settings/*, memory/*, vision/*
│   ├── hooks/                             # useChatTurn, useDesktopCompanion, usePersistedSettings, useToolApprovals, useVision, etc.
│   ├── data/personas/                     # Frontend persona metadata (kurisu.ts)
│   ├── services/                          # backendService, speechService, modelHub, systemDoctor, spriteCatalog, llmCatalog, vision/*
│   ├── types/                             # TypeScript domain contracts (amadeus.ts, desktop.ts)
│   ├── i18n/                              # Modular PT-BR / EN / JA translation dictionaries (pt.ts, en.ts, ja.ts)
│   ├── App.tsx                            # Main visual novel, call & companion state orchestrator
│   └── main.tsx                           # React DOM entry point
├── electron-builder.yml                   # Windows NSIS packaging & extraResources configuration
├── docker-compose.yml                     # Full-stack multi-container orchestration
├── Dockerfile                             # Multi-stage frontend production build
└── package.json                           # Frontend/Electron dependencies, checks, and build scripts
```

## 🧪 Testing, Latency Telemetry & Benchmarking

Live runtime diagnostics are available directly in the UI (**click the TTFA latency pill in the top bar** or open **Setup → SYSTEM**) showing the per-turn waterfall (`STT` → `RAG` → `Model Discovery` → `LLM TTFT / 1st Sentence` → `TTS TTFB`), rolling `p50`/`p95` stats, PCM underrun counts, and cold vs. warm averages.

<p align="center">
  <img src="docs/screenshots/08_settings_system_telemetry_doctor.png" alt="System Doctor, Backup & Live Latency Telemetry" width="840">
  <br>
  <em>Setup → SYSTEM — System Doctor hardware & storage checks, SQLite/ChromaDB <code>.zip</code> Backup/Restore, E2E TTFA waterfall, Cognitive Core, and MCP Tools telemetry (AMADEUS OS v0.6.0).</em>
</p>

Run the automated test and benchmark suites before submitting pull requests:

```bash
# 1. Backend unit & integration tests
python -m unittest discover -s server/tests -p "test_*.py"

# 2. Automated offline eval gates & baseline regression diff
python server/scripts/run_evals.py --offline

# 3. Frontend & Electron TypeScript strict type-checking, unit checks, and production build
npm run typecheck
npm run test:frontend
npm run build
npm run build:electron

# 4. Unified E2E latency & functioning benchmark (deterministic offline — zero API cost)
python server/scripts/benchmark_amadeus.py --offline

# 5. Live E2E benchmark (real LLM cold vs. warm + Colab/local Qwen3-TTS streaming, DSP & barge-in)
python server/scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"
```

Timestamped JSON and Markdown benchmark reports are saved automatically to `server/data/benchmarks/`.

## 🗺️ Roadmap

OpenAmadeus follows [Semantic Versioning 2.0.0](https://semver.org/) (`MAJOR.MINOR.PATCH`) under a strict **3-Tier Execution Triad** (Free Cloud / Local Mainstream 8–12GB GPU / Local Ultra-Lightweight CPU).

For the complete granular evolution timeline, technical milestones, and architectural decisions from `v0.1.0` through `v1.0.0`, see **[docs/ROADMAP.md](docs/ROADMAP.md)**.

> **Note:** The order and scope of planned milestones may change based on ongoing priority reviews. Suggestions, feature requests, and community contributions are always welcome!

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
4. **Verification**: Ensure all Python unit tests (`python -m unittest discover -s server/tests -p "test_*.py"`) and frontend checks (`npm run typecheck && npm run test:frontend`) pass cleanly before opening a Pull Request.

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
> The community acoustic models (RVC v2 and Qwen3-TTS) are hosted externally on Hugging Face by independent researchers. They represent experimental synthetic speech models and are neither officially endorsed by nor affiliated with the original voice cast or copyright holders.
> 
> **Asset Distribution Policy:**  
> To respect copyright boundaries, **no commercial game assets or sprite images are bundled or tracked in this Git repository**. The engine functions natively with a stylized procedural holographic silhouette. Users wishing to apply local character sprites do so privately on their own machines (`python scripts/setup_sprites.py`).
> 
> **Notice & Takedown:**  
> If you are a copyright holder and believe any material exceeds fair use or infringes your rights, please open an Issue for prompt resolution or removal.
