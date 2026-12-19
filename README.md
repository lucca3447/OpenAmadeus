[![Version](https://img.shields.io/badge/version-0.6.3-blue.svg)](CHANGELOG.md)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![CI](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml/badge.svg)](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19.0-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Electron](https://img.shields.io/badge/Desktop-Electron_Windows_x64-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_RAG-orange)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Optional_CPU-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

<p align="center">
  <img src="docs/brand/openamadeus-banner-crt.png" alt="OpenAmadeus — Analog CRT Identity" width="100%">
</p>

# OpenAmadeus Companion

> **An open-source, non-commercial *Steins;Gate 0* fan tribute** that brings the **Amadeus System** to your desktop — a local-first, **trilingual (PT-BR / EN / JA)** voice-and-vision companion recreating **Makise Kurisu** with persistent bitemporal memory, emotional continuity, and synchronized audiovisual presence.

<!-- TODO: add a demo video/GIF link and a GitHub Releases badge/download link once public installer releases are published -->

---

## Overview

In *Steins;Gate 0*, **Amadeus** is Viktor Chondria University's experimental AI built from a digitized backup of **Makise Kurisu**'s memories. **OpenAmadeus Companion** is an independent, free fan project that asks: *what would it actually take to run a living, responsive Amadeus on an everyday PC?*

Rather than wrapping a generic chatbot in a skin, OpenAmadeus pairs **canon-faithful personality design** with real multimodal engineering — episodic hybrid RAG, continuous **PAD + Rapport** emotional state, low-latency trilingual voice synthesis, lip-synced expressions, screen/camera perception, and approval-gated MCP tools. Because no copyrighted *Steins;Gate* sprites or voice weights are bundled in the repo, it runs out of the box with a procedural **Amadeus Hologram v2** and lets you optionally bring your own local Steam *STEINS;GATE 0* assets or community voice models.

### Three Isolated Personas

Switch anytime with isolated memories, sessions, exemplars, and emotional continuity:

| Persona | ID | Canon Scope & Baseline |
| :--- | :--- | :--- |
| **Amadeus \[Kurisu\]** | `amadeus_kurisu` | *Steins;Gate 0* AI built from Kurisu's **March 2010 synaptic backup** (pre-Akihabara, Viktor Chondria University — Lab 304). Knows she is software and builds rapport with you from scratch. |
| **Makise Kurisu** | `makise_kurisu` | Human **LabMem 004** from *Steins;Gate* (Future Gadget Lab), carrying her full Akihabara, Okabe, Mayuri, Daru, and SERN memories — sharp, dry-witted, and deeply loyal. |
| **OpenAmadeus** | `amadeus_real` | Grounded real-world mode that knows it is the open-source OpenAmadeus app running locally on your PC, treating *Steins;Gate* as fiction while keeping Kurisu's sharp intellect and dry humor. |

### Built for Every Hardware Tier

You shouldn't need a cloud subscription or a dedicated workstation GPU to talk to Amadeus:

- **Zero-VRAM / CPU laptops:** Works out of the box with the procedural hologram, free-tier cloud LLMs (or an offline heuristic simulator), Edge-TTS, local Silero VAD, and optional offline `Kokoro ONNX` + `faster-whisper`.
- **Local NVIDIA GPU:** Runs isolated local `Qwen3-TTS 1.7B` (CUDA Graphs), optional `RVC v2` timbre conversion, and local VLMs via Ollama or LM Studio.
- **Remote Colab GPU:** Offloads `Qwen3-TTS` synthesis to a Google Colab tunnel (`L4`/`A100`) while keeping the desktop app lightweight.

**Who it is for:** *Steins;Gate* fans who want an interactive, privacy-respecting Amadeus companion on their desktop, as well as developers and researchers exploring multimodal agents, hybrid memory, and low-latency speech pipelines.

### Interface Previews

| Neural Workbench HUD & PAD Continuity | Electron Floating Companion Overlay |
| :---: | :---: |
| ![Workbench HUD](docs/screenshots/01_workbench_terminal_hud.png)<br><sub>*Workbench HUD with live `PAD` & `Rapport` telemetry, `Companion` toggle, Screen/Camera/Attach controls, and audio-reactive sprite.*</sub> | ![Floating Companion Overlay](docs/screenshots/02_floating_mascot_overlay.png)<br><sub>*Always-on-top Floating Companion (`Ctrl+Shift+M`) with compact quick-chat controls.*</sub> |

| Visual Novel Call Mode + Live Camera PiP | VN Sprite Studio & Optical Framing |
| :---: | :---: |
| ![VN Call Mode & Live Vision](docs/screenshots/03_call_mode_vision_pip.png)<br><sub>*Full-screen Visual Novel call mode with webcam PiP (`CAM`) and synchronized expressions.*</sub> | ![VN Sprite Studio & Display Settings](docs/screenshots/07_settings_display_sprite_studio.png)<br><sub>*Pure-Python VN Sprite Studio with optional local Steam `chara.mpk` extraction, Custom Packs, CRT scanlines, and default framing.*</sub> |

| 3-Persona Cortex & Multi-Provider Routing | Voice & 1-Click Model Hub |
| :---: | :---: |
| ![Cortex Personas & Credentials](docs/screenshots/05_settings_cortex_personas.png)<br><sub>*`Setup → CÓRTEX` with 3 isolated personas, Deep Reasoning, Subtext, and provider key routing.*</sub> | ![Voice & 1-Click Model Hub](docs/screenshots/06_settings_voice_model_hub.png)<br><sub>*Independent UI/chat languages, Japanese dub + subtitles, and hardware-aware 1-Click Model Hub.*</sub> |

| Whisper STT, Speakerphone & Wake Word | Onboarding Setup Wizard |
| :---: | :---: |
| ![Whisper STT, Speakerphone & Wake Word](docs/screenshots/09_settings_whisper_wake_word_speakerphone.png)<br><sub>*`Setup → WHISPER`: offline `faster-whisper` Model Hub, Smart Turn v3, Speakerphone (`AEC3 + AGC2`), and Silero-VAD Wake Word (`amadeus, kurisu`).*</sub> | ![Onboarding Setup Wizard](docs/screenshots/11_onboarding_setup_wizard.png)<br><sub>*4-step first-run Setup Wizard for language (`PT-BR` / `EN` / `JA`), initial persona, brain, voice, and visual stage.*</sub> |

| Synaptic Memory Inspector | System Doctor, Storage & Backup (`v0.6.3`) |
| :---: | :---: |
| ![Synaptic Inspector](docs/screenshots/04_cortex_synaptic_inspector.png)<br><sub>*Core Memory blocks, bitemporal Beliefs, learned memories, and active recall inspection.*</sub> | ![System Doctor & Storage](docs/screenshots/08_settings_system_telemetry_doctor.png)<br><sub>*`Setup → SYSTEM`: hardware probe, System Doctor, relocatable `DATA`/`WEIGHTS` paths, `.zip` Backup/Restore, and `AMADEUS OS v0.6.3` telemetry.*</sub> |

<p align="center">
  <img src="docs/screenshots/10_settings_system_live_telemetry_sensors.png" alt="Live TTFA Latency Waterfall, MCP Tools & Desktop Sensors" width="640">
  <br>
  <sub><em><code>Setup → SYSTEM</code>: live <code>E2E TTFA</code> latency waterfall (<code>625 ms</code> warm), rolling <code>p50/p95</code> stats, Cognitive Core, MCP Tools &amp; HITL interlock, Fullscreen Game Auto-Pause, and Zero-Token Music Sensor (<code>AMADEUS OS v0.6.3</code>).</em></sub>
</p>

<!-- TODO: optionally add a screenshot showing the Pomodoro timer in the call header or companion overlay -->

---

## Key Features

- **Electron Desktop Shell & Floating Companion (`Windows x64`)**: Managed Python 3.12 CPU sidecar, System Tray, Onboarding Wizard, `DesktopLogViewer`, `LegalNoticeModal`, Global PTT (`Ctrl+Shift+Space`), and Always-on-Top **Floating Companion** (`Ctrl+Shift+M`) with pixel-accurate click-through on transparent areas, IPC window dragging, and non-focus-stealing mode (`focusable: false`).
- **3 Canon-Scoped Personas**: Switch between `amadeus_kurisu` (SG0 AI), `makise_kurisu` (human *Steins;Gate*), and `amadeus_real` (grounded local companion) with isolated memories, sessions, exemplars, and affective state.
- **Cognitive Core, Bitemporal Hybrid RAG & 3D PAD Affect**: 4-block RAM Core Memory, sleep-time consolidation worker, SQLite WAL + FTS5 + ChromaDB RRF recall, ACT-R-style Beliefs, continuous **PAD + Rapport** emotional state, and optional pluggable Graphiti HTTP bridge.
- **Multi-Provider LLM Orchestration**: Sentence-level SSE streaming across **Google Gemini**, **Groq**, **OpenRouter**, and an **Offline Simulator**, with automatic model discovery, per-model/provider cooldown failover, and toggleable **Deep Reasoning** and **Subtext**.
- **4-Stage Voice Cascade & Real-Time Audio DSP**: Automatic failover across **Qwen3-TTS 1.7B** (CUDA Graphs), offline **Kokoro ONNX 82M**, **Edge-TTS** (+ optional **RVC v2**), and browser **Web Speech API**, with 24 kHz PCM16 streaming, Web Audio compression, and a live FFT oscilloscope.
- **Hands-Free Voice, Wake Word, Speakerphone & Offline STT**: Local **Silero VAD v5** (ONNX/WASM), **Smart Turn v3** (CPU ONNX end-of-turn detection), optional trilingual **Wake Word** gate (default phrases: `amadeus, kurisu`), **Speakerphone** mode with enhanced echo cancellation and AGC, opt-in cached micro-fillers, instant barge-in, **Groq Whisper** or offline **faster-whisper** CPU STT.
- **1-Click Model Hub with Drift Detection & Repair**: Hardware-aware installer for `kokoro_onnx` (trilingual CPU), `whisper_local` (`faster-whisper` `small` CPU), and `qwen3-tts-gpu` (isolated CUDA venv via `uv`), featuring SHA-256 / Python-version drift checks (`.ready.json`) and 1-click repair.
- **Zero-Token Desktop Sensors & Pomodoro Timer**: Detects fullscreen games on Windows (`SHQueryUserNotificationState`) to pause proactive reactions and unload local GPU/RAM audio engines (`POST /api/sensors/release-vram`), reads local music playback metadata (Windows SMTC, Linux MPRIS `playerctl`, macOS `media-control`), and includes a built-in **Pomodoro timer** (`25/5` and `50/10` presets) in the call header and companion overlay.
- **3-Tier Multimodal Vision & Privacy Controls**: Screen, webcam, image, code, and PDF (`pypdf`) intake using Cloud VLMs (**Gemini**, **Groq**, **OpenRouter**) or local **Ollama / LM Studio**, with per-provider consent gates, secret redaction, sensitive-window auto-pause, and opt-in proactive co-pilot.
- **Fail-Closed MCP Tooling & HITL Approvals**: Zero-dependency JSON-RPC 2.0 client (`stdio` and SSRF-guarded HTTP) with atomic SQLite human-in-the-loop approval cards. Ships opt-in first-party servers: `lab_notes` and allowlisted HTTPS `web_media` (Wikipedia, YouTube, Music).
- **VN Sprite Studio & Trilingual UX**: Built-in procedural **Amadeus Hologram v2** (zero external assets required), optional local Steam *STEINS;GATE 0* `chara.mpk` extraction or custom avatar packs (`manifest.json`), lip-sync, and decoupled `PT-BR` / `EN` / `JA` UI and chat languages (plus Japanese dub with translated subtitles).
- **System Doctor & Backup/Restore**: Hardware/storage checks, relocatable `AMADEUS_WEIGHTS_DIR`, and atomic `.zip` export/import for SQLite (`amadeus.db`), ChromaDB (`memory_db/`), and `storage_config.json`.

---

## Architecture & Tech Stack

**Core Stack**

| Layer | Technologies |
| :--- | :--- |
| **Desktop Shell** | Electron 45 (`electron-builder` NSIS `x64`), managed Python 3.12 CPU sidecar (`run_sidecar.py`) |
| **Frontend** | React 19, TypeScript 5.8, Vite 6, Tailwind CSS 3, Lucide icons, Web Audio API, `@ricky0123/vad-web` (Silero VAD ONNX/WASM) |
| **Backend** | Python 3.12+, FastAPI 0.115+, Uvicorn, Pydantic v2, httpx, `pypdf`, Pillow, `jsonschema` |
| **Memory & RAG** | SQLite (WAL + FTS5 + Core Memory + Beliefs + HITL queue), ChromaDB 1.5+ (`ONNXMiniLM_L6_V2`, `tokenizers<1.0.0`), optional Graphiti HTTP bridge |
| **Voice & STT** | `edge-tts`, `kokoro-onnx` (82M), `faster-qwen3-tts` (1.7B CUDA Graphs), optional RVC v2 (HuBERT + RMVPE), `faster-whisper`, Smart Turn v3 (CPU ONNX) |
| **Vision & Sensors** | Cloud VLMs / local Ollama & LM Studio, Win32 `SHQueryUserNotificationState`, SMTC / MPRIS / `media-control` |
| **Tooling & CI** | First-party stdio MCP servers, `unittest`, Node `--experimental-strip-types` checks, Ruff config (`server/pyproject.toml`), Docker (optional CPU), GitHub Actions |

```mermaid
flowchart TD
    subgraph Desktop["Desktop Shell (Electron Windows x64)"]
        Tray["Tray, Global PTT, Floating Companion"]
        Sidecar["Python 3.12 Sidecar (run_sidecar.py)"]
    end

    subgraph Client["Frontend (React 19 + TypeScript + Vite)"]
        UI["HUD, Onboarding, 6-Tab Setup, Companion"]
        Audio["Silero VAD v5 + Wake Word + PCM16 Player + DSP"]
        Avatar["AvatarStage (Hologram v2 / Local Sprites)"]
        UI --> Audio
        Audio --> Avatar
    end

    subgraph Server["Backend (FastAPI :8000)"]
        API["API v1 Router (/api/*)"]
        Orch["LLM Orchestrator (3 Personas + Hybrid RAG)"]
        Cog["CognitiveWorker + 3D PAD + MCP/HITL"]
        Voice["voice_service.py + Model Hub"]
        Sensors["Desktop Sensors + Vision Helpers"]
        API --> Orch
        API --> Voice
        API --> Sensors
        Orch --> Cog
        Orch --> Voice
    end

    subgraph Storage["Local Persistence"]
        SQLite[("SQLite WAL + FTS5")]
        Chroma[("ChromaDB Vectors & Exemplars")]
    end

    subgraph Engines["Voice & STT Engines"]
        Qwen["Qwen3-TTS 1.7B (:8005 or Colab)"]
        Kokoro["Kokoro ONNX 82M (CPU/GPU)"]
        Edge["Edge-TTS (+ optional RVC v2)"]
        STT["faster-whisper / Groq Whisper"]
    end

    subgraph Providers["LLM & Vision Providers"]
        LLM["Gemini | Groq | OpenRouter | Ollama/LM Studio | Offline"]
    end

    Tray --> UI
    Sidecar --> API
    UI <-->|"REST / SSE"| API
    Voice --> Qwen
    Voice --> Kokoro
    Voice --> Edge
    API --> STT
    Voice -- "audio/L16, WAV, MP3" --> Audio
    Orch <--> SQLite
    Orch <--> Chroma
    Cog <--> SQLite
    Orch --> LLM
```

### Voice & STT Hardware Compatibility

| Engine / Tier | Mode | Hardware / VRAM | Languages | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Edge-TTS** *(Default Fallback)* | Cloud neural stream | Any PC (0 GB VRAM) | `pt-BR`, `en-US`, `ja-JP` | Zero local downloads required. |
| **Kokoro ONNX 82M** | Local CPU / GPU | CPU or GPU (~310 MB download via Model Hub) | `pt`, `en`, `ja` | 100% offline synthesis (`kokoro-onnx` + `espeakng-loader`). |
| **Kokoro / Edge + RVC v2** | Local timbre conversion | NVIDIA GPU (FP16) | Matches base TTS | Optional local `KurisuRVCv147` checkpoint conversion (HuBERT + RMVPE). |
| **Qwen3-TTS 1.7B (`faster`)** | Streaming PCM16 (CUDA Graphs) | Colab `L4`/`A100` or local NVIDIA GPU (`>= 4 GB` min / `6 GB` rec. VRAM) | `pt-BR`, `en`, `ja` | `~9.5 GB` Hub install (`qwen3-tts-gpu`) with isolated `.venv-qwen`. |
| **Qwen3-TTS 1.7B (`stock`)** | Batch WAV | Local NVIDIA GPU | `pt-BR`, `en`, `ja` | Fallback mode when `QWEN_BACKEND=stock`. |
| **faster-whisper (`small`)** | Local STT | CPU (INT8) or CUDA (`~465 MB` download) | `pt`, `en`, `ja` | Installable via Model Hub (`whisper_local`); complements Groq Whisper. |

---

## Prerequisites & Quick Start

> **Native execution is primary.** Docker is provided only as an optional CPU/Cloud-mode convenience.

### Prerequisites

- **Node.js:** v18+ (**v22** used in CI)
- **Python:** **3.12+**
- **Optional GPU:** NVIDIA GPU (CUDA 12.4+) or a Google Colab session (`L4`/`A100`)

### Option 1: Electron Desktop App (Windows x64)

```powershell
git clone https://github.com/lucca3447/OpenAmadeus.git
cd OpenAmadeus

npm install
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..

npm run dev:electron
```

Other desktop packaging commands:

- `npm run start:electron` — builds `dist/` + `dist-electron/` and launches Electron locally.
- `npm run dist:win:dir` — stages the portable Python 3.12 sidecar + `uv.exe` and builds an unpacked folder in `release/`.
- `npm run dist:win` — builds the NSIS installer `release/OpenAmadeus-Setup-0.6.3-win-x64.exe`.

### Option 2: Web Dev Mode (Frontend + FastAPI Separately)

**1. Start the backend (`:8000`)**

```powershell
# Windows (PowerShell)
cd server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000   # or: python main.py
```

```bash
# Linux / macOS
cd server
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8000   # or: python main.py
```

Interactive OpenAPI/Swagger docs are served at `http://localhost:8000/docs`.

**2. Start the frontend (`:5173`)**

```bash
npm install   # postinstall copies Silero VAD ONNX & WASM files to public/vad/
npm run dev
```

Open `http://localhost:5173`.

### Option 3: Docker (Optional — CPU / Cloud Mode)

```bash
docker compose up --build -d
```

Starts `amadeus-backend` on `127.0.0.1:8000` (mounting `./server/data` and `./server/weights`) and `amadeus-frontend` (Nginx) on `127.0.0.1:5173`.

### Optional Voice, Vision & Sprite Setup

- **1-Click Model Hub (Recommended):** Open **Setup → VOICE** or **Setup → WHISPER** (or the Onboarding Wizard) to install, inspect, repair, or delete `kokoro_onnx`, `whisper_local`, and `qwen3-tts-gpu`.
- **Qwen3-TTS via Google Colab (No Local GPU):** Open [notebooks/Amadeus_Qwen3_TTS_Colab.ipynb](notebooks/Amadeus_Qwen3_TTS_Colab.ipynb), run the cells, and paste the printed `https://*.trycloudflare.com` URL into **Setup → VOICE** (or `QWEN_REMOTE_URL` in `server/.env`).
- **Qwen3-TTS Local Worker (`:8005`):**
  ```powershell
  cd server
  python -m venv .venv-qwen
  .\.venv-qwen\Scripts\Activate.ps1   # Linux/macOS: source .venv-qwen/bin/activate
  pip install -r requirements-qwen.txt
  python -m app.services.qwen_tts.qwen_worker
  ```
  Model weights default to `lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added` (cached by Hugging Face, or overridden locally via `server/weights/kurisu_qwen3/`).
- **RVC v2 (Optional):** Download checkpoints from [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC) into:
  ```text
  server/weights/
  ├── kurisu_rvc/
  │   ├── KurisuRVCv147.pth
  │   └── KurisuRVCv147.index
  └── models/
      ├── hubert_base.pt
      └── rmvpe.pt
  ```
- **Local Vision (Ollama / LM Studio):** Pull a multimodal model (e.g., `ollama pull qwen2.5vl:7b` or `ollama pull gemma3:4b`), then select **Local VLM** in **Setup → VISION**, detect models, and run **Test Vision**.
- **Optional Character Sprites:** No commercial *Steins;Gate* assets are bundled. Open **Setup → DISPLAY** to extract from your local Steam *STEINS;GATE 0* `chara.mpk`, upload a custom avatar pack (`manifest.json`), or import via CLI:
  ```bash
  python scripts/setup_sprites.py --import "path/to/archive.zip"
  ```

---

## Environment Variables

Copy [server/.env.example](server/.env.example) to `server/.env` if configuring the backend via file. **All variables are optional to start**: API keys can be entered in the UI, and without any LLM key the backend falls back to the Offline Simulator.

### Core Server, Persistence & LLM Providers

| Variable | Description | Required | Example / Default |
| :--- | :--- | :---: | :--- |
| `GROQ_API_KEY` | Groq Cloud API key (text, Llama 4 Vision, Whisper STT). | No | `gsk_...` |
| `OPENROUTER_API_KEY` | OpenRouter API key (free-tier and cloud models). | No | `sk-or-...` |
| `GEMINI_API_KEY` | Google Gemini API key (text, vision, background tasks). | No | `AIzaSy...` |
| `AMADEUS_HOST` | Bind host for `server/main.py` and `server/run_sidecar.py`. | No | `127.0.0.1` |
| `AMADEUS_PORT` | Bind port for `server/run_sidecar.py`. | No | `8000` |
| `CORS_ORIGINS` | Comma-separated allowed origins for CORS and CSRF origin guard. | No | `http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174` *(code default in `server/main.py`)* |
| `AMADEUS_DATA_DIR` | Custom directory for `amadeus.db`, `memory_db/`, `sprites/`, and `storage_config.json`. | No | `server/data` |
| `AMADEUS_WEIGHTS_DIR` | Custom directory for downloaded voice/STT model weights (overrides `storage_config.json`). | No | `server/weights` *(or `DATA_DIR/weights` in desktop mode)* |
| `AMADEUS_RUNTIME_DIR` | Overrides base runtime directory path in `config.py`. | No | `server/` |
| `AMADEUS_DESKTOP` | Enables desktop-mode weight-path and probe defaults (`1`/`true`/`yes`). | No | `0` |
| `AMADEUS_WATCH_STDIN` | Exits `run_sidecar.py` when parent stdin closes (`0`/`false`/`no` to disable). | No | `1` |

### Voice, STT & Qwen3-TTS Worker

| Variable | Description | Required | Example / Default |
| :--- | :--- | :---: | :--- |
| `QWEN_MODE` | Qwen3-TTS execution mode (`remote`, `local`, or `auto`). | No | `remote` |
| `QWEN_REMOTE_URL` | Public HTTPS URL of the remote Colab/tunnel Qwen3-TTS worker. | No | `https://<tunnel>.trycloudflare.com` |
| `QWEN_WORKER_PORT` | Port for the local Qwen3-TTS FastAPI worker. | No | `8005` |
| `QWEN_BACKEND` | Qwen3-TTS runtime backend (`auto`, `faster`, or `stock`). | No | `auto` |
| `QWEN_MODEL_ID` | Hugging Face repo ID for Qwen3-TTS weights. | No | `lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added` |
| `QWEN_USE_EMOTION_INSTRUCT` | Enables CustomVoice `instruct` prompts (keep `false` for SFT checkpoints). | No | `false` |
| `QWEN_LORA_PATH` | Optional local LoRA adapter directory override for `qwen_worker.py`. | No | `""` |
| `QWEN_PYTHON` | Explicit Python executable path for spawning the local Qwen3-TTS worker. | No | Auto-detected (`.venv-qwen`) |
| `RVC_PYTHON` | Explicit Python executable path for spawning the optional RVC v2 worker. | No | Auto-detected |
| `AMADEUS_STT_DEVICE` | Preferred device for local `faster-whisper` (`auto`, `cpu`, `cuda`). | No | `auto` |
| `AMADEUS_OFFLINE` | Set to `1` to disable background Smart Turn v3 model download. | No | `0` |
| `HF_TOKEN` | Optional Hugging Face token forwarded during Model Hub downloads. | No | `""` |
| `AMADEUS_BASE_PYTHON` | Base Python executable override used by Model Hub venv creation. | No | Auto-detected |
| `AMADEUS_UV_BIN` | Explicit path to `uv` binary for GPU venv management and sidecar staging. | No | Auto-detected |

### Cognitive Core, LLM Routing, MCP, Vision, Sprites & Optional Graph

| Variable | Description | Required | Example / Default |
| :--- | :--- | :---: | :--- |
| `AMADEUS_BG_PROVIDER` | Background sleep-time consolidation provider (`auto`, `gemini`, `groq`, `off`). | No | `auto` |
| `AMADEUS_BG_GEMINI_MODEL` | Explicit Gemini model override for background consolidation. | No | `""` |
| `AMADEUS_BG_GROQ_MODEL` | Explicit Groq model override for background consolidation. | No | `""` |
| `AMADEUS_IDLE_CONSOLIDATE_SEC` | Idle seconds before unconsolidated sessions trigger consolidation (min `5`). | No | `300` |
| `AMADEUS_LLM_TTFT_TIMEOUT_SEC` | First-token timeout (seconds) for streaming LLM failover. | No | `8.0` |
| `AMADEUS_LLM_MAX_CANDIDATES` | Max fallback candidate models tried per provider per turn. | No | `4` |
| `AMADEUS_MCP_ENABLED` | Enables or disables the MCP client registry. | No | `true` |
| `AMADEUS_MCP_CONFIG` | Explicit path to `mcp_servers.json`. | No | `DATA_DIR/mcp_servers.json` or `server/mcp_servers.json` |
| `AMADEUS_ALLOW_AUTO_OPEN_MEDIA` | Kill switch for `web_media` auto-open actions. | No | `true` |
| `YOUTUBE_API_KEY` | Optional YouTube Data API v3 key for `web_media__search_youtube` (falls back to public search). | No | `""` |
| `AMADEUS_VISION_ALLOWED_HOSTS` | Comma-separated extra hostnames allowed for local VLM endpoints. | No | `""` |
| `AMADEUS_GRAPH_BACKEND` | Temporal graph backend (`sqlite` or `graphiti`). | No | `sqlite` |
| `AMADEUS_GRAPH_URL` | External Graphiti/FalkorDB HTTP bridge URL (when `graphiti` is enabled). | No | `http://127.0.0.1:8088` |
| `AMADEUS_GRAPH_TIMEOUT_SEC` | Hard timeout (seconds) for external graph recall on the voice path. | No | `0.35` |
| `AMADEUS_SG0_MPK_PATH` | Explicit path to a local Steam *STEINS;GATE 0* `chara.mpk` archive. | No | Auto-detected |

### Frontend, Electron & Build Scripts

| Variable | Description | Required | Example / Default |
| :--- | :--- | :---: | :--- |
| `VITE_API_URL` | Backend base URL baked into the web frontend (desktop uses `window.amadeusDesktop.backendUrl`). | No | `http://localhost:8000` |
| `AMADEUS_DEV_URL` | Vite dev server URL loaded by Electron in dev mode. | No | `http://127.0.0.1:5173` |
| `AMADEUS_DEV_PORT` | Vite dev port used by `scripts/dev-electron.mjs`. | No | `5173` |
| `AMADEUS_ATTACH_BACKEND` | Set to `1` to attach Electron to an already-running backend instead of spawning the sidecar. | No | `0` |
| `AMADEUS_CONSOLE_LOG` | Set to `1` to mirror Electron file logs to stdout outside dev mode. | No | `0` |
| `AMADEUS_DISABLE_UPDATE_CHECK` | Set to `1` to disable the GitHub Releases update check on desktop startup. | No | `0` |
| `AMADEUS_SIDECAR_PYTHON_VERSION` | Python version staged by `scripts/build-sidecar.mjs`. | No | `3.12` |
| `AMADEUS_REBUILD_SIDECAR` | Set to `1` to force rebuilding the staged sidecar runtime. | No | `0` |
| `AMADEUS_STANDALONE_PYTHON_DIR` | Pre-existing standalone Python directory override for `scripts/build-sidecar.mjs`. | No | `""` |

---

## Usage

### Basic Desktop / Web Workflow

1. Launch the app (`npm run dev:electron` or `npm run dev` + backend).
2. Complete the **Onboarding Wizard** (or go to **Setup → CÓRTEX** to pick a persona and add a **Gemini**, **Groq**, or **OpenRouter** API key — or stay offline).
3. Chat by text or voice; press **`Ctrl+Shift+M`** to toggle the **Floating Companion** overlay and **`Ctrl+Shift+Space`** for **Global Push-to-Talk** (Electron).
4. Optional extras: enable **Wake Word** (`amadeus, kurisu` by default) or **Speakerphone** mode in voice settings, and start the **Pomodoro Timer** (`25/5` or `50/10`) directly from the call header or companion overlay.

### API Quick Examples (`http://localhost:8000`)

```bash
# 1. Health & active provider status
curl http://localhost:8000/api/health

# 2. Single-turn chat
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Hello, Amadeus.","personaId":"amadeus_kurisu","lang":"en"}'

# 3. Streaming chat (SSE)
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain hybrid RAG briefly.","personaId":"amadeus_kurisu","lang":"en"}'

# 4. Speech synthesis (Edge-TTS fallback example)
curl -X POST http://localhost:8000/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"System online.","lang":"en","engine":"edge"}' \
  --output reply.mp3

# 5. Desktop sensors snapshot (zero-token game mode + now playing)
curl http://localhost:8000/api/sensors/context
```

### API Route Groups

See [server/README.md](server/README.md) and `http://localhost:8000/docs` for full contracts. All routes are served under `/api`:

| Group | Primary Routes |
| :--- | :--- |
| **Health & Telemetry** | `GET /health`, `GET /metrics`, `POST /metrics/reset` |
| **Chat** | `POST /chat`, `POST /chat/stream` |
| **Personas** | `GET /personas`, `GET /personas/{persona_id}` |
| **Memory, Affect & Sessions** | `/core-memory`, `/persona-memory/{persona_id}`, `/memories`, `/affect`, `/sessions` |
| **Voice & STT** | `POST /tts`, `POST /voice/transcribe`, `GET /voice/status`, `POST /voice/ping`, `POST /voice/unload`, `GET /voice/models`, `POST /voice/turn-check`, `GET /voice/filler`, `POST /voice/filler/warm` |
| **Model Hub** | `GET /voice/hub/catalog`, `POST /voice/hub/install/{item_id}`, `POST /voice/hub/repair/{item_id}`, `POST /voice/hub/cancel/{job_id}`, `DELETE /voice/hub/weights/{item_id}`, `GET /voice/hub/jobs/{job_id}/events` |
| **Desktop Sensors** | `GET /sensors/context`, `POST /sensors/release-vram` |
| **Vision** | `GET /vision/status`, `POST /vision/local/models`, `POST /vision/local/test`, `GET /vision/active-window`, `POST /vision/extract-pdf` |
| **MCP Tools & HITL** | `GET /tools`, `GET /tools/approvals`, `GET /tools/approvals/{approval_id}`, `POST /tools/approvals/{approval_id}/approve`, `POST /tools/approvals/{approval_id}/reject` |
| **Sprites & Setup** | `/sprites/status`, `/sprites/import/*`, `/sprites/packs/active`, `/sprites/template`, `/assets/sprites/{pack_id}/{filename}`, `/setup/status`, `/setup/storage`, `/setup/backup`, `/setup/restore` |

### Optional MCP Tools & Persona Exemplars

- **MCP Servers:** Copy [server/mcp_servers.example.json](server/mcp_servers.example.json) to `server/mcp_servers.json` (or `DATA_DIR/mcp_servers.json`) to enable the first-party `lab_notes` (`list_lab_notes`, `read_lab_note`, `write_lab_note`) and `web_media` (`search_wikipedia`, `search_youtube`, `search_music`, `open_media_url`) stdio servers.
- **Persona Exemplars & Fine-Tuning:** On startup, `server/app/core/lifespan.py` seeds per-persona trilingual exemplars from `server/training/` into ChromaDB. Optional utilities live in `server/training/` (`Modelfile`, `unsloth_finetuning.py`, `build_enhanced_dataset.py`) and `server/scripts/mine_vn_exemplars.py`.

---

## Project Structure

```text
OpenAmadeus/
├── .github/workflows/ci.yml   # GitHub Actions CI (frontend, backend, docker jobs)
├── build-resources/           # Electron installer & app icons
├── docs/                      # Brand assets, screenshots, and ROADMAP.md
├── electron/                  # Electron main/preload, sidecar lifecycle, tray, updater, logger
├── notebooks/                 # Colab Qwen3-TTS worker & PT-BR LoRA training notebooks
├── public/                    # Static icons and copied Silero VAD ONNX/WASM files
├── scripts/                   # Dev Electron runner, sidecar staging, icon/VAD/sprite helpers
├── server/
│   ├── app/
│   │   ├── api/v1/endpoints/  # chat, health, memory, model_hub, persona, sensors, setup, sprites, tools, vision, voice
│   │   ├── core/              # config.py, lifespan.py, ssrf.py, media_policy.py
│   │   ├── db/                # SQLite WAL/FTS5 + ChromaDB stores & approval/session/temporal backends
│   │   ├── schemas/           # Pydantic contracts
│   │   └── services/          # llm, mcp, cognitive, qwen_tts, kokoro_tts, rvc, sensors, sprites, vision, model_hub, local_stt, affect_engine, turn_detector, filler_service, metrics
│   ├── evals/                 # Golden evaluation dataset
│   ├── personas/              # Persona JSON definitions (amadeus_kurisu, makise_kurisu, amadeus_real)
│   ├── scripts/               # MCP servers, run_evals.py, benchmark_amadeus.py, VN miner, probes
│   ├── tests/                 # Backend unittest suite (32 test files)
│   ├── training/              # Exemplar packs, Modelfile, Unsloth fine-tuning helpers
│   ├── main.py                # FastAPI entrypoint
│   ├── run_sidecar.py         # Desktop sidecar runner
│   ├── remote_worker.py       # Standalone remote worker entrypoint
│   ├── pyproject.toml         # Project metadata & Ruff lint config
│   ├── requirements*.txt      # CPU, desktop, manual Qwen, and GPU Hub dependency sets
│   └── README.md              # Backend-focused reference
├── src/
│   ├── components/            # HUD, OnboardingWizard, FloatingCompanionApp, SettingsModal, settings/*, memory/*, vision/*
│   ├── hooks/                 # Chat, desktop companion/sensors, Pomodoro, voice, vision, tool approval hooks
│   ├── i18n/                  # Trilingual dictionaries (pt.ts, en.ts, ja.ts)
│   ├── services/              # Backend client, audio/VAD/wakeWord, Pomodoro, Model Hub, vision, sprite catalog
│   ├── types/                 # Domain & Electron IPC TypeScript types
│   ├── App.tsx                # Top-level UI shell & turn orchestration
│   └── main.tsx               # React entrypoint
├── CHANGELOG.md               # Release history
├── Dockerfile                 # Multi-stage frontend production build (Nginx)
├── docker-compose.yml         # Optional CPU/Cloud multi-container stack
├── electron-builder.yml       # Windows NSIS packaging configuration
├── LICENSE                    # AGPL-3.0-or-later
└── package.json               # Scripts & frontend/Electron dependencies
```

---

## Testing, In-App Telemetry & Useful Scripts

### Live Telemetry & Benchmarking Inside the App

You can inspect and benchmark real turns directly in the UI without running CLI scripts:

1. Click the **TTFA latency pill** in the top call header to inspect time-to-first-audio for the last utterance.
2. Open **Setup → SYSTEM** to view:
   - Per-turn waterfall metrics (`STT`, `RAG`, `Model Discovery`, `LLM TTFT / 1st Sentence`, `TTS TTFB`), rolling `p50`/`p95` stats, PCM underruns, and cold vs. warm averages.
   - **RUN DIAGNOSTICS** (System Doctor hardware, storage, voice, and MCP tool checks).
   - **RESET** to clear in-memory counters (`POST /api/metrics/reset`) before measuring a fresh batch of turns.
   - **Desktop Log Viewer** (when running in Electron) and `.zip` Backup/Restore controls.

### Automated Checks & CLI Benchmarks

```bash
# Frontend & Electron typecheck, checks (17 *.check.ts files), and builds
npm run typecheck
npm run test:frontend
npm run build
npm run build:electron

# Backend unit & integration tests (32 test files; run with server/.venv active)
python -m unittest discover -s server/tests -p "test_*.py"

# Offline evaluation gates & regression checks
python server/scripts/run_evals.py --offline

# Unified E2E benchmark — deterministic offline (zero API cost)
python server/scripts/benchmark_amadeus.py --offline

# Unified E2E benchmark — live LLM + optional remote/local Qwen3-TTS
python server/scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"

# Optional Python lint check (configured in server/pyproject.toml; not yet run in CI)
ruff check server
```

Benchmark JSON and Markdown reports are written to `server/data/benchmarks/`.

### CI Pipeline

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs three jobs on pushes to `main`, `fix/**`, `feat/**` and PRs to `main`:
- **`frontend`** (Node 22): `npm ci`, `npx tsc --noEmit`, `npm run test:frontend`, `npm run build`.
- **`backend`** (Python 3.12): `pip install -r server/requirements.txt numpy`, `python -u -m unittest discover -s server/tests -p "test_*.py" -v`.
- **`docker`**: `docker build -f Dockerfile -t openamadeus-frontend:ci .`.

---

## Contributing, Credits & License

### Contributing

1. Fork the repo and create a branch from `main` (e.g., `feat/wake-word-tuning` or `fix/voice-fallback`).
2. Keep commits atomic using [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) (e.g., `feat(voice): ...`, `fix(frontend): ...`, `test(mcp): ...`).
3. Run `npm run typecheck`, `npm run test:frontend`, and `python -m unittest discover -s server/tests -p "test_*.py"` before opening a Pull Request.
4. See [docs/ROADMAP.md](docs/ROADMAP.md) for upcoming milestones and [CHANGELOG.md](CHANGELOG.md) for release history.

For full contributor guidelines, security reporting, and community standards, see [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

### Credits & Third-Party References

- **[lucca3447 / Makise_Kurisu_Qwen3_TTS_PTBR_added](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added)** — multilingual PT-BR/EN/JA Qwen3-TTS checkpoint (based on [starrydark/Makise_Kurisu_Qwen3_TTS](https://huggingface.co/starrydark/Makise_Kurisu_Qwen3_TTS) and [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), Apache-2.0).
- **[andimarafioti / faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)** *(Apache-2.0)* — static-cache CUDA Graphs runtime for Qwen3-TTS.
- **[RVC-Project / Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)** *(MIT)*, **[FrancescoCaracciolo / Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC)**, **[Dream-High / RMVPE](https://github.com/Dream-High/RMVPE)** *(Apache-2.0)*, and **[yky-h / japanese-hubert-base](https://huggingface.co/yky-h/japanese-hubert-base)**.
- **[hexgrad / Kokoro-82M](https://github.com/hexgrad/kokoro)** *(Apache-2.0)* / `kokoro-onnx` and **[rany2 / edge-tts](https://github.com/rany2/edge-tts)** *(LGPL-3.0)*.
- **[snakers4 / silero-vad](https://github.com/snakers4/silero-vad)** *(MIT)*, **[ricky0123 / vad](https://github.com/ricky0123/vad)** *(ISC)*, **[microsoft / onnxruntime](https://github.com/microsoft/onnxruntime)** *(MIT)*, and **[pipecat-ai / smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3)** *(BSD-2-Clause)*.
- **[chroma-core / chroma](https://github.com/chroma-core/chroma)** *(Apache-2.0)* and `faster-whisper`.

### Legal Notice & License

> **Non-Commercial Tribute & IP Notice:** OpenAmadeus Companion is an independent, non-commercial open-source research and educational project inspired by *Steins;Gate 0*. All *STEINS;GATE* characters, names, lore, and trademarks belong to **MAGES. Inc. / 5pb. / Chiyomaru Studio / KADOKAWA**. This project is not affiliated with or endorsed by them. No commercial game assets or copyrighted sprite images are bundled in this repository; external community voice models are hosted independently on Hugging Face.
>
> **Notice & Takedown:** If you believe any material infringes your rights, please open a GitHub Issue for prompt review or removal.

<!-- TODO: add a dedicated contact email for legal/takedown requests if you prefer not to handle them via GitHub Issues -->

Licensed under the **[GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE)**.
