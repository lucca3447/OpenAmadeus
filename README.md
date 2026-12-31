[![Version](https://img.shields.io/badge/version-0.10.5-blue.svg)](CHANGELOG.md)
[![Releases](https://img.shields.io/github/v/release/lucca3447/OpenAmadeus?include_prereleases&label=releases&color=orange)](https://github.com/lucca3447/OpenAmadeus/releases)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![CI](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml/badge.svg)](https://github.com/lucca3447/OpenAmadeus/actions/workflows/ci.yml)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19.3-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Electron](https://img.shields.io/badge/Desktop-Electron_Windows_x64-47848F?logo=electron&logoColor=white)](https://www.electronjs.org/)
[![sqlite-vec](https://img.shields.io/badge/sqlite--vec-Single--File_ACID_RAG-orange)](https://github.com/asg017/sqlite-vec)
[![Website](https://img.shields.io/badge/web-openamadeus.tech-f97316)](https://www.openamadeus.tech/)
[![Discord](https://img.shields.io/badge/Discord-Join_Community-5865F2?logo=discord&logoColor=white)](https://discord.com/invite/kSjHuBnD9)
[![Docker](https://img.shields.io/badge/Docker-Optional_CPU-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/brand/openamadeus-banner-crt.png" alt="OpenAmadeus — Analog CRT Identity" width="100%">
</p>

# OpenAmadeus Companion

> **An open-source, non-commercial *Steins;Gate 0* fan tribute** that brings the **Amadeus System** to your desktop — a local-first, **multilingual (PT-BR / EN / JA / `zh-CN`)** voice-and-vision companion recreating **Makise Kurisu** with single-file ACID memory, emotional continuity, and a unified **0 GB neural VRAM** Avatar Studio.

<p align="center">
  <a href="https://www.openamadeus.tech/"><strong>openamadeus.tech</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/lucca3447/OpenAmadeus/releases"><strong>Download v0.10.5 (Releases)</strong></a> &nbsp;·&nbsp;
  <a href="https://discord.com/invite/kSjHuBnD9"><strong>Discord</strong></a> &nbsp;·&nbsp;
  <a href="docs/AVATAR_STUDIO_GUIDE.md"><strong>Avatar Studio Guide</strong></a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md"><strong>Changelog</strong></a>
</p>

<p align="center">
  <img src="docs/screenshots/demo_avatar_studio_v080.gif" alt="OpenAmadeus v0.8.0 — Living 2.5D, Live2D & 3D VRM (WIP)" width="780">
  <br>
  <sub><em>Avatar Studio: Living 2.5D WebGL2 · Live2D sandbox iframe · 3D VRM (WIP)  <code>docs/screenshots/</code>.</em></sub>
</p>

---

## Overview

In *Steins;Gate 0*, **Amadeus** is Viktor Chondria University's experimental AI built from a digitized backup of **Makise Kurisu**'s memories. **OpenAmadeus Companion** is an independent, free fan project that asks: *what would it actually take to run a living, responsive Amadeus on an everyday PC?*

Rather than wrapping a generic chatbot in a skin, OpenAmadeus pairs **canon-faithful personality design** with real multimodal engineering — single-file **`sqlite-vec`** episodic hybrid RAG, continuous **PAD + Rapport** emotional state, low-latency multilingual voice synthesis, a **4-layer 60 FPS behavioral Avatar Studio**, screen/camera/document perception, and approval-gated MCP tools. Because the repository and installer are **100% OSI-clean** (zero copyrighted *Steins;Gate* assets or proprietary Live2D SDK binaries bundled), it runs out of the box with the procedural **Amadeus Hologram** and lets you optionally bring your own local sprites, Live2D models, or `.vrm` avatars.

### Three Isolated Personas

Switch anytime with isolated memories, sessions, exemplars, and emotional continuity — and import/export via **Character Cards V2/V3 (`.png` / `.charx`)**:

| Persona | ID | Canon Scope & Baseline |
| :--- | :--- | :--- |
| **Amadeus \[Kurisu\]** | `amadeus_kurisu` | *Steins;Gate 0* AI built from Kurisu's **March 2010 synaptic backup** (pre-Akihabara, Viktor Chondria University — Lab 304). Knows she is software and builds rapport with you from scratch. |
| **Makise Kurisu** | `makise_kurisu` | Human **LabMem 004** from *Steins;Gate* (Future Gadget Lab), carrying her full Akihabara, Okabe, Mayuri, Daru, and SERN memories — sharp, dry-witted, and deeply loyal. |
| **OpenAmadeus** | `amadeus_real` | Grounded real-world mode that knows it is the open-source OpenAmadeus app running locally on your PC, treating *Steins;Gate* as fiction while keeping Kurisu's sharp intellect and dry humor. |

### Built for Every Hardware Tier

You shouldn't need a cloud subscription or a dedicated workstation GPU to talk to Amadeus:

| Mode | VRAM | Voice / Face / Memory Stack | Setup |
| :--- | :---: | :--- | :--- |
| **CPU-Only / Laptops** | **0 GB** | 0 GB Avatar Studio, `Kokoro ONNX` / `Pocket TTS EN` / `Edge-TTS`, `DuplexTurn Nano`, `wav2arkit_cpu` ARKit-52, `multilingual-e5-small` + `hs-rerank-1` | Default out of the box (hash-pinned Python 3.12 CPU sidecar) |
| **Local NVIDIA GPU** | `6–16 GB+` | Isolated `server/gpu_worker/` (`DATA_DIR/venvs/gpu_worker`): Kurisu `1.7B` SFT `Qwen3-TTS` (`CustomVoice` default, `Base` opt-in Voice Clone), GPU `face3d` (`LAM_Audio2Expression`), `rag_gpu`, `DuplexTurn Small` (`16 GB+`) | 1-click via **Model Hub** (zero `torch`/`grpcio` in desktop lockfiles) |
| **Remote Google Colab** | **0 GB local** | Same unified `server/gpu_worker/` on Colab `L4`/`A100` with `tar.zst` Drive venv cache, DoH TCP `443` tunnel chain & Bearer auth | Run **3 cells** in [`Amadeus_GPU_Worker_Colab.ipynb`](notebooks/Amadeus_GPU_Worker_Colab.ipynb) and paste `https://...#token=...` in **Setup → VOICE** |

### Interface Previews (`v0.10.5`)

> All 4 previews below were captured cleanly in English (`en`) via headless Chromium (`1280×800`) against synthetic mock responses — zero personal data, zero real tokens, zero copyrighted assets.

| Local Model Hub (SHA-256 + Smart Bundle) | Voice & Unified GPU Worker (1-Click `#token=`) |
| :---: | :---: |
| ![OpenAmadeus v0.10.5 Model Hub](docs/screenshots/v0105_model_hub.png)<br><sub>*`Setup → MODEL HUB`: 1-click CPU/GPU packs, `HTTPS + SHA-256 Fail-Closed` mirror badge, Recommended Bundle, and dynamic per-pack VRAM warnings.*</sub> | ![OpenAmadeus v0.10.5 Voice and GPU Worker](docs/screenshots/v0105_voice_gpu_worker.png)<br><sub>*`Setup → VOICE`: Remote Colab / local CUDA routing, synthetic `https://example-worker.trycloudflare.com` endpoint, session-only Bearer token, and live worker telemetry.*</sub> |

| Mind v2 Synaptic Memory Inspector (`sqlite-vec`) | Avatar Studio (`0 GB` Neural VRAM · `3D VRM` WIP) |
| :---: | :---: |
| ![OpenAmadeus v0.10.5 Mind v2 Memory Inspector](docs/screenshots/v0105_mind_memory_inspector.png)<br><sub>*`Synaptic Inspector`: Bitemporal `amadeus.db` schema v3 memories, RAM blocks, observations, entity tags, and `MEMORY.md` / Obsidian `.zip` / Anki `.tsv` export.*</sub> | ![OpenAmadeus v0.10.5 Display Avatar Studio](docs/screenshots/v0105_display_avatar_studio.png)<br><sub>*`Setup → DISPLAY`: 4 pluggable stages, `Auto → HeadAudio → wLipSync → Formant` Speech-to-Face cascade, `.vrma` / 6-layer motion, and experimental `OpenANI-1` (off by default).*</sub> |

<details>
<summary><strong>Community stage previews &amp; earlier captures</strong> — Live2D, Living 2.5D, 3D VRM (WIP), Floating Companion, Cortex &amp; Onboarding</summary>

> **Asset Attribution:** Previews below feature third-party community models loaded locally into `DATA_DIR` (never bundled in the repository or installer): Live2D **Kurisu 08 by [@linaqruf_](https://x.com/linaqruf_) × Astra · STEINS;GATE fan model** and 3D VRM **[Makise Kurisu / 牧瀬紅莉栖](https://hub.vroid.com/en/characters/8276698905559025084/models/7316914820220871940) (Lab Coat)** by [er123wjenny](https://hub.vroid.com/en/users/27870955) *(VRoid Hub)*.

| Neural Workbench HUD + Live2D + Silent `<think>` (`v0.8.0`) | Electron Floating Companion Overlay |
| :---: | :---: |
| ![Workbench HUD with Live2D and Silent Reasoning](docs/screenshots/workbench_live2d_think.png)<br><sub>*Workbench HUD showing Live2D (`Kurisu 08`), collapsed silent `<think>` bubble (isolated from TTS), `SQLITE-VEC`, and live `PAD` / `Rapport` telemetry.*</sub> | ![Floating Companion Overlay](docs/screenshots/02_floating_mascot_overlay.png)<br><sub>*Always-on-top Floating Companion (`Ctrl+Shift+M`) with pixel-accurate click-through, quick-chat controls, and Pomodoro timer.*</sub> |

| Unified Avatar Studio (`v0.8.0`) | Cortex Connection Registry & Character Cards (`v0.8.0`) |
| :---: | :---: |
| ![Avatar Studio Living 2.5D](docs/screenshots/avatar_studio_living_25d.png)<br><sub>*`Setup → DISPLAY` Avatar Studio (`0 GB Neural VRAM`): 4 pluggable stages, 1-Click Steam import, `174/174` `.depth.png` cache, and `lipsync-2d`.*</sub> | ![Cortex Connection Registry](docs/screenshots/settings_cortex_connections.png)<br><sub>*Priority-ordered Connection Registry (Gemini, Groq, Ollama auto-detect), effective route preview, and Character Card V2/V3 `.PNG`/`.CHARX`.*</sub> |

| Living 2.5D (WebGL2) VN Call Mode (`v0.8.0`) | Pluggable Live2D VN Call Mode (`v0.8.0`) |
| :---: | :---: |
| ![Living 2.5D Call Mode](docs/screenshots/stage_living_25d_call.png)<br><sub>*WebGL2 2.5D parallax stage with optional CPU `.depth.png` relief, `POSE: AUTO`, `AUTO · MEDIUM` framing, and amber rim glow.*</sub> | ![Live2D Call Mode](docs/screenshots/stage_live2d_call.png)<br><sub>*Clean-room WebGL2 Live2D inside a network-blocked sandbox iframe with live STT oscilloscope and 30 Hz physics.*</sub> |

| 3D VRM NPR Stage — WIP (`v0.8.0`) | Avatar Studio — 3D VRM & `.vrma` (`v0.8.0`) |
| :---: | :---: |
| ![3D VRM NPR Stage](docs/screenshots/stage_3d_vrm_huke.png)<br><sub>*Early 3D VRM (`@pixiv/three-vrm`) stage with stylized anime NPR shader, `AUTO · MEDIUM` quality guard, and procedural blinks.*</sub> | ![Avatar Studio 3D VRM](docs/screenshots/avatar_studio_3d_vrm.png)<br><sub>*Local `.vrm` asset manager, `.vrma` animations with `0.5 s` crossfade, and active stage/driver status strip.*</sub> |

| Speech-to-Face & Avatar Model Hub (`v0.8.0`) | Synaptic Memory Inspector (`sqlite-vec`) |
| :---: | :---: |
| ![Speech-to-Face and Avatar Model Hub](docs/screenshots/avatar_studio_speech_to_face_hub.png)<br><sub>*CPU Speech-to-Face cascade (`Auto` / `callable-lipsync` / `HeadAudio` / `wLipSync` / `Formant`), Avatar Model Hub, and `<think>` toggle.*</sub> | ![Synaptic Inspector](docs/screenshots/04_cortex_synaptic_inspector.png)<br><sub>*Core Memory blocks, bitemporal Beliefs, learned memories, and active recall inspection backed by single-file `sqlite-vec`.*</sub> |

| Voice & 1-Click Model Hub | Whisper STT, Speakerphone & Wake Word |
| :---: | :---: |
| ![Voice & 1-Click Model Hub](docs/screenshots/06_settings_voice_model_hub.png)<br><sub>*Independent UI/chat languages, Japanese dub + subtitles, and hardware-aware 1-Click Model Hub.*</sub> | ![Whisper STT, Speakerphone & Wake Word](docs/screenshots/09_settings_whisper_wake_word_speakerphone.png)<br><sub>*`Setup → WHISPER`: offline `faster-whisper` Model Hub, Smart Turn v3, Speakerphone (`AEC3 + AGC2`), and Wake Word (`amadeus, kurisu`).*</sub> |

<p align="center">
  <img src="docs/screenshots/11_onboarding_setup_wizard.png" alt="Onboarding Setup Wizard" width="600">
  <br>
  <sub><em>4-step first-run Setup Wizard for language (<code>PT-BR</code> / <code>EN</code> / <code>JA</code>), initial persona, brain, voice, and visual stage.</em></sub>
</p>

</details>

---

## Key Features

### Unified Avatar Studio (`v0.8.0` · 0 GB Neural VRAM · 100% OSI-Clean)

Read the full setup guide and clean **VRM 1.0 ARKit-52** recipe (`hinzka/52blendshapes-for-VRoid-face`) in **[docs/AVATAR_STUDIO_GUIDE.md](docs/AVATAR_STUDIO_GUIDE.md)**.

- **4-Layer Behavioral Engine (`AvatarBehaviorEngine`, 60 FPS CPU/WASM):** Renderer-agnostic loop uniting continuous **PAD + Rapport** blending (`PadToArkitBlender`, viseme clamping ≤ 1.0 and mandibular exclusivity), physiological eye control (`EyesAliveController`: saccades, VOR, Poisson blinks, conversational gaze aversion), Simplex posture/breathing + *Nichijou* idle routines + **7 Rapport-scaled `TouchZone`s**, and pluggable **Speech-to-Face** lip-sync.
- **Pluggable CPU Speech-to-Face Cascade (`Auto`):**
  - *VRM & Live2D:* **`callable-lipsync`** (vendored Apache-2.0 pure-JS runtime + on-demand SHA-256 verified weights via Model Hub) → **`HeadAudio`** (MIT AudioWorklet) → **`wLipSync`** (MIT AudioWorklet) → **`Formant`** (Web Audio FFT).
  - *2D / 2.5D Sprites:* **`lipsync-2d`** (ONNX Web Worker, SHA-256 verified via Model Hub) → **`Formant`**.
- **Three Pluggable Stages:**
  1. **Living 2.5D / Classic 2D:** 60 FPS WebGL2 parallax shader (procedural relief or optional CPU-cached `.depth.png` via **Depth-Anything-V2 Small ONNX**), hair sway, breathing, 128×128 O(1) click-through alpha mask, and automatic 2D fallback.
  2. **3D VRM  NPR *(WIP)*:** Lazy-loaded `@pixiv/three-vrm` + `@pixiv/three-vrm-animation` with stylized anime NPR shading on `MToonMaterial` (distance-compensated outlines, subtle face-attenuated paper grain, amber/cyan rim light, micro-glitch), `.vrma` 0.5 s crossfade, Three.js `Raycaster` touch zones, and idle FPS throttling.
  3. **Live2D *(Pluggable)*:** Clean-room WebGL2 engine (zero `CubismWebFramework`) isolated inside `<iframe sandbox="allow-scripts">` with `connect-src 'none'`, Cubism Core 4/5/6 ABI, SHA-256 verified local import of `live2dcubismcore.min.js` / `CubismSdkForWeb-5-r.5.zip`, 30 Hz physics, layered blush, 8K texture downscaling, native HitAreas, and a quick variant switcher pill (`Open` / `Classic` / `Buttoned`).

### Core Platform (`v0.8.5`–`v0.10.5` Mind v2, GPU Worker, Face3D & Hardening)

- **Unified GPU Worker (`server/gpu_worker/`) & 3-Cell Colab Fast-Boot (`v0.10.5`):** Optional PyTorch/CUDA workloads live in an isolated FastAPI microservice (`127.0.0.1:8005` default) with mandatory `Authorization: Bearer` (`hmac.compare_digest`), 1-click `#token=` extraction into `sessionStorage` (zero tokens in query strings or logs), `tar.zst` Drive venv caching, DoH TCP `443` / `1.1.1.1` SNI tunnel probing (Cloudflare → Zrok → Ngrok → Pinggy port `443`), automatic `worker_proc` cleanup on failure, and **Kurisu `1.7B` SFT** kept as the default `CustomVoice` model on all GPUs (`0.6B-Base`/`1.7B-Base` opt-in for Voice Clone).
- **Speech-to-Face `wav2arkit_cpu`, GPU `face3d` (LAM) & `MotionBroker` (`v0.10.5`):** Zero-VRAM CPU ONNX ARKit-52 speech-to-face (`wav2arkit_cpu`, `<= 2` ORT threads) with `faceOnly` `.vrma` preservation, plus optional GPU `LAM_Audio2Expression` (`face3d_lam`, SHA-256 auto-fetch on Colab, isolated `torch.cuda.Stream()`) bridged over `WS /v1/motion/ws` with transparent CPU fallback and optional BYO-NIM gRPC client.
- **Mind v2 Cognitive & Memory Engine (`v0.10.0`–`v0.10.5`):** Schema v3 `amadeus.db` with typed observations, contradiction guard, weighted associative CSR/PPR graph, two-mode `CognitiveWorker`, persona-isolated `user_mental_model`, atomic dynamic `sqlite-vec` dimension migration, **`hs-rerank-1` CPU ONNX** + optional **`rag_gpu`** (`120 ms` fail-open timeout), and **`16/16` offline eval suites**.

- **Unified LLM Registry, Cognitive Slot Split & VRAM Envelopes (`E0` / `E1-A`–`E1-D`–`E3`):** Official `openai` + `google-genai` 2-codec adapter, priority-ordered connections with per-connection reasoning levels, separate voice and cognitive background LLM slots, multi-key rotation, 1-click local auto-discovery (Ollama, LM Studio, `llama.cpp`), automatic hardware **VRAM Envelopes (`E0`–`E3`, `E1-A`–`E1-D`)** with human-readable policy guidance & collapsible manual overrides in `CortexTab`, single-slot `E1-A` (`-np 1`) background `cognitive_worker` deferral, `--cache-reuse 256` / `-np 1` / `--no-mmproj` `llama.cpp` KV-cache guards, `activeSubprofile` telemetry in `/api/health`, plus zero-spin-wait ONNX Runtime `execution_policy`.
- **Single-File ACID Memory (`sqlite-vec`), `MemGuard`, Associative Graph RAG & Bitemporal Export:** Memory embeddings (`Xenova/multilingual-e5-small` ONNX INT8 + `all-MiniLM-L6-v2` fallback + FTS5 trigram CJK fallback) and dialogue exemplars live inside `amadeus.db` (`WAL` + `FTS5` + `sqlite-vec`), with typed `MemGuard` records, in-memory CSR/PPR associative graph indexing, ACT-R/Flashbulb recall reranking, learned-only contradiction expiry, 4-block RAM Core Memory, bitemporal Beliefs, **bitemporal memory export (`GET /api/memories/export`)** to `MEMORY.md`, persona-isolated Obsidian `.zip` vault (`INDEX.md` + cross-persona SQL edge isolation), Anki `.tsv` (closed facts excluded), and JSON with an `include_history` toggle in Memory Inspector, plus live `.zip` backup/restore.
- **ALMA 3-Scale Affect, ZifaMem Hygiene, `Reconsider v2`, Multilingual (`PT-BR`/`EN`/`JA`/`zh-CN`) & Anti-Drift:** Continuous 3-scale ALMA affect engine anchored to Kurisu's OCEAN baseline with ZifaMem prompt hygiene (qualitative affect trajectory, zero raw PAD floats), `Reconsider v2` turn-level etiquette gating, Zone-3 persona anti-drift auditing, native **PT-BR/EN/JA/ZH-CN** XML prompts and persona language profiles loaded directly from disk (zero DB migration) with KV-cache-safe prefixes and hybrid `zh-CN` subtitles + canonical JA Qwen3-TTS audio routing, Character Cards V2/V3 (`.png`/`.charx`), and a collapsed **silent `<think>` bubble** with Gemini/Gemma thought/scratchpad isolation (`includeThoughts: false` when reasoning is `off`) isolated from TTS.
- **Full-Duplex Voice (`/api/voice/ws`), `DuplexTurn Nano` & Unified `sherpa-onnx` Speech Suite:** Loopback-only full-duplex WebSocket voice pipeline (`VoiceDuplexClient` with transparent HTTP fallback, server-side barge-in, 60 FPS avatar backchannels, `voice_busy` yield, speculative `PrefetchedRagBundle`), **`AudioContext` emotion clock sync** (deferred `onMeta` visual updates preventing premature expression shifts before audible playback), **`DuplexTurn Nano`** INT8 ONNX semantic turn detector (14 languages; legacy local Smart Turn v3 fallback), pluggable `sherpa-onnx` local wake-word (`kws_zipformer_en_int8`), language-aware `SttRouter` (`Parakeet TDT 0.6B v3`, `Moonshine Base EN`, `faster-whisper`), and multi-tier TTS (**Qwen3-TTS 1.7B**, **Kyutai Pocket TTS EN**, **Kokoro ONNX 82M**, **Edge-TTS** + optional **RVC v2**, Web Speech API) — all installable via the SHA-256 verified **Model Hub** with 3-layer fail-closed **`HF_ENDPOINT`** mirror support (write validation, read `env_invalid` surfacing, and SHA-256 download enforcement, ADR-08).
- **Lightweight Continuous Perception (0 GB VRAM) & Kreuzberg Document Intake:** Event-driven Windows CPU screen awareness (`dxcam` / `windows-cap`, `uiautomation`, native `Windows.Media.Ocr` + opt-in `RapidOCR`), opt-in local camera telemetry (`YuNet` + `MediaPipe FaceLandmarker` with direct avatar eye-tracking), quiet gating during Pomodoro focus sessions, and pinned Rust-core `kreuzberg` document extraction (88 formats: PDF, DOCX/OMML, PPTX, XLSX, ODT/ODS/ODP, EPUB, RTF) with secret redaction.
- **Authoritative Clock, Clean Boot State & Scoped Micro-Fillers:** Explicit `starting` sidecar boot state, authoritative per-turn local clock (`clientTimezone` + `tzdata`), and vocal micro-fillers scoped strictly to MCP tools, Kreuzberg extraction, and `inspect_visual_now HIGH`.
- **MCP Tooling & `amadeus-mcp` Server:** Fail-closed JSON-RPC 2.0 client (`lab_notes`, allowlisted `web_media`) with atomic SQLite HITL approvals, plus an opt-in **`amadeus-mcp`** server (`mcp >= 2.3.0`) with a live SSE bridge to the desktop companion.
- **Electron Desktop, Opt-In Distribution, Sensors & Pomodoro:** Windows `x64` NSIS app with managed Python 3.12 CPU sidecar, opt-in `electron-updater` (`autoDownload=false`, `autoInstallOnAppQuit=false`) with automatic fallback to GitHub Releases + `SHA256SUMS.txt` when pre-SignPath signature checks fail, automated WinGet publishing ([`.github/workflows/winget.yml`](.github/workflows/winget.yml); see [CODE_SIGNING.md](CODE_SIGNING.md) and [PRIVACY.md](PRIVACY.md)), System Tray, Global PTT (`Ctrl+Shift+Space`), Floating Companion (`Ctrl+Shift+M`), fullscreen game auto-pause with VRAM release, music metadata sensor (SMTC / MPRIS / `media-control`), and built-in Pomodoro timer (`25/5`, `50/10`).
- **Supply-Chain & Release Hardening:** Hash-pinned Python sidecar lockfile (`--require-hashes --no-deps`), multi-arch hash-pinned opt-in vision lockfiles (`server/requirements-vision-optin.txt` + `server/requirements-vision-mediapipe.txt`, `--require-hashes --no-deps --only-binary :all:`), commit-pinned SHA-256 Model Hub downloads, SHA-40-pinned GitHub Actions, Trivy `HIGH,CRITICAL` SARIF gate + expiring `.trivyignore`, automated draft Windows releases with `SHA256SUMS.txt` + GitHub Build Provenance Attestation, tightened loopback CSRF checks, and Electron `sandbox` / `contextIsolation` / `webSecurity` / `will-attach-webview` guards.

---

## Architecture & Tech Stack

**Core Stack**

| Layer | Technologies |
| :--- | :--- |
| **Desktop Shell** | Electron 45 (`electron-builder` NSIS `x64`, `sandbox` + `contextIsolation` + `webSecurity`), managed Python 3.12 CPU sidecar (`run_sidecar.py`) |
| **Frontend** | React 19.3, TypeScript 5.8, Vite 6, Tailwind CSS 3, Lucide icons, Web Audio API, `@ricky0123/vad-web` (Silero VAD ONNX/WASM) |
| **Avatar Studio** | `AvatarBehaviorEngine` (60 FPS CPU/WASM), WebGL2 2.5D shader, clean-room Live2D WebGL2 sandbox iframe, `@pixiv/three-vrm` + `@pixiv/three-vrm-animation` (`three`), `callable-lipsync` (vendored pure-JS), `@met4citizen/headaudio`, `wlipsync`, `lipsync-2d` |
| **Backend** | Python 3.12+, FastAPI 0.115+, Uvicorn, Pydantic v2, httpx, `openai`, `google-genai`, `kreuzberg` (4.10.4, 88 formats), `tzdata`, Pillow, `jsonschema` |
| **Memory & RAG** | Single-file ACID SQLite (`amadeus.db`): WAL + FTS5 (trigram CJK fallback) + `sqlite-vec` (0.1.9) + `multilingual-e5-small` / `all-MiniLM-L6-v2` ONNX, typed `MemGuard`, CSR/PPR graph, ACT-R/Flashbulb rerank, ALMA 3-scale affect, optional Graphiti HTTP bridge |
| **Voice & STT** | Full-duplex `WS /api/voice/ws`, `sherpa-onnx` (`Parakeet TDT 0.6B v3`, `Moonshine Base EN`, `KWS Zipformer`, `Kyutai Pocket TTS EN`), `DuplexTurn Nano` (legacy Smart Turn v3 fallback), `faster-whisper`, `kokoro-onnx` (82M), `edge-tts`, `faster-qwen3-tts` (1.7B CUDA 12.8), optional RVC v2 |
| **Vision & Sensors** | Windows CPU perception (`dxcam`, `windows-cap`, `uiautomation`, `Windows.Media.Ocr`), opt-in CPU vision (`RapidOCR`, `YuNet`, `MediaPipe FaceLandmarker`), cloud/local VLMs, Win32 `SHQueryUserNotificationState`, SMTC / MPRIS / `media-control` |
| **MCP, Tooling & CI** | First-party stdio MCP servers (`lab_notes`, `web_media`), opt-in `amadeus-mcp` (`mcp >= 2.3.0`), `unittest`, Node `--experimental-strip-types`, Ruff, Docker (optional CPU), SHA-pinned GitHub Actions + Trivy SARIF + Build Provenance |

```mermaid
flowchart TD
    subgraph Desktop["Desktop Shell (Electron Windows x64)"]
        Tray["Tray, Global PTT, Floating Companion"]
        Sidecar["Python 3.12 Hash-Pinned Sidecar"]
    end

    subgraph Client["Frontend (React 19 + TypeScript + Vite)"]
        UI["HUD, Onboarding, 6-Tab Setup, Companion, <think>"]
        Audio["VoiceDuplexClient (WS/HTTP) + Silero VAD + AudioContext Clock"]
        Behavior["AvatarBehaviorEngine (60 FPS, 0 GB VRAM)"]
        Stages["Living 2.5D / 2D | Live2D Sandbox | 3D VRM NPR"]
        UI --> Audio
        Audio --> Behavior
        Behavior --> Stages
    end

    subgraph Server["Backend (FastAPI :8000)"]
        API["API v1 Router (/api/* + WS /api/voice/ws)"]
        Orch["LLM Orchestrator (3 Personas, Reconsider, Clock, Lorebook)"]
        Cog["CognitiveWorker + ALMA/ZifaMem + Anti-Drift + MCP/HITL"]
        Voice["voice_service.py + SttRouter + DuplexTurn + Model Hub"]
        Assets["CPU Perception + Avatar Stores + Kreuzberg"]
        API --> Orch
        API --> Voice
        API --> Assets
        Orch --> Cog
        Orch --> Voice
    end

    subgraph Storage["Single-File ACID Persistence"]
        DB[("amadeus.db (SQLite WAL + FTS5 + sqlite-vec + CSR/PPR)")]
        LocalAssets[("DATA_DIR (Sprites, .depth.png, Live2D, VRM)")]
    end

    subgraph Engines["Voice, KWS & STT Engines"]
        Qwen["Qwen3-TTS 1.7B (:8005 CUDA 12.8 or Colab)"]
        LocalTTS["Pocket TTS EN (sherpa-onnx) | Kokoro ONNX 82M | Edge-TTS"]
        STT["Parakeet TDT | Moonshine EN | faster-whisper | KWS Zipformer"]
    end

    subgraph Providers["Connection Registry (Voice + Cognitive Slots & VLM)"]
        LLM["Gemini | Groq | OpenRouter | DeepSeek | Mistral | Ollama / LM Studio / llama.cpp"]
    end

    Tray --> UI
    Sidecar --> API
    UI <-->|"REST / SSE / WS"| API
    Voice --> Qwen
    Voice --> LocalTTS
    API --> STT
    Voice -- "audio/L16, WAV, MP3" --> Audio
    Orch <--> DB
    Cog <--> DB
    Assets <--> LocalAssets
    Orch --> LLM
```

### Model Hub (`1-Click`, Commit-Pinned & SHA-256 Verified)

| Hub ID / Tier | Mode | Size / Hardware | Purpose |
| :--- | :--- | :--- | :--- |
| **`lipsync_2d`** *(Avatar)* | CPU / WASM | ~7 MB (0 GB VRAM) | Causal 50 Hz lip-sync ONNX driver for 2D / 2.5D sprites (`Formant` fallback). |
| **`depth_anything_v2_small`** *(Avatar)* | CPU ONNX | ~26 MB (0 GB VRAM) | Generates cached `.depth.png` relief maps for real 2.5D parallax. |
| **`callable_lipsync_tiny`** *(Avatar)* | CPU / WASM | ~18 MB (0 GB VRAM) | Apache-2.0 ARKit-52 neural lip-sync for VRM/Live2D (falls back to `HeadAudio` → `wLipSync` → `Formant`). |
| **`kokoro_onnx`** *(TTS)* | Local CPU / GPU | ~310 MB | 100% offline multilingual synthesis (`pt`, `en`, `ja`, `zh`). |
| **`pocket_tts_en_int8`** *(TTS)* | CPU (`sherpa-onnx`) | ~191 MB | Low-latency offline English TTS (Kyutai Pocket TTS INT8, ADR-02 consent gated). |
| **`qwen3-tts-gpu`** *(TTS)* | Isolated CUDA 12.8 venv | ~9.5 GB (`>= 4 GB` min / `6 GB` rec. VRAM) | `Qwen3-TTS 1.7B` streaming PCM16 (`faster` CUDA Graphs). |
| **`parakeet_tdt_v3_int8`** *(STT)* | CPU (`sherpa-onnx`) | ~642 MB | High-accuracy local PT/EN speech recognition (`CC-BY-4.0`). |
| **`moonshine_base_en_int8`** *(STT)* | CPU (`sherpa-onnx`) | ~274 MB | Ultra-low-latency local English speech recognition (`MIT`). |
| **`whisper_local`** *(STT)* | CPU (INT8) / CUDA | ~465 MB | Offline `faster-whisper` (`small`, JA/ZH primary & universal fallback). |
| **`kws_zipformer_en_int8`** *(KWS)* | CPU (`sherpa-onnx`) | ~15 MB | Always-on 1-thread local wake-word keyword spotting (zero `voice_busy` standby). |
| **`duplex_turn_nano`** *(Turn)* | CPU ONNX INT8 | ~21 MB | 14-language semantic end-of-utterance turn detector (`Apache-2.0`). |
| **`duplex_turn_small`** *(Turn)* | Isolated GPU worker | ~1.5 GB (`>= 15.6 GB` VRAM) | Higher-capacity local `16 GB+` turn detector with `80 ms` fail-open fallback to Nano. |
| **`wav2arkit_cpu`** *(Avatar)* | CPU ONNX | ~48 MB (0 GB VRAM) | ARKit-52 CPU speech-to-face (`<= 2` ORT threads, `faceOnly` `.vrma` preservation). |
| **`face3d_lam`** *(Avatar)* | Isolated GPU worker | ~390 MB | `LAM_Audio2Expression` GPU facial animation (pinned SHA-256, isolated CUDA stream). |
| **`multilingual_e5_small`** *(Memory)* | CPU ONNX INT8 | ~135 MB | Multilingual PT/EN/JA/ZH embeddings for `amadeus.db` hybrid recall (`MIT`). |
| **`hs_rerank_1`** *(Memory)* | CPU ONNX INT8 | ~220 MB (0 GB VRAM) | Multilingual post-retrieval cross-encoder reranker (`120 ms` fail-open timeout). |
| **`rapidocr_ppocrv5`** *(Vision)* | CPU ONNX (`opt-in`) | ~20 MB (0 GB VRAM) | Multilingual CPU OCR fallback when Windows `Windows.Media.Ocr` is insufficient. |
| **`camera_local_telemetry`** *(Vision)* | CPU (`opt-in`) | ~95 MB (0 GB VRAM) | Local `YuNet` + `MediaPipe FaceLandmarker` gaze, posture, and presence telemetry. |
| **Edge-TTS** *(Default Fallback)* | Cloud stream | 0 MB / 0 GB VRAM | Zero local downloads required (`pt-BR`, `en-US`, `ja-JP`, `zh-CN`). |
| **Kokoro / Edge + RVC v2** *(Manual)* | NVIDIA GPU (FP16) | Optional checkpoint | Local timbre conversion (`KurisuRVCv147` + HuBERT + RMVPE). |

---

## Prerequisites & Quick Start

> **Native execution is primary.** Docker is provided only as an optional CPU/Cloud-mode convenience.

### Prerequisites

- **Node.js:** v18+ (**v22** used in CI)
- **Python:** **3.12+**
- **Optional GPU:** NVIDIA GPU (CUDA 12.8 / `cu128` wheels, driver `>= 550`) or a Google Colab session (`L4`/`A100`)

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
- `npm run dist:win:dir` — stages the portable hash-pinned Python 3.12 sidecar + `uv.exe` and builds an unpacked folder in `release/`.
- `npm run dist:win` — builds the NSIS installer `release/OpenAmadeus-Setup-0.10.5-win-x64.exe`.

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

### Optional Avatar, Voice & Vision Setup

- **Avatar Studio (`Setup → DISPLAY`):** Import local Steam *STEINS;GATE 0* sprites or custom packs, Live2D (`CubismSdkForWeb-5-r.5.zip` + compiled model `.zip`), or `.vrm` / `.vrma` files — and install `lipsync_2d`, `depth_anything_v2_small`, or `callable_lipsync_tiny` in 1 click. See **[docs/AVATAR_STUDIO_GUIDE.md](docs/AVATAR_STUDIO_GUIDE.md)**.
- **1-Click Voice/STT Model Hub & `HF_ENDPOINT` Mirror:** Open **Setup → VOICE** or **Setup → WHISPER** (or the Onboarding Wizard) to install, verify, repair, or delete local packs (`kokoro_onnx`, `pocket_tts_en_int8`, `parakeet_tdt_v3_int8`, `moonshine_base_en_int8`, `whisper_local`, `kws_zipformer_en_int8`, `duplex_turn_nano`, `multilingual_e5_small`, `qwen3-tts-gpu`) and optionally configure a fail-closed HTTPS `HF_ENDPOINT` mirror.
- **Unified GPU Worker via Google Colab:** Open [notebooks/Amadeus_GPU_Worker_Colab.ipynb](notebooks/Amadeus_GPU_Worker_Colab.ipynb), run its 3 cells, and paste the printed `https://...#token=...` link into **Setup → VOICE** (1-click URL + Bearer token split).
- **Qwen3-TTS Local Worker (`:8005`):**
  ```powershell
  cd server
  python -m venv .venv-qwen
  .\.venv-qwen\Scripts\Activate.ps1   # Linux/macOS: source .venv-qwen/bin/activate
  pip install -r requirements-qwen.txt
  python -m app.services.qwen_tts.qwen_worker
  ```
- **RVC v2 (Optional):** Download checkpoints from [FrancescoCaracciolo/Kurisu-RVC](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC) into `server/weights/kurisu_rvc/` (`KurisuRVCv147.pth`, `.index`) and `server/weights/models/` (`hubert_base.pt`, `rmvpe.pt`).
- **Local LLMs / VLMs:** Run Ollama, LM Studio, or `llama.cpp`, then click **AUTO-DETECT** in **Setup → CÓRTEX** (or **Local VLM** in **Setup → VISION**).

---

## Environment Variables

Copy [server/.env.example](server/.env.example) to `server/.env` if configuring the backend via file. **All variables are optional to start**: API keys and provider connections can be managed in **Setup → CÓRTEX**, and without any LLM key the backend falls back to the Offline Simulator.

### Core Server, Persistence & LLM Providers

| Variable | Description | Default |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` | Optional cloud provider keys seeded into the Connection Registry. | `""` |
| `AMADEUS_LLM_ALLOWED_HOSTS` | Extra LAN hostnames allowed for custom OpenAI-compatible endpoints (SSRF guard). | `""` |
| `AMADEUS_HOST` / `AMADEUS_PORT` | Bind host and port for `server/main.py` and `server/run_sidecar.py`. | `127.0.0.1` / `8000` |
| `CORS_ORIGINS` | Comma-separated allowed origins for CORS and CSRF origin guard. | `http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174` |
| `AMADEUS_DATA_DIR` | Directory for `amadeus.db`, `sprites/`, `live2d/`, `vrm/`, and `storage_config.json`. | `server/data` |
| `AMADEUS_WEIGHTS_DIR` | Directory for downloaded voice/STT/avatar weights (overrides `storage_config.json`). | `server/weights` |
| `AMADEUS_RUNTIME_DIR` / `AMADEUS_DESKTOP` / `AMADEUS_WATCH_STDIN` | Runtime path override, desktop-mode defaults (`0`/`1`), and parent-stdin exit watcher (`1`). | `server/` / `0` / `1` |

### Voice, STT & Qwen3-TTS Worker

| Variable | Description | Default |
| :--- | :--- | :--- |
| `QWEN_MODE` / `QWEN_REMOTE_URL` / `QWEN_WORKER_PORT` | Execution mode (`remote`/`local`/`auto`), Colab tunnel URL, and local worker port. | `remote` / `""` / `8005` |
| `QWEN_BACKEND` / `QWEN_MODEL_ID` | Runtime backend (`auto`/`faster`/`stock`) and Hugging Face weights ID. | `auto` / `lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added` |
| `QWEN_USE_EMOTION_INSTRUCT` / `QWEN_LORA_PATH` | CustomVoice instruct toggle (keep `false` for SFT) and optional LoRA path. | `false` / `""` |
| `QWEN_PYTHON` / `RVC_PYTHON` / `AMADEUS_BASE_PYTHON` / `AMADEUS_UV_BIN` | Optional executable overrides for GPU/RVC venvs and `uv`. | Auto-detected |
| `AMADEUS_STT_DEVICE` / `AMADEUS_OFFLINE` / `HF_TOKEN` | `faster-whisper` device (`auto`/`cpu`/`cuda`), offline Smart Turn toggle (`0`/`1`), optional HF token. | `auto` / `0` / `""` |
| `HF_ENDPOINT` | Optional fail-closed HTTPS Hugging Face mirror for Model Hub downloads (e.g. `https://hf-mirror.com`). | `""` |

### Cognitive Core, MCP, Vision, Sprites, Graph & Desktop Build

| Variable | Description | Default |
| :--- | :--- | :--- |
| `AMADEUS_BG_PROVIDER` / `AMADEUS_BG_GEMINI_MODEL` / `AMADEUS_BG_GROQ_MODEL` | Background sleep-time consolidation provider and optional model overrides. | `auto` / `""` / `""` |
| `AMADEUS_IDLE_CONSOLIDATE_SEC` / `AMADEUS_LLM_TTFT_TIMEOUT_SEC` / `AMADEUS_LLM_MAX_CANDIDATES` | Consolidation idle window (`min 5`), streaming TTFT fail-fast budget, fallback cap. | `300` / `8.0` / `4` |
| `AMADEUS_MCP_ENABLED` / `AMADEUS_MCP_CONFIG` | Toggle MCP client registry and path to `mcp_servers.json`. | `true` / `DATA_DIR/mcp_servers.json` |
| `AMADEUS_ALLOW_AUTO_OPEN_MEDIA` / `YOUTUBE_API_KEY` | Kill switch for `web_media` auto-open and optional YouTube Data API v3 key. | `true` / `""` |
| `AMADEUS_VISION_ALLOWED_HOSTS` / `AMADEUS_SG0_MPK_PATH` | Extra LAN hosts for local VLMs and explicit Steam *STEINS;GATE 0* `chara.mpk` path. | `""` / Auto-detected |
| `AMADEUS_GRAPH_BACKEND` / `AMADEUS_GRAPH_URL` / `AMADEUS_GRAPH_TIMEOUT_SEC` | Optional Graphiti HTTP bridge (`sqlite` or `graphiti`). | `sqlite` / `http://127.0.0.1:8088` / `0.35` |
| `VITE_API_URL` / `AMADEUS_DEV_URL` / `AMADEUS_DEV_PORT` / `AMADEUS_ATTACH_BACKEND` | Frontend API URL and Electron dev/sidecar attachment controls. | `http://localhost:8000` / `5173` / `0` |
| `AMADEUS_DISABLE_UPDATE_CHECK` / `AMADEUS_CONSOLE_LOG` / `AMADEUS_REBUILD_SIDECAR` | Desktop updater check, file-log mirroring, and sidecar rebuild flags. | `0` / `0` / `0` |

---

## Usage

### Quick Examples (`http://localhost:8000`)

```bash
# 1. Health & active provider status
curl http://localhost:8000/api/health

# 2. Streaming chat (SSE) with authoritative local timezone
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain sqlite-vec briefly.","personaId":"amadeus_kurisu","lang":"en","clientTimezone":"UTC"}'

# 3. Speech synthesis (Edge-TTS fallback example)
curl -X POST http://localhost:8000/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"System online.","lang":"en","engine":"edge"}' \
  --output reply.mp3

# 4. Desktop sensors snapshot (zero-token game mode + now playing)
curl http://localhost:8000/api/sensors/context
```

### API Route Groups

See [server/README.md](server/README.md) and `http://localhost:8000/docs` for full contracts. All routes are served under `/api`:

| Group | Primary Routes |
| :--- | :--- |
| **Health & Telemetry** | `GET /health`, `GET /metrics`, `POST /metrics/reset` |
| **Chat & LLM Registry** | `POST /chat`, `POST /chat/stream`, `GET /llm/status`, `POST /llm/catalog`, `POST /llm/local/discover`, `POST /llm/test`, `POST /llm/vram-profile` |
| **Personas & Cards** | `GET /personas`, `POST /personas/import`, `GET /personas/{persona_id}`, `GET /personas/{persona_id}/export`, `GET /personas/{persona_id}/avatar`, `DELETE /personas/{persona_id}` |
| **Memory, Affect & Sessions** | `/core-memory`, `/persona-memory/{persona_id}`, `/memories`, `GET /memories/export`, `/affect`, `/sessions` |
| **Voice, KWS & STT** | `WS /voice/ws` *(full-duplex)*, `POST /tts`, `POST /voice/transcribe`, `GET /voice/status`, `POST /voice/ping`, `POST /voice/unload`, `GET /voice/models`, `POST /voice/turn-check`, `GET /voice/filler`, `POST /voice/filler/warm` |
| **Model Hub & Local Assets** | `GET /voice/hub/catalog`, `PUT /voice/hub/mirror`, `POST /voice/hub/install/{item_id}`, `POST /voice/hub/repair/{item_id}`, `POST /voice/hub/cancel/{job_id}`, `DELETE /voice/hub/weights/{item_id}`, `GET /voice/hub/jobs/{job_id}/events`, `GET /assets/models/lipsync-2d.onnx`, `GET /assets/models/callable-lipsync/{subdir}/{filename}` |
| **Sprites (2D / 2.5D)** | `/sprites/status`, `/sprites/import/*`, `/sprites/packs/active`, `/sprites/template`, `POST /sprites/depth/generate`, `GET /assets/sprites/{pack_id}/{filename}`, `GET /assets/sprites/{pack_id}/depth/{filename}` |
| **Live2D & 3D VRM** | `/avatars/live2d/status`, `/avatars/live2d/runtime` (`GET`/`DELETE`), `POST /avatars/live2d/runtime/import`, `POST /avatars/live2d/models/import`, `POST /avatars/live2d/active`, `DELETE /avatars/live2d/models/{model_id}`, `GET /assets/live2d/{model_id}/{asset_path}`, `/avatars/vrm/status`, `POST /avatars/vrm/import`, `POST /avatars/vrm/active`, `DELETE /avatars/vrm/{kind}/{asset_id}`, `GET /assets/vrm/{kind}/{filename}` |
| **Vision & Kreuzberg Docs** | `GET /vision/status`, `POST /vision/local/models`, `POST /vision/local/test`, `GET /vision/active-window`, `POST /vision/extract-document` *(alias: `/vision/extract-pdf`)* |
| **Desktop Sensors & Setup** | `GET /sensors/context`, `POST /sensors/release-vram`, `/setup/status`, `/setup/storage`, `/setup/backup`, `/setup/restore` |
| **MCP Tools, HITL & Bridge** | `GET /tools`, `/tools/approvals/*`, `GET`/`POST /mcp-server/config`, `GET /mcp-server/events` |

### Optional MCP Servers & Exemplars

- **First-Party MCP Client Servers:** Copy [server/mcp_servers.example.json](server/mcp_servers.example.json) to `server/mcp_servers.json` (or `DATA_DIR/mcp_servers.json`) for `lab_notes` and allowlisted HTTPS `web_media`.
- **Opt-In `amadeus-mcp` Server (`server/scripts/amadeus_mcp_server.py`):** Exposes `get_context`, `remember_fact`, `set_mood`, and `send_message` over SQLite WAL for external coding assistants (`mcp >= 2.3.0`), with opt-in controls and `mcp.json` copy inside Settings.
- **Persona Exemplars:** On startup, `lifespan.py` seeds trilingual contrastive exemplars from `server/training/` directly into `amadeus.db` (`sqlite-vec`) with dataset-hash parity checks.

---

## Repository Map

Short, practical guides for each major folder:

| Folder | Guide | Purpose |
| :--- | :--- | :--- |
| `src/` | [`src/README.md`](src/README.md) | React 19 UI shell, Avatar Studio (0 GB VRAM), Settings, Memory Inspector, 4-language `i18n/` |
| `electron/` | [`electron/README.md`](electron/README.md) | Windows `x64` Electron shell, security guards, managed Python 3.12 CPU sidecar, updater |
| `server/` | [`server/README.md`](server/README.md) | FastAPI backend, Mind v2 (`sqlite-vec`), MCP tooling, voice cascade, evals & benchmarks |
| `server/gpu_worker/` | [`server/gpu_worker/README.md`](server/gpu_worker/README.md) | Isolated optional GPU worker (`Qwen3-TTS`, `face3d` LAM, `rag_gpu`, `DuplexTurn Small`, Bearer auth) |
| `notebooks/` | [`notebooks/README.md`](notebooks/README.md) | Canonical 3-cell Colab Fast-Boot notebook (`REPO_REF="main"`), LoRA helper & spikes |
| `docs/` | [`docs/README.md`](docs/README.md) | Index of Avatar Studio guide, Roadmap, brand assets, screenshots & policy docs |

## Project Structure

```text
OpenAmadeus/
├── .github/workflows/         # SHA-pinned ci.yml, trivy.yml (SARIF), release.yml (SHA256SUMS + attestation), winget.yml
├── build-resources/           # Electron installer & app icons
├── docs/                      # Brand assets, screenshots, AVATAR_STUDIO_GUIDE.md, ROADMAP.md
├── electron/                  # Main/preload, hardened webview/security guards, sidecar, tray, updater
├── notebooks/                 # Colab Qwen3-TTS worker & PT-BR LoRA training notebooks
├── public/                    # Static icons and copied Silero VAD ONNX/WASM files
├── scripts/                   # Dev runner, hash-pinned sidecar staging, icon/VAD/sprite helpers
├── server/
│   ├── app/
│   │   ├── api/v1/endpoints/  # chat, health, live2d, llm, memory, model_hub, persona, sensors, setup, sprites, tools, vision, voice, vrm
│   │   ├── core/              # config.py, lifespan.py, ssrf.py, media_policy.py
│   │   ├── db/                # Single-file SQLite WAL + FTS5 + sqlite-vec stores, embeddings, hybrid_search, temporal backend
│   │   ├── schemas/           # Pydantic contracts
│   │   └── services/          # llm, mcp, character_card, cognitive, vrm_manager, live2d_manager, model_hub, qwen_tts, kokoro_tts, rvc, local_stt, sensors, sprites, vision, vram_profile, affect_engine, turn_detector, filler_service, metrics
│   ├── evals/                 # Golden evaluation datasets & multi-turn scenarios
│   ├── personas/              # Multilingual persona JSON definitions (PT-BR, EN, JA, ZH-CN: amadeus_kurisu, makise_kurisu, amadeus_real)
│   ├── scripts/               # amadeus_mcp_server.py, stdio MCP servers, run_evals.py, benchmark_amadeus.py
│   ├── tests/                 # Backend unittest suite
│   ├── training/              # Contrastive exemplar packs, Modelfile, Unsloth fine-tuning helpers
│   ├── requirements*.txt      # CPU, hash-pinned desktop lockfile, opt-in vision pins, unified Qwen/GPU deps
│   └── README.md              # Backend-focused reference
├── src/
│   ├── components/            # HUD, AvatarStage, Living25DSpriteCanvas, Live2DAvatarStage, VrmAvatarStage, Onboarding, FloatingCompanionApp, SettingsModal, settings/*, memory/*, vision/*
│   ├── hooks/                 # Chat, companion/sensors, Pomodoro, voice, vision, tool approval hooks
│   ├── i18n/                  # Multilingual dictionaries (pt.ts, en.ts, ja.ts, zh.ts) + i18n.check.ts
│   ├── services/              # backendService, avatar/ (4-layer engine, drivers, live2d/, vendor/), speech/, vision/, modelHub, llmCatalog, spriteCatalog, living25dShader
│   ├── types/                 # Domain & Electron IPC TypeScript types
│   └── App.tsx                # Top-level UI shell & turn orchestration
├── .trivyignore               # Expiring Trivy ignore entries with rationale
├── CHANGELOG.md               # Release history
├── Dockerfile                 # Multi-stage frontend production build (Nginx)
├── docker-compose.yml         # Optional CPU/Cloud multi-container stack
├── electron-builder.yml       # Windows NSIS packaging configuration
├── LICENSE                    # AGPL-3.0-or-later
└── package.json               # Scripts & frontend/Electron dependencies
```

---

## Testing, Telemetry & CI

Inspect real-turn telemetry directly inside the app via the **TTFA latency pill** in the call header or **Setup → SYSTEM** (per-turn waterfall, rolling `p50`/`p95`, System Doctor, Desktop Log Viewer, and live single-file `.zip` Backup/Restore).

```bash
# Frontend & Electron typecheck, *.check.ts suite, and builds
npm run typecheck
npm run test:frontend
npm run build
npm run build:electron

# Backend unit & integration tests (with server/.venv active)
python -m unittest discover -s server/tests -p "test_*.py"

# Deterministic persona & regression eval gates (16 offline suites / multi-turn live)
AMADEUS_EMBEDDING_MODEL=minilm python server/scripts/run_evals.py --offline --no-save
python server/scripts/run_evals.py --live-multiturn

# Unified E2E benchmark (offline, optional hardware gate, or live LLM + Qwen3-TTS)
python server/scripts/benchmark_amadeus.py --offline
python server/scripts/benchmark_amadeus.py --offline --hardware-gate t1   # t1 | t2 | t5 | t6
python server/scripts/benchmark_amadeus.py --live --in-process --api-key "<KEY>" --qwen-url "https://<tunnel>.trycloudflare.com"

# Optional Python lint check
ruff check server
```

### CI, Security & Release Workflows

All workflow actions are pinned to full **40-character commit SHAs**:

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** `frontend` (Node 22 `typecheck`, `test:frontend`, `build`), `backend` (Python 3.12 `unittest` suite), and `docker` image build.
- **[`.github/workflows/trivy.yml`](.github/workflows/trivy.yml):** Weekly and PR/push Trivy vulnerability & secret scan (`HIGH,CRITICAL`, uploads SARIF to GitHub Security).
- **[`.github/workflows/release.yml`](.github/workflows/release.yml):** Tag-triggered Windows NSIS installer build with Trivy gate, `SHA256SUMS.txt`, `latest.yml`/`.blockmap`, and **GitHub Build Provenance Attestation**.
- **[`.github/workflows/winget.yml`](.github/workflows/winget.yml):** Published-release WinGet manifest automation (`vedantmgoyal9/winget-releaser`, SHA-40 pinned).

---

## Contributing, Credits & License

### Contributing

1. Fork the repo and branch from `main` (e.g., `feat/vrm-shader-tuning` or `fix/voice-fallback`).
2. Keep commits atomic using [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).
3. Run `npm run typecheck`, `npm run test:frontend`, and `python -m unittest discover -s server/tests -p "test_*.py"` before opening a PR.
4. See [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md).

For full guidelines, security reporting, privacy, code signing, and community standards, see [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [PRIVACY.md](PRIVACY.md), [CODE_SIGNING.md](CODE_SIGNING.md), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

### Credits & Third-Party References

- **Community Live2D Preview Model:** Kurisu 08 by [@linaqruf_](https://x.com/linaqruf_) × Astra · STEINS;GATE fan model (external fan model loaded locally by the user; never bundled in OpenAmadeus).
- **Community 3D VRM Preview Model:** [Makise Kurisu / 牧瀬紅莉栖](https://hub.vroid.com/en/characters/8276698905559025084/models/7316914820220871940) (Lab Coat) by [er123wjenny](https://hub.vroid.com/en/users/27870955) on VRoid Hub (external model loaded locally by the user; never bundled in OpenAmadeus).
- **Avatar, 3D VRM & Speech-to-Face:** [`@pixiv/three-vrm`](https://github.com/pixiv/three-vrm) & `@pixiv/three-vrm-animation` *(MIT)*, [`three`](https://github.com/mrdoob/three.js) *(MIT)*, [`hinzka/52blendshapes-for-VRoid-face`](https://github.com/hinzka/52blendshapes-for-VRoid-face), **[`callable-lipsync`](https://www.npmjs.com/package/callable-lipsync)** *(Apache-2.0, vendored pure-JS runtime; weights downloaded on demand)*, [`@met4citizen/headaudio`](https://github.com/met4citizen/HeadAudio) *(MIT)*, [`wlipsync`](https://github.com/mrxz/wLipSync) *(MIT)*, [`Lumonopolis/lipsync-2d`](https://huggingface.co/Lumonopolis/lipsync-2d) *(Apache-2.0)*, and [`Depth-Anything-V2-Small`](https://github.com/DepthAnything/Depth-Anything-V2) *(Apache-2.0 ONNX quantized CPU)*.
- **Memory, Documents & MCP:** [`asg017/sqlite-vec`](https://github.com/asg017/sqlite-vec) *(MIT/Apache-2.0)*, [`Xenova/multilingual-e5-small`](https://huggingface.co/Xenova/multilingual-e5-small) *(MIT)*, [`kreuzberg-dev/kreuzberg-lts` (`kreuzberg` v4 LTS)](https://github.com/kreuzberg-dev/kreuzberg-lts) *(MIT)*, and [`modelcontextprotocol/python-sdk`](https://github.com/modelcontextprotocol/python-sdk) (`mcp >= 2.3.0`, *MIT*).
- **Voice, KWS, STT, Vision & Turn Detection:** [`k2-fsa/sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) *(Apache-2.0)*, [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) *(CC-BY-4.0)*, [`UsefulSensors/moonshine`](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8) *(MIT)*, [`kyutai/pocket-tts`](https://huggingface.co/kyutai/pocket-tts) *(CC-BY-4.0 weights / MIT & Apache-2.0 code)*, [`neilonix88/DuplexTurn`](https://huggingface.co/neilonix88/DuplexTurn) *(Apache-2.0)*, [`RapidOCR`](https://github.com/RapidAI/RapidOCR) / `YuNet` / `MediaPipe` *(Apache-2.0 / MIT)*, [`lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added`](https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added) (based on [`starrydark/Makise_Kurisu_Qwen3_TTS`](https://huggingface.co/starrydark/Makise_Kurisu_Qwen3_TTS) and [`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS), *Apache-2.0*), [`andimarafioti/faster-qwen3-tts`](https://github.com/andimarafioti/faster-qwen3-tts) *(Apache-2.0)*, [`RVC-Project`](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) *(MIT)*, [`FrancescoCaracciolo/Kurisu-RVC`](https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC), [`Dream-High/RMVPE`](https://github.com/Dream-High/RMVPE) *(Apache-2.0)*, [`yky-h/japanese-hubert-base`](https://huggingface.co/yky-h/japanese-hubert-base), [`hexgrad/Kokoro-82M`](https://github.com/hexgrad/kokoro) *(Apache-2.0)*, [`rany2/edge-tts`](https://github.com/rany2/edge-tts) *(LGPL-3.0)*, [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) *(MIT)*, [`ricky0123/vad`](https://github.com/ricky0123/vad) *(ISC)*, [`microsoft/onnxruntime`](https://github.com/microsoft/onnxruntime) *(MIT)*, [`pipecat-ai/smart-turn-v3`](https://huggingface.co/pipecat-ai/smart-turn-v3) *(BSD-2-Clause, legacy fallback)*, and [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) *(MIT)*. See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for full SPDX license attributions and upstream links.

### Legal Notice & License

> **Non-Commercial Tribute & OSI Compliance:** OpenAmadeus Companion is an independent, non-commercial open-source project inspired by *Steins;Gate 0*. All *STEINS;GATE* characters, names, lore, and trademarks belong to **MAGES. Inc. / 5pb. / Chiyomaru Studio / KADOKAWA**. This project is not affiliated with or endorsed by them. **The repository and installer are 100% OSI-clean**: zero copyrighted *Steins;Gate* assets, sprites, voice weights, or Live2D Cubism SDK binaries (`live2dcubismcore.min.js` / `CubismWebFramework`) are bundled. All third-party assets remain solely on the user's machine under `DATA_DIR`.
>
> **Notice & Takedown:** If you believe any material infringes your rights, please open a GitHub Issue for prompt review or removal.

Licensed under the **[GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)](LICENSE)**.
