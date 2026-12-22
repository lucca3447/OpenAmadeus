# OpenAmadeus Roadmap

OpenAmadeus is a local-first, privacy-first multimodal AI companion designed to run across three hardware tiers — from lightweight CPU-only laptops and free cloud LLMs to dedicated local NVIDIA/AMD/Apple Silicon GPUs — without locking features behind subscriptions or cloud-only runtimes.

> **Note:** Version targets and feature order are directional and may evolve as milestones are tested with the community. Detailed technical designs are finalized per release cycle.

---

## Guiding Principles

- **3-Tier Hardware Guarantee:** Core features remain fast and responsive on CPU-only machines (0 GB VRAM) as well as local GPU setups (6–12 GB VRAM).
- **Privacy by Design:** Local storage by default, explicit user consent before sharing screen or camera context, allowlist-gated remote channels, and strict human-in-the-loop approval for external tools.
- **IP & 100% OSI Open-Source Hygiene:** Licensed under `AGPL-3.0-or-later`. No copyrighted third-party sprites, audio, proprietary runtimes, or non-OSI model weights are bundled in this repository. Users bring and manage their own local assets, with explicit consent notices for zero-shot voice cloning.

---

## Completed Milestones

- **v0.1.0 – v0.4.0:** Multi-LLM routing, hybrid local memory with consolidation and emotional state modeling, low-latency neural voice pipeline, MCP tool governance, and automated evaluation suite.
- **v0.5.0:** Privacy-first screen/camera awareness, document context support, and local-first visual controls.
- **v0.6.0:** Standalone Electron desktop app (full dashboard + floating desktop companion), Windows NSIS installer, portable Python sidecar, and isolated optional GPU acceleration via Model Hub.
- **v0.6.1:** Proactive Co-Pilot & Natural Browsing fixes for smoother screen observation during everyday browsing.
- **v0.6.2:** End-to-end TTFA & Voice latency optimization (streaming fail-fast with per-model/provider cooldowns, versioned fast-model priority, elimination of redundant stream-timeout retries, faster remote TTS, and expanded latency telemetry).
- **v0.6.3:** Switched license to **AGPL-3.0-or-later**, upgraded the backend sidecar/CI/Docker runtime to **Python 3.12**, added Model Hub drift detection with 1-click repair, improved Floating Companion click-through/dragging/focus behavior, added zero-token music metadata and fullscreen game auto-pause with VRAM release, introduced Speakerphone mode, optional Wake Word gating, and a built-in Pomodoro timer, and fixed Qwen3-TTS, local Whisper, Silero VAD, and Colab tunnel issues.
- **v0.7.0:** Unified multi-provider & local LLM layer with an explicit ordered Connection Registry, multi-key rotation, live local model discovery (Ollama, LM Studio, llama.cpp, DeepSeek, OpenAI-compatible endpoints), redesigned Cortex UI, and automatic VRAM Guard profiles.
- **v0.7.1:** Consolidated memory and vector storage into a single ACID `sqlite-vec` database (`amadeus.db`) with idempotent legacy migration and simplified `.zip` backups, expanded document ingestion with Kreuzberg (MIT), and hardened the release supply chain (hash-pinned Python sidecar, SHA-pinned CI workflows, Trivy security gates, and attested Windows releases).
- **v0.7.2:** Added the Living 2.5D WebGL2 sprite renderer (`lipsync-2d` ONNX Web Worker + optional CPU `.depth.png` relief maps, 0 GB neural VRAM), Character Cards V2/V3 (`.png`/`.charx`) import/export, silent collapsible `<think>` reasoning display isolated from TTS, opt-in `amadeus-mcp` server for external coding assistants, and SHA-256 Model Hub verification.
- **v0.7.3:** Refined the trilingual persona architecture (native PT/EN/JA prompts, compact dynamic telemetry with rapport tiers and hiatus regimes, cooldown-gated selective lorebook, contrastive voice exemplars with multilingual retrieval isolation, full Character Card V3 `extensions.openamadeus` round-trip, and automated deterministic persona hard-fail evaluations).
- **v0.8.0:** Delivered the 60 FPS 4-layer `AvatarBehaviorEngine` (0 GB neural VRAM), early 3D VRM stage (WIP; `@pixiv/three-vrm`, `.vrma` crossfade, Raycaster touch zones), isolated clean-room WebGL2 Live2D stage (`<iframe sandbox="allow-scripts">`, SHA-256 verified Cubism Core 4/5/6, quick variant switching), pluggable CPU Speech-to-Face cascade (`callable-lipsync` via Model Hub → `HeadAudio` → `wLipSync` → `Formant`), unified **Avatar Studio** UI, and the VRM 1.0 ARKit-52 guide ([docs/AVATAR\_STUDIO\_GUIDE.md](https://www.google.com/search?q=AVATAR_STUDIO_GUIDE.md)).

---

## Upcoming Releases

### v0.9.0 — Hybrid Multilingual Brain, CPU Speech, 3D VRM Polish, `zh-CN` Beta & Auto-Updates
- **Hybrid Multilingual Memory & Cognitive Split:** Reciprocal Rank Fusion (RRF) combining SQLite FTS5 (`trigram` for CJK + `unicode61`) with `sqlite-vec`, multilingual CPU embeddings (`multilingual-e5-small`), separate fast voice vs. background cognitive LLM slots with bitemporal conflict resolution, and expanded multi-turn evaluations.
- **Language-Qualified Offline CPU Speech:** `sherpa-onnx` offline STT (`Parakeet TDT 0.6B v3` for EN/PT, streaming MIT `Moonshine Voice` for JA/ZH/EN), `microWakeWord` custom local wake words, and MIT CPU TTS (`Kyutai Pocket TTS` for EN/PT; GPU Qwen3-TTS already provides native ZH/JA/EN/PT-BR).
- **Simplified Chinese (`zh-CN`) Beta & Mirror Support:** Initial `zh-CN` UI localization, `README.zh-CN.md`, Chinese persona prompts (supporting both native Chinese Qwen3-TTS voice and Chinese text + canonical Japanese voice), and optional HTTPS Model Hub mirror configuration (`HF_ENDPOINT`) with fail-closed SHA-256 verification.
- **3D VRM Stage Graduation:** Finalizing the `vrm_3d` stage from its `v0.8.0` early preview.
- **Study Workflows & Streamlined Distribution:** Config-only Obsidian and Anki MCP presets, human-readable `MEMORY.md` belief-lineage export, built-in `electron-updater` auto-updates, automated WinGet releases, and parallel SignPath Foundation code-signing onboarding.

### v0.10.0 — Modern MCP (`2026-07-28`), Secure Remote GPU Pairing & Telegram Bridge
- **Stateless MCP Ecosystem:** Client and server compatibility with the `2026-07-28` stateless MCP specification (OAuth 2.0/OIDC alignment), Official MCP Registry browsing, and `SKILL.md` discovery.
- **Secure LAN/WAN GPU Worker Pairing:** Guided local-network (`zeroconf`) and remote (Tailscale / Colab) worker pairing with short-lived rate-limited PINs and explicit confirmation prompts.
- **Opt-in Telegram Companion Bridge:** Privacy-first, allowlist-gated Telegram integration (`aiogram`) connecting mobile chat to your local memory and persona.
- **Calibrated Proactive Attention:** Zero-token interruption budgeting that stays quiet during active typing, microphone use, or Pomodoro focus blocks.
- **Stable `zh-CN` Support:** Community-refined Simplified Chinese localization and full evaluation coverage.

### v0.11.0 — Cross-Platform & Apple Silicon Acceleration
- **Native Linux & macOS Packaging:** Official Linux (AppImage) and macOS (Apple Silicon) desktop builds with reproducible checksums.
- **Non-CUDA Local TTS Paths:** Apple Silicon acceleration via `mlx-audio` (Qwen3-TTS with `ZONOS3-Mini` fallback), plus community best-effort GGML and Linux AMD ROCm profiles.

### v1.0.0 — Stable Release
- **Full 3-Tier & Security Audit:** End-to-end stability, privacy, supply-chain, and 100% OSI / `AGPL-3.0-or-later` compliance audit across `pt`, `en`, `ja`, and `zh-CN`.
- **Signed Releases & Finalized Docs:** Code-signed Windows builds via SignPath Foundation (upon approval), complete `THIRD_PARTY_NOTICES.md`, and finalized contributor guides.

---

## Post-v1.0 / Community Plugin Backlog

The following ideas are intentionally kept outside the `v1.0.0` critical path to preserve 0 GB neural VRAM avatar performance, 100% OSI compliance, and solo maintainability:
- **Neural portrait & co-speech gesture renderers** (high GPU requirements or non-OSI weight licenses).
- **Webcam gesture input** (CPU contention with 60 FPS rendering and privacy friction).
- **Community voice channel bridges (e.g., Discord Voice)** (upstream API churn).
