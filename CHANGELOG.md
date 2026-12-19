# Changelog

All notable changes to OpenAmadeus are documented in this file.

## [0.6.3] - 2026-12-18

### Added
- **Model Hub drift detection & 1-click repair:** Detects missing, corrupted, outdated, or Python-mismatched Qwen3-TTS installs (`.ready.json` SHA-256 and Python version checks) and lets you repair them in one click.
- **Floating Companion desktop improvements:** Added pixel-accurate click-through on transparent areas, smoother IPC window dragging, and non-focus-stealing behavior (`focusable: false`).
- **Desktop sensors (no AI tokens used):** Automatically detects fullscreen games to pause proactive reactions and release GPU VRAM, and reads local music playback metadata for lightweight context.
- **Speakerphone mode, Wake Word & Pomodoro timer:**
  - Added Speakerphone mode with enhanced echo cancellation and automatic gain control for using speakers instead of headphones.
  - Added an optional Silero-VAD wake word gate so hands-free voice only triggers the AI after hearing your wake phrase.
  - Added a built-in Pomodoro focus timer in the call header and companion overlay.

### Changed
- **License:** Switched project license from GPLv3 to **AGPL-3.0-or-later** across `LICENSE`, package metadata, docs, UI strings, and brand assets.
- **Runtime:** Upgraded the portable desktop sidecar, CI workflows, and Docker image to **Python 3.12**.
- **Avatar architecture (internal):** Extracted `AvatarStageProps` and decoupled `AmadeusSpriteView` to prepare for future avatar rendering options.
- **Docs:** Updated `.gitignore` and roadmap notes; streamlined `README.md` and `server/README.md` for clarity.

### Fixed
- **Qwen3-TTS audio:** Prevented audio distortion/explosions on inline code blocks and certain Japanese canonical phrases.
- **Local Whisper STT:** Fixed CUDA `cublas` fallback handling, a startup readiness race condition, WebM decoding compatibility with PyAV 19, and hands-free commit gating.
- **Colab & dev workflow:** Added public DNS fallback (`1.1.1.1` / `8.8.8.8`) for Cloudflare Colab tunnels, fixed Silero VAD bundling in dev mode, added a Colab status fallback, and excluded `server/` from Vite file watching.
- **Dependencies:** Pinned `tokenizers<1.0.0` for ChromaDB ONNX embedding compatibility.
- **Tests:** Skipped the WebM decode test cleanly when optional STT dependencies are not installed.

## [0.6.2] - 2026-12-16
- Improved end-to-end voice and streaming response latency with faster failover, per-model/provider cooldowns, versioned fast-model priority, fewer redundant retries, faster remote TTS, and expanded latency metrics.

## [0.6.1] - 2026-12-16
- Improved proactive co-pilot and natural browsing behavior during everyday screen observation.

## [0.6.0] - 2026-12-16
- Added the standalone Electron desktop app (dashboard and floating desktop companion), Windows NSIS installer, portable Python sidecar, and isolated optional GPU acceleration through the Model Hub.
