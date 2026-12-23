# OpenAmadeus Roadmap

OpenAmadeus is a local-first, privacy-first multimodal AI companion built around **dynamic per-subsystem modularity** — letting you freely decide whether each component (chat LLM, background reasoning, screen/camera perception, STT, TTS, and Avatar) runs locally on CPU or GPU, remotely via cloud/Colab/LAN, or stays off — without locking features behind subscriptions or cloud-only runtimes.

> **Note:** Version targets and feature order are directional and may evolve as milestones are tested with the community. Detailed technical designs are finalized per release cycle.

---

## Guiding Principles

- **Dynamic Modularity & 0 GB Neural VRAM Core:** Both the 60 FPS Avatar Studio and continuous perception are designed to stay lightweight on CPU (0 GB neural VRAM), scaling smoothly from CPU/cloud setups to modest (6–8 GB) and high-VRAM local GPUs without rigid hardware tiers.
- **Privacy by Design:** Local storage by default, independent opt-in controls for screen and camera, allowlist-gated remote channels, and strict human-in-the-loop approval for external tools.
- **IP & 100% OSI Open-Source Hygiene:** Licensed under `AGPL-3.0-or-later`. No copyrighted third-party sprites, audio, proprietary runtimes, or non-OSI/non-commercial model weights are bundled in this repository. Users bring and manage their own local assets, with explicit consent notices for zero-shot voice cloning.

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
- **v0.8.0:** Delivered the 60 FPS 4-layer `AvatarBehaviorEngine` (0 GB neural VRAM), early 3D VRM stage (WIP; `@pixiv/three-vrm`, `.vrma` crossfade, Raycaster touch zones), isolated clean-room WebGL2 Live2D stage (`<iframe sandbox="allow-scripts">`, SHA-256 verified Cubism Core 4/5/6, quick variant switching), pluggable CPU Speech-to-Face cascade (`callable-lipsync` via Model Hub → `HeadAudio` → `wLipSync` → `Formant`), unified **Avatar Studio** UI, explicit sidecar `starting` boot state, client-local timezone clock, and the VRM 1.0 ARKit-52 guide ([docs/AVATAR_STUDIO_GUIDE.md](docs/AVATAR_STUDIO_GUIDE.md)).

---

## Upcoming Releases

### v0.8.1 — Conversational Naturalness & Visual Context Polish
*Zero new dependencies — focused on responsiveness and natural dialogue with vision active.*
- **Faster Turn Latency & Smarter Caching:** Reduced turn-to-turn overhead when screen or camera awareness is enabled, alongside reduced redundant visual processing on static screens.
- **Natural Screen & Camera Awareness:** Cleaner separation between desktop context and webcam presence, awareness of closed/switched apps, and on-demand fresh visual inspection without robotic narration.
- **Smoother Voice Interruptions & Proactivity:** More accurate conversation memory when interrupting mid-sentence and less repetitive proactive commentary, backed by new automated naturalness evaluations.

### v0.8.5 — Low-Overhead Continuous Perception & Local GPU Co-Residency
*Decouples continuous desktop and camera awareness from voice response latency.*
- **0 GB VRAM Background Perception:** Lightweight, event-driven screen understanding and privacy-first local camera presence/gaze awareness running off the voice critical path, with direct avatar eye-tracking integration.
- **Focus-Aware Quiet Mode (Phase 1):** Automatic suppression of proactive interruptions during fullscreen gaming and active focus sessions.
- **Improved Local VRAM Co-Residency:** Refined GPU memory profiles (6–16 GB+) so local chat/vision models and local voice synthesis coexist with minimal reloading overhead.

### v0.9.0 — Low-Latency Duplex Voice, Offline CPU Speech & Multilingual Memory
- **Faster End-to-End Voice Pipeline:** Unified low-latency duplex voice transport, improved end-of-turn detection under background audio, and natural visual listening cues.
- **Expanded Offline CPU Speech:** Faster local CPU speech-to-text across supported languages, lightweight local wake words, and additional offline CPU voice synthesis options.
- **Hybrid Multilingual Brain:** Upgraded hybrid full-text + vector memory recall across PT, EN, JA, and CJK, plus dedicated fast-voice vs. background-reasoning LLM routing and conflict-aware memory updates.

### v0.9.5 — 3D VRM Graduation, `zh-CN` Beta, Study Workflows & Auto-Updates
- **3D VRM Stage Graduation:** Finalizing the `vrm_3d` stage out of its `v0.8.0` early preview.
- **Simplified Chinese (`zh-CN`) Beta:** Initial `zh-CN` UI localization, `README.zh-CN.md`, Chinese persona support (including Chinese text + canonical Japanese voice mode), and optional verified Model Hub mirrors.
- **Study Workflows & Streamlined Distribution:** Config-only Obsidian and Anki presets, human-readable `MEMORY.md` export, built-in desktop auto-updates, automated WinGet releases, and SignPath Foundation code-signing onboarding.

### v0.10.0 — Modern MCP, Remote GPU Pairing, Telegram & Optional Live Mode
- **Modern Stateless MCP:** Updated client and server support for the latest stateless MCP specification with hardened untrusted-metadata handling.
- **Secure Remote GPU Pairing:** Guided local-network and remote GPU worker pairing with short-lived verification and explicit confirmation prompts.
- **Opt-In Telegram Companion Bridge:** Privacy-first, allowlist-gated Telegram integration connecting mobile chat to your local memory and persona.
- **Expanded Focus Budgeting & Optional Live Mode:** Broader activity-aware quiet rules, experimental opt-in cloud multimodal Live mode (with automatic fallback), and graduation of `zh-CN` to stable.

### v1.0.0 — Stable Windows Release & Security Audit
- **Full Stability & Security Audit:** Zero new features; end-to-end reliability, privacy, supply-chain, and 100% OSI / `AGPL-3.0-or-later` compliance audit across all supported languages and hardware setups.
- **Signed Releases & Finalized Docs:** Code-signed Windows builds via SignPath Foundation (upon approval), complete `THIRD_PARTY_NOTICES.md`, and finalized contributor guides.

### v1.1.0 — Cross-Platform (Linux & macOS Apple Silicon)
- **Native Linux & macOS Packaging:** Official Linux (AppImage) and macOS (Apple Silicon) desktop builds with reproducible checksums.
- **Non-CUDA Local TTS & Platform Fallbacks:** Apple Silicon local TTS acceleration, community best-effort GGML/ROCm profiles, and platform-native perception fallbacks.

---

## Post-v1.0 / Community Plugin Backlog

Intentionally kept outside the `v1.0.0` critical path to preserve 0 GB neural VRAM performance, 100% OSI compliance, and solo maintainability:
- **Neural portrait & co-speech gesture renderers** (high GPU requirements or restrictive weight licenses).
- **Webcam hand-gesture controls** (CPU contention with 60 FPS rendering and privacy friction).
- **Third-party voice channel bridges (e.g., Discord Voice)** (upstream API churn).