# OpenAmadeus Roadmap

OpenAmadeus is a local-first, privacy-first multimodal AI companion designed to run across three hardware tiers — from lightweight CPU-only laptops and free cloud LLMs to dedicated local NVIDIA/AMD/Apple Silicon GPUs — without locking features behind subscriptions or cloud-only runtimes.

> **Note:** Version targets and feature order are directional and may evolve as milestones are tested with the community. Detailed technical designs are finalized per release cycle.

---

## Guiding Principles

- **3-Tier Hardware Guarantee:** Core features remain fast and responsive on CPU-only machines (0 GB VRAM) as well as local GPU setups.
- **Privacy by Design:** Local storage by default, explicit user consent before sharing screen or camera context, and strict human-in-the-loop approval for external tools.
- **IP & Open-Source Hygiene:** No copyrighted third-party sprites, audio, or character assets are ever bundled in this repository. Users bring and manage their own local assets.

---

## Completed Milestones

- **v0.1.0 – v0.4.0:** Multi-LLM routing, hybrid local memory with consolidation and emotional state modeling, low-latency neural voice pipeline, MCP tool governance, and automated evaluation suite.
- **v0.5.0:** Privacy-first screen/camera awareness, document context support, and local-first visual controls.
- **v0.6.0:** Standalone Electron desktop app (full dashboard + floating desktop companion), Windows NSIS installer, portable Python sidecar, and isolated optional GPU acceleration via Model Hub.
- **v0.6.1:** Proactive Co-Pilot & Natural Browsing fixes for smoother screen observation during everyday browsing.
- **v0.6.2:** End-to-end TTFA & Voice latency optimization (streaming fail-fast with per-model/provider cooldowns, versioned fast-model priority, elimination of redundant stream-timeout retries, faster remote TTS, and expanded latency telemetry).
- **v0.6.3:** Switched license to **AGPL-3.0-or-later**, upgraded the backend sidecar/CI/Docker runtime to **Python 3.12**, added Model Hub drift detection with 1-click repair, improved Floating Companion click-through/dragging/focus behavior, added zero-token music metadata and fullscreen game auto-pause with VRAM release, introduced Speakerphone mode, optional Wake Word gating, and a built-in Pomodoro timer, and fixed Qwen3-TTS, local Whisper, Silero VAD, and Colab tunnel issues.
- **v0.7.0:** Unified multi-provider & local LLM layer with an explicit ordered Connection Registry, multi-key rotation, live local model discovery (Ollama, LM Studio, llama.cpp, OpenAI-compatible endpoints), redesigned Cortex UI, and automatic VRAM Guard profiles.
- **v0.7.1:** Consolidated memory and vector storage into a single ACID `sqlite-vec` database (`amadeus.db`) with idempotent legacy migration and simplified `.zip` backups, expanded document ingestion with Kreuzberg, and hardened the release supply chain (hash-pinned Python sidecar, SHA-pinned CI workflows, Trivy security gates, and attested Windows releases).
- **v0.7.2:** Added the Living 2.5D WebGL2 sprite renderer (`lipsync-2d` ONNX Web Worker + optional CPU `.depth.png` relief maps, 0 GB neural VRAM), Character Cards V2/V3 (`.png`/`.charx`) import/export, silent collapsible `<think>` reasoning display isolated from TTS, opt-in `amadeus-mcp` server for external coding assistants, and SHA-256 Model Hub verification.
- **v0.7.3:** Refined the trilingual persona architecture (native PT/EN/JA prompts, compact dynamic telemetry with rapport tiers and hiatus regimes, cooldown-gated selective lorebook, contrastive voice exemplars with multilingual retrieval isolation, full Character Card V3 `extensions.openamadeus` round-trip, and automated deterministic persona hard-fail evaluations).
- **v0.8.0:** Delivered the 60 FPS 4-layer `AvatarBehaviorEngine` (0 GB neural VRAM), early 3D VRM stage (WIP; `@pixiv/three-vrm`, `.vrma` crossfade, Raycaster touch zones), isolated clean-room WebGL2 Live2D stage (`<iframe sandbox="allow-scripts">`, SHA-256 verified Cubism Core 4/5/6, quick variant switching), pluggable CPU Speech-to-Face cascade (`callable-lipsync` via Model Hub → `HeadAudio` → `wLipSync` → `Formant`), unified **Avatar Studio** UI, and the VRM 1.0 ARKit-52 guide ([docs/AVATAR_STUDIO_GUIDE.md](AVATAR_STUDIO_GUIDE.md)).

---

## Upcoming Releases

### v0.9.0 — Faster Offline Speech & Study Workflows
- Expanded CPU-friendly offline speech recognition and lightweight voice synthesis options in the Model Hub.
- One-click study and personal knowledge-base presets integrated with focus sessions.
- Human-readable memory export with belief history and auditability.

### v0.10.0 — Modern Tool Ecosystem, Remote GPU Pairing & Experimental Plugins
- Updated MCP protocol compatibility, browsable tool registry integration, and lighter skill loading.
- Guided local-network and remote GPU worker pairing (for offloading heavy models to another PC or cloud GPU).
- Optional experimental plugins for community voice channels, optional mobile messaging bridges, and GPU-accelerated animation.

### v0.11.0 — Cross-Platform & Non-CUDA Acceleration
- Native Linux and macOS (Apple Silicon) desktop packages.
- Expanded local hardware acceleration paths beyond NVIDIA CUDA.

### v1.0.0 — Stable Release
- Cross-platform stability audit across all 3 hardware tiers.
- Automated updates and streamlined package-manager distribution.
- Finalized documentation, security hardening, and contributor guides.