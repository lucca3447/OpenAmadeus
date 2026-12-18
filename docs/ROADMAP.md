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

---

## Upcoming Releases

### v0.6.3 — AGPL-3.0 Transition, Runtime Modernization & Desktop Ergonomics
- License transition to **AGPL-3.0-or-later** to keep OpenAmadeus and its network-hosted derivatives open for the community.
- Modernized portable backend runtime and one-click environment repair.
- Smoother floating companion behavior (non-intrusive focus, improved click-through and dragging).
- Smarter OS-level awareness to stay out of the way during fullscreen games and media playback.
- Better hands-free voice experience (speakerphone echo handling, refined wake-word gating) and built-in focus timer.

### v0.7.0 — Unified Multi-Provider & Local LLMs, Single-File Memory, Mobile Messaging & Living 2D
- **Unified Multi-Provider & Local LLM Support:** Seamless routing and failover across major cloud providers, multiple API keys, and local LLM servers (Ollama, LM Studio, and OpenAI-compatible endpoints) with automatic local model discovery and smart VRAM profiles alongside local voice synthesis.
- Simplified single-file local memory architecture for faster backups and cleaner portability.
- Broader document ingestion for study and research files.
- Optional mobile messaging bridge (text & voice) sharing your local memory and voice pipeline — no separate mobile app required.
- External developer-tool integration so coding assistants can trigger companion alerts and reactions.
- Community character card import/export support and optional silent reasoning display.
- More lively 2D sprite presentation with improved motion and speech synchronization on lightweight hardware.

### v0.8.0 — Next-Gen Avatar Studio & Expressive Behavior Engine
- Unified **Avatar Studio** supporting multiple pluggable visual stages (2D sprites, Live2D, and 3D VRM) with local user import.
- Continuous behavior engine driving natural eye contact, subtle micro-expressions, organic idle routines, and interactive reactions tied to emotional state and rapport.
- Custom anime-inspired 3D stylization designed to run smoothly without competing for local AI VRAM.

### v0.9.0 — Faster Offline Speech & Study Workflows
- Expanded CPU-friendly offline speech recognition and lightweight voice synthesis options in the Model Hub.
- One-click study and personal knowledge-base presets integrated with focus sessions.
- Human-readable memory export with belief history and auditability.

### v0.10.0 — Modern Tool Ecosystem, Remote GPU Pairing & Experimental Plugins
- Updated MCP protocol compatibility, browsable tool registry integration, and lighter skill loading.
- Guided local-network and remote GPU worker pairing (for offloading heavy models to another PC or cloud GPU).
- Optional experimental plugins for community voice channels and GPU-accelerated animation.

### v0.11.0 — Cross-Platform & Non-CUDA Acceleration
- Native Linux and macOS (Apple Silicon) desktop packages.
- Expanded local hardware acceleration paths beyond NVIDIA CUDA.

### v1.0.0 — Stable Release
- Cross-platform stability audit across all 3 hardware tiers.
- Automated updates and streamlined package-manager distribution.
- Finalized documentation, security hardening, and contributor guides.