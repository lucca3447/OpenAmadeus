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
- **v0.8.1:** Improved visual context naturalness, reduced redundant screen/camera processing, refined proactive timing, and made voice interruptions more accurate.
- **v0.8.5:** Added lightweight CPU continuous screen and opt-in local camera awareness (0 GB neural VRAM), avatar gaze tracking, focus-aware quiet mode, 6–16 GB VRAM profiles, Vision Model Hub packs, per-connection reasoning level controls, and Live2D/Floating Companion UI fixes.
- **v0.9.0:** Delivered hardware VRAM envelopes (`E0`–`E3`) with `llama.cpp` guards, full-duplex `/api/voice/ws` voice with `DuplexTurn Nano`, unified `sherpa-onnx` local speech (`Parakeet TDT`, `Moonshine EN`, local KWS, `Pocket TTS EN`), `multilingual-e5-small` + typed `MemGuard` + CSR/PPR graph + ACT-R/Flashbulb memory, ALMA 3-scale affect engine with ZifaMem hygiene, `Reconsider` etiquette gate & Zone-3 anti-drift auditor, `AudioContext` emotion clock sync, and fail-closed Model Hub supply-chain hardening.
- **v0.9.1:** Delivered `zh-CN` beta pack, bitemporal `MEMORY.md` / Obsidian / Anki exports, VRAM sub-profile UX (`E0` / `E1-A`–`E1-D`), 3-layer `HF_ENDPOINT` mirror validation, opt-in `electron-updater`, and multi-arch hash-pinned vision lockfiles.
- **v0.9.5:** Delivered the 3D VRM stage foundation (dual VRM 0.0/1.0 lifecycle, `.vrma` state machine + 6-layer 0-VRAM procedural motor, GLB inspector), experimental opt-in `OpenANI-1` neural motion infrastructure, dedicated Model Hub settings tab, and 3D hardware benchmark gates (`T1`/`T3`/`T4`).
- **v0.10.0:** Delivered **Mind v2** (`amadeus.db` Schema v3 with typed Observations, deterministic 4-language contradiction guard, weighted CSR/PPR graph, two-mode `CognitiveWorker`, persona-isolated `user_mental_model`, KV-cache-safe Zone-1 freezing, `Reconsider v2`, `affect_engine` v2, and 16/16 offline evals), uncapped `16gb`/`24gb_plus` VRAM tier scaling, 3-level data-driven Model Hub UX with 1-click Smart Bundle queue and Onboarding integration, and **Stable `zh-CN`** support.
- **v0.10.5:** Delivered the **Unified GPU Worker** (`server/gpu_worker/` with loopback default, Bearer auth, ref-counted venv, and 3-cell Colab Fast-Boot + tunnel chain), CPU 3D face speech-to-face (`wav2arkit_cpu` ONNX + FIR anti-aliasing + `MotionBroker` + VRM `faceOnly`), dynamic `sqlite-vec` dimension migration with `hs-rerank-1` CPU / `Qwen3-Embedding` & `Qwen3-Reranker` / `DuplexTurn Small` upgrades, and GPU `face3d` (`LAM_Audio2Expression` + optional BYO-NIM gRPC client).

---

## Upcoming Releases

### v0.11.0 — Living Proactivity & Pocket Companion (Phase 1)
- **Prospective Memory & Focus-Aware Proactivity:** Scheduled/contextual future triggers in Mind v2, inner-thought timing gates, and non-intrusive activity awareness (typing, active mic/call, fullscreen focus) so Amadeus reaches out naturally without interrupting.
- **Amadeus on Your Phone (Phase 1 — Zero-Server):** Responsive mobile `VN Call` web client with 1-click QR pairing over LAN / Tailscale HTTPS (`Bearer` session auth), plus allowlist-gated **Telegram** (text + voice notes + call deep-link) and generic **`ntfy`/Webhook** channel bridges sharing the same `amadeus.db` mind.
- **Zero-Friction Adoption & Diagnostics:** Local opt-in memory importer (ChatGPT / Claude / SillyTavern exports → `amadeus.db` with human review), 1-click redacted diagnostic bundle in System Doctor, and stateless MCP (`2026-07-28`) updates.

### v1.0.0 — Stable Windows x64 Release
- **Living 3D VRM Graduation (WIP → Stable):** Natural, proportion-aware 3D body motion at `0 GB` extra neural VRAM (auto-rig proportion calibration with analytical torso anti-clipping, 2-bone arm IK with clavicle coupling, prosody-driven beat gestures + macro-stance shifts with second-order dynamics, and masked `.vrma` layering) alongside lighting/shader polish and ARKit-52 calibration across VRM 0.0 and 1.0.
- **Long-Horizon Reliability & Verification:** Full automated hardware/latency/memory evaluation gates across CPU-only (`0 GB` VRAM), local NVIDIA GPUs, and remote Colab workers.
- **Privacy, OSI Licensing & Packaging Polish:** Complete security/privacy audit, clean `winget` / NSIS installer polish, and finalized 4-language (`en`, `pt`, `ja`, `zh-CN`) documentation.

### Post-v1.0
- **Cross-Platform Desktop:** Native Linux (AppImage / `.deb`) and macOS (Apple Silicon) desktop builds with native screen/window/audio adapters.
- **Pocket Companion (Phase 2 & 3):** Installable mobile PWA with Wake Lock, optional Always-On CPU Home Hub guide (Docker), and a thin Android companion wrapper (UnifiedPush/`ntfy` + native incoming-call screen via APK/F-Droid).
- **Frontier Visuals & Extensibility:** Optional WebGPU rendering, optional GPU-worker streaming neural co-speech body motion routed through our anti-clipping/IK guardrails, community-maintained channel bridge templates, and high-VRAM / remote multimodal connectors.