# Changelog

All notable changes to OpenAmadeus are documented in this file.

## [0.10.5] - 2026-12-31

### Added
- **Unified GPU Worker (`server/gpu_worker/`) & Bearer Auth:**
  - Consolidated optional GPU workloads into a single FastAPI worker (`server/gpu_worker/main.py`, loopback `127.0.0.1` default) with mandatory `Authorization: Bearer <AMADEUS_WORKER_TOKEN>` (`hmac.compare_digest`) across HTTP and WebSocket routes, `/health` module telemetry (`warming_up` / `ready`), and `POST /api/gpu-worker/config` + `X-Amadeus-Worker-Token` sidecar bridging (zero tokens in query strings or logs).
  - Added 1-click `#token=` endpoint parsing (`src/utils/workerEndpoint.ts`) storing tokens in `sessionStorage` by default (zero `localStorage` leakage) and unified `DATA_DIR/venvs/gpu_worker` installation with ref-counted cleanup and read-only legacy venv fallback in `model_hub.py`.
- **Colab Fast-Boot Notebook (3 Cells) & Tunnel Chain:**
  - Added `notebooks/Amadeus_GPU_Worker_Colab.ipynb` + `server/gpu_worker/colab_bootstrap.py` with `tar.zst` Drive venv caching (`py{M.m}-cuda{ver}-{hash12}`), local SSD `/content/hf_cache` sync (`HF_HUB_OFFLINE=1`), CUDA 12.8/13.0 reuse, and an automatic tunnel chain (`CF_TUNNEL_TOKEN` HTTP/2 → Cloudflare Quick HTTP/2 → `ZROK_TOKEN` → `NGROK_TOKEN` → Pinggy SSH port `443`) printing a single `https://...#token=...` link. Replaced `notebooks/Amadeus_Qwen3_TTS_Colab.ipynb` with a 1-cell redirect notice.
  - Hardened tunnel startup with DoH TCP `443` + `1.1.1.1` SNI probing (avoiding GCE negative DNS caching), Pinggy SSH port `443`, and automatic `worker_proc` cleanup on tunnel failure (`51aba79`, `fd3695c`).
- **CPU 3D Face (`wav2arkit_cpu`), `MotionBroker` & VRM `faceOnly` Mode (0 GB Neural VRAM):**
  - Added `WorkloadClass.FACE_3D` (`<= 2` ORT threads, zero spin-wait), `server/app/services/wav2arkit_service.py` (ONNX CPU ARKit-52 speech-to-face with 23-tap Hann FIR anti-aliasing `24 kHz → 16 kHz` downsampling and 60 s idle unload), `server/app/services/motion_broker.py`, SHA-256 Model Hub pack `wav2arkit_cpu`, `OpenAniRetargeter` `faceOnly` packets preserving `.vrma` / 6-layer body motion, and automatic `callable-lipsync` pause in `VrmAvatarStage`.
- **Dynamic `sqlite-vec` Dimensions, Rerankers & `DuplexTurn Small`:**
  - Added atomic `recreate_vec_tables(conn, dim)` + `embedding_dim` metadata with `.pre-<model>.bak` backup and boot-time anti-downgrade guard when a local `gpu_worker` is warming up.
  - Added `server/app/services/reranker_service.py` (`hs-rerank-1` CPU ONNX + local `gpu_worker/modules/rag_gpu.py` `Qwen3-Embedding` / `Qwen3-Reranker` with hard `120 ms` fail-open timeout wired into `hybrid_search.py` → `reconsider_gate.py:rerankScore`) and `gpu_worker/modules/turn_gpu.py` (`DuplexTurn Small` local `16gb`/`24gb_plus` with `80 ms` fail-open fallback to `DuplexTurn Nano`).
- **GPU `face3d` (`LAM_Audio2Expression`) & BYO-NIM gRPC Client:**
  - Added `server/gpu_worker/modules/face3d.py` (minimal Apache-2.0 `Audio2Expression` PyTorch module with LAM→Apple ARKit-52 permutation, FIR `24 kHz → 16 kHz` resampler, fractional frame accumulator, and `WS /v1/motion/ws` barge-in cancellation) bridged into `MotionBroker` with transparent fallback to `wav2arkit_cpu`.
  - Added SHA-256-pinned `LAM_Audio2Expression` auto-fetch on Colab and isolated `face3d` onto a dedicated `torch.cuda.Stream()` (`e2abbca`).
  - Added optional `server/gpu_worker/modules/byo_nim_grpc.py` + `server/gpu_worker/requirements-byo-nim.txt` (kept strictly outside the base CPU sidecar) for user-supplied Audio2Face-3D NIM gRPC endpoints.

### Changed
- **Kurisu `1.7B` SFT Default Across All GPUs:** Kept `Makise_Kurisu_Qwen3_TTS_PTBR_added` (`1.7B` SFT) as the default `CustomVoice` model on all GPUs, keeping `0.6B-Base` / `1.7B-Base` strictly opt-in for Voice Clone (`a0a4bad`).
- **Showcase & Documentation Refresh:** Updated `README.md`, `README.zh-CN.md`, `server/README.md`, `CONTRIBUTING.md`, and `SECURITY.md` to `v0.10.5`, refreshed the Discord invite, added clean Playwright showcase captures (`docs/screenshots/v0105_*.png`), concise folder guides (`src/`, `electron/`, `server/gpu_worker/`, `notebooks/`, `docs/`), and `.github/` PR/Issue templates.
- **Release Version Sync:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION` (`server/app/core/config.py`), `server/app/services/turn_detector.py`, `electron/preload.ts`, `server/gpu_worker/main.py`, and `server/README.md` to `0.10.5`.

### Fixed
- **Dynamic Pack Name in Model Hub VRAM Warning:** Replaced hardcoded `"Qwen3-TTS 1.7B"` in `settingsModal.modelHub.gpuVramTooLowDesc` (`src/i18n/{en,pt,ja,zh}.ts`) with `{name}` via `formatHubVramTooLowDesc` (`src/services/modelHub.ts`) so GPU packs like `duplex_turn_small` display their own name and VRAM requirement (covered in `modelHub.check.ts`).

### Security
- **Upstream Dependency Carry-Overs (Checked `2026-12-31`):**
  - `pillow==13.0.0` (`CVE-2026-137940`, MEDIUM ~5.7 in unused `PIL.ImageMath`): `pillow==13.1.0` is not yet published on PyPI (expected `2027-01-02`); `server/requirements-desktop.txt` and `server/requirements-vision-optin.txt` remain untouched with zero `torch` and zero `grpcio`.
  - `transformers==5.15.1` in GPU worker / Qwen requirements (`CVE-2026-145808` / `GHSA-p9cj-vqc4-6qf6`, `.trivyignore` `exp:2027-03-01`): pinned until upstream `faster-qwen3-tts` supports `transformers>=5.25.0` (the affected `transformers serve` CLI path is unused).

## [0.10.0] - 2026-12-30

### Added
- **Mind v2 Cognitive & Memory Architecture (`amadeus.db` Schema v3, 0 LLM in Recall Critical Path):**
  - **Typed Observations, Contradiction Guard & Weighted Associative Graph:** Added `life_domain`, `entity_tags`, `evidence_count`, and `corrective_context` to `memories` (`MEMORY_GRAPH_SCHEMA_VERSION = "3"`), deterministic 4-language contradiction/exclusive-slot guard calibrated on `multilingual-e5-small` (separating Observation merges from bitemporal supersession), `search_active_learned_for_contradiction`, and degree-capped cross-category `same_entity` + `supports`/`caused_by` edges in the CSR/PPR graph (`contradicts` excluded from PPR traversal).
  - **Two-Mode `CognitiveWorker` & Persona-Isolated `user_mental_model`:** Split background consolidation into lightweight `turn_checkpoint` (`CheckpointConsolidation`, zero Zone-1 mutations) and full `hangup`/`idle_sweep`/`shutdown` (`SleepTimeConsolidation` with `causal_links`, `affect_appraisal`, and per-persona `user_mental_model` in `persona_memory`), plus `_session_zone1_core_cache` keeping Zone 1 bit-for-bit frozen across mid-session edits (routed as compact `[MEMORY SESSION UPDATES]` diffs in Zone 3).
  - **`Reconsider v2` Etiquette Gate & `affect_engine` v2:** Added multi-label 4-language `detect_turn_domains` (with short-continuation domain inheritance vs. casual-greeting cost), decoupled `_compute_retrieval_benefit` with `rerankScore` hook, direct-mention shield, asymmetric cross-domain penalties, Zone-3 domain partitioning with localized `[Ressalva: ...]` caveats, persona-scoped `affectProfile.teasingPatterns` loaded from disk, 4-language negation guards, and staleness-guarded `apply_cognitive_appraisal`.
  - **Mind v2 Offline Evaluation Suites (`16/16` Offline Evals):** Added `server/scripts/mind_v2_benchmark.json` (65 scenarios across `pt`/`en`/`ja`/`zh`) covering temporal recall/abstention, PersistBench etiquette/short-continuation hygiene, and MIST/anti-sycophancy `corrective_context` preservation, integrated into `run_evals.py` (`--offline` and `--mind-live`).
- **Uncapped VRAM Tier Scaling (`16gb` / `24gb_plus`) & `remote_gpu_worker` Flag:** Distinguished `16gb` (`15500..21999 MB`) and `24gb_plus` (`>= 22000 MB`) with `tier_24gb`, `remote_gpu_worker: bool = False`, FP16 KV-cache flags for `16gb`/`16gb_plus`/`24gb_plus`, and silent backward-compatible aliases (`16gb_plus -> tier_16gb`, `24gb_plus -> tier_24gb`, `gpu_abundant -> 24gb_plus`).
- **Data-Driven 3-Level Model Hub UX & 1-Click Smart Bundle Queue:**
  - Extended `GET /api/voice/hub/catalog` with `lang`, `avatar_mode`, and `tts_route` query parameters returning per-item `ux_tier` (`essential` | `optional` | `gpu_upgrade` | `experimental`), `experimental`, contextual `recommended`, and `recommendation_bundle` (3–5 curated packs enforcing Kokoro vs. Pocket TTS RAM mutual exclusion and filtering already-installed packs), plus `zh` support across all remaining packs.
  - Added sequential `modelHubMonitor.startBundleInstall()` / `cancelBundle()` queue (`X/N` progress, skip-installed, fault-tolerant per item), 3-level data-driven `ModelHubPanel` (Level 1 `<SmartBundleCard />`, Level 2 Optionals & GPU Upgrades, Level 3 Collapsed Full Catalog + isolated Experimental section), and `<SmartBundleCard />` integration in `OnboardingWizard` Step 3.

### Changed
- **Simplified Chinese (`zh-CN`) Promoted to Stable:** Removed `Beta` labels across `OnboardingWizard`, `VoiceTab`, `src/i18n/{pt,en,ja,zh}.ts`, `README.md`, and `README.zh-CN.md` (preserving the factual note that local KWS Zipformer focuses on EN/PT wake words).
- **Release Version Sync:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION` (`server/app/core/config.py`), `server/app/services/turn_detector.py`, `electron/preload.ts`, and `server/README.md` to `0.10.0`.

### Security
- **Upstream Dependency Notes (Checked `2026-12-30`):**
  - `pillow==13.0.0` (`CVE-2026-137940`, MEDIUM ~5.7 in unused `PIL.ImageMath`): `pillow==13.1.0` is scheduled for `2027-01-02` and is not yet published on PyPI; `server/requirements-desktop.txt` remains pinned to `13.0.0` until `13.1.0` is available.
  - `transformers==5.15.1` in `server/requirements-qwen-gpu.txt` (`CVE-2026-145808` / `GHSA-p9cj-vqc4-6qf6`, `.trivyignore` `exp:2027-03-01`): pinned until upstream `faster-qwen3-tts` supports `transformers>=5.25.0` (the affected `transformers serve` CLI path is unused).

## [0.9.5] - 2026-12-29

### Added
- **3D VRM Stage Foundation (`vrm_3d`, still marked WIP / Early Preview — 0 GB Extra Neural VRAM):**
  - **`VrmLifecycleManager` Dual VRM 0.0 / 1.0 & `SpringBoneStabilizer`:** Extracted full VRM 0.0/1.0 lifecycle (`ensureDecoupledExpressions` prior to `combineMorphs`, `rotateVRM0`, `v0CompatShade`, `baseYaw`, `VRMLookAtQuaternionProxy`, `VRMUtils.deepDispose`, FOV 30° with azimuth lock, `NoToneMapping` + `DirectionalLight(0xffffff, Math.PI)`, optional Huke toggle on `amadeus_kurisu`, `#1839` black-outline guard, and 60 Hz sub-stepped SpringBone stabilization with $\Delta t \le 0.05\text{ s}$).
  - **`.vrma` State Machine (`VrmaStateMachine`) & 6-Layer Procedural Motor (`0 MB` Extra VRAM):** Continuous `.vrma` state routing (`idle` pool ↔ `listening` ↔ `thinking` ↔ `speaking` ↔ `happy`/`tsundere`, `0.40–0.50 s` crossfade) layered under additive ALMA breathing, pole-clamped `SecondOrderDynamics`, Andrist gaze aversion / VOR / blink de-conflict, natural fallback posture/hands, default `MEDIUM` camera framing, non-sleepy `GENTLE SMILE` calibration, and `FacialArbitrator` with per-channel ARKit-52 safety ceilings and `<= 1.00` eyelid/mandible caps.
  - **Avatar Studio VRM GLB Inspector & BYOM Guide:** Added stdlib GLB metadata inspector (`inspect_vrm_glb_metadata`, 16 MB JSON cap) reporting VRM 0.0/1.0 spec version, `ARKit-52` coverage, creator license, and geometry/SpringBone budgets in `VrmAssetsPanel`, plus an updated [docs/AVATAR_STUDIO_GUIDE.md](docs/AVATAR_STUDIO_GUIDE.md).
- **Experimental Opt-In `OpenANI-1` Neural Motion Infrastructure (Off by Default):** Added isolated `DATA_DIR/venvs/openani` runtime (`.safetensors` only, zero PyTorch in the base CPU sidecar), NDJSON producer (`server/scripts/openani_producer.py`), shared loopback WebSocket guard (`server/app/core/ws_guard.py`), PCM lookahead pipeline, and local-vs-remote VRAM headroom accounting (remote Colab TTS = `0 MB` local VRAM), kept behind an explicit experimental toggle (`openAniMode = 'off'` by default).
- **Settings & Onboarding UX Overhaul:** Added a dedicated `Model Hub` tab (`ModelHubPanel` + `modelHubMonitor`), decluttered `CortexTab` and `SystemTab`, added a Version/Releases web card, streamlined first-run language selection on `IncomingCallScreen` / `OnboardingWizard`, and fixed sidebar/GPU telemetry display.
- **3D Hardware Benchmark Gates (`T1` / `T3` / `T4`):** Extended `server/scripts/benchmark_amadeus.py` and `server/tests/test_benchmark.py` with `--hardware-gate t3`, `--hardware-gate t4`, `--vrm-telemetry`, and `--motion-profile` (`default` `.vrma` + Procedural 6L at `0 MB` extra VRAM vs. `openani_experimental`), plus `window.__AMADEUS_VRM_TELEMETRY__` snapshot instrumentation.

### Changed
- **Release Version Sync:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION` (`server/app/core/config.py`), `server/app/services/turn_detector.py`, `electron/preload.ts`, and `server/README.md` to `0.9.5`.

### Fixed
- **Stream & Model Hub Reliability:** Prevented `SentenceStream` infinite loops on malformed tags and false backend-offline states, aligned `_install_openani_job` with `HubJob`/`download_file_atomic`, and fixed `uv` `--extra-index-url` priority for optional PyTorch wheels.

### Security
- **Documented Supply-Chain Carry-Overs (Checked `2026-12-29`):**
  - `pillow==13.0.0` (`CVE-2026-137940`, MEDIUM ~5.7 in unused `PIL.ImageMath`, Dependabot #40): `pillow==13.1.0` is scheduled for `2027-01-02` and is not yet published on PyPI; `server/requirements-desktop.txt` remains untouched and this item is carried over.
  - `transformers==5.15.1` in `server/requirements-qwen-gpu.txt` (`CVE-2026-145808` / `GHSA-p9cj-vqc4-6qf6`, `.trivyignore` `exp:2027-03-01`): `faster-qwen3-tts==0.5.4` / `qwen-tts-hf==0.1.1.post1` still lack upstream support for `transformers>=5.25.0` (`MimiConfig.rope_theta`); kept unchanged as the vulnerable `transformers serve` CLI path is unused.

## [0.9.1] - 2026-12-28

### Added
- **Simplified Chinese (`zh-CN`) Beta Pack:** Full Simplified Chinese UI (`src/i18n/zh.ts` with parity verification in `i18n.check.ts`), native Chinese persona prompts/language profiles loaded directly from disk (zero DB migration), multilingual backend support across memory/ALMA/ZifaMem/Reconsider/HITL copy, hybrid `zh-CN` subtitles + canonical JA Qwen3-TTS audio routing, and [README.zh-CN.md](README.zh-CN.md).
- **Bitemporal Memory Export (`MEMORY.md`, Obsidian `.zip` Vault & Anki `.tsv`):** Added `GET /api/memories/export` supporting Markdown (`MEMORY.md`), persona-isolated Obsidian vault `.zip` (individual notes + `INDEX.md` + cross-persona SQL edge isolation), Anki `.tsv` (closed facts excluded), and JSON, with an `include_history` toggle in Memory Inspector.
- **VRAM Sub-Profile UX (`E0` / `E1-A`–`E1-D`) & 3-Layer `HF_ENDPOINT` Mirror Support:** Added human-readable VRAM policy guidance and collapsible manual overrides in `CortexTab`, `activeSubprofile` telemetry in `/api/health`, and fail-closed `HF_ENDPOINT` mirror validation across write, read (`env_invalid` surfacing), and SHA-256-enforced Model Hub downloads (ADR-08).
- **Desktop Distribution (`electron-updater` Opt-In & Hardened Winget Workflow):** Added opt-in `electron-updater` (`autoDownload=false`, `autoInstallOnAppQuit=false`) with automatic fallback to the GitHub Release page + `SHA256SUMS.txt` when pre-SignPath signature checks fail, plus an isolated SHA-40-pinned `.github/workflows/winget.yml` workflow.
- **SignPath Compliance Docs & Offline Benchmark/Eval Gates:** Added [CODE_SIGNING.md](CODE_SIGNING.md) and [PRIVACY.md](PRIVACY.md), expanded `server/scripts/benchmark_amadeus.py` and `run_evals.py` with isolated offline RAG, 25k-node CSR/PPR, `DuplexTurn Nano`, `/api/voice/ws` duplex, and `--hardware-gate {t1,t2,t5,t6}` hardware validation suites (validated on RTX 3050 6 GB).

### Changed
- **Hardware Calibration & UX/UI Polish:** Deferred background `cognitive_worker` consolidation during single-slot `E1-A` (`-np 1`) sessions without cloud targets, added `--cache-reuse 256` and `-np 1` to `6gb`/`8gb` KV-cache flags, added `task.n_tokens`/`cached n_tokens` parsing and Windows dGPU LUID filtering in benchmark probes, and unified `sqlite-vec` terminology across UI and tests.
- **Release Version Sync:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION` (`server/app/core/config.py`), `server/app/services/turn_detector.py`, `electron/preload.ts`, `README.md`, `README.zh-CN.md`, and `server/README.md` to `0.9.1`.

### Fixed
- **Thought/Scratchpad Isolation:** Stripped and isolated Gemini/Gemma native, malformed, orphan-closing, and plain-text thought preambles across streaming and non-streaming paths (`sentence_stream.py`, `emotion_service.py`, `gemini.py`, `providers.py`, `codecs.py`, `frontendParsers.ts`), sending `includeThoughts: false` when reasoning is `off` with HTTP 400 downgrade fallback.
- **On-Demand Camera Capture & Visual Inspection:** Enabled on-demand 640×480 RAM JPEG capture without active preview, added face-absence hysteresis, enforced backend cloud consent with short digest TTL in `inspect_tool.py`/`world_state.py`, and fixed VLM tuple unpacking/default model handling.
- **Windows SMTC Media Sensor & Loopback CSRF Guard:** Stabilized Windows SMTC detection with UTF-8 PowerShell execution, multi-session scanning, and transient timeout grace (`media_sensor.py`), and tightened loopback CSRF checks in `server/main.py` (`test_csrf_guard.py`).

### Security
- **Multi-Arch Hash-Pinned Vision Opt-In Lockfiles:** Replaced bare version pins with multi-arch Python 3.12 SHA-256 lockfiles (`server/requirements-vision-optin.in` → `server/requirements-vision-optin.txt` constrained to `server/requirements-desktop.txt` for zero ABI/version drift, plus isolated `server/requirements-vision-mediapipe.txt` for `mediapipe==1.5.0` due to its `flatbuffers~=25.9` / `opencv-contrib-python` conflict), enforced by `model_hub.py` via `--require-hashes --no-deps --only-binary :all:` without altering non-vision installs, and packaged via `electron-builder.yml`.
- **Documented Supply-Chain Carry-Overs:**
  - `pillow==13.0.0` (`CVE-2026-137940`, MEDIUM ~5.7 in unused `PIL.ImageMath`, Dependabot #40): `pillow==13.1.0` is not yet published on PyPI as of `2026-12-28` (expected ~`2027-01-02`); carried over to a post-release patch / `v0.9.5` without adding an unnecessary `.trivyignore` entry (outside the `HIGH,CRITICAL` Trivy gate).
  - `transformers==5.15.1` in `server/requirements-qwen-gpu.txt` (`CVE-2026-145808` / `GHSA-p9cj-vqc4-6qf6`, `.trivyignore` `exp:2027-03-01`): `faster-qwen3-tts==0.5.4` / `qwen-tts-hf==0.1.1.post1` have no upstream release compatible with `transformers>=5.25.0` (`MimiConfig.rope_theta`); carried over to `v0.9.5` (the vulnerable `transformers serve` CLI path is unused).

## [0.9.0] - 2026-12-26

### Added
- **VRAM Hardware Envelopes (`E0`–`E3`, `E1-A`–`E1-D`) & `llama.cpp` Guards:** Added hardware envelope classification with explicit desktop/anti-sysmem VRAM reserves, automatic `llama.cpp` KV-cache / `--no-mmproj` flags, local Qwen3-TTS offload policy, and an extensible ONNX Runtime `execution_policy` with zero spin-wait.
- **Full-Duplex Voice Pipeline (`/api/voice/ws`) & `DuplexTurn Nano`:** Added a loopback-only duplex WebSocket voice facade (`VoiceDuplexClient` with transparent HTTP fallback, server-side barge-in, 60 FPS avatar backchannels, `voice_busy` yield, and speculative `PrefetchedRagBundle`), alongside the `DuplexTurn Nano` INT8 ONNX semantic end-of-utterance turn detector (14 languages, SHA-256 Model Hub pack).
- **Unified `sherpa-onnx` Local Speech Suite (KWS, Multi-Engine STT & Pocket TTS EN):** Added the language-aware `SttRouter` (`Parakeet TDT 0.6B v3` PT/EN, `Moonshine Base EN`, and `faster-whisper` JA/ZH/universal fallback), pluggable `SherpaKeywordSpotterBackend` local wake-word (`kws_zipformer_en_int8` with rolling RMS gate and zero `voice_busy` standby), and `Kyutai Pocket TTS` EN with Kokoro RAM mutual exclusion, zh-CN/JA routing, and explicit ADR-02 voice consent UI (`pt`/`en`/`ja`).
- **Multilingual Memory, Typed `MemGuard` Schema, CSR/PPR Graph & ACT-R/Flashbulb Rerank:** Added `Xenova/multilingual-e5-small` ONNX INT8 embeddings with FTS5 trigram CJK fallback and atomic `amadeus.db` migration, split voice/cognitive LLM slots with learned-only contradiction expiry, typed `MemGuard` memory records, CSR/PPR associative graph indexing, and ACT-R/Flashbulb recall reranking.
- **ALMA 3-Scale Affect Engine & ZifaMem Hygiene:** Implemented the 3-scale ALMA affect model anchored to Kurisu's OCEAN baseline with ZifaMem prompt hygiene (qualitative affect trajectory, zero raw PAD floats).
- **`Reconsider` Etiquette Gate & Zone-3 Anti-Drift Auditor:** Added conversational etiquette gating (`Reconsider`) and Zone-3 persona anti-drift auditing in the cognitive pipeline.
- **`AudioContext` Emotion Clock Sync:** Synchronized emotion and visual transitions to the `AudioContext` playback clock over WS/SSE with deferred `onMeta` visual updates, preventing premature facial expression shifts before audible playback.

### Changed
- **Scoped Vocal Micro-Fillers & Startup Order:** Restricted vocal micro-fillers strictly to MCP tool execution, Kreuzberg document extraction, and `inspect_visual_now HIGH`, and warmed ONNX embeddings before MCP startup to prevent GIL timeouts.
- **Release & Roadmap Metadata Alignment:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION`, `electron/preload.ts`, `Dockerfile`, `README.md`, and `docs/ROADMAP.md` to `0.9.0`.

### Security
- **Model Hub & Supply-Chain Hardening:** Enforced fail-closed SHA-256 verification and commit-pinned downloads across all Model Hub packs (`whisper_local`, `rapidocr_ppocrv5`, `camera_local_telemetry`, `qwen3-tts-gpu`, `parakeet`, `moonshine`, `pocket_tts`, `duplex_turn_nano`, `kws_zipformer_en_int8`), activated `_validate_ocr_weight_path()` with explicit local RapidOCR ONNX paths, moved opt-in vision wheels into `server/requirements-vision-optin.txt` (`--only-binary :all:`), unified `server/requirements-qwen.txt` with `server/requirements-qwen-gpu.txt` (`--index-strategy first-index`), hardened subprocess secret scrubbing, WS CORS/KWS bounds, and backup restore ZIP/config validation, verified `sherpa_onnx` in `scripts/build-sidecar.mjs`, added Docker Dependabot coverage, added expiring `.trivyignore` (`exp:2027-03-01`) for the `transformers serve` advisory on the unused CLI path, and completed SPDX / `CC-BY-4.0` upstream attributions in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## [0.8.5] - 2026-12-24

### Added
- **Lightweight Continuous Perception (0 GB VRAM):** Event-driven Windows screen awareness and opt-in local camera telemetry running on CPU off the voice critical path, with direct avatar eye-tracking integration.
- **On-Demand Visual Inspection & Focus Quiet Gate:** Added on-demand visual inspection tool support, single-owner screen/camera arbitration, and quiet gating during active Pomodoro focus sessions.
- **VRAM Profiles (6–16 GB) & Vision Model Hub:** Added explicit 6/8/12/16 GB VRAM co-residency profiles and SHA-256 verified on-demand Vision Packs in the Model Hub (`pt`/`en`/`ja`).
- **Per-Connection Reasoning Level Controls:** Added inline reasoning level selection (`auto`, `off`, `low`, `medium`, `high`) in `Setup → Cortex` (`pt`/`en`/`ja`).

### Changed
- **Release & Roadmap Alignment:** Updated version metadata across frontend, Electron, backend, `README.md`, and `docs/ROADMAP.md` to `0.8.5`.

### Fixed
- **Persistent Model Hub Downloads:** Active downloads now stay visible and resume cleanly after closing and reopening the settings modal.
- **LLM Fallback & Gemini 2.5 Compatibility:** Handled unsupported reasoning levels across fallback connections without spurious error bubbles, and left Gemini 2.5 `auto` reasoning unmanaged.
- **Live2D Framing & Floating Companion UI:** Improved Live2D close-up framing, increased Floating Companion window bounds for better subtitle readability, and fixed the chat avatar icon in packaged builds.
- **Supply-Chain & Verification:** Updated hash-pinned desktop dependencies, hardened Model Hub download validation, added [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and expanded perception/VRAM checks.

## [0.8.1] - 2026-12-23

### Added
- **Visual Context & Caching Improvements:** Reduced redundant screen/camera processing and improved prompt caching and visual awareness consistency across `pt`/`en`/`ja`.
- **Natural Proactivity & Look-Now Shortcut:** Refined proactive response/silence behavior with cooldowns and added a quick Look-Now refresh (`Alt+L` / PiP button).
- **Accurate Voice Interruptions:** Improved mid-sentence interruption handling, soft audio ducking, and conversation history accuracy.
- **Naturalness Checks:** Added automated offline checks for visual context and interruption behavior.

### Changed
- **Background Memory Persistence:** Moved memory saving strictly to the background worker with safer shutdown flushing for short sessions.

## [0.8.0] - 2026-12-22

### Added
- **4-Layer Behavioral Engine (`AvatarBehaviorEngine`, 60 FPS, 0 GB Neural VRAM):** Unified renderer-agnostic behavior loop combining continuous PAD + Rapport blending (`PadToArkitBlender`, 24×4 affect matrix with viseme clamping ≤ 1.0 and mandibular exclusivity), physiological eye saccades/VOR/Poisson blinks/conversational gaze aversion (`EyesAliveController`), pluggable CPU lip-sync (`SpeechToFaceRegistry`), and Simplex posture/breathing + *Nichijou* idle routines + Rapport-scaled touch reactions (`PostureAndIdleDirector`).
- **3D VRM Stage (`vrm_3d`, Work in Progress):** Early preview (not yet finalized) of the lazy-loaded `@pixiv/three-vrm` + `@pixiv/three-vrm-animation` stage with stylized anime NPR shading on `MToonMaterial` (distance-compensated outlines, subtle face-attenuated paper grain, amber/cyan rim light, holographic micro-glitch), local `.vrm`/`.vrma` asset store with streaming GLB validation, 0.5 s crossfade animation mixer, Raycaster touch zones, Floating Companion hit-test (zero `gl.readPixels()`), and idle FPS throttling.
- **Pluggable CPU Speech-to-Face Drivers & Model Hub Weights:** Added `callable-lipsync` (vendored pure-JS Apache-2.0 runtime + on-demand SHA-256 verified `callable_lipsync_tiny` weights via Model Hub), `HeadAudio` (MIT AudioWorklet), and `wLipSync` (MIT AudioWorklet), with `Auto` cascade (`callable-lipsync` when installed → `HeadAudio` → `wLipSync` → `Formant`) in VRM/Live2D and `lipsync-2d` → `Formant` in 2D/2.5D.
- **Isolated Clean-Room Live2D Stage (`live2d`):** Clean-room WebGL2 Live2D engine running inside a network-blocked `<iframe sandbox="allow-scripts">` (no `allow-same-origin`, `connect-src 'none'`, zero `CubismWebFramework`) supporting Cubism Core 4/5/6 ABI (Core 6.0.1), SHA-256 verified local runtime import (`CubismSdkForWeb-5-r.5.zip` / `live2dcubismcore.min.js`), hardened `.zip` model manager, 30 Hz rate-invariant physics, motion-aware blending, independent layered blush, vowel sync, 8K texture downscaling, Floating Companion hit-testing, and a quick variant switcher pill (`Open` / `Classic` / `Buttoned`) on the workbench stage.
- **Unified Avatar Studio (`Setup → Display`) & ARKit-52 Guide:** Consolidated `sprite_25d`, `sprite_2d`, `live2d`, and `vrm_3d` into a single contextual Avatar Studio with a live active-stage/assets/driver status strip, renderer-neutral Speech-to-Face controls, discreet external-links-only Recommended Setup block, trilingual (`pt`/`en`/`ja`) copy, and [docs/AVATAR_STUDIO_GUIDE.md](docs/AVATAR_STUDIO_GUIDE.md) covering the clean VRM 1.0 ARKit-52 (`hinzka`) recipe.

### Changed
- **Release & Roadmap Metadata Alignment:** Aligned `package.json`, `package-lock.json`, `server/pyproject.toml`, `APP_VERSION`, and `electron/preload.ts` to `0.8.0` and updated `docs/ROADMAP.md` milestones.
- **Documentation & Community Attribution:** Updated `README.md` screenshots for `v0.8.0` and refreshed community model attribution links (including `kurisu-04`) across `README.md` and `docs/AVATAR_STUDIO_GUIDE.md`.

### Fixed
- **Boot State & Client-Local Per-Turn Clock:** Added a `starting` sidecar boot state in Electron/UI and per-turn client-local timezone clock support (`tzdata>=2024.1`, covered by `test_temporal_clock.py`).
- **Floating Companion Cold-Start Sync:** Synced initial Companion state via a pull/request-state handshake on cold start.
- **Companion Live2D Lip-Sync:** Driven Companion lip-sync from `externalMouthState` and a hidden-window timer so mouth motion stays active reliably.
- **Pomodoro Duplicate Announcements:** Moved transition announcements out of `setState` updaters in `usePomodoro` to prevent duplicate messages.
- **Laptop Viewport Layout:** Prevented `CallHeader` overflow and tightened `CompanionPanel` spacing on smaller viewports.

### Security
- **100% OSI & Supply-Chain Hygiene:** Zero `live2dcubismcore.min.js`, zero `CubismWebFramework`, zero *Steins;Gate* assets, and zero `callable-lipsync` weights bundled in the repository or `dist/`; vendored audited pure-JS `callable-lipsync` runtime (absent from `package.json`/`package-lock.json`); preserved Electron hardening (`sandbox`, `contextIsolation`, `webSecurity`, `will-attach-webview` block).

## [0.7.3] - 2026-12-20

### Added
- **Trilingual Persona Architecture (`systemPrompts` PT/EN/JA):** Refactored base prompts for `amadeus_kurisu`, `makise_kurisu`, and `amadeus_real` into compact XML blocks (450–650 token core budget) with native Portuguese, English, and Japanese variants, preserving KV-cacheable static prefix ordering and compact dynamic telemetry (`[CALL TELEMETRY]` with Rapport tiers 1–3, three hiatus `Δt` regimes, and screen/sensor evidence).
- **Selective Cooldown-Gated Lorebook & 24 Contrastive Voice Exemplars:** Added session-scoped turn cooldowns (24h window via `messages.recalled_memories`) and `minRapportTier` gating to persona lorebooks, alongside 24 curated contrastive voice exemplars per canonical persona.
- **Deterministic Persona Hard-Fail Gates & Multi-Turn Live Eval Runner:** Added 5 deterministic post-strip hard-fail checks (`visual_artifact_in_speech`, `written_verbosity`, `assistant_leak`, `anachronism_or_lore_spam`, `parasocial_drift`), prompt token-budget assertions, and a 6-scenario / 14-turn `--live-multiturn` runner in `server/scripts/run_evals.py`.

### Changed
- **Character Card V3 (`extensions.openamadeus`) Lossless Round-Trip:** Preserved sanitized trilingual `systemPrompts`, localized `descriptions`, and lorebook `cooldownTurns` / `minRapportTier` metadata across `.png` and `.charx` export/import round-trips, and added `systemPrompts` typing to frontend `PersonaProfile`.
- **Backend & Release Metadata Alignment:** Aligned `APP_VERSION`, `server/pyproject.toml`, `electron/preload.ts`, and `package.json` to `0.7.3` and updated `docs/ROADMAP.md` milestones.

### Fixed
- **Multilingual Exemplar Retrieval Isolation (`sqlite-vec`):** Exhausted same-language relaxed matches before cross-language backfill in `search_exemplars()`, eliminating English 0-hit under-retrieval and preventing Portuguese exemplars from leaking into English turns when `canonicalVoice=True` (`require_ja=True`).
- **Idempotent Exemplar Re-Seed Guard:** Hardened `seed_exemplars()` fast-path verification to check `dataset_hash` across all rows for `(persona_id, source_tag)` and verify `exemplars_vec` count parity so partial/legacy databases heal cleanly on startup.
- **XML `<output_tags>` Remember Placeholder Filtering:** Expanded `parse_tags()` placeholder rejection in `emotion_service.py` to block echoed short PT/EN/JA template tokens (`Title|One-sentence fact|Tone`, `Título|Fato em 1 frase|Tom`, `題名|一文の事実|感情`) from polluting learned memories.

## [0.7.2] - 2026-12-20

### Added
- **Living 2.5D WebGL2 Sprite Renderer (`AvatarStage`):** Added a 60 FPS WebGL2 shader (`sprite_25d`, default with automatic `sprite_2d` fallback on `webglcontextlost` or missing WebGL2) featuring 2.5D depth parallax (real `.depth.png` relief or procedural portrait dome when no depth map is present), speech-reactive breathing, organic hair sway, crossfading, `document.hidden` pause, and full preservation of the 128×128 O(1) click-through alpha mask in the Floating Companion (0 GB neural VRAM, zero `gl.readPixels()`).
- **CPU `.depth.png` Cache Generator (`POST /api/sprites/depth/generate`, `GET /api/assets/sprites/{pack_id}/depth/{filename}`):** Generates grayscale depth maps strictly on CPU (`onnxruntime` `CPUExecutionProvider` + Pillow + numpy, zero PyTorch) with alpha-to-zero masking, atomic caching under `DATA_DIR/sprites/<pack_id>/depth/`, SSE progress tracking, and optional post-MPK import generation when installed.
- **`lipsync-2d` ONNX Web Worker Driver:** Reuses the bundled `onnxruntime-web` WASM runtime (`/vad/`, zero new npm dependencies) for streaming 80-bin Log-Mel causal lip-sync (`h_in`/`conv_cache_in`) with Schmitt-trigger hysteresis and automatic fallback to Web Audio FFT F1/F2 formants when the model is not downloaded.
- **Model Hub SHA-256 Verification & Avatar Tier:** Added fail-closed SHA-256 digest verification before atomic `os.replace` in `model_hub.py`, registered `lipsync_2d` and `depth_anything_v2_small` (`tier="avatar"`, `requires_gpu=False`, verified Hugging Face SHA-256), and exposed `GET /api/assets/models/lipsync-2d.onnx` for locally installed weights.
- **Silent Collapsible `<think>` Bubble:** Streams and renders internal reasoning blocks (`<think>`, `<thought>`, `<reasoning>`, etc.) in a collapsible UI bubble completely isolated from TTS audio synthesis and spoken dialogue.
- **Character Cards V2/V3 (`.png` / `.charx`):** Added secure parser, exporter, and Persona UI for importing/exporting Character Cards V2/V3 with strict archive/size/regex safety bounds.
- **Opt-in `amadeus-mcp` Server (`mcp>=2.3.0`):** Exposed an opt-in MCP server over single-file SQLite WAL (`get_context`, `remember_fact`, `set_mood`, `send_message`) with Settings UI opt-in controls, `mcp.json` snippet copy, and a live SSE event bridge to the desktop companion.

### Fixed
- **TTS Italicized Media Titles:** Replaced the broad `*...*` stripping regex with targeted roleplay stage-direction detection across `sentence_stream.py`, `voice_service.py`, `emotion_service.py`, `qwen_worker.py`, and `frontendParsers.ts` so italicized song, game, anime, and book titles (e.g. `*Hollow Knight*`, `*Steins;Gate*`, `*Hacking to the Gate*`) are spoken naturally while stage actions (`*sorri*`, `*sighs*`) remain stripped.
- **Memory Consolidation Speaker Attribution:** Enforced explicit `STRICT SPEAKER ATTRIBUTION` and `Operator:` vs. `Assistant (<persona>):` transcript labeling in `cognitive_worker.py` so the assistant's own replies, tastes, or lore are not saved as operator facts.
- **Settings Display Tab Polling Loop:** Stabilized callback refs and added request sequence guards in `ModelHubPanel.tsx`, `SpritesSection.tsx`, and `DisplayTab.tsx` to eliminate an infinite `/api/voice/hub/catalog` + `/api/sprites/status` refresh loop and prevent active SSE streams from being cancelled on parent re-render.
- **Character Card Export & MCP Bridge Polish:** Downloaded exported cards via Blob URL so Electron's `will-navigate` guard does not block export; kept the MCP SSE stream alive across mood updates; surfaced `mcp_external` memories; added clipboard fallback for `mcp.json` copy.

## [0.7.1] - 2026-12-20

### Added
- **Unified `sqlite-vec` Vector Storage:** Consolidated memory and dialogue exemplar embeddings into the existing bitemporal SQLite WAL/FTS5 database (`amadeus.db`) via `sqlite-vec==0.1.9` (`memories_vec`, `exemplars`, `exemplars_vec`, `schema_meta`), giving text, FTS5, bitemporal beliefs, and 384-dim vectors true single-file ACID transactions.
- **Standalone Persistent `ONNXMiniLM_L6_V2` Embedder:** Runs directly on CPU `onnxruntime` + `tokenizers` + `numpy` (zero ChromaDB, zero PyTorch), preserving the unpadded single-query fast path, SHA-256 verification of cached `model.onnx`/`tokenizer.json`, and automatic fallback downloads to `WEIGHTS_DIR/embeddings/all-MiniLM-L6-v2`.
- **Idempotent Legacy ChromaDB Migration:** Automatically migrates existing active memories and any orphan rows from legacy `memory_db/chroma.sqlite3` via read-only stdlib `sqlite3` on first boot (zero `chromadb` dependency), leaving `memory_db/` untouched on disk as a fallback.
- **Async `Kreuzberg` Document Ingestion (`POST /api/vision/extract-document`):** Replaced `pypdf` with pinned `kreuzberg==4.10.4` (MIT, CPU-only Rust core, zero PyTorch) supporting tabular and encrypted PDFs (`X-Document-Password` header), DOCX with Office Math/OMML to LaTeX, PPTX, XLSX, ODT, ODS, ODP, EPUB, and RTF while preserving 10 MB streaming caps, 12k char bounding, and secret redaction.
- **Expanded Attachment Intake:** Updated `ControlBar`, `PromptBar`, and frontend file intake to accept `.docx`, `.pptx`, `.xlsx`, `.odt`, `.ods`, `.odp`, `.epub`, and `.rtf` alongside `.pdf`, code, text, and images.
- **Supply-Chain & Release Hardening:** Added SHA-256 hash-pinned Python sidecar lockfile (`server/requirements-desktop.in` -> `server/requirements-desktop.txt`) enforced with `--require-hashes --no-deps` in `scripts/build-sidecar.mjs`, SHA-pinned GitHub Actions (`ci.yml`, `trivy.yml`, `release.yml`), Trivy `HIGH,CRITICAL` security gate + SARIF upload, hardened `.github/dependabot.yml`, and automated Windows NSIS draft releases with `SHA256SUMS.txt` and GitHub Build Provenance Attestation.

### Changed
- **Single-File `.zip` Backup & Live Restore:** `/api/setup/backup` now exports a single ACID `amadeus.db` snapshot (plus `storage_config.json` and `backup_meta.json`) with no `memory_db/` folder; `/api/setup/restore` reloads live without Windows ChromaDB file-lock restarts (`restart_required: false`) and transparently migrates pre-v0.7.1 backups.
- **Health, Status & UI Badges:** Updated `/api/health`, `/api/vision/status`, sidebar/header/inspector badges, and trilingual i18n strings (`pt`, `en`, `ja`) to report `sqlite-vec` and `Kreuzberg`, while keeping `chromaCount`, `pypdfAvailable`, and `/api/vision/extract-pdf` as backwards-compatible aliases.
- **Dependencies & Portable Sidecar:** Removed `chromadb`, `pypdf`, and the `tokenizers<1.0.0` cap from `server/requirements.txt` and `server/requirements-desktop.txt`. Hardened `scripts/build-sidecar.mjs` to wipe staged `Lib/site-packages` before `uv pip install` and assert that `sqlite-vec` (`vec0`) + `kreuzberg` load cleanly with zero `torch` or `chromadb` present. Upgraded optional Qwen GPU worker (`server/requirements-qwen-gpu.txt`) to PyTorch `2.10.0+cu128` and updated Electron (`45.8.1`) and React (`19.3.1`).
- **Desktop & Deserialization Security:** Added explicit `webSecurity`, `allowRunningInsecureContent`, `webviewTag`, `navigateOnDragDrop`, and `will-attach-webview` guards in `electron/main.ts`, and enabled `weights_only=True` in `server/app/services/rvc/lib/rmvpe.py`.

### Fixed
- **Sidecar Packaging Isolation:** Prevented leftover host packages in managed CPython `site-packages` from leaking into `build/sidecar-runtime/python` during desktop sidecar builds.
- **`tokenizers` v1.0 Compatibility:** Updated `_configure_tokenizer` in `server/app/db/embeddings.py` to support both `tokenizers < 1.0` and `tokenizers >= 1.0` (`Truncation`/`Padding`/`compile()`).
- **Cognitive Worker & Memory Inspector:** Inherited UI Connection Registry in Cognitive Worker, stripped thinking tags, exposed worker health, and refreshed persona memories when opening `MemoryInspectorModal`.

## [0.7.0] - 2026-12-19

### Added
- **Explicit Ordered Connection Registry:** Replaced the legacy "1 primary key + backup keys + separate local block" setup with a single priority-ordered list of provider connections, supporting enable/disable toggles, drag-and-drop / up-down priority reordering, and multiple connections per provider (multi-key rotation).
- **Declarative Provider Presets:** Built-in presets for **Google Gemini**, **Groq Cloud**, **OpenRouter**, **DeepSeek**, **Mistral AI**, **Ollama Local**, **LM Studio**, **llama.cpp Server**, and **Custom OpenAI-Compatible** — adding new OpenAI-compatible providers requires zero code changes.
- **Unified Backend Discovery & Catalog (`POST /api/llm/catalog`):** Consolidated live model discovery, capability inference (`vision`, `tools`, `reasoning`), and TTL caching (600s cloud / 30s local) in the backend as the single source of truth.
- **Local LLM Auto-Detection:** Probes Ollama (`/api/tags` & `/api/ps`), LM Studio (`/api/v0/models`), and llama.cpp in one click, filtering out non-chat models.
- **Automatic VRAM Guard (ADR-05):** Coordinates local LLMs/VLMs, fullscreen game mode, and local Qwen3-TTS across five profiles (`auto`, `balanced_8gb`, `gpu_abundant`, `cloud_cpu`, `manual`) with configurable offload toggles.
- **Per-Connection Health & Self-Healing States:** Separates transient failures (`429`, `5xx`, TTFT timeouts → temporary cooldown) from config/auth failures (`401`/`403`, invalid-key `400`, `404`, `no_models`) without poisoning healthy connections.
- **Manual Model ID Override & Safe Base URL Normalization:** Supports custom `model` IDs for gateways without `/v1/models` and safely normalizes OpenAI-compatible base URLs while preserving custom proxy paths.
- **Redesigned Cortex UI & Grouped Model Picker:** `Setup → Córtex` shows the ordered connection list, "+ Add Provider" preset picker, live route preview, Cascade vs. Strict conflict warning, inline status badges, and 1-click Test / Refresh Models; `PromptBar` groups models by connection. Full trilingual UI strings (`pt`, `en`, `ja`).

### Changed
- **Official 2-Codec SDK Adapter:** Standardized LLM execution on the official `openai` and `google-genai` SDKs (`max_retries=0` / `attempts=1`), preserving Gemini 3 `thought_signature`, v0.6.2 TTFT fail-fast budgets, and granular cooldowns.
- **OpenRouter Resilience:** Live `/api/v1/models` discovery preferring `:free` zero-cost models (paid models remain selectable when pinned) and `openrouter/free` as the default auto-routing fallback. Auth errors surface immediately without emergency fallback masking.
- **Connectivity Testing (`POST /api/llm/test`):** Validates against the pinned model or first live-discovered model instead of hardcoded IDs.
- **Key Prefix Handling:** Removed provider-identity inference from routing logic; prefix checks remain strictly as non-binding UI hints (including Gemini `AQ.*` keys and custom tokens).
- **Seamless Migration:** Auto-migrates legacy `localStorage` settings (`apiKey`, `backupApiKeys`, `localLlm*`, `llmMode`) and `.env` variables into ordered connections.

### Fixed
- **Graceful Capability Degradation:** Auto-retries without `tools` on unsupported-tool HTTP 400 responses, and ignores `reasoning` / `reasoning_content` stream deltas so hidden chain-of-thought never leaks into dialogue.
- **Gemini `AQ.*` Keys & Auth Failover Isolation:** Properly recognizes `AQ.*` keys in UI hints and immediately fails over on invalid-key/auth errors without retrying remaining models on the broken connection.

### Security
- Enforced SSRF validation on all non-loopback custom endpoint URLs (`AMADEUS_LLM_ALLOWED_HOSTS` allowlist for LAN hosts).
- Ensured API keys are never echoed in logs, `/api/health`, `/api/llm/status`, `/api/llm/catalog`, or error responses.

### Notes & Caveats
- **Small / very weak models warning:** Very small local models (e.g. 1B–4B) or heavily constrained free-tier models can degrade OpenAmadeus's experience — expect weaker persona consistency, missing or malformed emotion/pose/camera and `<ja>` TTS tags, unreliable MCP tool calls or JSON memory consolidation, occasional scratchpad/reasoning leakage, or slower/timed-out responses (especially on CPU). For best results, keep a capable model at priority `#1` (e.g., Gemini Flash / Flash-Lite, Groq 70B+/120B, or 7B–14B+ local models with tool/vision support) and use smaller or free models as cascade backups.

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
