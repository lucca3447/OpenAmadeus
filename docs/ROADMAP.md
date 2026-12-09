# 🧭 OpenAmadeus Companion: SemVer 0.y.z Granular Roadmap

This document aligns the evolution of the project strictly with the **[Semantic Versioning 2.0.0](https://semver.org/)** specification:
> *"Major version zero (0.y.z) is for initial development. Anything may change at any time. The public API should not be considered stable."*

There is no rush to `1.0.0`. Every backward-compatible feature set increments **MINOR (`0.y.0`)** or **PATCH (`0.y.z`)**, keeping the project in the agile `0.x` series.

---

### 🏛️ Core Architectural Principle: The 3-Tier Execution Guarantee
No feature in OpenAmadeus may force the user into expensive enterprise APIs or require top-tier enthusiast GPUs (>16GB). Every major capability adheres to the **3-Tier Execution Triad**:
1. **Tier 1 — Free Cloud / Remote (0 GB Local VRAM):** Google Colab GPU Tunnels (T4 16GB), Gemini 2.5 Flash Free Tier, Groq Cloud Free Tier, OpenRouter Free, and Edge-TTS — runs smoothly on lightweight laptops or machines with 4–6GB VRAM.
2. **Tier 2 — Mainstream Local GPU (8 GB – 12 GB VRAM):** Calibrated for real-world user hardware (**RTX 3060 12GB, RTX 4060 8GB, RTX 5060 8GB**) using optimized KV cache (`max_seq_len=1024`), 4-bit quantization, and intelligent VRAM lifecycle management.
3. **Tier 3 — Local Ultra-Lightweight (CPU / Low Power):** Kokoro 82M (~350MB), Silero VAD ONNX (~2MB), local active-window text extraction, and Offline Heuristic Simulator — enabling full companion operation while gaming or running heavy local workloads without GPU contention or internet dependency.

---

## 📍 SemVer Evolution Timeline (`0.y.z`)

### 🟢 `v0.1.0` (Released)
- Real-time streaming for Kurisu Qwen3-TTS with CUDA Graphs (~391 ms TTFA, 1.92x RTF).
- Server-side $C^0$ amplitude continuity ramp (120 samples / 5 ms).
- Client-side Web Audio DSP: 16-bit alignment buffer, 480 ms jitter buffer, 1.65x make-up gain (+4.3 dB), and dynamic compressor (-20 dB, 3.5:1).
- Resilient 4-stage voice cascade (Qwen3 &rarr; Kokoro 82M &rarr; Edge-TTS &rarr; Web Speech).
- Initial dynamic Few-Shot RAG in ChromaDB with hybrid SQLite WAL persistence.

---

### 🟢 `v0.2.0`: Acoustic Expressiveness, 174 Sprites & Hands-Free Voice Call (Completed)
- **Acoustic Ground Truth Mapping:** Empirical mapping of 21 canonical acoustic states (`EMOTION_ACOUSTIC_TARGETS`) and Talker/PredictorGraph calibration.
- **174-Slot Sprite Resolution:** Complete mapping of all 174 sprite slots across `default`, `crossed_arms`, and `backview` poses at `closeup`, `medium`, and `full` camera framings with autonomous eye-blink alignment.
- **Hands-Free & Push-to-Talk Call Modes:** High-speed STT via Groq Whisper Turbo, barge-in voice interruption, and subtitle hallucination filtering.

---

### 🟢 `v0.2.1`: Conversational Naturalness, Organic Pose/Camera Unlocking & Trilingual Foundation (Completed)
- **Body Grammar & Persona 2.0:** Canonical cognitive habits (zero chatbot mirroring, scientific rationalization of shyness, tech fluency).
- **Circadian Call Telemetry & Episodic Bridge:** Real-time injection of local time, period of day, turn counter, hiatus duration ($\Delta t$), rapport stage, and previous call memory.
- **130 Canonical Exemplars:** Rebuilt Few-Shot RAG dataset in SQLite and ChromaDB covering all 21 emotion clusters.
- **2-Beat Sprite Transitions & Trilingual Base:** Frontend expression transitions and language-aware phonetic cleaning across PT, EN, and JA.

---

### 🟢 `v0.2.2`: Sentence-Level LLM &rarr; TTS Streaming, Mid-Speech Pose Shifts & 8GB GPU Optimization (Completed)
*Focus: Real-time responsiveness, dynamic body language during speech, and rock-solid worker execution.*
1. ✅ **LLM &rarr; TTS Sentence-Level SSE Streaming (`POST /api/chat/stream`)**:
   - `SentenceStreamBuffer` boundary parser emitting `visual`, `sentence`, and `done` events upon first complete clause.
   - Tag-first conditioning (`<!--emotion:X,pose:Y,camera:Z-->`) placed at token 0 so Kurisu shifts posture before speech synthesis starts.
   - Frontend `SentenceSpeaker` prefetch audio queue (`fetchQueue`) maintaining sample-accurate $C^0$ Web Audio continuity without GPU worker preemption collisions.
   - HUD `ttfa_ms` telemetry and instant barge-in aborting both in-flight LLM stream and GPU synthesis (`POST /abort`).
2. ✅ **Dynamic Mid-Speech Pose, Expression & Camera Shifts**:
   - Support for mid-speech inline tags between sentences + organic rhetorical shift inference (`infer_sentence_shift`).
   - Sprite pose/expression/camera transitions synchronized exactly at sentence audio onset (`reveal()`).
   - Rebalanced 130 canonical exemplars and prompt directives to eliminate `crossed_arms` bias in favor of natural transitions between `default`, `crossed_arms`, `thinking`, `angry`, and `backview`.
3. ✅ **Pre-LLM Listening Micro-Reactions (Listening Gaze)**:
   - Instant visual response (questions &rarr; `thinking`, teasing &rarr; `blushing`/`annoyed`, greetings &rarr; `smile`) in the ~200-400ms prior to first LLM token arrival.
4. ✅ **PT-BR Prosody Stabilization & 8GB+ GPU Local Worker Optimization**:
   - Talker sampling calibrated (`temperature=0.75`, `top_p=0.85`) to eliminate tail-token accent drift in Portuguese.
   - Continuous producer streaming via `asyncio.Queue` on dedicated `_gpu_executor` thread (matching Google Colab architecture).
   - KV Cache trimmed (`max_seq_len=1024`) with post-warmup `torch.cuda.empty_cache()` for smooth execution on 8GB VRAM GPUs (RTX 3060/4060/5060).
   - Strict isolation in `resolve_target_url` preventing stale remote Colab URLs from overriding local mode.

---

### 🟢 `v0.3.0`: Acoustic, VAD, Multilingual & Cognitive Depth (Completed)
*Focus: Noise-immune speech detection, authentic Steins;Gate lore grounding, trilingual localization, F1/F2 formant lip-sync, and native PT-BR voice fine-tuning.*
1. ✅ **Silero VAD Web (`@ricky0123/vad-web`)**:
   - Client-side ONNX neural Voice Activity Detection (hosted locally in `public/`) replacing raw RMS volume thresholding.
   - Eliminates false barge-in triggers from keyboard typing, mouse clicks, and breathing, avoiding unnecessary Groq Whisper API calls.
2. ✅ **End-of-Call Session Summarization & Canonical Lorebook**:
   - Automatic single-pass episodic summary generated in `memory_store.py` upon call hangup / session close (zero per-turn LLM overhead during conversation).
   - Lightweight, deterministic keyword/regex JSON *Lorebook* (~25 lines in `orchestrator.py`) injecting exact canonical lore when key terms are mentioned (*IBN 5100*, *SERN*, *Leskinen*, *Kerr Black Hole*, *Operation Skuld*).
3. ✅ **Multilingual, Formant Lip-Sync & Cloud-Trained Acoustic Upgrades**:
   - Cultural persona adaptation and 100% complete UI localization across `PT-BR`, `EN`, and `JA` via zero-dependency typed dictionary (`src/i18n.ts`).
   - Canonical Japanese dubbing mode (`canonicalJpVoice`) emitting Japanese speech via single-pass inline `<!--ja:...-->` tags while displaying subtitles in the user's chosen language.
   - Native PT-BR Qwen3-TTS hybrid restoration + bilingual replay LoRA training notebook (`notebooks/Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb`) eliminating foreign accent drift.
   - Real-time phonetic vowel/formant lip-sync (`F1/F2` spectral analysis: `600–950 Hz` open &rarr; `02`, `250–550 Hz` close/mid &rarr; `01`, silence &rarr; `00`) driving the 3 canonical mouth frames of the 174 VN sprites.

---

### 🟢 `v0.3.1`: Streaming Sync, Local Hardening, Docker/Env Readiness & CI (Completed)
*Focus: End-to-end streaming polish, local security hardening, Docker/environment reliability, and clean structural foundations for `v0.4.0` multimodal vision and `v0.5.0` Tauri v2 desktop.*
1. ✅ **Streaming Subtitle, Lip-Sync & Canonical JP Alignment**:
   - Preserved progressive typing across multi-sentence responses (`SubtitleBox.tsx`), cleared `isProcessing` on first audible sentence, guarded full history persistence on mid-speech cancel, and silenced synthetic mouth flap during inter-sentence pauses (`AmadeusSpriteView.tsx`).
   - Grouped multi-sentence translations under each `<!--ja:...-->` delimiter (`sentence_stream.py`), blocked mid-turn PT audio fallback after JA speech begins, and added `[HH:MM:SS.mmm]` stream/TTS telemetry logs.
2. ✅ **Local Hardening, 3-Tier Stability & Worker Lifecycle**:
   - Locked default CORS/bind to local origins (`localhost:5173`, `127.0.0.1:5173`, and Tauri v2 `tauri.localhost`), added SSRF worker URL guards (`qwen_manager.py`), and added path traversal validation on persona and RVC checkpoint loaders.
   - Offloaded blocking Kokoro and RVC inference off the asyncio event loop, added cross-platform RVC Python discovery, skipped PT-only Kokoro on EN/JA fallback, implemented clean worker shutdown in `lifespan.py`, and replaced full-table `/api/health` scans with `SELECT COUNT(*)`.
3. ✅ **Docker, `.env` Wiring & Automated CI**:
   - Fixed frontend `Dockerfile` `postinstall` build (`COPY scripts ./scripts`), enabled `server/.env` loading (`load_dotenv`) with env API key fallback and unified LLM message builders (`orchestrator.py`), removed expiring hardcoded Colab URLs, isolated GPU manual scripts into `server/scripts/`, and added GitHub Actions CI (`.github/workflows/ci.yml`).

---

### 🟢 `v0.3.2`: Runtime Latency Telemetry, E2E Benchmarks & Cold-Start Optimization (Completed)
*Focus: Full per-stage latency observability, automated offline/live benchmarking, and empirical elimination of first-turn cold-start bottlenecks.*
1. ✅ **Backend & Frontend Runtime Telemetry (`GET /api/metrics`, `X-TTS-*`, Setup → `SYSTEM`)**:
   - Added zero-dependency rolling metrics collector (`server/app/services/metrics.py`, `deque(maxlen=50)`) exposing `p50`/`p95`, cold vs. warm averages, and error/fallback/abort counters via `GET /api/metrics` and `POST /api/metrics/reset`.
   - Instrumented `/api/chat`, `/api/chat/stream`, and `/api/tts` with per-stage breakdowns (`rag_ms`, `model_discovery_ms`, `llm_fallback_attempts`, `llm_ttft_ms`, `llm_first_sentence_ms`, `handshake_ms`, `ttfb_ms`, `realtime_speed_x`), exposed via `ChatResponse.metrics` and CORS-exposed `X-TTS-*` headers.
   - Upgraded `CallHeader.tsx` TTFA badge (color-coded + clickable) and added a localized PT/EN/JA **Live Latency Telemetry & Diagnostics** panel in `SettingsModal.tsx` (`SYSTEM` tab) displaying per-turn waterfalls, STT Whisper latency, PCM audio underrun counts, and 1-click subsystem probes.
   - Migrated `SettingsModal.tsx` to native `<dialog>` (`showModal()`, `closedby="any"` + light-dismiss fallback, `overscroll-behavior: contain`) with auto-diagnostics on `SYSTEM` open and an actionable `v0.3.2` Active Runtime Stack ledger.
2. ✅ **Unified CLI Benchmark Suite & Script Upgrades**:
   - Created `server/scripts/benchmark_amadeus.py` supporting `--offline` (health, RAG hit rate & latency, offline chat/SSE, `SentenceStream`, `/api/metrics`) and `--live` (cold vs. warm LLM, trilingual/canonical JP, Colab/local Qwen3 streaming/WAV + DSP acoustic anomaly checks, and barge-in abort recovery) with automatic JSON + Markdown report export to `server/data/benchmarks/`.
   - Updated `compare_local_remote.py` and `qwen_probe.py` to print `TTFB`, total latency, and real-time speed (`x`) in summary tables, and added unit coverage in `server/tests/test_metrics.py`.
3. ✅ **Empirical Cold-Start & Per-Turn Latency Optimization**:
   - Added background ONNX embedding warm-up on server startup (`lifespan.py`) and LRU single-embedding reuse (`_embed_query` + `query_embeddings` in `memory_store.py`), eliminating the ~25–28s first-turn ONNX cold stall and reducing per-turn embeddings from 4x to 1x (~3.8x–7.9x faster offline/RAG turns).
   - Added 10-minute TTL caching for Groq/Gemini `/models` discovery (`groq.py`, `gemini.py`) plus a loop-aware keep-alive `httpx.AsyncClient` in `orchestrator.py`, dropping warm `model_discovery_ms` from ~430 ms to 0 ms.

---

### 🟢 `v0.3.3`: Persistent ONNX Session, KV Prefix Cache, Non-Blocking RAG & Honest Benchmarks (Completed)
*Focus: Eliminating per-query ONNX reloads and fixed-256 CPU padding, keeping the FastAPI event loop non-blocking, optimizing KV prefix caching, and separating uncached vs. cached RAG latency.*
1. ✅ **Persistent `ONNXMiniLM_L6_V2` & Dynamic Single-Query Padding (`memory_store.py`)**:
   - Added `_PersistentDefaultEF(DefaultEmbeddingFunction)` keeping one `ONNXMiniLM_L6_V2` session resident in RAM (fixing ChromaDB `1.5.9`'s per-call reload) and disabling fixed 256-token padding on single queries (`enable_truncation(max_length=256)` preserved), cutting uncached `rag_cold_query_ms` `p50` from `389.6 ms` to **`9.7 ms`** (**`40×` faster**) with `max_abs_diff < 1e-5`.
   - Removed private `_embedding_function` access and redundant `collection.get()` pre-queries in `_query_memory_group()`, restricted `_embed_lock` to LRU cache lookups/writes only, reused `query_embeddings` + `embeddings` in `add_memory()`, and added reentrant thread-scoped SQLite `connection_scope()` with explicit WAL transactions.
2. ✅ **KV Prefix Cache Prompt Ordering & Non-Blocking Turn I/O (`orchestrator.py`)**:
   - Reordered `_build_system_prompt()` to place static persona/language/canonical-voice blocks at the top and per-turn memories, exemplars, rolling summary, and circadian telemetry at the bottom.
   - Offloaded `_prepare_turn_context()` and `_persist_turn_result()` (including offline simulator + barge-in persistence) via `asyncio.to_thread()` inside `connection_scope()`.
3. ✅ **Lifespan-Aware Honest Benchmarking & Test Coverage (`benchmark_amadeus.py`, `tests/`)**:
   - Updated `run_offline_suite()` to run inside `with TestClient(app) as client:` and report explicit `rag_cold_query_ms` (`9.7 ms` `p50`) vs. `rag_cached_ms` (`5.1 ms` `p50`) plus uncached `chat_offline` runs (`34.6–35.4 ms` `p50`).
   - Added unit coverage for connection reuse/rollback, `collection.get()` removal, single-embedding `add_memory`, concurrent `_embed_query`, KV prefix ordering, and `_PersistentDefaultEF` batch/truncation safety (`88/88` tests in `21.06 s`).

---

### 🟢 `v0.4.0`: Amadeus Cognitive Core, MCP Agentic Tooling & Automated Evals (Completed — `feat/v040-cognitive-core`)
*Focus: Asynchronous sleep-time memory consolidation, safe agentic MCP tool execution with Human-in-the-Loop approvals, quantitative evaluation gates, and bitemporal + emotional continuity.*
1. ✅ **Cognitive Core Infra, RAM Core Memory & Sleep-Time Compute (Slice 1 — Completed)**:
   - Implemented `complete_background()` structured-output runner (`background.py`) with Gemini schema sanitization, `/models` 404 fallback discovery, and Gemini ↔ Groq failover.
   - Added RAM-resident 4-block `CoreMemory` (`0 ms` KV-prefix injection + `/api/core-memory` CRUD) and coalescing `CognitiveWorker` (`hangup` + `idle`) with per-session exponential backoff, global circuit breaker (`cognitive.circuit_open`), and `CURRENT DATE` grounding.
   - Exposed non-secret `.env` provider auto-detection in `/api/health` + UI, added `.env` cross-provider failover (`Groq → OpenRouter → Gemini`), and handled Gemini 3 compatibility (penalty omission + `thoughtSignature` preservation).
2. ✅ **Zero-Dependency MCP Client, Bounded Tool Loop & Atomic HITL Approvals (Slice 2 — Completed)**:
   - Built stdlib JSON-RPC 2.0 `stdio` (`Popen` compatible with Windows `--reload`) and SSRF-guarded Streamable HTTP transports (`mcp_client.py`) plus opt-in reference server `mcp_lab_notes_server.py` (`0 ms` overhead when unconfigured).
   - Enforced a fail-closed policy gate (ignoring external `readOnlyHint`, `jsonschema` validation, hard timeouts, and `UNTRUSTED EXTERNAL DATA` wrapping) alongside a bounded `max_steps=3` tool loop in `/api/chat` and `/api/chat/stream`.
   - Added atomic single-use SQLite HITL approvals (`200`/`409`/`410`/`404`) via `/api/tools` and `/api/tools/approvals/*` plus `tools` telemetry in `GET /api/metrics`.
3. ✅ **Automated Evals, Optional LLM-as-a-Judge & Baseline Regression Diff (Slice 3 — Completed)**:
   - Added versioned `server/evals/golden_dataset.json`, CLI `server/scripts/run_evals.py` (`--offline`, `--live`, `--judge`, `--compare`), and CI-integrated `server/tests/test_evals.py` (`114/114` backend tests passing).
   - Established deterministic 5-suite offline gates (RAG baseline `R@1=0.83`, `R@K=0.92`, `MRR=0.88`, `FP_Rej=1.00`, Lorebook `6/6`, Hygiene `8/8`, MCP Safety `7/7`, Cognitive `5/5`) plus live structured `EvalJudgeVerdict` scoring via `complete_background()` (`6/6` turns, `4.79/5.0` avg).
4. ✅ **Bitemporal SQLite Memory, FTS5 Hybrid RRF & Beliefs (Slice 4 — Completed)**:
   - Added local bitemporal history (`valid_from`/`valid_to`, non-destructive superseding), SQLite FTS5 + ChromaDB Reciprocal Rank Fusion, ACT-R/Ebbinghaus confidence-weighted Beliefs, and a pluggable Graphiti/external-graph adapter interface.
5. ✅ **Continuous PAD + Rapport Engine & Cognitive/HITL React UI (Slice 5 — Completed)**:
   - Added 3D continuous emotional state (**PAD + Rapport** mapped across the 22 expressions, plus an opt-in hide toggle), Core Memory & Beliefs inspector tabs in `MemoryInspectorModal.tsx`, interactive single-use HITL approval cards in chat with natural spoken confirmations, and Cognitive/MCP/PAD telemetry in `Setup → SYSTEM`.
6. ✅ **Semantic End-of-Turn & Local Micro-Fillers (Slice 6 — Completed)**:
   - Added pure-NumPy Whisper log-mel + CPU ONNX `SmartTurnDetector` (`pipecat-ai/smart-turn-v3`, `POST /api/voice/turn-check`) wired into Hands-Free VAD via gapless `16 kHz` PCM16 WAV capture with Silero `MicVAD` pre-roll (holding incomplete pauses up to 2s with a Setup toggle) alongside opt-in disk-cached micro-fillers strictly keyed by active voice timbre (default OFF).
7. ✅ **Safe First-Party Web & Media MCP (`web_media` — Completed)**:
   - Added pure-stdlib `mcp_web_media_server.py` (`search_wikipedia`, `search_youtube`, `search_music`, `open_media_url`) governed by a centralized HTTPS domain allowlist (`media_policy.py`), hybrid HITL/auto-open policy (`allowAutoOpenMedia` toggle in `Setup → SYSTEM`, default OFF, isolated to `web_media__open_media_url`), optional `allowed_http_hosts` hardening for external HTTP MCP servers, Unicode/accented `lab_notes` filenames with clean HITL preview cards, clickable HTTPS Markdown links in chat, TTS raw URL stripping, and canonical JP voice preservation during HITL prompts (`142/142` backend tests passing).

---

### 🟢 `v0.5.0`: 3-Tier Multimodal Vision (Screen + Camera + Files), Privacy-First Co-Pilot & Token Budgets (Completed — `feat/v050-multimodal-vision`)
*Focus: Giving Kurisu genuine visual perception of the operator's screen, webcam, code, and PDFs with zero heavy Python setup friction, explicit Cloud consent, and strict free-tier token discipline.*
1. ✅ **3-Tier Vision Engines & `/api/vision/*` Backend (Slice 1 — Completed)**:
   - **Tier 1 (Zero-Setup Cloud — Default):** Auto-promotes visual turns only (`Gemini Flash`, `Groq Llama 4 Scout`, `OpenRouter Gemma 4 Free`) without overwriting the user's preferred text chat model, plus optional Dedicated Cloud Vision Key.
   - **Tier 2 (Local GPU — 100% Private):** SSRF-guarded OpenAI-compatible client (`local_vlm.py`) connecting directly to **Ollama (`http://127.0.0.1:11434/v1`) / LM Studio** (`qwen2.5vl:7b`, `gemma3:4b`) with 1-click model discovery (`/api/vision/local/models`) and 1×1 PNG live probe (`/api/vision/local/test`) — zero extra CUDA/PyTorch bloat in `requirements.txt`.
   - **Tier 3 (Ultra-Light CPU):** Pure-Python `pypdf` extraction (`/api/vision/extract-pdf`) with graceful fallback + opt-in Windows `ctypes` foreground window title sensor (`/api/vision/active-window`).
   - Strict token & privacy guardrails: max 4 images (2 MB each), total 12k-char attachment budget (24k on Gemini/Local), automatic secret redaction (`privacy.py`), zero base64/file persistence in SQLite/ChromaDB, and 0 extra prompt tokens on text-only turns.
2. ✅ **Electron-Ready `FrameSource`, Capture Pipeline & Pure Checks (Slice 2 — Completed)**:
   - Portable `FrameSource` interface (`src/services/vision/types.ts` + `webFrameSource.ts`) isolating `getDisplayMedia`/`getUserMedia` so the `v0.6.0` Electron desktop shell swaps in native `desktopCapturer` capture without rewriting backend/UI.
   - Quality/token presets (`Eco` ~260 tok / `Balanced` ~520 tok / `HD Code`), `32×18` luma `frameDiff.ts`, trilingual `voiceTrigger.ts`, client `secretRedactor.ts`, `fileIntake.ts`, and `useVision.ts` (guaranteeing webcam LED shutdown on call end/unmount).
3. ✅ **Privacy-First Cloud Consent, HUD Controls, PiP & Lightbox (Slice 3 — Completed)**:
   - First-time per-provider `CloudVisionConsentModal` (`<dialog>`) with 1-click switch to Local Ollama, collapsible `VisionPipOverlay` (with 1-click 0-token Pause), Screen/Camera/Attach controls in both Workbench & Call Mode, `Alt+S` snapshot, `Ctrl+V` paste, Drag & Drop, and `AttachmentTray` + `AttachmentPreviewModal`.
4. ✅ **`Setup → VISION` Tab, Vision Telemetry & Trilingual i18n (Slice 4 — Completed)**:
   - Complete `VisionTab.tsx` (3-Tier engine cards, 1-click Ollama detect/test, Video-Call vs Economy mode, privacy & consent revocation, Co-Pilot controls), Vision & Privacy telemetry in `SystemTab.tsx`, and 100% `pt`/`en`/`ja` i18n parity.
5. ✅ **Proactive Co-Pilot (`useVisionCoPilot`) & `vision_safety` Eval Gate (Slice 5 — Completed)**:
   - Opt-in (`off` / `silent` / `voice`, default `off`) proactive observer with `32×18` Canvas Diff (unchanged screen = 0 requests), rolling hourly cap (`20/h` default), automatic privacy pause on sensitive windows (`1Password`, `Bitwarden`, `Incognito`, `.env`, banks), lean `768px` eco probes (`max_tokens=256`, 4-turn history, `[NO_COMMENT]` silence), and deterministic `vision_safety` gate in `run_evals.py`.

---

### 🟢 `v0.6.0`: Turnkey End-User Experience, Voice & STT Hub, VN Sprite Studio, 3 Personas & Electron Desktop (Completed — `feat/v060-turnkey-desktop` → `main`)
*Focus: Making OpenAmadeus effortless for end users with zero terminal friction, legal 1-click VN sprite extraction, hardware-aware voice/STT provisioning, multi-persona isolation, and a native Windows Electron desktop shell.*
1. ✅ **Foundation, Hardware Probe, Portable Paths & First-Boot Voice Fixes**:
   - Portable `AMADEUS_DATA_DIR`, dynamic `AMADEUS_WEIGHTS_DIR` (relocate heavy weights to any drive via UI), `GET /api/setup/status`, `PUT /api/setup/storage`, and atomic SQLite/ChromaDB `.zip` backup/restore (`/api/setup/backup`, `/api/setup/restore`).
   - Fixed first-boot 10s voice stalls (safe Edge-TTS defaults, `RVCManager.list_available_models() -> []`, conditional `HF_HUB_OFFLINE`, `<1 ms` capability pre-checks, mutual VRAM unload, and expired Colab tunnel circuit-breaker).
2. ✅ **Pure-Python VN Sprite Studio (`chara.mpk` + `.lay` + Custom Packs + Hologram v2)**:
   - Streaming MAGES. MPK v2 reader (`seek()`, zero full-file RAM load) + read-only Steam locator (`STEINS;GATE 0/USRDIR/chara.mpk`) + 3-layer `.lay` compositor (`0x1` body + `0x2000000x` face + `0x40000xxx` mouth) with Pillow `FASTOCTREE` optimization (**174/174 sprites in ~9 s, ~19.6 MB**).
   - Drag & Drop `.mpk`/`.zip`/folder import, Custom Avatar Packs (`manifest.json` + downloadable `.zip` template), backend-served hot-reload (`?v=<rev>`), and audio-reactive Amadeus Holographic Core v2.
3. ✅ **1-Click Voice & STT Model Hub (`kokoro-onnx` Trilingual + `faster-whisper` CPU + `.venv-gpu`)**:
   - Upgraded Kokoro to `kokoro-onnx` + `espeakng-loader` (CPU offline in `PT`, `EN`, and `JA`) and added offline CPU `faster-whisper` (`POST /api/voice/transcribe`, with Windows temp audio handle close fix) unlocking microphone input in Desktop builds without requiring a Groq key.
   - Immutable anti-SSRF catalog (`kokoro_onnx`, `whisper_local`, `smart_turn`, `kurisu_rvc`, `kurisu_qwen3`), atomic `.part` download/resume/cancel with SSE progress, unified `.venv-gpu` via `uv`, and manual + idle VRAM unload.
4. ✅ **3 Canon-Scoped Personas, Stratified VN Exemplars & Deep Reasoning Toggle**:
   - Isolated memory, session caches, Core Memory diary blocks, and PAD affect across **`amadeus_kurisu`** (SG0 AI), **`makise_kurisu`** (*Steins;Gate* LabMem 004), and **`amadeus_real`** (real-world open-source AI companion), plus `server/scripts/mine_vn_exemplars.py` for optional local `sc3tools` exemplar mining and a `Deep Reasoning` (`enableReasoning`) toggle in `Setup → CÓRTEX`.
5. ✅ **First-Run Onboarding Wizard, System Doctor & Electron Windows Desktop Shell**:
   - 4-step Onboarding Wizard (`pt`/`en`/`ja` parity), System Doctor, and `scripts/Start-Amadeus.bat` portable launcher.
   - Migrated desktop shell from Tauri v2 to **Electron** (`electron/` + `electron-builder.yml` NSIS installer) with managed Python sidecar (`uv.exe` bootstrap, `AMADEUS_PARENT_PID` watchdog + `taskkill /T /F`, guaranteed GPU VRAM unload on app quit), loopback static UI server, System Tray, dark-themed Always-on-Top Floating Mascot (`Ctrl+Shift+M` toggle + `40 ms` click-through watchdog), native `desktopCapturer`, and Global Push-to-Talk (`Ctrl+Shift+Space`).

*Deferred to `v0.6.1`:* Tsundere Study/Focus Pomodoro Mode and automatic periodic idle VRAM unload timer.

---

### 🏁 `v1.0.0`: Production Release & Ecosystem Polish
*Focus: Out-of-the-box cross-platform polish, signed installers, and public API stability.*
1. **Public API Contract Freeze**: Stable, versioned REST/SSE endpoints.
2. **Signed Standalone Installers & Cross-Platform Bundles**:
   - Building on `v0.6.0`'s Windows Electron NSIS installer (`npm run electron:dist`) and Hardware-Aware 1-Click Voice/STT Model Hub with signed binaries and macOS/Linux desktop packaging.
3. **Optional Docker Setup (CPU / Cloud Mode)**: Maintained as a secondary convenience option; native execution remains the primary recommended path for local GPU workloads.
