# `server/gpu_worker/` — Unified Optional GPU Worker

Isolated **FastAPI** microservice (`version="0.10.5"`) that keeps all optional PyTorch/CUDA and gRPC workloads strictly separated from the CPU-only desktop sidecar. Runs either locally (`DATA_DIR/venvs/gpu_worker`) or remotely on Google Colab via authenticated HTTPS tunnel.

## Isolation & Security Guarantees

- **Zero leakage:** `torch` and `grpcio` must never enter `server/requirements-desktop.txt` or `server/requirements-vision-optin.txt`.
- **Loopback default:** `DEFAULT_HOST = "127.0.0.1"` (`:8005`). Never default to `0.0.0.0`.
- **Mandatory Bearer auth:** Every HTTP and WebSocket route requires `Authorization: Bearer <AMADEUS_WORKER_TOKEN>` validated via `hmac.compare_digest` (`auth.py`). Never accept or log tokens in query strings.
- **Ephemeral client handoff:** Colab prints a `#token=...` fragment once; the frontend parses it client-side into `sessionStorage` (`src/utils/workerEndpoint.ts`) and forwards it to the sidecar over `POST /api/gpu-worker/config` / `X-Amadeus-Worker-Token`.

## Entry Points & Modules

- `main.py` — FastAPI app, lifespan warmup, `/health` per-module status (`warming_up` / `ready`), HTTP & WebSocket routing.
- `auth.py` — Constant-time Bearer token dependency for HTTP & WS endpoints.
- `colab_bootstrap.py` — Colab fast-boot orchestrator: `tar.zst` Drive venv cache (`py{M.m}-cuda{ver}-{hash12}`), `/content/hf_cache` local SSD sync (`HF_HUB_OFFLINE=1`), CUDA 12.8/13.0 reuse, DoH TCP `443` / `1.1.1.1` SNI tunnel probing, tunnel fallback chain, and `worker_proc` cleanup on failure.
- `modules/tts.py` — `Qwen3-TTS` (`faster-qwen3-tts`): keeps **Makise Kurisu `1.7B` SFT** (`lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added`) as default `CustomVoice` model on all GPUs; `0.6B-Base` / `1.7B-Base` remain opt-in for Voice Clone.
- `modules/face3d.py` — Minimal Apache-2.0 `LAM_Audio2Expression` module with pinned SHA-256 auto-fetch on Colab, ARKit-52 permutation, `24 kHz → 16 kHz` FIR resampler, `WS /v1/motion/ws` barge-in cancellation, and isolated `torch.cuda.Stream()`.
- `modules/rag_gpu.py` — Optional local `Qwen3-Embedding` / `Qwen3-Reranker` (called with hard `120 ms` fail-open timeout from `server/app/services/reranker_service.py`; remote URLs forbidden for RAG reranking).
- `modules/turn_gpu.py` — Optional local `DuplexTurn Small` (`16 GB+` GPU; `80 ms` fail-open fallback to CPU `DuplexTurn Nano`).
- `modules/byo_nim_grpc.py` — Optional BYO Audio2Face-3D NIM gRPC client (`requirements-byo-nim.txt`).
- `requirements-base.txt`, `requirements-cu124.txt`, `requirements-cu128.txt`, `requirements-byo-nim.txt` — Isolated worker dependency manifests.

## End-to-End Flows

### 1. Sidecar → Worker (`tts` & `face3d`)
```text
UI (Setup → VOICE)
  → pastes https://tunnel.example#token=<secret>
  → workerEndpoint.ts strips #token → sessionStorage only
  → POST /api/gpu-worker/config (stores URL + token in sidecar memory)
  → Sidecar sends Authorization: Bearer <token>:
      • POST /v1/tts/stream       → PCM16 (Kurisu 1.7B SFT)
      • WS   /v1/motion/ws        → ARKit-52 frames (isolated CUDA stream, barge-in cancel)
      • POST /v1/rag/rerank       → local-only (120 ms fail-open timeout)
      • POST /v1/turn/check       → local-only (80 ms fail-open to DuplexTurn Nano)
```

### 2. Colab 3-Cell Fast-Boot (`notebooks/Amadeus_GPU_Worker_Colab.ipynb`)
```text
Cell 1: Clone REPO_REF="main" → install/restore cached tar.zst venv from Drive
Cell 2: Sync HF weights to /content/hf_cache (+ optional pinned LAM face3d auto-fetch)
Cell 3: Start gpu_worker.main on 127.0.0.1:8005
        → Probe tunnels via DoH TCP 443 + 1.1.1.1 SNI (avoiding GCE negative DNS cache)
        → Chain: CF_TUNNEL_TOKEN → Cloudflare Quick → ZROK → NGROK → Pinggy SSH :443
        → On tunnel failure: terminate worker_proc cleanly
        → On success: print single https://...#token=<ephemeral_token> link
```

## Where to Edit When Adding a New GPU Module

1. Create `modules/<name>.py` with lazy weight loading and graceful CPU/missing-weight errors.
2. Register module initialization and a status entry (`warming_up` / `ready` / `disabled`) inside `main.py` `/health`.
3. Protect every new HTTP/WS route with `auth.py` Bearer verification.
4. Put extra Python deps in `requirements-base.txt` / `requirements-cu*.txt` (or a new opt-in `requirements-<name>.txt`), **never** in desktop lockfiles.
5. Add backend integration tests under `server/tests/` (mocking heavy weights so tests run on CPU CI).

## Manual Local Run & Tests

```powershell
# Manual isolated local worker (from server/)
cd server
uv venv .venv-gpu --python 3.12
uv pip install --python .venv-gpu -r gpu_worker/requirements-base.txt -r gpu_worker/requirements-cu128.txt
$env:AMADEUS_WORKER_TOKEN = "choose-a-strong-local-secret"
.\.venv-gpu\Scripts\python.exe -m gpu_worker.main

# Targeted CPU unit tests (from server/ with server/.venv active)
AMADEUS_EMBEDDING_MODEL=minilm python -m unittest tests.test_gpu_worker_auth tests.test_colab_bootstrap tests.test_face3d_ws_bridge tests.test_byo_nim_grpc
```
