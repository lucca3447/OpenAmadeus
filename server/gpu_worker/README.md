# `server/gpu_worker/` — Unified Optional GPU Worker

Isolated FastAPI microservice that consolidates optional PyTorch/CUDA workloads away from the CPU-only desktop sidecar. Runs either locally (`DATA_DIR/venvs/gpu_worker`) or remotely on Google Colab via HTTPS tunnel.

## Entry Points & Modules

- `main.py` — FastAPI app (`version="0.10.5"`), lifespan warmup, `/health` module telemetry (`warming_up` / `ready`), HTTP & WebSocket endpoints, default bind `127.0.0.1:8005`.
- `auth.py` — Mandatory `Authorization: Bearer <AMADEUS_WORKER_TOKEN>` validation using `hmac.compare_digest` across HTTP and WebSocket routes.
- `colab_bootstrap.py` — Fast-boot setup for Colab: `tar.zst` Drive venv cache (`py{M.m}-cuda{ver}-{hash12}`), `/content/hf_cache` SSD sync, DoH TCP `443` / `1.1.1.1` SNI tunnel probe, fallback chain (Cloudflare → Zrok → Ngrok → Pinggy port `443`), and `worker_proc` cleanup on failure.
- `modules/tts.py` — Qwen3-TTS (`faster-qwen3-tts`): keeps **Kurisu `1.7B` SFT** as default `CustomVoice` model on all GPUs (`0.6B-Base` / `1.7B-Base` opt-in for Voice Clone).
- `modules/face3d.py` — Minimal Apache-2.0 `LAM_Audio2Expression` module with pinned SHA-256 auto-fetch on Colab, ARKit-52 mapping, `WS /v1/motion/ws`, and isolated `torch.cuda.Stream()`.
- `modules/rag_gpu.py` — Optional GPU `Qwen3-Embedding` / `Qwen3-Reranker` (`120 ms` fail-open timeout from backend).
- `modules/turn_gpu.py` — Optional `DuplexTurn Small` (`16 GB+` local GPU, `80 ms` fail-open fallback to `DuplexTurn Nano`).
- `modules/byo_nim_grpc.py` — Optional BYO Audio2Face-3D NIM gRPC client (`requirements-byo-nim.txt`, strictly outside the desktop sidecar).
- `requirements-base.txt`, `requirements-cu124.txt`, `requirements-cu128.txt`, `requirements-byo-nim.txt` — Isolated worker dependency manifests.

## Architectural & Security Rules

- **Loopback default:** Never default `DEFAULT_HOST` to `0.0.0.0`; external exposure goes through authenticated HTTPS tunnels.
- **No tokens in query strings or logs:** Bearer auth is header-only (and `#token=` fragment for 1-click UI copy/paste).
- **Strict isolation:** Never leak `torch` or `grpcio` into `server/requirements-desktop.txt` or `server/requirements-vision-optin.txt`.

## Targeted Tests

From `server/` with `server/.venv` active:

```bash
AMADEUS_EMBEDDING_MODEL=minilm python -m unittest tests.test_gpu_worker_auth tests.test_colab_bootstrap tests.test_face3d_ws_bridge
```
