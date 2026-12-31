"""Unified GPU Worker FastAPI Server (Local 8-24 GB+ & Remote Colab).

Design invariants:
- Binds strictly to 127.0.0.1 by default (even in Colab, tunnels connect over loopback).
- Requires Authorization: Bearer <AMADEUS_WORKER_TOKEN> (constant-time hmac.compare_digest)
  on every HTTP route and WebSocket handshake.
- Boots immediately (< 3 s) reporting status="warming_up" / "idle" with per-module status map
  so tunnels and clients can connect before heavy GPU weights finish loading.
- Independent lazy loading per module: tts, face3d, rag_gpu.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional

_SERVER_DIR = str(Path(__file__).resolve().parents[1])
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

try:
    import torch
except ImportError:
    torch = None

try:
    import soundfile as sf
except ImportError:
    sf = None

import numpy as np

from gpu_worker.auth import (
    get_or_create_worker_token,
    verify_bearer_token,
    verify_ws_bearer,
)
from gpu_worker.modules.face3d import Face3DModule, OUTPUT_FPS as FACE3D_FPS
from gpu_worker.modules.rag_gpu import DEFAULT_EMBED_MODEL_KEY, DEFAULT_MRL_DIM, DEFAULT_RERANK_MODEL_KEY, RAGGPUModule
from gpu_worker.modules.tts import (
    TTSModule,
    _enter_torch_inference,
    _to_pcm16,
    prepare_worker_segments,
)
from gpu_worker.modules.turn_gpu import TurnGPUModule

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8005

_gpu_lock = threading.Lock()
_gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus_gpu")
_face3d_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus_face3d")
tts_module = TTSModule(_gpu_lock, _gpu_executor)
face3d_module = Face3DModule(_gpu_lock, _gpu_executor)
rag_gpu_module = RAGGPUModule(_gpu_lock, _gpu_executor)
turn_gpu_module = TurnGPUModule(_gpu_lock, _gpu_executor)


class EmbedRequest(BaseModel):
    texts: List[str]
    is_query: bool = False
    model_id: str = DEFAULT_EMBED_MODEL_KEY
    mrl_dim: int = DEFAULT_MRL_DIM


class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    model_id: str = DEFAULT_RERANK_MODEL_KEY


class TurnPredictRequest(BaseModel):
    audio_pcm16_b64: str
    sample_rate: int = 16000
    threshold: float = 0.5


class SynthesizeRequest(BaseModel):
    text: str
    language: Optional[str] = "Portuguese"
    speaker: Optional[str] = "kurisu"
    instruct: Optional[str] = None
    temperature: Optional[float] = 0.75
    top_p: Optional[float] = 0.85
    repetition_penalty: Optional[float] = 1.05
    max_new_tokens: Optional[int] = 2048
    ref_audio_b64: Optional[str] = None
    ref_text: Optional[str] = ""
    x_vector_only_mode: bool = True
    voice_consent: bool = False


def _gpu_telemetry() -> Dict[str, Any]:
    if torch is not None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "name": props.name,
            "vram_total_mb": round(props.total_memory / (1024**2), 1),
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
        }
    return {"name": "cpu", "vram_total_mb": 0.0, "vram_allocated_mb": 0.0}


def _aggregate_status() -> str:
    all_states = [tts_module.status, face3d_module.status, rag_gpu_module.status, turn_gpu_module.status]
    if any(v == "ready" for v in all_states):
        return "ready"
    if any(v == "loading" for v in all_states):
        return "warming_up"
    if tts_module.status == "error":
        return f"error: {tts_module.load_error}"
    return "warming_up"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_or_create_worker_token()
    preload = (os.environ.get("AMADEUS_GPU_PRELOAD_MODULES") or "tts").strip().lower()
    preload_set = {m.strip() for m in preload.split(",") if m.strip() and m.strip() != "none"}
    if "tts" in preload_set:
        tts_module.trigger_load_async()
    if "face3d" in preload_set:
        face3d_module.trigger_load_async()
    if "rag_gpu" in preload_set:
        rag_gpu_module.trigger_load_async()
    if "turn_gpu" in preload_set:
        turn_gpu_module.trigger_load_async()
    yield
    tts_module.unload()
    face3d_module.unload()
    rag_gpu_module.unload()
    turn_gpu_module.unload()


app = FastAPI(title="OpenAmadeus Unified GPU Worker", version="0.10.5", lifespan=lifespan)


@app.middleware("http")
async def bearer_auth_middleware(request: Request, call_next):
    if not verify_bearer_token(request.headers.get("authorization")):
        return JSONResponse(
            status_code=401,
            content={"detail": "Unauthorized: valid Authorization: Bearer token required."},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await call_next(request)


@app.get("/health")
async def health_check():
    gpu = _gpu_telemetry()
    modules = {
        "tts": tts_module.status,
        "face3d": face3d_module.status,
        "rag_gpu": rag_gpu_module.status,
        "turn_gpu": turn_gpu_module.status,
    }
    module_errors = {
        k: err
        for k, err in (
            ("tts", tts_module.load_error),
            ("face3d", face3d_module.load_error),
            ("rag_gpu", getattr(rag_gpu_module, "load_error", None)),
            ("turn_gpu", getattr(turn_gpu_module, "load_error", None)),
        )
        if err
    }
    return {
        "status": _aggregate_status(),
        "device": tts_module.device_name,
        "gpu": gpu,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "vram_allocated_mb": gpu["vram_allocated_mb"],
        "backend": tts_module.active_backend,
        "model_id": tts_module.active_model_id,
        "warning": tts_module.warning,
        "modules": modules,
        "module_errors": module_errors,
    }


@app.post("/v1/modules/{module_name}/load")
async def load_module(module_name: str):
    name = (module_name or "").strip().lower()
    if name == "tts":
        tts_module.trigger_load_async()
        return {"module": "tts", "status": tts_module.status}
    if name == "face3d":
        face3d_module.trigger_load_async()
        return {"module": "face3d", "status": face3d_module.status}
    if name == "rag_gpu":
        rag_gpu_module.trigger_load_async()
        return {"module": "rag_gpu", "status": rag_gpu_module.status}
    if name == "turn_gpu":
        turn_gpu_module.trigger_load_async()
        return {"module": "turn_gpu", "status": turn_gpu_module.status}
    raise HTTPException(status_code=404, detail=f"Unknown GPU worker module: {module_name}")


@app.post("/v1/modules/{module_name}/unload")
async def unload_module(module_name: str):
    name = (module_name or "").strip().lower()
    if name == "tts":
        tts_module.unload()
        return {"module": "tts", "status": tts_module.status}
    if name == "face3d":
        face3d_module.unload()
        return {"module": "face3d", "status": face3d_module.status}
    if name == "rag_gpu":
        rag_gpu_module.unload()
        return {"module": "rag_gpu", "status": rag_gpu_module.status}
    if name == "turn_gpu":
        turn_gpu_module.unload()
        return {"module": "turn_gpu", "status": turn_gpu_module.status}
    raise HTTPException(status_code=404, detail=f"Unknown GPU worker module: {module_name}")


@app.post("/v1/rag/embed")
async def rag_embed(req: EmbedRequest):
    if not req.texts:
        return {"embeddings": [], "dim": int(req.mrl_dim), "model_id": req.model_id}
    loop = asyncio.get_running_loop()
    try:
        vecs = await loop.run_in_executor(
            _gpu_executor,
            lambda: rag_gpu_module.embed_sync(
                req.texts,
                is_query=bool(req.is_query),
                model_id=req.model_id,
                mrl_dim=int(req.mrl_dim),
            ),
        )
        return {"embeddings": vecs, "dim": len(vecs[0]) if vecs else int(req.mrl_dim), "model_id": req.model_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"rag_gpu embed unavailable: {exc}") from exc


@app.post("/v1/rag/rerank")
async def rag_rerank(req: RerankRequest):
    if not req.documents:
        return {"scores": [], "model_id": req.model_id}
    loop = asyncio.get_running_loop()
    try:
        scores = await loop.run_in_executor(
            _gpu_executor,
            lambda: rag_gpu_module.rerank_sync(
                req.query,
                req.documents,
                model_id=req.model_id,
            ),
        )
        return {"scores": scores, "model_id": req.model_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"rag_gpu rerank unavailable: {exc}") from exc


@app.post("/v1/turn/predict")
async def turn_predict(req: TurnPredictRequest):
    if not (req.audio_pcm16_b64 or "").strip():
        raise HTTPException(status_code=400, detail="audio_pcm16_b64 cannot be empty.")
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            _gpu_executor,
            lambda: turn_gpu_module.predict_sync(
                req.audio_pcm16_b64,
                sample_rate=int(req.sample_rate),
                threshold=float(req.threshold),
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"turn_gpu predict unavailable: {exc}") from exc


@app.post("/abort")
@app.post("/v1/tts/abort")
async def abort_active_generation():
    gen_id = tts_module.abort()
    return {"status": "aborted", "active_gen_id": gen_id}


def _resolve_clone_prompt(req: SynthesizeRequest) -> Any:
    if not req.ref_audio_b64:
        return None
    try:
        ref_bytes = base64.b64decode(req.ref_audio_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 ref_audio_b64: {exc}") from exc
    try:
        return tts_module.clone_cache.get_or_build(
            tts_module.model,
            ref_audio_bytes=ref_bytes,
            ref_text=req.ref_text or "",
            x_vector_only_mode=bool(req.x_vector_only_mode),
            voice_consent=bool(req.voice_consent),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice clone prompt failed: {exc}") from exc


@app.post("/synthesize_stream")
@app.post("/v1/tts/synthesize_stream")
async def synthesize_stream(req: SynthesizeRequest):
    if tts_module.status == "idle":
        tts_module.trigger_load_async()
    if tts_module.model is None:
        raise HTTPException(status_code=503, detail="GPU Worker TTS module is still warming up.")

    segments = prepare_worker_segments(req.text or "", language=req.language or "Portuguese")
    if not segments:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    clone_prompt = _resolve_clone_prompt(req)
    my_id = tts_module.abort()
    cancel_ev = threading.Event()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue()

    def is_cancelled() -> bool:
        return cancel_ev.is_set() or tts_module._active_gen_id != my_id

    def produce():
        try:
            with _gpu_lock, _enter_torch_inference():
                for chunk, _ in tts_module.iter_audio(segments, req, is_cancelled, voice_clone_prompt=clone_prompt):
                    loop.call_soon_threadsafe(queue.put_nowait, _to_pcm16(chunk))
        except Exception as e:
            print(f"[GPU Worker/TTS] Streaming generation error: {e}")
        finally:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass

    _gpu_executor.submit(produce)

    async def pcm_body():
        try:
            while (pcm := await queue.get()) is not None:
                yield pcm
        finally:
            cancel_ev.set()

    return StreamingResponse(
        pcm_body(),
        media_type="audio/L16;rate=24000",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": "24000",
            "X-Backend": tts_module.active_backend,
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/synthesize")
@app.post("/v1/tts/synthesize")
async def synthesize(req: SynthesizeRequest):
    if tts_module.status == "idle":
        tts_module.trigger_load_async()
    if tts_module.model is None:
        raise HTTPException(status_code=503, detail="GPU Worker TTS module is still warming up.")

    segments = prepare_worker_segments(req.text or "", language=req.language or "Portuguese")
    if not segments:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    clone_prompt = _resolve_clone_prompt(req)
    my_id = tts_module._active_gen_id

    def _run_sync():
        with _gpu_lock, _enter_torch_inference():
            pieces = []
            sr = 24000
            for chunk, chunk_sr in tts_module.iter_audio(
                segments, req, lambda: tts_module._active_gen_id != my_id, voice_clone_prompt=clone_prompt
            ):
                sr = chunk_sr
                pieces.append(chunk)
            if not pieces:
                return None
            full_audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            buf = io.BytesIO()
            sf.write(buf, full_audio, sr, format="WAV", subtype="PCM_16")
            return buf.getvalue()

    try:
        loop = asyncio.get_running_loop()
        wav_bytes = await loop.run_in_executor(_gpu_executor, _run_sync)
        if wav_bytes is None:
            raise HTTPException(status_code=499, detail="Synthesis preempted by newer utterance.")
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-Backend": tts_module.active_backend},
        )
    except HTTPException:
        raise
    except Exception as e:
        if torch is not None and hasattr(torch.cuda, "OutOfMemoryError") and isinstance(e, torch.cuda.OutOfMemoryError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(status_code=507, detail="GPU memory insufficient for this utterance.")
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


@app.websocket("/v1/motion/ws")
async def motion_ws(websocket: WebSocket):
    """Authenticated WebSocket endpoint for GPU 3D Face (`LAM_Audio2Expression`) streaming."""
    if not verify_ws_bearer(websocket):
        await websocket.close(code=4401, reason="Unauthorized")
        return
    await websocket.accept()
    loop = asyncio.get_running_loop()
    try:
        await websocket.send_json({"type": "status", "module": "face3d", "status": face3d_module.status})
        while True:
            msg = await websocket.receive_json()
            kind = str(msg.get("type") or "")
            if kind == "ping":
                await websocket.send_json({"type": "pong", "module": "face3d", "status": face3d_module.status})
            elif kind == "cancel":
                turn_id = str(msg.get("turn_id") or "")
                nonce = int(msg.get("barge_in_nonce") or 0)
                face3d_module.cancel(turn_id=turn_id, barge_in_nonce=nonce)
                await websocket.send_json(
                    {"type": "cancelled", "turn_id": turn_id, "barge_in_nonce": nonce}
                )
            elif kind == "audio_window":
                pcm_b64 = str(msg.get("pcm24k_b64") or "")
                turn_id = str(msg.get("turn_id") or "")
                clock_ms = float(msg.get("audio_clock_ms") or 0.0)
                try:
                    frames = await loop.run_in_executor(
                        _face3d_executor,
                        lambda: face3d_module.infer_pcm24k_b64_sync(pcm_b64, turn_id=turn_id or None),
                    )
                    await websocket.send_json(
                        {
                            "type": "pose_frames",
                            "provider": "face3d_lam",
                            "face_only": True,
                            "arkit_order": "apple",
                            "turn_id": turn_id,
                            "start_clock_ms": clock_ms,
                            "fps": FACE3D_FPS,
                            "arkit_52": frames,
                        }
                    )
                except Exception as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)[:240], "status": face3d_module.status})
            else:
                await websocket.send_json({"type": "error", "detail": f"Unsupported motion message type: {kind}"})
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    host = (os.environ.get("AMADEUS_WORKER_HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST
    port = int(os.environ.get("AMADEUS_WORKER_PORT") or os.environ.get("QWEN_WORKER_PORT") or str(DEFAULT_PORT))
    uvicorn.run(app, host=host, port=port)
