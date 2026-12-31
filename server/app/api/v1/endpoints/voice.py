import asyncio
import logging
import os
from typing import Optional
from urllib.parse import quote
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile, WebSocket
from pydantic import BaseModel

logger = logging.getLogger(__name__)
from fastapi.responses import StreamingResponse
from app.schemas.voice import (
    TTSRequest,
    QwenPingRequest,
    GpuWorkerConfigRequest,
    GpuWorkerConfigResponse,
    QwenWorkerStatus,
    VoiceEngineStatus,
    TurnCheckResponse,
    FillerWarmRequest,
)
from app.services.filler_service import get_cached_filler, is_filler_reason_allowed, warm_filler_cache
from app.services.voice_service import EmptySpeakableTextError, synthesize_speech
from app.services.qwen_tts.qwen_manager import QwenTTSManager, WORKER_URL as QWEN_LOCAL_URL
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.pocket_tts.pocket_manager import MAX_CUSTOM_REF_BYTES, PocketTTSManager
from app.services.local_stt import LocalSTTService, MAX_STT_AUDIO_BYTES
from app.services.rvc.rvc_manager import RVCManager
from app.services.turn_detector import (
    MAX_PCM_BYTES,
    SAMPLE_RATE as TURN_SAMPLE_RATE,
    pcm16le_bytes_to_float32,
    smart_turn_detector,
)
from app.services.sensors.media_sensor import is_media_playing_cached
from app.services.vision.world_state import world_state_buffer
from app.services.voice_duplex import handle_voice_duplex_ws
from app.services.wake_word_service import wake_word_service
from app.services.metrics import metrics_registry

router = APIRouter()

@router.post("/tts")
async def text_to_speech(req: TTSRequest):
    tts_meta: dict = {}
    busy_token = world_state_buffer.begin_voice_busy(reason="http_tts", ttl_sec=20.0)
    try:
        content_type, audio_stream = await synthesize_speech(
            text=req.text,
            voice=req.voice or "pt-BR-FranciscaNeural",
            rate=req.rate or "+5%",
            pitch=req.pitch or "+15Hz",
            use_rvc=bool(req.use_rvc),
            rvc_model=req.rvc_model or "KurisuRVCv147",
            rvc_pitch=req.rvc_pitch or 0,
            rvc_index_rate=req.rvc_index_rate if req.rvc_index_rate is not None else 0.75,
            rvc_protect=req.rvc_protect if req.rvc_protect is not None else 0.33,
            engine=req.engine or "qwen3",
            qwen_mode=req.qwen_mode or "remote",
            qwen_remote_url=req.qwen_remote_url,
            emotion=req.emotion,
            instruct=req.instruct,
            stream=bool(req.stream),
            allow_fallback=req.allow_fallback if req.allow_fallback is not None else True,
            allowed_fallbacks=req.allowed_fallbacks,
            lang=req.lang or "pt",
            vram_profile=req.vram_profile,
            auto_offload_local_tts=req.auto_offload_local_tts,
            pocket_ref_voice=req.pocket_ref_voice,
            pocket_voice_consent=bool(req.pocket_voice_consent),
            metrics_out=tts_meta,
        )
    except EmptySpeakableTextError:
        world_state_buffer.end_voice_busy(busy_token)
        return Response(status_code=204, headers={"Cache-Control": "no-cache"})
    except Exception:
        world_state_buffer.end_voice_busy(busy_token)
        raise

    async def _tracked_audio_stream():
        try:
            async for chunk in audio_stream:
                yield chunk
        finally:
            world_state_buffer.end_voice_busy(busy_token)
    headers = {
        "X-Accel-Buffering": "no",
        "Cache-Control": "no-cache",
    }
    if tts_meta:
        headers["X-TTS-Engine"] = str(tts_meta.get("engine_used", "unknown"))
        headers["X-TTS-Fallback"] = "true" if tts_meta.get("fallback_used") else "false"
        headers["X-TTS-Mode"] = str(tts_meta.get("mode", "unknown"))
        if tts_meta.get("handshake_ms") is not None:
            headers["X-TTS-Handshake-Ms"] = str(tts_meta["handshake_ms"])
        if tts_meta.get("vram_action"):
            headers["X-TTS-VRAM-Action"] = str(tts_meta["vram_action"])
    if "L16" in content_type:
        headers["X-Audio-Format"] = "pcm_s16le"
        headers["X-Sample-Rate"] = "24000"

    return StreamingResponse(_tracked_audio_stream(), media_type=content_type, headers=headers)


@router.post("/gpu-worker/config", response_model=GpuWorkerConfigResponse)
async def configure_gpu_worker(req: GpuWorkerConfigRequest, request: Request):
    """Stores remote GPU worker (remote_url, token) in sidecar RAM (shared by TTS and MotionBroker).

    Accepts token via JSON body (`token`) or `X-Amadeus-Worker-Token` header — never query string.
    """
    header_token = (request.headers.get("x-amadeus-worker-token") or "").strip() or None
    eff_token = req.token if req.token is not None else header_token

    if req.remote_url is not None and req.remote_url.strip():
        clean_url = req.remote_url.strip().rstrip("/")
        if not await QwenTTSManager.is_allowed_worker_url_async(clean_url):
            raise HTTPException(
                status_code=400,
                detail="Worker URL rejected by SSRF policy (use clean https:// root URL without #fragment or ?query).",
            )
    else:
        clean_url = req.remote_url

    saved = QwenTTSManager.set_remote_config(
        remote_url=clean_url,
        token=eff_token,
        clear_token=bool(req.clear_token),
    )
    return GpuWorkerConfigResponse(
        status="ok",
        remote_url=saved["remote_url"],
        token_configured=saved["token_configured"],
    )


@router.post("/voice/ping", response_model=QwenWorkerStatus)
@router.post("/ping", response_model=QwenWorkerStatus)
async def ping_qwen_endpoint(req: QwenPingRequest, request: Request):
    """
    Pings the Qwen-TTS / Unified GPU worker (remote or local) and returns latency, status and hardware info.
    """
    if req.remote_url is not None and not req.remote_url.strip():
        return {
            "status": "offline",
            "device": None,
            "vram_allocated_mb": None,
            "ping_ms": None,
            "url": None,
            "mode": "remote",
            "error": "Remote Colab URL not configured",
        }
    header_token = (request.headers.get("x-amadeus-worker-token") or "").strip() or None
    eff_token = (req.worker_token or "").strip() or header_token
    return await QwenTTSManager.ping_worker(target_url=req.remote_url, worker_token=eff_token)


@router.get("/voice/status", response_model=VoiceEngineStatus)
@router.get("/status", response_model=VoiceEngineStatus)
async def get_voice_status(request: Request, remote_url: Optional[str] = None):
    """
    Returns full diagnostics of all audio sub-engines:
    - Remote Qwen-TTS status
    - Local Qwen-TTS status
    - Kokoro-TTS local availability
    - RVC available models
    """
    saved_remote, _ = QwenTTSManager.get_remote_config()
    explicit_remote = (remote_url or "").strip().rstrip("/")
    env_remote = os.environ.get("QWEN_REMOTE_URL", "").strip().rstrip("/")
    target_remote = explicit_remote or saved_remote or env_remote
    header_token = (request.headers.get("x-amadeus-worker-token") or "").strip() or None
    local_url = QWEN_LOCAL_URL
    if not target_remote or not QwenTTSManager.is_remote_url(target_remote):
        local_status = await QwenTTSManager.ping_worker(target_url=local_url)
        remote_status = {
            "status": "offline",
            "device": None,
            "vram_allocated_mb": None,
            "ping_ms": None,
            "url": None,
            "mode": "remote",
            "error": "Remote Colab URL not configured",
        }
    else:
        remote_status, local_status = await asyncio.gather(
            QwenTTSManager.ping_worker(target_url=target_remote, worker_token=header_token),
            QwenTTSManager.ping_worker(target_url=local_url),
        )

    kokoro_ok = KokoroTTSManager.is_available()
    pocket_ok = PocketTTSManager.is_available()
    rvc_models = RVCManager.list_available_models()
    rvc_ok = len(rvc_models) > 0

    active = "edge_rvc"
    if remote_status.get("status") == "ready" or local_status.get("status") == "ready":
        active = "qwen3"
    elif kokoro_ok:
        active = "kokoro"
    elif pocket_ok:
        active = "pocket"

    wake_status = wake_word_service.get_status()
    return VoiceEngineStatus(
        qwen_remote=remote_status,
        qwen_local=local_status,
        kokoro_available=kokoro_ok,
        pocket_available=pocket_ok,
        rvc_available=rvc_ok,
        rvc_models=rvc_models,
        active_engine=active,
        smart_turn_available=smart_turn_detector.is_model_ready(),
        turn_detector_backend=smart_turn_detector.active_backend_name(),
        local_stt_engines=LocalSTTService.get_engines_status(),
        wake_word_available=bool(wake_status.get("available")),
        wake_word_backend=str(wake_status.get("backend") or "fallback_text"),
    )


@router.post("/voice/turn-check", response_model=TurnCheckResponse)
@router.post("/turn-check", response_model=TurnCheckResponse)
async def check_turn_endpoint(
    request: Request,
    threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
):
    """Classifies trailing 16 kHz PCM16 mono audio for semantic end-of-turn completion."""
    raw_chunks = bytearray()
    async for chunk in request.stream():
        if len(raw_chunks) + len(chunk) > MAX_PCM_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Payload excede janela maxima de 8s ({MAX_PCM_BYTES} bytes).",
            )
        raw_chunks.extend(chunk)
    raw_pcm = bytes(raw_chunks)
    if len(raw_pcm) < 2:
        raise HTTPException(status_code=400, detail="Audio PCM16LE vazio.")

    audio = pcm16le_bytes_to_float32(raw_pcm)
    duration_ms = round((audio.size / TURN_SAMPLE_RATE) * 1000.0, 1)
    media_playing = is_media_playing_cached()
    prediction = await asyncio.to_thread(
        smart_turn_detector.predict,
        audio,
        threshold,
        media_playing=media_playing,
    )

    metrics_registry.record_turn_check(
        {
            "complete": prediction.complete,
            "probability": prediction.probability,
            "backend": prediction.backend,
            "latency_ms": prediction.latency_ms,
            "duration_ms": duration_ms,
            "media_calibrated": prediction.media_calibrated,
        }
    )

    return TurnCheckResponse(
        complete=prediction.complete,
        probability=prediction.probability,
        backend=prediction.backend,
        latency_ms=prediction.latency_ms,
        threshold=prediction.threshold,
        duration_ms=duration_ms,
        media_calibrated=prediction.media_calibrated,
        recommended_hold_ms=prediction.recommended_hold_ms,
    )


@router.get("/voice/filler")
@router.get("/filler")
async def get_cached_filler_endpoint(
    engine: str = "qwen3",
    qwen_mode: str = "remote",
    use_rvc: bool = False,
    rvc_model: str = "KurisuRVCv147",
    rvc_pitch: int = 0,
    voice: str = "pt-BR-FranciscaNeural",
    lang: str = "pt",
    variant: int = 0,
    reason: str = "",
):
    """Returns a disk-cached vocal micro-filler strictly for allowlisted slow operations, or 204."""
    if not is_filler_reason_allowed(reason):
        return Response(status_code=204)
    hit = await asyncio.to_thread(
        get_cached_filler,
        engine=engine,
        qwen_mode=qwen_mode,
        use_rvc=use_rvc,
        rvc_model=rvc_model,
        rvc_pitch=rvc_pitch,
        voice=voice,
        lang=lang,
        variant=variant,
    )
    if hit is None:
        return Response(status_code=204)

    audio_bytes, meta = hit
    return Response(
        content=audio_bytes,
        media_type=meta.get("content_type") or "audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-Filler-Key": str(meta.get("key") or ""),
            "X-Filler-Text": quote(str(meta.get("text") or ""), safe=" "),
        },
    )


@router.post("/voice/filler/warm")
@router.post("/filler/warm")
async def warm_filler_endpoint(req: FillerWarmRequest):
    """Generates and caches one micro-filler clip in the active timbre without cross-engine fallback."""
    try:
        return await warm_filler_cache(
            engine=req.engine or "qwen3",
            qwen_mode=req.qwen_mode or "remote",
            qwen_remote_url=req.qwen_remote_url,
            use_rvc=bool(req.use_rvc),
            rvc_model=req.rvc_model or "KurisuRVCv147",
            rvc_pitch=req.rvc_pitch or 0,
            rvc_index_rate=req.rvc_index_rate if req.rvc_index_rate is not None else 0.75,
            rvc_protect=req.rvc_protect if req.rvc_protect is not None else 0.33,
            voice=req.voice or "pt-BR-FranciscaNeural",
            rate=req.rate or "+5%",
            pitch=req.pitch or "+15Hz",
            lang=req.lang or "pt",
            allow_fallback=False,
            variant=req.variant,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Filler warm unavailable: {exc}")


@router.post("/voice/transcribe")
async def transcribe_local_audio(
    request: Request,
    lang: str = Query(default="pt"),
    engine: str = Query(default="auto"),
):
    """Offline speech-to-text via language-aware CPU router (Parakeet TDT, Moonshine EN, faster-whisper)."""
    if not LocalSTTService.is_available():
        logger.warning("[STT] /api/voice/transcribe rejected: no local STT engine available")
        raise HTTPException(
            status_code=503,
            detail="No local STT engine is installed. Install Parakeet, Moonshine, or Whisper in Setup -> WHISPER.",
        )
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > MAX_STT_AUDIO_BYTES:
            logger.warning("[STT] /api/voice/transcribe rejected: payload exceeds %d bytes", MAX_STT_AUDIO_BYTES)
            raise HTTPException(status_code=413, detail="Audio exceeds 10 MB limit.")
        chunks.extend(chunk)
    if not chunks:
        logger.warning("[STT] /api/voice/transcribe rejected: empty audio payload")
        raise HTTPException(status_code=400, detail="Empty audio payload for transcription.")

    mime_type = request.headers.get("content-type", "audio/webm")
    with world_state_buffer.voice_busy_scope(reason="http_stt", ttl_sec=15.0):
        try:
            return await LocalSTTService.transcribe(bytes(chunks), lang=lang, mime_type=mime_type, engine=engine)
        except ValueError as exc:
            logger.warning("[STT] /api/voice/transcribe bad audio (mime=%s bytes=%d lang=%s): %s", mime_type, len(chunks), lang, exc)
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.warning("[STT] /api/voice/transcribe failed (mime=%s bytes=%d lang=%s): %s", mime_type, len(chunks), lang, exc)
            raise HTTPException(status_code=500, detail=f"Local transcription failed: {exc}")


class VoiceUnloadRequest(BaseModel):
    target_engine: Optional[str] = None
    qwen_mode: Optional[str] = None


@router.post("/voice/unload")
@router.post("/unload")
async def unload_unused_voice_engines(req: Optional[VoiceUnloadRequest] = None):
    """Proactively unloads inactive local TTS engines (Qwen3 VRAM / Kokoro RAM) on engine switch."""
    target = ((req.target_engine if req else None) or "").strip().lower()
    qwen_mode = ((req.qwen_mode if req else None) or "remote").strip().lower()
    unloaded = []
    if target != "qwen3" or qwen_mode == "remote":
        if await QwenTTSManager.shutdown():
            unloaded.append("qwen3_local")
    if target != "kokoro":
        if KokoroTTSManager.unload():
            unloaded.append("kokoro")
    if target != "pocket":
        if PocketTTSManager.unload():
            unloaded.append("pocket")
    return {"status": "ok", "unloaded": unloaded}


@router.post("/voice/pocket/reference")
async def upload_pocket_reference_voice(
    file: UploadFile = File(...),
    consent: bool = Form(False),
):
    """Stores a user-supplied zero-shot WAV reference for Pocket TTS (ADR-02 consent enforced fail-closed)."""
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Consentimento explícito do titular da voz (ADR-02) é obrigatório para enviar áudio de referência.",
        )
    fname = (file.filename or "").strip()
    if not fname.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Apenas arquivos PCM WAV (.wav) são aceitos.")
    raw = await file.read(MAX_CUSTOM_REF_BYTES + 1)
    if len(raw) > MAX_CUSTOM_REF_BYTES:
        raise HTTPException(status_code=413, detail="Áudio de referência excede o limite de 15 MB.")
    try:
        ref_id = PocketTTSManager.save_custom_reference(fname, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "ref_id": ref_id, "pocket_ref_voices": PocketTTSManager.list_custom_references()}


@router.delete("/voice/pocket/reference/{ref_id}")
async def delete_pocket_reference_voice(ref_id: str):
    """Deletes a stored custom Pocket TTS reference WAV."""
    try:
        removed = PocketTTSManager.delete_custom_reference(ref_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "removed": removed, "pocket_ref_voices": PocketTTSManager.list_custom_references()}


@router.websocket("/voice/ws")
async def voice_duplex_websocket(websocket: WebSocket):
    """Loopback-only full-duplex voice WebSocket facade."""
    await handle_voice_duplex_ws(websocket)


@router.get("/voice/models")
@router.get("/models")
async def get_voice_models():
    """Returns available local voice/STT capabilities discovered in weights directories."""
    wake_status = wake_word_service.get_status()
    return {
        "rvc_models": RVCManager.list_available_models(),
        "kokoro_voices": ["pf_dora", "af_heart", "jf_alpha", "zf_xiaobei"],
        "kokoro_onnx_available": KokoroTTSManager.is_onnx_available(),
        "pocket_tts_available": PocketTTSManager.is_available(),
        "pocket_ref_voices": PocketTTSManager.list_custom_references(),
        "local_stt_available": LocalSTTService.is_available(),
        "local_stt_engines": LocalSTTService.get_engines_status(),
        "wake_word_available": bool(wake_status.get("available")),
        "wake_word_backend": str(wake_status.get("backend") or "fallback_text"),
        "edge_voices": ["pt-BR-FranciscaNeural", "pt-BR-ThalitaNeural", "en-US-JennyNeural", "ja-JP-NanamiNeural"],
    }
