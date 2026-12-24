"""Vision diagnostics, local VLM discovery/testing, active-window privacy sensor, and Kreuzberg document extraction."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, Literal, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import (
    DEFAULT_LOCAL_VISION_URL,
    VISION_MAX_DOCUMENT_UPLOAD_BYTES,
    VISION_MAX_IMAGE_BYTES,
    VISION_MAX_IMAGES_PER_TURN,
    VISION_MAX_PDF_UPLOAD_BYTES,
    VISION_MAX_TOTAL_ATTACHMENT_CHARS,
)
from app.services.vision.camera_worker import camera_telemetry_worker, is_camera_worker_available
from app.services.vision.document_extract import (
    extract_document_text,
    is_document_extractor_available,
    supported_document_extensions,
)
from app.services.vision.local_vlm import list_local_vision_models, test_local_vision_endpoint
from app.services.vision.native_capture import native_screen_capture
from app.services.vision.ocr_service import ocr_service
from app.services.vision.privacy import is_sensitive_window_title
from app.services.vision.screen_worker import screen_perception_worker
from app.services.vision.uia_sensor import is_uia_available
from app.services.vision.window_sensor import get_active_window_title, is_window_sensor_supported
from app.services.vision.world_state import world_state_buffer

router = APIRouter()


class LocalVisionModelsRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)


class LocalVisionTestRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    model: str = Field(min_length=1, max_length=128)


class PerceptionConfigRequest(BaseModel):
    screenEnabled: Optional[bool] = None
    cameraEnabled: Optional[bool] = None
    paused: Optional[bool] = None
    cameraPreviewEnabled: Optional[bool] = None
    cameraIndex: Optional[int] = Field(default=None, ge=0, le=8)
    sessionId: Optional[str] = Field(default=None, max_length=128)


class AttentionGateRequest(BaseModel):
    pomodoroRunning: Optional[bool] = None
    pomodoroPhase: Optional[Literal["idle", "focus", "break"]] = None
    userPaused: Optional[bool] = None


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_same_origin_preview_request(request: Request, preview_header: Optional[str]) -> bool:
    """Blocks cross-origin <img src="http://127.0.0.1:8000/..."> hotlinking even on loopback."""
    # Require explicit custom header (forces CORS preflight / blocks plain <img> tag requests)
    if (preview_header or "").strip() != "1":
        return False
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in ("same-origin", "same-site", "none"):
        return False
    origin = (request.headers.get("origin") or "").strip()
    if origin:
        host = (urlparse(origin).hostname or "").strip().lower()
        if host not in _LOOPBACK_HOSTS:
            return False
    return True


@router.get("/vision/status")
def vision_status() -> Dict[str, Any]:
    configured = {
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "groq": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
    }
    extractor_ok = is_document_extractor_available()
    cap_status = native_screen_capture.status()
    ocr_stat = ocr_service.status()
    return {
        "ok": True,
        "documentExtractor": "kreuzberg",
        "documentExtractorAvailable": extractor_ok,
        "pypdfAvailable": extractor_ok,
        "supportedDocumentExtensions": supported_document_extensions(),
        "windowSensorSupported": is_window_sensor_supported(),
        "defaultLocalUrl": DEFAULT_LOCAL_VISION_URL,
        "cloudVisionProviders": configured,
        "nativeCapture": {
            **cap_status,
            "uiaAvailable": is_uia_available(),
            "winrtOcrAvailable": ocr_stat["winrtOcrAvailable"],
            "rapidOcrAvailable": ocr_stat["rapidOcrAvailable"],
            "cameraWorkerAvailable": is_camera_worker_available(),
            "screenWorker": screen_perception_worker.status(),
            "cameraWorker": camera_telemetry_worker.status(),
        },
        "limits": {
            "maxImages": VISION_MAX_IMAGES_PER_TURN,
            "maxImageBytes": VISION_MAX_IMAGE_BYTES,
            "maxTotalAttachmentChars": VISION_MAX_TOTAL_ATTACHMENT_CHARS,
            "maxPdfBytes": VISION_MAX_PDF_UPLOAD_BYTES,
            "maxDocumentBytes": VISION_MAX_DOCUMENT_UPLOAD_BYTES,
        },
    }


@router.post("/vision/local/models")
async def vision_local_models(req: LocalVisionModelsRequest) -> Dict[str, Any]:
    async with httpx.AsyncClient() as client:
        return await list_local_vision_models(client, req.baseUrl)


@router.post("/vision/local/test")
async def vision_local_test(req: LocalVisionTestRequest) -> Dict[str, Any]:
    async with httpx.AsyncClient() as client:
        return await test_local_vision_endpoint(client, req.baseUrl, req.model)


@router.get("/vision/active-window")
async def vision_active_window() -> Dict[str, Any]:
    supported = is_window_sensor_supported()
    title = await asyncio.to_thread(get_active_window_title) if supported else None
    is_sensitive, matched_rule = is_sensitive_window_title(title)
    return {
        "supported": supported,
        "title": None if is_sensitive else title,
        "isSensitive": is_sensitive,
        "matchedRule": matched_rule,
    }


async def _handle_extract_document(
    request: Request,
    filename: str,
    redact: bool,
    content_type: Optional[str],
    password: Optional[str],
) -> Dict[str, Any]:
    # Stream bounded raw document bytes (zero python-multipart dependency; fail fast on >10 MB).
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > VISION_MAX_DOCUMENT_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Document exceeds maximum allowed size ({VISION_MAX_DOCUMENT_UPLOAD_BYTES // (1024 * 1024)} MB).",
            )
    raw = bytes(buf)
    result = await extract_document_text(
        raw,
        filename=filename,
        content_type=content_type,
        redact=redact,
        password=password,
    )
    if not result.get("ok"):
        raise HTTPException(
            status_code=int(result.get("code") or 422),
            detail=result.get("error") or "Document extraction failed.",
        )
    return {
        "ok": True,
        "name": (filename or "document.pdf")[:120],
        "text": result["text"],
        "mimeType": result["mimeType"],
        "format": result["format"],
        "totalPages": result["totalPages"],
        "pagesRead": result["pagesRead"],
        "truncated": result["truncated"],
        "redactedCount": result["redactedCount"],
        "chars": result["chars"],
        "tablesCount": result["tablesCount"],
    }


@router.post("/vision/extract-document")
async def vision_extract_document(
    request: Request,
    filename: str = Query(default="document.pdf", max_length=120),
    redact: bool = Query(default=True),
    x_document_password: Optional[str] = Header(default=None, alias="X-Document-Password"),
) -> Dict[str, Any]:
    return await _handle_extract_document(
        request,
        filename=filename,
        redact=redact,
        content_type=request.headers.get("content-type"),
        password=x_document_password,
    )


@router.post("/vision/extract-pdf")
async def vision_extract_pdf(
    request: Request,
    filename: str = Query(default="document.pdf", max_length=120),
    redact: bool = Query(default=True),
    x_document_password: Optional[str] = Header(default=None, alias="X-Document-Password"),
) -> Dict[str, Any]:
    return await _handle_extract_document(
        request,
        filename=filename,
        redact=redact,
        content_type="application/pdf",
        password=x_document_password,
    )


@router.post("/vision/perception/config")
async def vision_perception_config(req: PerceptionConfigRequest) -> Dict[str, Any]:
    """Configures opt-in Canal A (screen) and Canal B (camera) CPU workers with single-owner handoff."""
    screen_stat = screen_perception_worker.configure(
        enabled=req.screenEnabled,
        paused=req.paused,
        session_id=req.sessionId,
    )
    cam_stat = await asyncio.to_thread(
        camera_telemetry_worker.configure,
        enabled=req.cameraEnabled,
        paused=req.paused,
        preview_enabled=req.cameraPreviewEnabled,
        camera_index=req.cameraIndex,
    )
    return {
        "ok": True,
        "screenWorker": screen_stat,
        "cameraWorker": cam_stat,
        "attentionGate": world_state_buffer.get_attention_gate(),
    }


@router.post("/vision/attention-gate")
async def vision_attention_gate(req: AttentionGateRequest) -> Dict[str, Any]:
    """Event-driven sync of Pomodoro focus/break & user pause into WorldStateBuffer Attention Gate."""
    world_state_buffer.update_attention_gate(
        pomodoro_running=req.pomodoroRunning,
        pomodoro_phase=req.pomodoroPhase,
        user_paused=req.userPaused,
    )
    return {"ok": True, "attentionGate": world_state_buffer.get_attention_gate()}


@router.get("/vision/world-state")
async def vision_world_state(session_id: str = Query(default="_default", alias="sessionId")) -> Dict[str, Any]:
    return {"ok": True, "worldState": world_state_buffer.get_snapshot(session_id)}


@router.get("/vision/telemetry/stream")
async def vision_telemetry_stream(
    request: Request,
    session_id: str = Query(default="_default", alias="sessionId"),
) -> StreamingResponse:
    """Lightweight <= 2 Hz SSE stream pushing symbolic camera gaze & WorldState status without polling."""

    async def _gen():
        last_payload = ""
        while not await request.is_disconnected():
            cam = world_state_buffer.get_camera_telemetry()
            att = world_state_buffer.get_attention_gate()
            snap = world_state_buffer.get_snapshot(session_id)
            payload = json.dumps(
                {
                    "revision": snap["revision"],
                    "activeWindow": snap["activeWindow"],
                    "screenSource": (snap.get("screenDigest") or {}).get("source", "off"),
                    "camera": cam,
                    "attentionGate": {
                        "suppressed": att.get("suppressed", False),
                        "suppressReason": att.get("suppressReason"),
                    },
                },
                ensure_ascii=False,
            )
            if payload != last_payload:
                last_payload = payload
                yield f"event: telemetry\ndata: {payload}\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/vision/camera/preview.jpg")
async def vision_camera_preview(
    request: Request,
    x_amadeus_preview: Optional[str] = Header(default=None, alias="X-Amadeus-Preview"),
) -> Response:
    """
    Opt-in local webcam preview served from Canal B RAM buffer (avoids exclusive webcam conflict).
    Protected against cross-origin <img> hotlinking via CORP: same-origin + Sec-Fetch-Site + custom header.
    """
    if not _is_same_origin_preview_request(request, x_amadeus_preview):
        raise HTTPException(status_code=403, detail="Cross-origin preview request denied.")

    jpeg = camera_telemetry_worker.get_preview_jpeg_bytes()
    if not jpeg:
        raise HTTPException(status_code=404, detail="Camera preview is disabled or unavailable.")

    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Cross-Origin-Resource-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
        },
    )
