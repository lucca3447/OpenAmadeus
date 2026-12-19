"""Vision diagnostics, local VLM discovery/testing, active-window privacy sensor, and Kreuzberg document extraction."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.core.config import (
    DEFAULT_LOCAL_VISION_URL,
    VISION_MAX_DOCUMENT_UPLOAD_BYTES,
    VISION_MAX_IMAGE_BYTES,
    VISION_MAX_IMAGES_PER_TURN,
    VISION_MAX_PDF_UPLOAD_BYTES,
    VISION_MAX_TOTAL_ATTACHMENT_CHARS,
)
from app.services.vision.document_extract import (
    extract_document_text,
    is_document_extractor_available,
    supported_document_extensions,
)
from app.services.vision.local_vlm import list_local_vision_models, test_local_vision_endpoint
from app.services.vision.privacy import is_sensitive_window_title
from app.services.vision.window_sensor import get_active_window_title, is_window_sensor_supported

router = APIRouter()


class LocalVisionModelsRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)


class LocalVisionTestRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    model: str = Field(min_length=1, max_length=128)


@router.get("/vision/status")
def vision_status() -> Dict[str, Any]:
    configured = {
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "groq": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
    }
    extractor_ok = is_document_extractor_available()
    return {
        "ok": True,
        "documentExtractor": "kreuzberg",
        "documentExtractorAvailable": extractor_ok,
        "pypdfAvailable": extractor_ok,
        "supportedDocumentExtensions": supported_document_extensions(),
        "windowSensorSupported": is_window_sensor_supported(),
        "defaultLocalUrl": DEFAULT_LOCAL_VISION_URL,
        "cloudVisionProviders": configured,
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
