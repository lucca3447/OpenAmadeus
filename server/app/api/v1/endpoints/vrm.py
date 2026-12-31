"""FastAPI endpoints for local .vrm and .vrma user asset management (DATA_DIR/avatars/vrm)."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.ws_guard import validate_loopback_ws
from app.services import vrm_manager
from app.services.motion_broker import motion_broker

router = APIRouter()

_MOTION_WS_MAX_SESSIONS = 2
_MOTION_WS_MAX_FRAME_BYTES = 256 * 1024
_motion_ws_lock = threading.Lock()
_motion_ws_active = 0


class SetActiveVrmRequest(BaseModel):
    model_id: Optional[str] = None
    animation_id: Optional[str] = None


class SetVrmaTagRequest(BaseModel):
    slot_tag: Optional[str] = None


@router.get("/avatars/vrm/status")
async def get_vrm_status() -> Dict[str, Any]:
    return await asyncio.to_thread(vrm_manager.get_vrm_status)


@router.post("/avatars/vrm/import")
async def import_vrm_asset(request: Request) -> Dict[str, Any]:
    """
    Streams raw application/octet-stream (.vrm or .vrma), validating GLB ('glTF' v2) header
    and byte-size ceiling during streaming before persisting to DATA_DIR/avatars/vrm.
    """
    raw_name = (request.headers.get("x-filename") or "").strip()
    try:
        kind, ext, display_name, max_bytes = vrm_manager.classify_vrm_upload(raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    tmp_dir = Path(tempfile.mkdtemp(prefix="amadeus_vrm_"))
    dest_tmp = tmp_dir / f"upload{ext}"
    written = 0
    header_buf = bytearray()
    header_validated = False

    try:
        with open(dest_tmp, "wb") as f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > max_bytes:
                    mb = max_bytes // (1024 * 1024)
                    raise HTTPException(status_code=413, detail=f"Upload exceeds {mb} MB safety limit.")
                if not header_validated:
                    need = 12 - len(header_buf)
                    if need > 0:
                        header_buf.extend(chunk[:need])
                    if len(header_buf) >= 12:
                        try:
                            vrm_manager.validate_glb_header(bytes(header_buf))
                        except ValueError as exc:
                            raise HTTPException(status_code=400, detail=str(exc))
                        header_validated = True
                f.write(chunk)

        if written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if not header_validated:
            try:
                vrm_manager.validate_glb_header(bytes(header_buf))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        return await asyncio.to_thread(
            vrm_manager.register_uploaded_asset,
            kind,
            ext,
            dest_tmp,
            display_name,
            written,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed importing VRM asset: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/avatars/vrm/active")
async def set_active_vrm_assets(req: SetActiveVrmRequest) -> Dict[str, Any]:
    fields = getattr(req, "model_fields_set", set())
    try:
        return await asyncio.to_thread(
            vrm_manager.set_active_vrm_assets,
            req.model_id,
            req.animation_id,
            update_model="model_id" in fields,
            update_animation="animation_id" in fields,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/avatars/vrm/animations/{asset_id}/tag")
async def set_vrma_clip_tag(asset_id: str, req: SetVrmaTagRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(vrm_manager.set_vrma_clip_tag, asset_id, req.slot_tag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete("/avatars/vrm/{kind}/{asset_id}")
async def delete_vrm_asset(kind: str, asset_id: str) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(vrm_manager.delete_vrm_asset, kind, asset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/assets/vrm/{kind}/{filename}")
async def serve_vrm_asset(kind: str, filename: str, v: Optional[str] = Query(default=None)):
    file_path = await asyncio.to_thread(vrm_manager.resolve_vrm_asset_file, kind, filename)
    if not file_path:
        raise HTTPException(status_code=404, detail="VRM asset not found.")
    headers = (
        {"Cache-Control": "public, max-age=31536000, immutable"}
        if v
        else {"Cache-Control": "no-cache"}
    )
    return FileResponse(str(file_path), media_type="model/gltf-binary", headers=headers)


@router.get("/avatars/vrm/motion/status")
async def get_vrm_motion_status() -> Dict[str, Any]:
    return motion_broker.status_snapshot()


@router.websocket("/avatars/vrm/motion/ws")
async def vrm_motion_ws(websocket: WebSocket) -> None:
    """Loopback-only WebSocket bridge routed via unified MotionBroker (face3d_lam / BYO-NIM / wav2arkit_cpu / OpenANI-1)."""
    global _motion_ws_active
    ok, reason = validate_loopback_ws(websocket)
    if not ok:
        await websocket.close(code=1008, reason=reason)
        return

    with _motion_ws_lock:
        if _motion_ws_active >= _MOTION_WS_MAX_SESSIONS:
            await websocket.close(code=1013, reason="Too many active motion sessions.")
            return
        _motion_ws_active += 1

    await websocket.accept()
    try:
        status = motion_broker.status_snapshot()
        await websocket.send_json({"type": "status", **status})
        while True:
            raw_text = await websocket.receive_text()
            if len(raw_text.encode("utf-8")) > _MOTION_WS_MAX_FRAME_BYTES:
                await websocket.send_json({"type": "error", "detail": "Motion frame exceeds 256 KB limit."})
                continue
            try:
                msg = json.loads(raw_text)
            except Exception:
                await websocket.send_json({"type": "error", "detail": "Invalid JSON frame."})
                continue
            if not isinstance(msg, dict):
                continue

            kind = str(msg.get("type") or "")
            if kind == "ping":
                await websocket.send_json({"type": "pong", **motion_broker.status_snapshot()})
            elif kind == "cancel":
                await motion_broker.cancel(
                    turn_id=str(msg.get("turn_id") or ""),
                    barge_in_nonce=int(msg.get("barge_in_nonce") or 0),
                )
                await websocket.send_json(
                    {
                        "type": "cancelled",
                        "turn_id": str(msg.get("turn_id") or ""),
                        "barge_in_nonce": int(msg.get("barge_in_nonce") or 0),
                    }
                )
            elif kind == "audio_window":
                try:
                    result = await motion_broker.infer_audio_window(msg)
                    await websocket.send_json(result)
                except Exception as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)[:240]})
    except WebSocketDisconnect:
        pass
    finally:
        with _motion_ws_lock:
            _motion_ws_active = max(0, _motion_ws_active - 1)
            remaining = _motion_ws_active
        if remaining == 0:
            motion_broker.on_vrm_inactive()
            await motion_broker.close_upstream_ws()
