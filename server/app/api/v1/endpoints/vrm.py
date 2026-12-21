"""FastAPI endpoints for local .vrm and .vrma user asset management (DATA_DIR/avatars/vrm)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.services import vrm_manager

router = APIRouter()


class SetActiveVrmRequest(BaseModel):
    model_id: Optional[str] = None
    animation_id: Optional[str] = None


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
