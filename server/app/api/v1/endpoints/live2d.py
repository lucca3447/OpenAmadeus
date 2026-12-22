"""Local Live2D runtime & model package endpoints (DATA_DIR/avatars/live2d, loopback + CSRF guarded)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from app.services import live2d_manager

router = APIRouter()


class SetActiveLive2DRequest(BaseModel):
    model_id: Optional[str] = None
    model_file: Optional[str] = None


@router.get("/avatars/live2d/status")
async def get_live2d_status() -> Dict[str, Any]:
    return await asyncio.to_thread(live2d_manager.get_live2d_status)


@router.post("/avatars/live2d/runtime/import")
async def import_live2d_runtime(
    request: Request,
    filename: Optional[str] = Query(default=None),
    allow_unverified: bool = Query(default=False),
) -> Any:
    raw_name = filename or request.headers.get("x-live2d-filename") or "live2dcubismcore.min.js"
    allow_flag = allow_unverified or (
        (request.headers.get("x-allow-unverified-runtime") or "").strip().lower() in ("1", "true", "yes")
    )
    try:
        upload_kind, display_name, max_bytes = live2d_manager.classify_runtime_upload(raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    tmp_dir = Path(tempfile.mkdtemp(prefix="amadeus_l2d_rt_"))
    suffix = ".zip" if upload_kind == "sdk_zip" else ".js"
    dest_tmp = tmp_dir / f"runtime{suffix}"
    written = 0
    try:
        with open(dest_tmp, "wb") as f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > max_bytes:
                    mb = max_bytes // (1024 * 1024)
                    raise HTTPException(status_code=413, detail=f"Runtime upload exceeds {mb} MB safety limit.")
                f.write(chunk)

        if written == 0:
            raise HTTPException(status_code=400, detail="Uploaded runtime file is empty.")

        return await asyncio.to_thread(
            live2d_manager.register_runtime_upload,
            upload_kind,
            dest_tmp,
            display_name,
            allow_unverified=allow_flag,
        )
    except live2d_manager.UnverifiedRuntimeHashError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "code": "unverified_runtime_hash",
                "sha256": exc.sha256,
                "detail": str(exc),
            },
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed importing Live2D runtime: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.delete("/avatars/live2d/runtime")
async def delete_live2d_runtime() -> Dict[str, Any]:
    return await asyncio.to_thread(live2d_manager.delete_runtime)


@router.get("/avatars/live2d/runtime")
async def serve_live2d_runtime():
    try:
        raw, meta = await asyncio.to_thread(live2d_manager.verify_and_read_runtime)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except live2d_manager.RuntimeTamperedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    headers = {
        **live2d_manager.LIVE2D_ASSET_SECURITY_HEADERS,
        "Cache-Control": "no-store",
        "X-Live2D-Runtime-SHA256": str(meta.get("sha256") or ""),
    }
    return Response(content=raw, media_type="application/octet-stream", headers=headers)


@router.post("/avatars/live2d/models/import")
async def import_live2d_model_zip(
    request: Request,
    filename: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    raw_name = filename or request.headers.get("x-live2d-filename") or "live2d_model.zip"
    if not raw_name.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Live2D models must be uploaded as a .zip archive.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="amadeus_l2d_zip_"))
    dest_tmp = tmp_dir / "package.zip"
    written = 0
    max_bytes = live2d_manager.MAX_MODEL_ZIP_BYTES
    try:
        with open(dest_tmp, "wb") as f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > max_bytes:
                    mb = max_bytes // (1024 * 1024)
                    raise HTTPException(status_code=413, detail=f"Live2D ZIP upload exceeds {mb} MB safety limit.")
                f.write(chunk)

        if written == 0:
            raise HTTPException(status_code=400, detail="Uploaded ZIP archive is empty.")

        return await asyncio.to_thread(
            live2d_manager.extract_and_register_model_zip,
            dest_tmp,
            raw_name,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed importing Live2D model ZIP: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/avatars/live2d/active")
async def set_active_live2d_model(req: SetActiveLive2DRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            live2d_manager.set_active_live2d_model,
            req.model_id,
            req.model_file,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/avatars/live2d/models/{model_id}")
async def delete_live2d_model(model_id: str) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(live2d_manager.delete_live2d_model, model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/assets/live2d/{model_id}/{asset_path:path}")
async def serve_live2d_asset(model_id: str, asset_path: str, v: Optional[str] = Query(default=None)):
    file_path, media_type = await asyncio.to_thread(
        live2d_manager.resolve_live2d_asset_file,
        model_id,
        asset_path,
    )
    if not file_path:
        raise HTTPException(status_code=404, detail="Live2D asset not found.")

    headers = {
        **live2d_manager.LIVE2D_ASSET_SECURITY_HEADERS,
        "Cache-Control": "public, max-age=31536000, immutable" if v else "no-cache",
    }
    return FileResponse(str(file_path), media_type=media_type, headers=headers)
