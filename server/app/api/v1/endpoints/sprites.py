"""FastAPI endpoints for VN Sprite Studio (Steam 1-click, Drag & Drop, Custom Packs, Hot-Reload)."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from app.services.sprites import depth_generator, sprite_manager
from app.services.sprites.steam_locator import find_sg0_chara_mpk

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_SPRITE_UPLOAD_BYTES = 2_500_000_000  # 2.5 GB (chara.mpk is ~1.5 GB)


class ImportPathRequest(BaseModel):
    path: str


class SetActivePackRequest(BaseModel):
    pack_id: str


class GenerateDepthRequest(BaseModel):
    pack_id: Optional[str] = None
    overwrite: bool = False


@dataclass
class _SpriteJob:
    job_id: str
    stage: str = "queued"
    current: int = 0
    total: int = 0
    message: str = ""
    done: bool = False
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    updated_at: float = field(default_factory=time.monotonic)


_jobs: Dict[str, _SpriteJob] = {}


def _prune_old_jobs() -> None:
    now = time.monotonic()
    stale = [jid for jid, j in _jobs.items() if j.done and (now - j.updated_at) > 600.0]
    for jid in stale:
        _jobs.pop(jid, None)


def _spawn_import_job(source_path: Path, cleanup_dir: Optional[Path] = None) -> str:
    _prune_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job = _SpriteJob(job_id=job_id)
    _jobs[job_id] = job

    def _progress(stage: str, current: int, total: int, message: str) -> None:
        job.stage = stage
        job.current = current
        job.total = total
        job.message = message
        job.updated_at = time.monotonic()

    async def _runner() -> None:
        try:
            res = await asyncio.to_thread(sprite_manager.import_from_path, source_path, _progress)
            job.stage = "done"
            job.result = res
            job.message = str(res.get("imported", 0))
            job.done = True
            job.updated_at = time.monotonic()
        except Exception as exc:
            logger.warning("Sprite import job %s failed: %s", job_id, exc)
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.done = True
            job.updated_at = time.monotonic()
        finally:
            if cleanup_dir is not None:
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    asyncio.create_task(_runner())
    return job_id


def _spawn_depth_job(pack_id: Optional[str], overwrite: bool = False) -> str:
    _prune_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job = _SpriteJob(job_id=job_id, stage="generating_depth")
    _jobs[job_id] = job

    def _progress(stage: str, current: int, total: int, message: str) -> None:
        job.stage = stage
        job.current = current
        job.total = total
        job.message = message
        job.updated_at = time.monotonic()

    async def _runner() -> None:
        try:
            res = await asyncio.to_thread(
                sprite_manager.generate_pack_depth_maps,
                pack_id,
                overwrite,
                _progress,
            )
            job.stage = "done"
            job.result = res
            job.message = str(res.get("generated", 0))
            job.done = True
            job.updated_at = time.monotonic()
        except Exception as exc:
            logger.warning("Sprite depth job %s failed: %s", job_id, exc)
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.done = True
            job.updated_at = time.monotonic()

    asyncio.create_task(_runner())
    return job_id


@router.get("/sprites/status")
async def get_sprites_status(probe_steam: bool = Query(default=True)) -> Dict[str, Any]:
    return await asyncio.to_thread(sprite_manager.get_sprites_status, probe_steam)


@router.post("/sprites/import/steam")
async def import_from_steam() -> Dict[str, Any]:
    mpk_path = await asyncio.to_thread(find_sg0_chara_mpk)
    if not mpk_path:
        raise HTTPException(
            status_code=404,
            detail="STEINS;GATE 0 (USRDIR/chara.mpk) was not auto-detected in Steam/GOG libraries.",
        )
    job_id = _spawn_import_job(mpk_path)
    return {"job_id": job_id, "source": str(mpk_path)}


@router.post("/sprites/import/path")
async def import_from_local_path(req: ImportPathRequest) -> Dict[str, Any]:
    cleaned = (req.path or "").strip().strip('"').strip("'")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Provide a path to a .mpk, .zip, or sprite folder.")
    p = Path(cleaned).expanduser()
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {cleaned}")
    job_id = _spawn_import_job(p)
    return {"job_id": job_id, "source": str(p)}


@router.post("/sprites/import/upload")
async def import_from_upload(request: Request) -> Dict[str, Any]:
    """Streams raw application/octet-stream (.zip or .mpk) to a temp file and starts an import job."""
    raw_name = (request.headers.get("x-filename") or "sprites.zip").strip()
    leaf = Path(raw_name).name
    suffix = Path(leaf).suffix.lower()
    if suffix not in (".zip", ".mpk"):
        raise HTTPException(status_code=400, detail="Upload must be a .zip archive or chara.mpk.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="amadeus_upload_"))
    dest_file = tmp_dir / f"upload{suffix}"
    written = 0
    try:
        with open(dest_file, "wb") as f:
            async for chunk in request.stream():
                written += len(chunk)
                if written > MAX_SPRITE_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload exceeds the 2.5 GB safety limit.")
                f.write(chunk)
    except HTTPException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed receiving upload: {exc}")

    if written == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    job_id = _spawn_import_job(dest_file, cleanup_dir=tmp_dir)
    return {"job_id": job_id, "bytes": written, "filename": leaf}


@router.get("/sprites/jobs/{job_id}/events")
async def stream_sprite_job_events(job_id: str) -> StreamingResponse:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Sprite import job not found.")

    async def _event_gen() -> AsyncGenerator[str, None]:
        last_sig: Optional[tuple] = None
        while True:
            pct = (
                int(round((job.current / job.total) * 100))
                if job.total > 0
                else (100 if job.done and not job.error else 0)
            )
            sig = (job.stage, job.current, job.total, job.message, job.done, job.error)
            if sig != last_sig:
                last_sig = sig
                payload: Dict[str, Any] = {
                    "job_id": job.job_id,
                    "stage": job.stage,
                    "current": job.current,
                    "total": job.total,
                    "percent": min(100, max(0, pct)),
                    "message": job.message,
                    "done": job.done,
                    "error": job.error,
                    "result": job.result,
                }
                if job.done and not job.error:
                    payload["status"] = await asyncio.to_thread(sprite_manager.get_sprites_status, False)
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if job.done:
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/sprites/packs/active")
async def set_active_sprite_pack(req: SetActivePackRequest) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(sprite_manager.set_active_pack, req.pack_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/sprites/template")
async def download_custom_pack_template() -> Response:
    zip_bytes = await asyncio.to_thread(sprite_manager.build_custom_pack_template_zip)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="amadeus_custom_avatar_template.zip"',
            "Cache-Control": "no-store",
        },
    )


@router.post("/sprites/depth/generate")
async def generate_sprite_depth_maps(req: Optional[GenerateDepthRequest] = None) -> Dict[str, Any]:
    if not depth_generator.is_depth_model_available():
        raise HTTPException(
            status_code=409,
            detail="Depth-Anything-V2 Small model is not installed. Download it in the Model Hub first.",
        )
    pack_id = (req.pack_id if req else None) or None
    overwrite = bool(req.overwrite) if req else False
    status = await asyncio.to_thread(sprite_manager.get_sprites_status, False)
    resolved_pack = (pack_id or status["active_pack_id"] or "kurisu").strip().lower()
    if resolved_pack == "hologram" or sprite_manager.get_pack_depth_dir(resolved_pack) is None:
        raise HTTPException(status_code=400, detail=f"Invalid sprite pack for depth generation: {resolved_pack}")
    sprites = await asyncio.to_thread(sprite_manager.list_pack_sprite_files, resolved_pack)
    if not sprites:
        raise HTTPException(status_code=400, detail=f"No sprites found in pack '{resolved_pack}'.")
    job_id = _spawn_depth_job(resolved_pack, overwrite=overwrite)
    return {"job_id": job_id, "pack_id": resolved_pack, "total": len(sprites)}


@router.get("/assets/sprites/{pack_id}/depth/{filename}")
async def serve_sprite_depth_asset(pack_id: str, filename: str, v: Optional[str] = Query(default=None)):
    file_path = await asyncio.to_thread(sprite_manager.resolve_depth_file, pack_id, filename)
    if not file_path:
        raise HTTPException(status_code=404, detail="Depth map not found.")
    headers = (
        {"Cache-Control": "public, max-age=31536000, immutable"}
        if v
        else {"Cache-Control": "no-cache"}
    )
    return FileResponse(str(file_path), media_type="image/png", headers=headers)


@router.get("/assets/sprites/{pack_id}/{filename}")
async def serve_sprite_asset(pack_id: str, filename: str, v: Optional[str] = Query(default=None)):
    file_path = await asyncio.to_thread(sprite_manager.resolve_sprite_file, pack_id, filename)
    if not file_path:
        raise HTTPException(status_code=404, detail="Sprite not found.")
    headers = (
        {"Cache-Control": "public, max-age=31536000, immutable"}
        if v
        else {"Cache-Control": "no-cache"}
    )
    return FileResponse(str(file_path), media_type="image/png", headers=headers)
