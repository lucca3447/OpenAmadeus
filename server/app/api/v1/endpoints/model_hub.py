"""FastAPI endpoints for the 1-Click Model Hub (Kokoro ONNX & local faster-whisper)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.core import config
from app.services import model_hub

router = APIRouter()


class HubMirrorUpdateRequest(BaseModel):
    hfEndpoint: Optional[str] = None


@router.get("/voice/hub/catalog")
async def get_voice_hub_catalog(
    force: bool = Query(default=False),
    lang: Optional[str] = Query(default=None),
    avatar_mode: Optional[str] = Query(default=None),
    tts_route: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        model_hub.get_hub_catalog,
        force,
        lang=lang,
        avatar_mode=avatar_mode,
        tts_route=tts_route,
    )


@router.put("/voice/hub/mirror")
async def update_voice_hub_mirror(req: HubMirrorUpdateRequest) -> Dict[str, Any]:
    try:
        await asyncio.to_thread(config.set_hf_endpoint, req.hfEndpoint)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await asyncio.to_thread(model_hub.get_hub_catalog, False)


@router.post("/voice/hub/install/{item_id}")
async def install_voice_hub_item(item_id: str) -> Dict[str, Any]:
    try:
        job_id = model_hub.start_install_job(item_id)
        return {"job_id": job_id, "item_id": item_id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/voice/hub/repair/{item_id}")
async def repair_voice_hub_item(item_id: str) -> Dict[str, Any]:
    try:
        job_id = model_hub.start_repair_job(item_id)
        return {"job_id": job_id, "item_id": item_id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/voice/hub/cancel/{job_id}")
async def cancel_voice_hub_job(job_id: str) -> Dict[str, Any]:
    ok = model_hub.cancel_install_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"status": "cancelling", "job_id": job_id}


@router.delete("/voice/hub/weights/{item_id}")
async def delete_voice_hub_weights(item_id: str) -> Dict[str, Any]:
    try:
        if item_id == model_hub.QWEN_GPU_ITEM_ID:
            from app.services.qwen_tts.qwen_manager import QwenTTSManager
            await QwenTTSManager.shutdown()
        return await asyncio.to_thread(model_hub.delete_item_weights, item_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"Could not delete weights (file in use): {exc}")


@router.get("/voice/hub/jobs/{job_id}/events")
async def stream_voice_hub_job(job_id: str) -> StreamingResponse:
    job = model_hub.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def _gen() -> AsyncGenerator[str, None]:
        # Client disconnect must never cancel the underlying download job (only POST /cancel/{job_id} cancels).
        last_sig: Optional[tuple] = None
        try:
            while True:
                sig = (job.stage, job.percent, job.downloaded_mb, job.message, job.done, job.cancelled, job.error)
                if sig != last_sig:
                    last_sig = sig
                    payload = model_hub.serialize_hub_job(job)
                    if job.done and not job.error:
                        payload["catalog"] = await asyncio.to_thread(model_hub.get_hub_catalog, True)
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if job.done:
                    break
                await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/assets/models/lipsync-2d.onnx")
async def serve_lipsync_2d_model() -> FileResponse:
    """Serves the locally downloaded lipsync-2d ONNX weights strictly from WEIGHTS_DIR (404 otherwise)."""
    model_path = await asyncio.to_thread(model_hub.get_lipsync_2d_model_path)
    if not model_path:
        raise HTTPException(status_code=404, detail="lipsync-2d model is not installed.")
    return FileResponse(
        str(model_path),
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/assets/models/callable-lipsync/{subdir}/{filename}")
async def serve_callable_lipsync_asset(subdir: str, filename: str) -> FileResponse:
    """Serves locally downloaded callable-lipsync tiny/arkit assets strictly from WEIGHTS_DIR (404 otherwise)."""
    asset_path = await asyncio.to_thread(model_hub.get_callable_lipsync_asset_path, subdir, filename)
    if not asset_path:
        raise HTTPException(status_code=404, detail="callable-lipsync asset is not installed.")
    media_type = "application/json" if filename.endswith(".json") else "application/octet-stream"
    return FileResponse(
        str(asset_path),
        media_type=media_type,
        headers={"Cache-Control": "no-cache"},
    )
