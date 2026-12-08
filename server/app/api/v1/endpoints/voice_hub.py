"""FastAPI endpoints for the 1-Click Voice & STT Model Hub and VRAM management."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.services import voice_hub

router = APIRouter()


class UnloadVramRequest(BaseModel):
    idle_unload_minutes: Optional[int] = None


@router.get("/voice/hub/catalog")
async def get_voice_hub_catalog(force: bool = Query(default=False)) -> Dict[str, Any]:
    return await asyncio.to_thread(voice_hub.get_hub_catalog, force)


@router.post("/voice/hub/install/{item_id}")
async def install_voice_hub_item(item_id: str) -> Dict[str, Any]:
    try:
        job_id = voice_hub.start_install_job(item_id)
        return {"job_id": job_id, "item_id": item_id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/voice/hub/cancel/{job_id}")
async def cancel_voice_hub_job(job_id: str) -> Dict[str, Any]:
    ok = voice_hub.cancel_install_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Job nao encontrado.")
    return {"status": "cancelling", "job_id": job_id}


@router.delete("/voice/hub/weights/{item_id}")
async def delete_voice_hub_weights(item_id: str) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(voice_hub.delete_item_weights, item_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/voice/hub/unload-vram")
async def unload_vram_endpoint(req: Optional[UnloadVramRequest] = None) -> Dict[str, Any]:
    res = await voice_hub.unload_vram_workers()
    if req is not None and req.idle_unload_minutes is not None:
        res["idle_unload_minutes"] = voice_hub.set_idle_unload_minutes(req.idle_unload_minutes)
    else:
        res["idle_unload_minutes"] = voice_hub.get_idle_unload_minutes()
    return res


@router.get("/voice/hub/jobs/{job_id}/events")
async def stream_voice_hub_job(job_id: str) -> StreamingResponse:
    job = voice_hub.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job nao encontrado.")

    async def _gen() -> AsyncGenerator[str, None]:
        last_sig: Optional[tuple] = None
        while True:
            sig = (job.stage, job.percent, job.downloaded_mb, job.message, job.done, job.error)
            if sig != last_sig:
                last_sig = sig
                payload: Dict[str, Any] = {
                    "job_id": job.job_id,
                    "item_id": job.item_id,
                    "stage": job.stage,
                    "percent": job.percent,
                    "downloaded_mb": job.downloaded_mb,
                    "total_mb": job.total_mb,
                    "eta_s": job.eta_s,
                    "message": job.message,
                    "done": job.done,
                    "cancelled": job.cancelled,
                    "error": job.error,
                }
                if job.done and not job.error:
                    payload["catalog"] = await asyncio.to_thread(voice_hub.get_hub_catalog, True)
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if job.done:
                break
            await asyncio.sleep(0.2)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
