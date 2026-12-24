"""Zero-token desktop sensors (OS media playback + fullscreen game detection) & VRAM release."""

from __future__ import annotations

import asyncio
import gc
from typing import Any, Dict, List

from fastapi import APIRouter, Query

from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.local_stt import LocalSTTService
from app.services.qwen_tts.qwen_manager import QwenTTSManager
from app.services.rvc.rvc_manager import RVCManager
from app.services.sensors.game_sensor import query_game_mode
from app.services.sensors.media_sensor import format_now_playing, query_media_context
from app.services.vision.world_state import world_state_buffer
from app.services.vram_profile import vram_coordinator

router = APIRouter()


@router.get("/sensors/context")
async def get_sensors_context(
    include_busy: bool = Query(default=True),
    include_media: bool = Query(default=True),
) -> Dict[str, Any]:
    """Returns zero-token game-mode (SHQueryUserNotificationState) and media metadata."""
    game_mode = await asyncio.to_thread(query_game_mode, include_busy)
    vram_coordinator.set_game_mode(bool(game_mode.get("active")))
    world_state_buffer.update_attention_gate(
        game_mode_active=bool(game_mode.get("active")),
        game_state=str(game_mode.get("state") or "normal"),
    )
    if include_media:
        media = await asyncio.to_thread(query_media_context)
    else:
        media = {
            "supported": False,
            "source": "disabled",
            "status": "stopped",
            "title": None,
            "artist": None,
            "album": None,
            "app": None,
        }
    return {
        "gameMode": game_mode,
        "media": media,
        "nowPlaying": format_now_playing(media),
    }


@router.post("/sensors/release-vram")
async def release_vram_for_game_mode() -> Dict[str, Any]:
    """Proactively unloads all local GPU/RAM audio engines when a fullscreen game starts."""
    vram_coordinator.set_game_mode(True)
    world_state_buffer.update_attention_gate(game_mode_active=True, game_state="d3d_fullscreen")
    unloaded: List[str] = []

    if await QwenTTSManager.shutdown():
        unloaded.append("qwen3_local")

    # RVCManager.shutdown() is synchronous and idempotent
    had_rvc = await RVCManager.is_worker_healthy()
    await asyncio.to_thread(RVCManager.shutdown)
    if had_rvc:
        unloaded.append("rvc")

    if await asyncio.to_thread(LocalSTTService.unload):
        unloaded.append("local_stt")

    if await asyncio.to_thread(KokoroTTSManager.unload):
        unloaded.append("kokoro")

    gc.collect()
    return {"status": "ok", "unloaded": unloaded}
