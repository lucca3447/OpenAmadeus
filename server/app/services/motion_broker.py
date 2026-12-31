"""Unified 3D Motion & Face Broker for ``/api/avatars/vrm/motion/ws``.

Routes VRM audio windows to the active neural motion/face provider without coupling the
WebSocket endpoint directly to a single backend:
1. ``openani_1`` — when explicitly enabled & installed (body ``joints_61`` + ``arkit_52``, Apple order).
2. ``wav2arkit_cpu`` — Nível 2 CPU ONNX pack (``face_only=True``, ``arkit_52`` alphabetical order, 0 GB VRAM).
3. ``none`` — frontend stays on ``callable-lipsync`` / 6-layer procedural engine.

Also coordinates mutual exclusion: activating GPU ``face3d`` or closing VRM sessions
unloads ``wav2arkit_cpu`` promptly so RAM stays bounded.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

from app.services.openani_manager import openani_manager as _default_openani_manager
from app.services.wav2arkit_service import (
    OUTPUT_FPS as WAV2ARKIT_FPS,
    Wav2ArkitService,
    wav2arkit_service as _default_wav2arkit_service,
)


class MotionBroker:
    """Routes VRM motion WebSocket requests across OpenANI-1 and wav2arkit_cpu."""

    def __init__(
        self,
        *,
        openani: Any = None,
        wav2arkit: Optional[Wav2ArkitService] = None,
    ) -> None:
        self._openani = openani if openani is not None else _default_openani_manager
        self._wav2arkit = wav2arkit if wav2arkit is not None else _default_wav2arkit_service
        self._gpu_face3d_active = False

    def set_gpu_face3d_active(self, active: bool) -> None:
        """Signals GPU face3d activation; immediately unloads CPU wav2arkit to save RAM."""
        self._gpu_face3d_active = bool(active)
        if self._gpu_face3d_active:
            self._wav2arkit.unload()

    def on_vrm_inactive(self) -> None:
        """Releases CPU wav2arkit weights immediately when leaving VRM 3D mode."""
        self._wav2arkit.unload()

    def _is_openani_active(self, oa_status: Dict[str, Any]) -> bool:
        return (
            bool(oa_status.get("installed"))
            and str(oa_status.get("mode") or "off") != "off"
            and str(oa_status.get("recommended_device") or "disabled") != "disabled"
        )

    def resolve_active_provider(self) -> str:
        oa_status = self._openani.status_snapshot()
        if self._is_openani_active(oa_status):
            return "openani_1"
        if not self._gpu_face3d_active and self._wav2arkit.is_installed():
            return "wav2arkit_cpu"
        return "none"

    def status_snapshot(self) -> Dict[str, Any]:
        oa_status = self._openani.status_snapshot()
        w2a_status = self._wav2arkit.status_snapshot()

        if self._is_openani_active(oa_status):
            return {
                **oa_status,
                "active_provider": "openani_1",
                "face_only": False,
                "arkit_order": "apple",
                "providers": {
                    "openani_1": oa_status,
                    "wav2arkit_cpu": w2a_status,
                },
            }

        if not self._gpu_face3d_active and bool(w2a_status.get("installed")):
            return {
                "installed": True,
                "running": bool(w2a_status.get("loaded")),
                "mode": "cpu",
                "recommended_device": "cpu",
                "locked_device": "cpu",
                "active_provider": "wav2arkit_cpu",
                "face_only": True,
                "arkit_order": "alphabetical",
                "providers": {
                    "openani_1": oa_status,
                    "wav2arkit_cpu": w2a_status,
                },
            }

        return {
            **oa_status,
            "installed": False,
            "running": False,
            "mode": "off",
            "recommended_device": "disabled",
            "locked_device": None,
            "active_provider": "none",
            "face_only": False,
            "arkit_order": "alphabetical",
            "providers": {
                "openani_1": oa_status,
                "wav2arkit_cpu": w2a_status,
            },
        }

    async def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        self._wav2arkit.cancel(turn_id=turn_id, barge_in_nonce=barge_in_nonce)
        try:
            await self._openani.cancel(turn_id=turn_id, barge_in_nonce=barge_in_nonce)
        except Exception:
            pass

    async def infer_audio_window(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        provider = self.resolve_active_provider()
        if provider == "openani_1":
            result = await self._openani.infer_audio_window(msg)
            if isinstance(result, dict):
                result.setdefault("provider", "openani_1")
                result.setdefault("face_only", False)
                result.setdefault("arkit_order", "apple")
            return result

        if provider == "wav2arkit_cpu":
            pcm_b64 = str(msg.get("pcm24k_b64") or "")
            turn_id = str(msg.get("turn_id") or "")
            clock_ms = float(msg.get("audio_clock_ms") or 0.0)
            frames = await asyncio.to_thread(
                self._wav2arkit.infer_pcm24k_b64,
                pcm_b64,
                turn_id=turn_id or None,
            )
            return {
                "type": "pose_frames",
                "provider": "wav2arkit_cpu",
                "face_only": True,
                "arkit_order": "alphabetical",
                "turn_id": turn_id,
                "start_clock_ms": clock_ms,
                "fps": WAV2ARKIT_FPS,
                "arkit_52": frames,
            }

        return {
            "type": "error",
            "detail": "No neural 3D motion or face provider is active.",
            "active_provider": "none",
        }


motion_broker = MotionBroker()
