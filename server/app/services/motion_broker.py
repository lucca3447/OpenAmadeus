"""Unified 3D Motion & Face Broker for ``/api/avatars/vrm/motion/ws``.

Routes VRM audio windows to the highest-priority active neural motion/face provider:
1. ``face3d_lam`` — GPU Worker ``WS /v1/motion/ws`` (local or remote Colab, ``Authorization: Bearer``
   in handshake headers, never in query string; ``arkit_order: "apple"``, ``face_only=True``).
2. ``byo_nim`` — User-configured BYO-NIM gRPC endpoint (``AMADEUS_BYO_NIM_TARGET``, isolated
   outside desktop sidecar deps).
3. ``wav2arkit_cpu`` — Nível 2 CPU ONNX pack (``face_only=True``, ``arkit_52`` alphabetical order, 0 GB VRAM).
4. ``openani_1`` — Only when experimental opt-in is enabled & installed (body ``joints_61`` + ``arkit_52``).
5. ``none`` — frontend stays on ``callable-lipsync`` / 6-layer procedural engine.

Provides immediate, non-blocking fallback to ``wav2arkit_cpu`` (or ``none``) whenever the
upstream GPU Worker WS disconnects, fails auth, or times out.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse, urlunparse

from app.services.openani_manager import openani_manager as _default_openani_manager
from app.services.wav2arkit_service import (
    OUTPUT_FPS as WAV2ARKIT_FPS,
    Wav2ArkitService,
    wav2arkit_service as _default_wav2arkit_service,
)

logger = logging.getLogger("amadeus.motion_broker")

UPSTREAM_WS_TIMEOUT_SEC = 1.5
UPSTREAM_FALLBACK_COOLDOWN_SEC = 15.0


def http_to_ws_motion_url(base_url: str) -> str:
    """Converts an http(s):// GPU worker base URL to ws(s)://.../v1/motion/ws (never includes query/fragment)."""
    raw = (base_url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme == "https":
        ws_scheme = "wss"
    elif scheme == "http":
        ws_scheme = "ws"
    elif scheme in ("ws", "wss"):
        ws_scheme = scheme
    else:
        raise ValueError(f"Unsupported GPU worker URL scheme: {parsed.scheme!r}")
    if not parsed.netloc:
        raise ValueError(f"Invalid GPU worker URL (missing host): {raw!r}")
    base_path = parsed.path.rstrip("/")
    motion_path = base_path if base_path.endswith("/v1/motion/ws") else f"{base_path}/v1/motion/ws"
    return urlunparse((ws_scheme, parsed.netloc, motion_path, "", "", ""))


def _default_gpu_worker_endpoint() -> Tuple[str, str]:
    """Reads active GPU worker (base_url, bearer_token) from QwenTTSManager RAM config."""
    try:
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        remote_url, remote_token = QwenTTSManager.get_remote_config()
        if remote_url and QwenTTSManager.is_allowed_worker_url(remote_url):
            token = remote_token or (os.environ.get("AMADEUS_WORKER_TOKEN") or "").strip()
            return remote_url, token

        if QwenTTSManager.is_running_local():
            local_url = QwenTTSManager.resolve_target_url(qwen_mode="local")
            return local_url, QwenTTSManager.get_or_create_local_token()
    except Exception:
        pass
    return "", ""


class _AiohttpWsAdapter:
    """Thin adapter around aiohttp.ClientWebSocketResponse + ClientSession."""

    def __init__(self, session: Any, ws: Any) -> None:
        self._session = session
        self._ws = ws

    @property
    def closed(self) -> bool:
        return bool(getattr(self._ws, "closed", True))

    async def send_json(self, payload: Dict[str, Any]) -> None:
        await self._ws.send_json(payload)

    async def receive_json(self, *, timeout: float = UPSTREAM_WS_TIMEOUT_SEC) -> Dict[str, Any]:
        return await asyncio.wait_for(self._ws.receive_json(), timeout=timeout)

    async def close(self) -> None:
        try:
            await self._ws.close()
        except Exception:
            pass
        try:
            await self._session.close()
        except Exception:
            pass


async def _default_ws_connector(ws_url: str, headers: Dict[str, str], timeout_sec: float) -> _AiohttpWsAdapter:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=max(2.0, timeout_sec + 1.0), sock_connect=timeout_sec, sock_read=timeout_sec)
    session = aiohttp.ClientSession(timeout=timeout)
    try:
        ws = await session.ws_connect(ws_url, headers=headers, heartbeat=20.0)
        return _AiohttpWsAdapter(session, ws)
    except Exception:
        await session.close()
        raise


class MotionBroker:
    """Routes VRM motion WebSocket requests across GPU face3d (LAM), BYO-NIM, wav2arkit_cpu, and OpenANI-1."""

    def __init__(
        self,
        *,
        openani: Any = None,
        wav2arkit: Optional[Wav2ArkitService] = None,
        gpu_endpoint_resolver: Optional[Callable[[], Tuple[str, str]]] = None,
        ws_connector: Optional[Callable[[str, Dict[str, str], float], Awaitable[Any]]] = None,
        byo_nim_client: Any = None,
        upstream_timeout_sec: float = UPSTREAM_WS_TIMEOUT_SEC,
        fallback_cooldown_sec: float = UPSTREAM_FALLBACK_COOLDOWN_SEC,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._openani = openani if openani is not None else _default_openani_manager
        self._wav2arkit = wav2arkit if wav2arkit is not None else _default_wav2arkit_service
        self._gpu_endpoint_resolver = gpu_endpoint_resolver or _default_gpu_worker_endpoint
        self._ws_connector = ws_connector or _default_ws_connector
        self._byo_nim_client = byo_nim_client
        self._upstream_timeout_sec = max(0.1, float(upstream_timeout_sec))
        self._fallback_cooldown_sec = max(0.0, float(fallback_cooldown_sec))
        self._clock = clock_fn

        self._gpu_face3d_active = False
        self._upstream_ws: Any = None
        self._upstream_ws_url: str = ""
        self._upstream_lock = asyncio.Lock()
        self._upstream_cooldown_until: float = 0.0
        self._last_upstream_error: Optional[str] = None

    def set_gpu_face3d_active(self, active: bool) -> None:
        """Signals GPU face3d activation; immediately unloads CPU wav2arkit to save RAM."""
        self._gpu_face3d_active = bool(active)
        if self._gpu_face3d_active:
            self._upstream_cooldown_until = 0.0
            self._last_upstream_error = None
            self._wav2arkit.unload()

    def on_vrm_inactive(self) -> None:
        """Releases CPU wav2arkit weights immediately when leaving VRM 3D mode."""
        self._wav2arkit.unload()

    async def close_upstream_ws(self) -> None:
        """Closes any open upstream GPU Worker WebSocket connection cleanly."""
        async with self._upstream_lock:
            ws = self._upstream_ws
            self._upstream_ws = None
            self._upstream_ws_url = ""
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    def _has_gpu_face3d_candidate(self) -> bool:
        if self._clock() < self._upstream_cooldown_until:
            return False
        if self._gpu_face3d_active:
            return True
        url, _ = self._gpu_endpoint_resolver()
        return bool(url)

    def _has_byo_nim(self) -> bool:
        if self._byo_nim_client is not None:
            return True
        return bool((os.environ.get("AMADEUS_BYO_NIM_TARGET") or "").strip())

    def _is_openani_active(self, oa_status: Dict[str, Any]) -> bool:
        return (
            bool(oa_status.get("installed"))
            and str(oa_status.get("mode") or "off") != "off"
            and str(oa_status.get("recommended_device") or "disabled") != "disabled"
        )

    def resolve_active_provider(self) -> str:
        if self._has_gpu_face3d_candidate():
            return "face3d_lam"
        if self._has_byo_nim():
            return "byo_nim"
        if self._wav2arkit.is_installed():
            return "wav2arkit_cpu"
        oa_status = self._openani.status_snapshot()
        if self._is_openani_active(oa_status):
            return "openani_1"
        return "none"

    def status_snapshot(self) -> Dict[str, Any]:
        oa_status = self._openani.status_snapshot()
        w2a_status = self._wav2arkit.status_snapshot()
        gpu_url, _ = self._gpu_endpoint_resolver()
        provider = self.resolve_active_provider()
        providers = {
            "face3d_lam": {
                "configured": bool(gpu_url) or self._gpu_face3d_active,
                "connected": self._upstream_ws is not None and not getattr(self._upstream_ws, "closed", True),
                "in_cooldown": self._clock() < self._upstream_cooldown_until,
                "last_error": self._last_upstream_error,
            },
            "byo_nim": {
                "configured": self._has_byo_nim(),
                "target": (os.environ.get("AMADEUS_BYO_NIM_TARGET") or "").strip() or None,
            },
            "wav2arkit_cpu": w2a_status,
            "openani_1": oa_status,
        }

        if provider == "face3d_lam":
            return {
                "installed": True,
                "running": True,
                "mode": "gpu",
                "recommended_device": "gpu",
                "locked_device": "gpu",
                "active_provider": "face3d_lam",
                "face_only": True,
                "arkit_order": "apple",
                "providers": providers,
            }

        if provider == "byo_nim":
            return {
                "installed": True,
                "running": True,
                "mode": "gpu",
                "recommended_device": "gpu",
                "locked_device": "gpu",
                "active_provider": "byo_nim",
                "face_only": True,
                "arkit_order": "apple",
                "providers": providers,
            }

        if provider == "wav2arkit_cpu":
            return {
                "installed": True,
                "running": bool(w2a_status.get("loaded")),
                "mode": "cpu",
                "recommended_device": "cpu",
                "locked_device": "cpu",
                "active_provider": "wav2arkit_cpu",
                "face_only": True,
                "arkit_order": "alphabetical",
                "providers": providers,
            }

        if provider == "openani_1":
            return {
                **oa_status,
                "active_provider": "openani_1",
                "face_only": False,
                "arkit_order": "apple",
                "providers": providers,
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
            "providers": providers,
        }

    async def _ensure_upstream_ws(self) -> Any:
        base_url, token = self._gpu_endpoint_resolver()
        if not base_url:
            raise ConnectionError("GPU worker URL is not configured.")
        ws_url = http_to_ws_motion_url(base_url)
        headers: Dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        async with self._upstream_lock:
            if (
                self._upstream_ws is not None
                and not getattr(self._upstream_ws, "closed", True)
                and self._upstream_ws_url == ws_url
            ):
                return self._upstream_ws
            if self._upstream_ws is not None:
                try:
                    await self._upstream_ws.close()
                except Exception:
                    pass
                self._upstream_ws = None

            ws = await self._ws_connector(ws_url, headers, self._upstream_timeout_sec)
            # Consume initial server status handshake frame if emitted immediately
            try:
                greeting = await ws.receive_json(timeout=min(0.5, self._upstream_timeout_sec))
                if isinstance(greeting, dict) and greeting.get("type") == "error":
                    await ws.close()
                    raise RuntimeError(str(greeting.get("detail") or "GPU face3d error"))
            except asyncio.TimeoutError:
                pass
            self._upstream_ws = ws
            self._upstream_ws_url = ws_url
            return ws

    async def _infer_via_gpu_face3d(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        ws = await self._ensure_upstream_ws()
        await ws.send_json(msg)
        resp = await ws.receive_json(timeout=self._upstream_timeout_sec)
        if not isinstance(resp, dict) or resp.get("type") != "pose_frames":
            detail = resp.get("detail") if isinstance(resp, dict) else "Invalid GPU face3d response"
            raise RuntimeError(str(detail or "GPU face3d returned non-pose_frames response"))
        resp.setdefault("provider", "face3d_lam")
        resp.setdefault("face_only", True)
        resp.setdefault("arkit_order", "apple")
        self._wav2arkit.unload()
        return resp

    async def _trip_upstream_fallback(self, exc: Exception) -> None:
        self._last_upstream_error = str(exc)[:200]
        self._gpu_face3d_active = False
        if self._fallback_cooldown_sec > 0:
            self._upstream_cooldown_until = self._clock() + self._fallback_cooldown_sec
        logger.warning("GPU face3d WS failed (%s); falling back transparently.", self._last_upstream_error)
        await self.close_upstream_ws()

    async def _infer_via_byo_nim(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        client = self._byo_nim_client
        if client is None:
            raise RuntimeError("BYO-NIM client is not initialized in sidecar (runs via gpu_worker).")
        pcm_b64 = str(msg.get("pcm24k_b64") or "")
        turn_id = str(msg.get("turn_id") or "")
        clock_ms = float(msg.get("audio_clock_ms") or 0.0)
        return await asyncio.to_thread(
            client.process_audio_window,
            pcm_b64,
            turn_id=turn_id,
            start_clock_ms=clock_ms,
        )

    async def _infer_local_fallback(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        if self._wav2arkit.is_installed():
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

        oa_status = self._openani.status_snapshot()
        if self._is_openani_active(oa_status):
            result = await self._openani.infer_audio_window(msg)
            if isinstance(result, dict):
                result.setdefault("provider", "openani_1")
                result.setdefault("face_only", False)
                result.setdefault("arkit_order", "apple")
            return result

        return {
            "type": "error",
            "detail": "No neural 3D motion or face provider is active.",
            "active_provider": "none",
        }

    async def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        self._wav2arkit.cancel(turn_id=turn_id, barge_in_nonce=barge_in_nonce)
        if self._upstream_ws is not None and not getattr(self._upstream_ws, "closed", True):
            try:
                await self._upstream_ws.send_json(
                    {"type": "cancel", "turn_id": turn_id, "barge_in_nonce": int(barge_in_nonce or 0)}
                )
            except Exception:
                await self.close_upstream_ws()
        try:
            await self._openani.cancel(turn_id=turn_id, barge_in_nonce=barge_in_nonce)
        except Exception:
            pass

    async def infer_audio_window(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        provider = self.resolve_active_provider()
        if provider == "face3d_lam":
            try:
                return await self._infer_via_gpu_face3d(msg)
            except Exception as exc:
                await self._trip_upstream_fallback(exc)
                return await self._infer_local_fallback(msg)

        if provider == "byo_nim":
            try:
                return await self._infer_via_byo_nim(msg)
            except Exception as exc:
                logger.warning("BYO-NIM failed (%s); falling back transparently.", exc)
                return await self._infer_local_fallback(msg)

        return await self._infer_local_fallback(msg)


motion_broker = MotionBroker()
