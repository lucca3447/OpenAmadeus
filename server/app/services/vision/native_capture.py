"""Single-owner Windows native screen capture (dxcam DXGI primary + windows-cap WGC fallback).

Invariants:
- Lazy/guarded Windows imports so Linux/macOS CI never fails on import.
- Pre-capture privacy gate via is_sensitive_window_title() BEFORE touching any pixels.
- Serialized by a single Lock on a dedicated 1-worker executor (never blocks FastAPI loop).
- Resilient DXGI recovery: handles DXGI_ERROR_ACCESS_LOST, None frames, UAC, screen lock,
  and resolution/HDR changes by releasing/recreating dxcam cleanly and falling back to windows-cap.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import io
import logging
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from app.services.vision.privacy import is_sensitive_window_title
from app.services.vision.window_sensor import get_active_window_title
from app.services.vision.world_state import compute_dhash, world_state_buffer

logger = logging.getLogger(__name__)

_DXGI_RECOVERY_COOLDOWN_SEC = 15.0
_MAX_CONSECUTIVE_DXGI_FAILURES = 2


@dataclass
class CapturedScreenFrame:
    rgb: np.ndarray
    jpeg_bytes: bytes
    width: int
    height: int
    dhash: Optional[int]
    backend: str  # "dxcam" | "windows_cap"
    window_title: str
    captured_at: float


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def is_dxcam_available() -> bool:
    return sys.platform == "win32" and _has_module("dxcam")


def is_windows_cap_available() -> bool:
    return sys.platform == "win32" and _has_module("windows_cap")


def is_native_capture_supported() -> bool:
    return sys.platform == "win32" and (is_dxcam_available() or is_windows_cap_available())


def _encode_rgb_to_jpeg(rgb: np.ndarray, max_width: int = 1024, quality: int = 78) -> Tuple[bytes, int, int]:
    img = Image.fromarray(rgb, mode="RGB")
    w, h = img.size
    if max_width > 0 and w > max_width:
        nh = max(1, int(round(h * (max_width / float(w)))))
        img = img.resize((max_width, nh), Image.Resampling.BILINEAR)
        w, h = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=max(40, min(95, int(quality))), optimize=True)
    return buf.getvalue(), w, h


def _is_dxgi_lost_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in (
            "dxgi_error_access_lost",
            "access_lost",
            "0x887a0026",
            "device_removed",
            "device_reset",
            "desktop",
            "uac",
            "duplicate",
            "resolution",
        )
    )


class NativeScreenCapture:
    """Thread-safe single owner of Windows screen capture (DXGI primary, WGC fallback)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus-screen-cap")
        self._dxcam_camera: Any = None
        self._dxgi_failures: int = 0
        self._dxgi_cooldown_until: float = 0.0
        self._last_backend: str = "none"
        self._last_error: Optional[str] = None

    def status(self) -> Dict[str, Any]:
        dxcam_ok = is_dxcam_available()
        wcap_ok = is_windows_cap_available()
        supported = sys.platform == "win32" and (dxcam_ok or wcap_ok)
        primary = "dxcam" if dxcam_ok else ("windows_cap" if wcap_ok else "none")
        return {
            "supported": supported,
            "owner": "sidecar_native" if supported else "browser_fallback",
            "backend": self._last_backend if self._last_backend != "none" else primary,
            "dxcamAvailable": dxcam_ok,
            "windowsCapAvailable": wcap_ok,
            "lastError": self._last_error,
        }

    def _release_dxcam_locked(self) -> None:
        cam = self._dxcam_camera
        self._dxcam_camera = None
        if cam is None:
            return
        try:
            if hasattr(cam, "is_capturing") and cam.is_capturing:
                cam.stop()
        except Exception:
            pass
        try:
            if hasattr(cam, "release"):
                cam.release()
        except Exception:
            pass

    def _ensure_dxcam_locked(self) -> Any:
        if self._dxcam_camera is not None:
            return self._dxcam_camera
        import dxcam  # type: ignore[import-not-found]

        self._dxcam_camera = dxcam.create(output_color="RGB")
        return self._dxcam_camera

    def _grab_dxcam_locked(self) -> Optional[np.ndarray]:
        if not is_dxcam_available():
            return None
        now = time.monotonic()
        if now < self._dxgi_cooldown_until:
            return None

        for attempt in range(2):
            try:
                cam = self._ensure_dxcam_locked()
                frame = cam.grab()
                if frame is None:
                    # DXGI returns None when the desktop hasn't flipped or during UAC/lock transitions.
                    self._dxgi_failures += 1
                    if self._dxgi_failures >= _MAX_CONSECUTIVE_DXGI_FAILURES:
                        self._release_dxcam_locked()
                        self._dxgi_cooldown_until = now + _DXGI_RECOVERY_COOLDOWN_SEC
                    return None
                arr = np.asarray(frame, dtype=np.uint8)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    self._dxgi_failures = 0
                    self._last_error = None
                    return arr[:, :, :3]
                return None
            except Exception as exc:
                self._last_error = f"dxcam:{type(exc).__name__}"
                self._release_dxcam_locked()
                if attempt == 0 and _is_dxgi_lost_error(exc):
                    # One immediate clean recreate on DXGI_ERROR_ACCESS_LOST / resolution change
                    logger.info("[NativeCapture] DXGI access lost; recreating dxcam handle.")
                    continue
                self._dxgi_failures += 1
                self._dxgi_cooldown_until = now + _DXGI_RECOVERY_COOLDOWN_SEC
                return None
        return None

    def _grab_windows_cap_locked(self) -> Optional[np.ndarray]:
        if not is_windows_cap_available():
            return None
        try:
            import windows_cap  # type: ignore[import-not-found]

            raw = None
            if hasattr(windows_cap, "capture_screen"):
                raw = windows_cap.capture_screen()
            elif hasattr(windows_cap, "capture_primary_monitor"):
                raw = windows_cap.capture_primary_monitor()
            elif hasattr(windows_cap, "ScreenCapture"):
                cap = windows_cap.ScreenCapture()
                try:
                    raw = cap.grab() if hasattr(cap, "grab") else cap.capture()
                finally:
                    if hasattr(cap, "close"):
                        cap.close()
            if raw is None:
                return None
            if isinstance(raw, Image.Image):
                return np.asarray(raw.convert("RGB"), dtype=np.uint8)
            arr = np.asarray(raw, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 4:
                # WGC commonly returns BGRA
                return arr[:, :, [2, 1, 0]]
            if arr.ndim == 3 and arr.shape[2] == 3:
                return arr
            return None
        except Exception as exc:
            self._last_error = f"windows_cap:{type(exc).__name__}"
            logger.debug("[NativeCapture] windows_cap fallback error: %s", exc)
            return None

    def capture_sync(
        self,
        *,
        max_width: int = 1024,
        quality: int = 78,
        skip_privacy_check: bool = False,
    ) -> Optional[CapturedScreenFrame]:
        """Captures a single screen frame synchronously after enforcing pre-capture privacy rules."""
        win_title = get_active_window_title() or ""
        if not skip_privacy_check:
            is_sens, matched_rule = is_sensitive_window_title(win_title)
            if is_sens:
                world_state_buffer.update_attention_gate(
                    sensitive_window=True,
                    sensitive_rule=matched_rule or "sensitive",
                )
                return None
            world_state_buffer.update_attention_gate(sensitive_window=False)

        with self._lock:
            rgb = self._grab_dxcam_locked()
            backend = "dxcam"
            if rgb is None:
                rgb = self._grab_windows_cap_locked()
                backend = "windows_cap"
            if rgb is None:
                return None
            self._last_backend = backend

        jpeg_bytes, w, h = _encode_rgb_to_jpeg(rgb, max_width=max_width, quality=quality)
        dhash = compute_dhash(jpeg_bytes)
        return CapturedScreenFrame(
            rgb=rgb,
            jpeg_bytes=jpeg_bytes,
            width=w,
            height=h,
            dhash=dhash,
            backend=backend,
            window_title=win_title,
            captured_at=time.time(),
        )

    async def capture_async(
        self,
        *,
        max_width: int = 1024,
        quality: int = 78,
        skip_privacy_check: bool = False,
    ) -> Optional[CapturedScreenFrame]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.capture_sync(
                max_width=max_width,
                quality=quality,
                skip_privacy_check=skip_privacy_check,
            ),
        )

    def shutdown(self) -> None:
        with self._lock:
            self._release_dxcam_locked()
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


native_screen_capture = NativeScreenCapture()
