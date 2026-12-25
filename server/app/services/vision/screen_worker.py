"""Canal A asynchronous CPU Screen Perception Worker (opt-in, 0 GB VRAM).

Pipeline order (zero-token first):
1. Attention Gate & privacy pre-check (game_mode_active pauses capture; sensitive window skips).
2. Windows UI Automation (IUIAutomationCacheRequest in isolated STA thread, timeout 0.6 s).
   - If UIA yields rich text and AX hash is unchanged -> 0 capture, 0 OCR, 0 VLM!
3. Single-owner native capture (dxcam DXGI -> windows-cap WGC) + dHash gate.
4. CPU OCR fallback (winrt-Windows.Media.Ocr primary -> opt-in RapidOCR PP-OCRv5).
5. Updates WorldStateBuffer in RAM (never blocks voice/chat hot path).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from app.services.vision.native_capture import native_screen_capture
from app.services.vision.ocr_service import ocr_service
from app.services.vision.privacy import is_sensitive_window_title
from app.services.vision.uia_sensor import is_uia_available, uia_sensor
from app.services.vision.window_sensor import get_active_window_title
from app.services.vision.world_state import (
    SCREEN_DHASH_THRESHOLD,
    hamming_distance,
    world_state_buffer,
)

logger = logging.getLogger(__name__)

MIN_UIA_USEFUL_CHARS = 24
DEFAULT_TICK_INTERVAL_SEC = 2.0


class ScreenPerceptionWorker:
    """Opt-in background Canal A worker updating WorldStateBuffer in CPU (0 GB VRAM)."""

    def __init__(self, interval_sec: float = DEFAULT_TICK_INTERVAL_SEC) -> None:
        self._interval_sec = max(0.75, float(interval_sec))
        self._enabled: bool = False
        self._paused: bool = False
        self._session_id: str = "_default"
        self._task: Optional[asyncio.Task[None]] = None
        self._last_dhash: Optional[int] = None
        self._last_ax_hash: str = ""
        self._last_window: str = ""
        self._ticks_total: int = 0
        self._ocr_runs: int = 0
        self._uia_runs: int = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def paused(self) -> bool:
        return self._paused

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "paused": self._paused,
            "sessionId": self._session_id,
            "intervalSec": self._interval_sec,
            "ticksTotal": self._ticks_total,
            "uiaRuns": self._uia_runs,
            "ocrRuns": self._ocr_runs,
        }

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        paused: Optional[bool] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if session_id:
            self._session_id = session_id.strip() or "_default"
        if paused is not None:
            self._paused = bool(paused)
            world_state_buffer.update_attention_gate(user_paused=self._paused)
        if enabled is not None:
            want = bool(enabled)
            if want and not self._enabled:
                self._enabled = True
                self._ensure_task()
            elif not want and self._enabled:
                self._enabled = False
                self._cancel_task()
        return self.status()

    def _ensure_task(self) -> None:
        if self._task is not None and not self._task.done():
            return
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._run_loop(), name="amadeus-canal-a")
        except RuntimeError:
            # No running loop (e.g. sync unit tests)
            self._task = None

    def _cancel_task(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    async def run_once(self, *, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Executes one Canal A zero-token perception step (safe to call directly in tests)."""
        sid = (session_id or self._session_id or "_default").strip() or "_default"
        self._ticks_total += 1

        # 1. Attention gate: pause capture completely during fullscreen games or user pause
        att = world_state_buffer.get_attention_gate()
        if self._paused or att.get("user_paused") or att.get("game_mode_active"):
            return {"status": "paused", "reason": att.get("suppressReason") or "paused"}

        # 1b. Cooperative voice yield: skip UIA/capture/OCR during active voice STT/TTS bursts
        if world_state_buffer.is_voice_busy():
            return {"status": "yielded_voice_busy"}

        # 2. Pre-capture privacy filter (before touching pixels or UIA)
        win_title = await asyncio.to_thread(get_active_window_title) or ""
        is_sens, rule = is_sensitive_window_title(win_title)
        if is_sens:
            world_state_buffer.update_attention_gate(sensitive_window=True, sensitive_rule=rule or "sensitive")
            return {"status": "privacy_blocked", "rule": rule}
        world_state_buffer.update_attention_gate(sensitive_window=False)

        window_changed = bool(win_title and self._last_window and win_title != self._last_window)
        if win_title:
            self._last_window = win_title

        # 3. Windows UI Automation first (zero pixels, zero tokens)
        uia_text = ""
        uia_hash = ""
        if is_uia_available():
            self._uia_runs += 1
            uia_snap = await uia_sensor.read_foreground()
            if uia_snap.ok and len(uia_snap.ax_summary) >= MIN_UIA_USEFUL_CHARS:
                uia_text = uia_snap.ax_summary
                uia_hash = uia_snap.ax_hash
                if uia_hash == self._last_ax_hash and not window_changed:
                    return {"status": "unchanged_uia", "window": win_title}
                self._last_ax_hash = uia_hash
                changed, rev = world_state_buffer.update_screen_digest(
                    sid,
                    window_title=win_title,
                    ax_summary=uia_text,
                    ax_hash=uia_hash,
                    source="uia",
                )
                return {"status": "updated_uia" if changed else "unchanged_uia", "revision": rev, "window": win_title}

        # 4. Fallback to single-owner native capture + dHash + WinRT OCR (or RapidOCR opt-in)
        frame = await native_screen_capture.capture_async(max_width=1024, quality=76)
        if frame is None:
            if win_title:
                world_state_buffer.update_screen_digest(sid, window_title=win_title, source="window_only")
            return {"status": "no_frame", "window": win_title}

        if (
            not window_changed
            and frame.dhash is not None
            and self._last_dhash is not None
            and hamming_distance(self._last_dhash, frame.dhash) <= SCREEN_DHASH_THRESHOLD
        ):
            return {"status": "unchanged_dhash", "window": win_title}

        self._last_dhash = frame.dhash
        self._ocr_runs += 1
        ocr_res = await ocr_service.recognize_async(frame.rgb)
        if ocr_res.ok:
            changed, rev = world_state_buffer.update_screen_digest(
                sid,
                window_title=win_title or frame.window_title,
                ax_summary=uia_text,
                ocr_text=ocr_res.text,
                dhash=frame.dhash,
                source=ocr_res.backend,
            )
            return {
                "status": "updated_ocr" if changed else "unchanged_ocr",
                "backend": ocr_res.backend,
                "revision": rev,
                "window": win_title,
            }

        changed, rev = world_state_buffer.update_screen_digest(
            sid,
            window_title=win_title or frame.window_title,
            ax_summary=uia_text,
            dhash=frame.dhash,
            source="window_only",
        )
        return {"status": "updated_window_only" if changed else "unchanged", "revision": rev, "window": win_title}

    async def _run_loop(self) -> None:
        while self._enabled:
            t0 = time.monotonic()
            try:
                await self.run_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("[CanalA] tick error: %s", exc)
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.25, self._interval_sec - elapsed))

    async def shutdown(self) -> None:
        self._enabled = False
        self._cancel_task()
        native_screen_capture.shutdown()
        uia_sensor.shutdown()
        ocr_service.shutdown()


screen_perception_worker = ScreenPerceptionWorker()
