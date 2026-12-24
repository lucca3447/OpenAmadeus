"""Isolated STA Windows UI Automation (UIA) sensor with IUIAutomationCacheRequest and per-HWND circuit breaker.

Invariants:
- Lazy/guarded Windows imports so Linux/macOS CI never fails.
- Dedicated single-thread STA executor (amadeus-uia) calling CoInitialize once.
- Batches properties via IUIAutomationCacheRequest (depth <= 4, max_nodes <= 64, max_chars <= 1600).
- Hard asyncio timeout (0.6 s) + per-HWND circuit breaker (2 consecutive timeouts -> 30 s cooldown).
- Applies redact_secrets() before any text leaves this module.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import logging
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from app.services.vision.privacy import is_sensitive_window_title, redact_secrets
from app.services.vision.window_sensor import get_active_window_title
from app.services.vision.world_state import compute_ax_hash

logger = logging.getLogger(__name__)

UIA_MAX_DEPTH = 4
UIA_MAX_NODES = 64
UIA_MAX_CHARS = 1600
UIA_TIMEOUT_SEC = 0.6
UIA_CIRCUIT_FAILS = 2
UIA_CIRCUIT_COOLDOWN_SEC = 30.0


@dataclass(frozen=True)
class UIASnapshot:
    ok: bool
    window_title: str
    hwnd: int
    ax_summary: str
    ax_hash: str
    node_count: int
    redacted_count: int
    timed_out: bool = False
    skipped_reason: Optional[str] = None


def is_uia_available() -> bool:
    if sys.platform != "win32":
        return False
    try:
        return (
            importlib.util.find_spec("comtypes") is not None
            and importlib.util.find_spec("uiautomation") is not None
        )
    except Exception:
        return False


def _get_foreground_hwnd() -> int:
    if sys.platform != "win32":
        return 0
    try:
        import ctypes

        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


class UIASensor:
    """Dedicated STA-thread UIA extractor with CacheRequest batching and per-HWND circuit breaker."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus-uia")
        self._cb_lock = threading.Lock()
        self._hwnd_timeouts: Dict[int, int] = {}
        self._hwnd_skip_until: Dict[int, float] = {}
        self._sta_initialized = False
        self._uia_client: Any = None
        self._cache_request: Any = None

    def _is_hwnd_tripped(self, hwnd: int) -> bool:
        if not hwnd:
            return False
        now = time.monotonic()
        with self._cb_lock:
            until = self._hwnd_skip_until.get(hwnd, 0.0)
            if until > now:
                return True
            if until > 0.0:
                self._hwnd_skip_until.pop(hwnd, None)
                self._hwnd_timeouts.pop(hwnd, None)
            return False

    def _record_hwnd_timeout(self, hwnd: int) -> None:
        if not hwnd:
            return
        with self._cb_lock:
            fails = self._hwnd_timeouts.get(hwnd, 0) + 1
            self._hwnd_timeouts[hwnd] = fails
            if fails >= UIA_CIRCUIT_FAILS:
                self._hwnd_skip_until[hwnd] = time.monotonic() + UIA_CIRCUIT_COOLDOWN_SEC
                logger.info("[UIA] Circuit breaker tripped for hwnd=%s (cooldown %ss)", hwnd, UIA_CIRCUIT_COOLDOWN_SEC)

    def _record_hwnd_success(self, hwnd: int) -> None:
        if not hwnd:
            return
        with self._cb_lock:
            self._hwnd_timeouts.pop(hwnd, None)
            self._hwnd_skip_until.pop(hwnd, None)

    def _ensure_sta_client(self) -> Tuple[Any, Any]:
        """Initializes COM STA + IUIAutomation + IUIAutomationCacheRequest once on the dedicated STA thread."""
        if not self._sta_initialized:
            import comtypes  # type: ignore[import-not-found]

            comtypes.CoInitialize()
            self._sta_initialized = True

        if self._uia_client is None:
            import comtypes.client  # type: ignore[import-not-found]

            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            client = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=uia_mod.IUIAutomation,
            )
            cache_req = client.CreateCacheRequest()
            # Batch Name (30005), ControlType (30003), AutomationId (30011), Value (30045)
            for prop_id in (30005, 30003, 30011, 30045):
                try:
                    cache_req.AddProperty(prop_id)
                except Exception:
                    pass
            try:
                cache_req.TreeScope = uia_mod.TreeScope_Element | uia_mod.TreeScope_Children
            except Exception:
                pass
            self._uia_client = client
            self._cache_request = cache_req

        return self._uia_client, self._cache_request

    def _extract_sync(self, hwnd: int, window_title: str) -> UIASnapshot:
        if not is_uia_available():
            return UIASnapshot(False, window_title, hwnd, "", "", 0, 0, skipped_reason="uia_unavailable")
        if not hwnd:
            return UIASnapshot(False, window_title, 0, "", "", 0, 0, skipped_reason="no_foreground_hwnd")

        try:
            client, cache_req = self._ensure_sta_client()
            root = client.ElementFromHandleBuildCache(hwnd, cache_req)
            if root is None:
                return UIASnapshot(False, window_title, hwnd, "", "", 0, 0, skipped_reason="empty_root")

            parts: List[str] = []
            seen: set[str] = set()
            nodes_visited = 0
            total_chars = 0

            queue: List[Tuple[Any, int]] = [(root, 0)]
            while queue and nodes_visited < UIA_MAX_NODES and total_chars < UIA_MAX_CHARS:
                elem, depth = queue.pop(0)
                nodes_visited += 1
                try:
                    name = str(getattr(elem, "CachedName", "") or "").strip()
                except Exception:
                    name = ""
                if name and len(name) >= 2 and name not in seen:
                    seen.add(name)
                    parts.append(name[:160])
                    total_chars += len(name[:160]) + 3

                if depth < UIA_MAX_DEPTH:
                    try:
                        children = elem.GetCachedChildren()
                        if children is not None:
                            count = min(int(children.Length), 16)
                            for i in range(count):
                                child = children.GetElement(i)
                                if child is not None:
                                    queue.append((child, depth + 1))
                    except Exception:
                        pass

            raw_summary = " | ".join(parts)[:UIA_MAX_CHARS]
            clean_summary, redacted_n = redact_secrets(raw_summary)
            return UIASnapshot(
                ok=bool(clean_summary),
                window_title=window_title,
                hwnd=hwnd,
                ax_summary=clean_summary,
                ax_hash=compute_ax_hash(f"{window_title}|{clean_summary}"),
                node_count=nodes_visited,
                redacted_count=redacted_n,
            )
        except Exception as exc:
            logger.debug("[UIA] extraction failed for hwnd=%s: %s", hwnd, exc)
            return UIASnapshot(False, window_title, hwnd, "", "", 0, 0, skipped_reason=type(exc).__name__)

    async def read_foreground(self, *, timeout_sec: float = UIA_TIMEOUT_SEC) -> UIASnapshot:
        """Reads foreground window UIA tree off the event loop with strict timeout and circuit breaker."""
        window_title = get_active_window_title() or ""
        is_sens, matched_rule = is_sensitive_window_title(window_title)
        if is_sens:
            return UIASnapshot(
                False,
                "",
                0,
                "",
                "",
                0,
                0,
                skipped_reason=f"sensitive:{matched_rule}",
            )

        hwnd = _get_foreground_hwnd()
        if self._is_hwnd_tripped(hwnd):
            return UIASnapshot(False, window_title, hwnd, "", "", 0, 0, skipped_reason="circuit_breaker")

        loop = asyncio.get_running_loop()
        try:
            snap = await asyncio.wait_for(
                loop.run_in_executor(self._executor, lambda: self._extract_sync(hwnd, window_title)),
                timeout=max(0.1, float(timeout_sec)),
            )
            self._record_hwnd_success(hwnd)
            return snap
        except asyncio.TimeoutError:
            self._record_hwnd_timeout(hwnd)
            return UIASnapshot(
                False,
                window_title,
                hwnd,
                "",
                "",
                0,
                0,
                timed_out=True,
                skipped_reason="timeout",
            )

    def shutdown(self) -> None:
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


uia_sensor = UIASensor()
