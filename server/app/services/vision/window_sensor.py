"""Optional Tier-3 active window title sensor (pure stdlib ctypes on Windows, safe no-op elsewhere)."""

from __future__ import annotations

import re
import sys
from typing import Optional

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def is_window_sensor_supported() -> bool:
    return sys.platform == "win32"


def get_active_window_title(max_chars: int = 180) -> Optional[str]:
    """Returns the foreground window title on Windows via Win32 user32, or None elsewhere."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return None
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = _CTRL_RE.sub(" ", buf.value).strip()
        if not title:
            return None
        return title[:max_chars]
    except Exception:
        return None
