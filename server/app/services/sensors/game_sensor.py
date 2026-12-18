"""Windows fullscreen game / D3D auto-pause sensor via Win32 SHQueryUserNotificationState (zero external deps)."""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional

from app.services.vision.window_sensor import get_active_window_title

QUNS_NOT_PRESENT = 1
QUNS_BUSY = 2
QUNS_RUNNING_D3D_FULL_SCREEN = 3
QUNS_PRESENTATION_MODE = 4
QUNS_ACCEPTS_NOTIFICATIONS = 5
QUNS_QUIET_TIME = 6
QUNS_APP = 7

QUNS_LABELS: Dict[int, str] = {
    QUNS_NOT_PRESENT: "not_present",
    QUNS_BUSY: "fullscreen_busy",
    QUNS_RUNNING_D3D_FULL_SCREEN: "d3d_fullscreen",
    QUNS_PRESENTATION_MODE: "presentation",
    QUNS_ACCEPTS_NOTIFICATIONS: "normal",
    QUNS_QUIET_TIME: "quiet_time",
    QUNS_APP: "store_app",
}


def _is_self_window(title: Optional[str]) -> bool:
    if not title:
        return False
    low = title.strip().lower()
    return "openamadeus" in low or "amadeus companion" in low


def classify_quns_state(
    state_code: int,
    *,
    foreground_title: Optional[str] = None,
    include_busy: bool = True,
) -> Dict[str, Any]:
    """Classifies a Win32 QUERY_USER_NOTIFICATION_STATE integer into a normalized snapshot."""
    label = QUNS_LABELS.get(state_code, "unknown")
    is_self = _is_self_window(foreground_title)

    if state_code == QUNS_RUNNING_D3D_FULL_SCREEN:
        active = True
    elif state_code in (QUNS_BUSY, QUNS_PRESENTATION_MODE):
        active = bool(include_busy) and not is_self
    else:
        active = False

    return {
        "supported": True,
        "active": active,
        "state": label,
        "stateCode": int(state_code),
    }


def query_game_mode(include_busy: bool = True) -> Dict[str, Any]:
    """Queries Win32 SHQueryUserNotificationState; safe no-op on non-Windows platforms."""
    if sys.platform != "win32":
        return {
            "supported": False,
            "active": False,
            "state": "unsupported",
            "stateCode": 0,
        }
    try:
        import ctypes

        state = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        if hr != 0:
            return {
                "supported": True,
                "active": False,
                "state": "error",
                "stateCode": int(hr),
            }
        fg_title = get_active_window_title()
        return classify_quns_state(
            int(state.value),
            foreground_title=fg_title,
            include_busy=include_busy,
        )
    except Exception:
        return {
            "supported": False,
            "active": False,
            "state": "error",
            "stateCode": 0,
        }
