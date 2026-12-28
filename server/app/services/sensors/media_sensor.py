"""Zero-token OS media metadata sensor: Windows SMTC, Linux MPRIS (playerctl), macOS (media-control)."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional

from app.services.vision.privacy import is_sensitive_window_title

logger = logging.getLogger(__name__)

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_CACHE_TTL_SEC = 5.0
_TIMEOUT_GRACE_SEC = 30.0
_WIN_SMTC_TIMEOUT_SEC = 4.5
_cache_lock = threading.Lock()
_cached_at = 0.0
_cached_snapshot: Optional[Dict[str, Any]] = None

_WIN_SMTC_PS = (
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;"
    "$OutputEncoding = [System.Text.Encoding]::UTF8;"
    "Add-Type -AssemblyName System.Runtime.WindowsRuntime;"
    "[void][Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime];"
    "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0];"
    "$op = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync();"
    "$mgr = $asTask.MakeGenericMethod([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]).Invoke($null, @($op)).GetAwaiter().GetResult();"
    "$readProps = { param($sess) $pOp = $sess.TryGetMediaPropertiesAsync(); $p = $asTask.MakeGenericMethod([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties]).Invoke($null, @($pOp)).GetAwaiter().GetResult(); $st = $sess.GetPlaybackInfo().PlaybackStatus.ToString(); @{ status=$st; title=$p.Title; artist=$p.Artist; album=$p.AlbumTitle; app=$sess.SourceAppUserModelId } };"
    "$chosen = $null;"
    "try { $sessions = $mgr.GetSessions() } catch { $sessions = @() };"
    "foreach ($sess in $sessions) {"
    "  try {"
    "    $info = & $readProps $sess;"
    "    if ($info.status -eq 'Playing' -and -not [string]::IsNullOrWhiteSpace($info.title)) { $chosen = $info; break }"
    "  } catch { continue }"
    "}"
    "if (-not $chosen) {"
    "  try {"
    "    $cur = $mgr.GetCurrentSession();"
    "    if ($cur) { $chosen = & $readProps $cur }"
    "  } catch { $chosen = $null }"
    "}"
    "if ($chosen) { Write-Output ($chosen | ConvertTo-Json -Compress) } else { Write-Output '{}' }"
)


def _clean_text(value: Any, max_len: int = 120) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = _CTRL_RE.sub(" ", value).strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _normalize_status(raw: Any) -> str:
    if isinstance(raw, bool):
        return "playing" if raw else "paused"
    s = str(raw or "").strip().lower()
    if s in ("playing", "4", "true"):
        return "playing"
    if s in ("paused", "5", "false"):
        return "paused"
    if s in ("stopped", "closed", "0", "1", "3"):
        return "stopped"
    return "unknown"


def _build_snapshot(
    *,
    supported: bool,
    source: str,
    status: str = "stopped",
    title: Optional[str] = None,
    artist: Optional[str] = None,
    album: Optional[str] = None,
    app: Optional[str] = None,
) -> Dict[str, Any]:
    clean_title = _clean_text(title)
    clean_artist = _clean_text(artist)
    clean_album = _clean_text(album)
    clean_app = _clean_text(app, 80)

    # Privacy guard: never leak sensitive/incognito media titles
    combined = " ".join(part for part in (clean_title, clean_artist, clean_app) if part)
    is_sensitive, _ = is_sensitive_window_title(combined)
    if is_sensitive:
        return {
            "supported": supported,
            "source": source,
            "status": "stopped",
            "title": None,
            "artist": None,
            "album": None,
            "app": None,
        }

    return {
        "supported": supported,
        "source": source,
        "status": status if clean_title else "stopped",
        "title": clean_title,
        "artist": clean_artist,
        "album": clean_album,
        "app": clean_app,
    }


def parse_smtc_output(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return _build_snapshot(supported=True, source="smtc")
    try:
        data = json.loads(text)
    except Exception:
        return _build_snapshot(supported=True, source="smtc")
    if not isinstance(data, dict) or not data.get("title"):
        return _build_snapshot(supported=True, source="smtc")
    return _build_snapshot(
        supported=True,
        source="smtc",
        status=_normalize_status(data.get("status")),
        title=data.get("title"),
        artist=data.get("artist"),
        album=data.get("album"),
        app=data.get("app"),
    )


def parse_mpris_output(raw: str) -> Dict[str, Any]:
    line = (raw or "").strip().splitlines()[0] if (raw or "").strip() else ""
    if not line:
        return _build_snapshot(supported=True, source="mpris")
    parts = line.split("\t")
    status = _normalize_status(parts[0] if len(parts) > 0 else "")
    title = parts[1] if len(parts) > 1 else None
    artist = parts[2] if len(parts) > 2 else None
    album = parts[3] if len(parts) > 3 else None
    app = parts[4] if len(parts) > 4 else None
    return _build_snapshot(
        supported=True,
        source="mpris",
        status=status,
        title=title,
        artist=artist,
        album=album,
        app=app,
    )


def parse_media_control_json(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return _build_snapshot(supported=True, source="media-control")
    try:
        data = json.loads(text)
    except Exception:
        return _build_snapshot(supported=True, source="media-control")
    if not isinstance(data, dict):
        return _build_snapshot(supported=True, source="media-control")
    status = _normalize_status(data.get("playing") if "playing" in data else data.get("status"))
    return _build_snapshot(
        supported=True,
        source="media-control",
        status=status,
        title=data.get("title"),
        artist=data.get("artist"),
        album=data.get("album"),
        app=data.get("bundleIdentifier") or data.get("app"),
    )


def format_now_playing(snap: Optional[Dict[str, Any]], max_chars: int = 160) -> Optional[str]:
    if not snap or snap.get("status") != "playing":
        return None
    title = _clean_text(snap.get("title"), 100)
    if not title:
        return None
    artist = _clean_text(snap.get("artist"), 60)
    label = f"{title} — {artist}" if artist else title
    return label[:max_chars]


def _query_windows_smtc() -> Optional[Dict[str, Any]]:
    ps = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps:
        return _build_snapshot(supported=False, source="none")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", _WIN_SMTC_PS],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_WIN_SMTC_TIMEOUT_SEC,
            creationflags=creationflags,
        )
        if proc.returncode != 0:
            logger.debug("[MediaSensor] SMTC PowerShell exited rc=%s: %s", proc.returncode, (proc.stderr or "")[:180])
            return _build_snapshot(supported=True, source="smtc")
        return parse_smtc_output(proc.stdout)
    except subprocess.TimeoutExpired:
        logger.debug("[MediaSensor] SMTC PowerShell timed out after %.1fs", _WIN_SMTC_TIMEOUT_SEC)
        return None
    except Exception as exc:
        logger.debug("[MediaSensor] SMTC query failed: %s", exc)
        return _build_snapshot(supported=True, source="smtc")


def _query_linux_mpris() -> Dict[str, Any]:
    playerctl = shutil.which("playerctl")
    if not playerctl:
        return _build_snapshot(supported=False, source="none")
    try:
        proc = subprocess.run(
            [playerctl, "metadata", "--format", "{{status}}\t{{title}}\t{{artist}}\t{{album}}\t{{playerName}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1.5,
        )
        if proc.returncode != 0:
            return _build_snapshot(supported=True, source="mpris")
        return parse_mpris_output(proc.stdout)
    except Exception:
        return _build_snapshot(supported=True, source="mpris")


def _query_macos_media_control() -> Dict[str, Any]:
    mc = shutil.which("media-control")
    if not mc:
        return _build_snapshot(supported=False, source="none")
    try:
        proc = subprocess.run(
            [mc, "get"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1.5,
        )
        if proc.returncode != 0:
            return _build_snapshot(supported=True, source="media-control")
        return parse_media_control_json(proc.stdout)
    except Exception:
        return _build_snapshot(supported=True, source="media-control")


def get_cached_media_context(*, max_age_sec: float = 15.0) -> Optional[Dict[str, Any]]:
    """Zero-blocking RAM cache read for voice hot path (never spawns OS subprocesses)."""
    with _cache_lock:
        if _cached_snapshot is None:
            return None
        if (time.monotonic() - _cached_at) > max(0.5, float(max_age_sec)):
            return None
        return dict(_cached_snapshot)


def is_media_playing_cached(*, max_age_sec: float = 15.0) -> bool:
    """Returns True iff cached OS media snapshot is fresh and actively playing."""
    snap = get_cached_media_context(max_age_sec=max_age_sec)
    return bool(snap and snap.get("status") == "playing")


def query_media_context(*, force_refresh: bool = False) -> Dict[str, Any]:
    """Returns cached OS media playback metadata without invoking any LLM or heavy deps."""
    global _cached_at, _cached_snapshot
    now = time.monotonic()
    with _cache_lock:
        if not force_refresh and _cached_snapshot is not None and (now - _cached_at) < _CACHE_TTL_SEC:
            return dict(_cached_snapshot)

    if sys.platform == "win32":
        snap = _query_windows_smtc()
        if snap is None:
            # Preserve a recent playing snapshot across a single transient PowerShell timeout
            with _cache_lock:
                if (
                    _cached_snapshot is not None
                    and _cached_snapshot.get("status") == "playing"
                    and (time.monotonic() - _cached_at) < _TIMEOUT_GRACE_SEC
                ):
                    return dict(_cached_snapshot)
            snap = _build_snapshot(supported=True, source="smtc")
    elif sys.platform == "darwin":
        snap = _query_macos_media_control()
    elif sys.platform.startswith("linux"):
        snap = _query_linux_mpris()
    else:
        snap = _build_snapshot(supported=False, source="none")

    with _cache_lock:
        _cached_at = time.monotonic()
        _cached_snapshot = snap
    return dict(snap)
