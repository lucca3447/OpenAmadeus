"""Shared fail-closed loopback + Origin/CSRF guard for local FastAPI WebSocket endpoints."""

from __future__ import annotations

import os
from typing import Optional, Set, Tuple

from fastapi import WebSocket

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
DEFAULT_WS_ALLOWED_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174,"
    "http://localhost:8000,http://127.0.0.1:8000"
)


def get_allowed_ws_origins() -> Set[str]:
    """Honors explicit CORS_ORIGINS strictly (matching main.py), falling back to defaults only when unset."""
    raw = (os.environ.get("CORS_ORIGINS") or "").strip()
    source = raw if raw else DEFAULT_WS_ALLOWED_ORIGINS
    return {o.strip().rstrip("/") for o in source.split(",") if o.strip()}


def is_loopback_host(host: Optional[str]) -> bool:
    if not host:
        return False
    norm = host.strip().lower()
    if norm.startswith("::ffff:"):
        norm = norm[7:]
    return norm in LOOPBACK_HOSTS


def is_ws_origin_allowed(origin: Optional[str]) -> bool:
    clean = (origin or "").strip().rstrip("/")
    if not clean:
        return True
    return clean in get_allowed_ws_origins()


def is_ws_sec_fetch_allowed(sec_fetch_site: Optional[str], origin: Optional[str]) -> bool:
    sfs = (sec_fetch_site or "").strip().lower()
    if not sfs or sfs in ("same-origin", "same-site", "none"):
        return True
    # Allow loopback cross-host (e.g. 127.0.0.1:5173 -> localhost:8000) only when Origin is explicitly whitelisted.
    clean_origin = (origin or "").strip().rstrip("/")
    return bool(clean_origin and clean_origin in get_allowed_ws_origins())


def validate_loopback_ws(websocket: WebSocket) -> Tuple[bool, str]:
    """Validates loopback host, Origin allowlist, and Sec-Fetch-Site before accepting a WebSocket."""
    client_host = websocket.client.host if websocket.client else None
    if not is_loopback_host(client_host):
        return False, "Loopback host required."
    origin = websocket.headers.get("origin")
    if not is_ws_origin_allowed(origin):
        return False, "Untrusted Origin blocked."
    sec_fetch_site = websocket.headers.get("sec-fetch-site")
    if not is_ws_sec_fetch_allowed(sec_fetch_site, origin):
        return False, "Cross-site WebSocket blocked."
    return True, "ok"
