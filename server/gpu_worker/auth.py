"""Fail-closed Authorization: Bearer authentication & secret masking for server/gpu_worker/."""

from __future__ import annotations

import hmac
import os
import re
import secrets
from typing import Optional

from fastapi import WebSocket

_URL_TOKEN_FRAGMENT_RE = re.compile(r"(#(?:[^#\s]*&)?token=)[^&\s]+", re.IGNORECASE)
_URL_TOKEN_QUERY_RE = re.compile(r"([?&]token=)[^&#\s]+", re.IGNORECASE)


def get_or_create_worker_token() -> str:
    """Returns AMADEUS_WORKER_TOKEN from env, generating a 32-byte ephemeral token if unset."""
    existing = (os.environ.get("AMADEUS_WORKER_TOKEN") or "").strip()
    if existing:
        return existing
    generated = secrets.token_urlsafe(32)
    os.environ["AMADEUS_WORKER_TOKEN"] = generated
    return generated


def extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    """Extracts the token from an 'Authorization: Bearer <token>' header."""
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def verify_bearer_token(auth_header: Optional[str], expected_token: Optional[str] = None) -> bool:
    """Constant-time fail-closed verification of a Bearer token."""
    expected = (expected_token if expected_token is not None else (os.environ.get("AMADEUS_WORKER_TOKEN") or "")).strip()
    if not expected:
        return False
    provided = extract_bearer_token(auth_header)
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def verify_ws_bearer(websocket: WebSocket, expected_token: Optional[str] = None) -> bool:
    """Verifies Authorization: Bearer on WebSocket upgrade headers (never accepts query-string tokens)."""
    auth_header = websocket.headers.get("authorization")
    return verify_bearer_token(auth_header, expected_token=expected_token)


def mask_url_secrets(text: str) -> str:
    """Masks any #token=... or ?token=... in strings before logging."""
    if not text:
        return ""
    masked = _URL_TOKEN_FRAGMENT_RE.sub(r"\1[REDACTED]", str(text))
    masked = _URL_TOKEN_QUERY_RE.sub(r"\1[REDACTED]", masked)
    return masked
