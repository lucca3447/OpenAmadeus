"""Strict HTTPS domain allowlist policy for web search and media opening tools (pure stdlib)."""

from __future__ import annotations

import ipaddress
import re
from typing import Any, Tuple
from urllib.parse import urlparse

ALLOWED_MEDIA_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "music.youtube.com",
        "open.spotify.com",
        "music.apple.com",
    }
)

_WIKIPEDIA_HOST_RE = re.compile(r"^[a-z]{2,3}\.wikipedia\.org$")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x1f\x7f\s]")
_UNSAFE_URL_CHARS_RE = re.compile(r'[\\"\'`<>]')
_MAX_URL_CHARS = 2048


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def validate_allowed_media_url(url: Any) -> Tuple[bool, str]:
    """Validate that url is HTTPS, well-formed, credential-free, and on an allowlisted media/wiki host."""
    if not isinstance(url, str):
        return False, "URL must be a string."
    clean = url.strip()
    if not clean:
        return False, "URL cannot be empty."
    if len(clean) > _MAX_URL_CHARS:
        return False, f"URL exceeds {_MAX_URL_CHARS} characters."
    if _CONTROL_OR_SPACE_RE.search(clean) or _UNSAFE_URL_CHARS_RE.search(clean):
        return False, "URL contains control characters, whitespace, or unsafe characters."

    try:
        parsed = urlparse(clean)
    except Exception as exc:
        return False, f"Invalid URL: {exc}"

    if parsed.scheme.lower() != "https":
        return False, "Only https:// URLs are permitted."
    if not parsed.netloc or not parsed.hostname:
        return False, "URL must include a valid host."
    if parsed.username is not None or parsed.password is not None:
        return False, "Embedded credentials are not allowed in URLs."
    try:
        port = parsed.port
    except ValueError:
        return False, "Invalid port in URL."
    if port not in (None, 443):
        return False, f"Non-standard port {port} is blocked."

    host = parsed.hostname.lower().rstrip(".")
    if not host or host == "localhost" or _is_ip_literal(host):
        return False, f"Local or IP host '{host}' is blocked."

    if host in ALLOWED_MEDIA_HOSTS or _WIKIPEDIA_HOST_RE.match(host):
        if host in ("youtube.com", "www.youtube.com", "m.youtube.com") and (parsed.path or "").lower().startswith("/redirect"):
            return False, "YouTube /redirect open-redirect paths are blocked."
        return True, clean

    return False, f"Host '{host}' is not in the allowed media/Wikipedia domain list."


def detect_media_source(url: str) -> str:
    """Return a clean source identifier for UI labels and natural approval copy."""
    try:
        host = (urlparse((url or "").strip()).hostname or "").lower().rstrip(".")
    except Exception:
        return "web"

    if host == "music.youtube.com":
        return "youtube_music"
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        return "youtube"
    if host == "open.spotify.com":
        return "spotify"
    if host == "music.apple.com":
        return "apple_music"
    if _WIKIPEDIA_HOST_RE.match(host):
        return "wikipedia"
    return "web"
