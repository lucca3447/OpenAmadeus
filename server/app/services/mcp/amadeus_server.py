"""First-party external MCP server (`amadeus-mcp`) built on official `mcp >= 2.3.0` (MCPServer).

Exposes 4 tightly validated tools over OpenAmadeus's single-file SQLite WAL database:
- speak_alert: queue a sanitized voice/subtitle alert for the live desktop UI (rate-limited)
- set_mood: nudge the active persona's PAD affective state and notify the live UI
- remember_fact: persist an auditable memory into SQLite + FTS5 + sqlite-vec
- get_lab_notes: read-only access confined strictly to AMADEUS_DATA_DIR/lab_notes

Security posture:
- Fail-closed opt-in (`DATA_DIR/mcp_server_config.json`, disabled by default).
- Primary transport is `stdio` (zero network ports).
- Optional `streamable-http` transport enforces loopback host, `stateless_http=True`
  (immune to CVE-2026-59951), Origin/Host anti-DNS-rebinding, and 256-bit Bearer token.
"""

from __future__ import annotations

import hmac
import importlib.metadata
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from typing import Any, Dict, Literal, Optional, Tuple
import unicodedata
from urllib.parse import urlparse

from app.core import config
from app.services.affect_engine import EMOTION_PAD_VECTORS, _clamp
from app.services.persona_service import resolve_persona_id

MIN_MCP_VERSION = (2, 3, 0)

DEFAULT_MCP_SERVER_CONFIG: Dict[str, bool] = {
    "enabled": False,
    "allow_speak_alert": True,
    "allow_set_mood": True,
    "allow_remember_fact": True,
    "allow_lab_notes": True,
}

SPEAK_ALERT_MAX_CHARS = 400
SPEAK_ALERT_MAX_PER_MIN = 6
SPEAK_ALERT_COOLDOWN_SEC = 5.0
MEMORY_TITLE_MAX_CHARS = 80
MEMORY_CONTENT_MAX_CHARS = 280
REASON_MAX_CHARS = 200
MAX_NOTE_BYTES = 16_384

VALID_MOOD_EMOTIONS = frozenset(EMOTION_PAD_VECTORS.keys())
VALID_PRIORITIES = frozenset({"low", "normal", "high"})
ALLOWED_MEMORY_CATEGORIES = frozenset(
    {"external_agent", "project", "preference", "fact", "research", "note", "user"}
)

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_THINK_BLOCK_RE = re.compile(
    r"(?is)<(think|thought|reasoning|reflection|internal|scratchpad)\b[^>]*>[\s\S]*?(?:</\1>|$)"
)
_COMMENT_RE = re.compile(r"(?is)<!--[\s\S]*?(?:-->|$)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TOOL_BOUNDARY_RE = re.compile(r"\[(/?TOOL_RESULT\b)", re.IGNORECASE)
_SAFE_STEM_RE = re.compile(r"^[\w][\w .\-]{0,60}$", re.UNICODE)
_WIN_RESERVED = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def get_mcp_sdk_version() -> Tuple[int, ...]:
    raw = importlib.metadata.version("mcp")
    parts = [int(p) for p in raw.split(".")[:3] if p.isdigit()]
    return tuple(parts)


def assert_mcp_sdk_safe() -> Tuple[int, ...]:
    ver = get_mcp_sdk_version()
    if ver < MIN_MCP_VERSION:
        raise RuntimeError(
            f"mcp>={'.'.join(map(str, MIN_MCP_VERSION))} required (CVE-2026-59951), got {ver}"
        )
    return ver


def get_mcp_server_config_path() -> Path:
    return config.DATA_DIR / "mcp_server_config.json"


def get_mcp_server_token_path() -> Path:
    return config.DATA_DIR / "mcp_server.token"


def get_lab_notes_dir() -> Path:
    return config.DATA_DIR / "lab_notes"


def load_mcp_server_config() -> Dict[str, bool]:
    """Loads persisted opt-in config (fail-closed defaults if missing or invalid)."""
    cfg = dict(DEFAULT_MCP_SERVER_CONFIG)
    path = get_mcp_server_config_path()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in DEFAULT_MCP_SERVER_CONFIG:
                    if isinstance(raw.get(key), bool):
                        cfg[key] = raw[key]
        except Exception:
            pass
    env_override = (os.environ.get("AMADEUS_MCP_SERVER_ENABLED") or "").strip().lower()
    if env_override in ("1", "true", "yes", "on"):
        cfg["enabled"] = True
    elif env_override in ("0", "false", "no", "off"):
        cfg["enabled"] = False
    return cfg


def save_mcp_server_config(patch: Dict[str, Any]) -> Dict[str, bool]:
    """Atomically persists opt-in toggles into DATA_DIR/mcp_server_config.json."""
    cfg = load_mcp_server_config()
    for key in DEFAULT_MCP_SERVER_CONFIG:
        if key in patch and isinstance(patch[key], bool):
            cfg[key] = patch[key]
    path = get_mcp_server_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return cfg


def ensure_http_bearer_token() -> str:
    """Returns or creates a 256-bit random Bearer token for optional loopback HTTP mode."""
    token_path = get_mcp_server_token_path()
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing
    token = secrets.token_urlsafe(32)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = token_path.with_suffix(".token.tmp")
    tmp.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, token_path)
    return token


def sanitize_external_text(raw: Any, max_len: int) -> str:
    """Strips control chars, thinking blocks, HTML tags, comment directives, and tool boundaries."""
    if not isinstance(raw, str):
        return ""
    text = _THINK_BLOCK_RE.sub(" ", raw)
    text = _COMMENT_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _TOOL_BOUNDARY_RE.sub(r"(\1", text)
    text = _CONTROL_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def _check_opt_in(cfg: Dict[str, bool], perm_key: str) -> Optional[str]:
    if not cfg.get("enabled", False):
        return (
            "amadeus-mcp is disabled (fail-closed opt-in). "
            "Enable it in OpenAmadeus -> Setup -> SYSTEM -> External MCP Server."
        )
    if not cfg.get(perm_key, False):
        return f"Permission '{perm_key}' is disabled in OpenAmadeus -> Setup -> SYSTEM."
    return None


def resolve_lab_note_path(filename: Any, *, notes_dir: Optional[Path] = None) -> Tuple[bool, Any]:
    """Confines read-only lab note filenames strictly to AMADEUS_DATA_DIR/lab_notes."""
    if not isinstance(filename, str):
        return False, "filename must be a string."
    clean = unicodedata.normalize("NFC", filename).strip()
    if (
        not clean
        or ".." in clean
        or "/" in clean
        or "\\" in clean
        or ":" in clean
        or any(ord(c) < 32 or ord(c) == 127 for c in clean)
    ):
        return False, "Invalid filename. Use a plain '.md' filename without directories."

    if clean.lower().endswith(".md"):
        stem = clean[:-3].strip()
    elif "." not in clean:
        stem = clean
    else:
        return False, "Invalid filename. Use a plain '.md' filename without directories."

    stem = re.sub(r"\s+", " ", stem)
    if (
        not stem
        or stem.startswith(".")
        or stem.endswith(".")
        or not _SAFE_STEM_RE.match(stem)
        or stem.split(".")[0].strip().lower() in _WIN_RESERVED
    ):
        return False, "Invalid filename. Use a plain '.md' filename without directories."

    root_dir = notes_dir if notes_dir is not None else get_lab_notes_dir()
    root_dir.mkdir(parents=True, exist_ok=True)
    root = root_dir.resolve()
    target = (root / f"{stem}.md").resolve()
    if not target.is_relative_to(root) or target.parent != root:
        return False, "Path traversal blocked."
    return True, target


def handle_speak_alert(
    store: Any,
    *,
    text: str,
    emotion: str = "neutral",
    priority: str = "normal",
    persona_id: Optional[str] = None,
    cfg: Optional[Dict[str, bool]] = None,
    cooldown_sec: float = SPEAK_ALERT_COOLDOWN_SEC,
    max_per_min: int = SPEAK_ALERT_MAX_PER_MIN,
) -> Dict[str, Any]:
    active_cfg = cfg if cfg is not None else load_mcp_server_config()
    denied = _check_opt_in(active_cfg, "allow_speak_alert")
    if denied:
        return {"ok": False, "error": denied}

    clean_text = sanitize_external_text(text, SPEAK_ALERT_MAX_CHARS)
    if not clean_text:
        return {"ok": False, "error": "text must be a non-empty string (1..400 chars)."}

    clean_emotion = (emotion or "neutral").strip().lower()
    if clean_emotion not in VALID_MOOD_EMOTIONS:
        return {
            "ok": False,
            "error": f"Invalid emotion '{clean_emotion}'. Allowed: {', '.join(sorted(VALID_MOOD_EMOTIONS))}",
        }

    clean_priority = (priority or "normal").strip().lower()
    if clean_priority not in VALID_PRIORITIES:
        return {"ok": False, "error": "Invalid priority. Allowed: low, normal, high."}

    recent_count, latest_ts = store.count_recent_external_events("speak_alert", window_sec=60.0)
    now = time.time()
    if latest_ts is not None and (now - latest_ts) < cooldown_sec:
        wait_s = round(max(0.1, cooldown_sec - (now - latest_ts)), 1)
        return {"ok": False, "error": f"Rate limited: wait {wait_s}s before sending another speak_alert."}
    if recent_count >= max_per_min:
        return {
            "ok": False,
            "error": f"Rate limited: max {max_per_min} speak_alert calls per minute.",
        }

    pid = resolve_persona_id(persona_id)
    event_id = store.enqueue_external_event(
        "speak_alert",
        {
            "text": clean_text,
            "emotion": clean_emotion,
            "priority": clean_priority,
            "personaId": pid,
            "source": "amadeus-mcp",
        },
    )
    return {
        "ok": True,
        "eventId": event_id,
        "emotion": clean_emotion,
        "priority": clean_priority,
        "personaId": pid,
        "text": clean_text,
    }


def handle_set_mood(
    store: Any,
    *,
    emotion: str,
    intensity: float = 0.6,
    reason: str = "",
    persona_id: Optional[str] = None,
    cfg: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    active_cfg = cfg if cfg is not None else load_mcp_server_config()
    denied = _check_opt_in(active_cfg, "allow_set_mood")
    if denied:
        return {"ok": False, "error": denied}

    clean_emotion = (emotion or "").strip().lower()
    if clean_emotion not in VALID_MOOD_EMOTIONS:
        return {
            "ok": False,
            "error": f"Invalid emotion '{clean_emotion}'. Allowed: {', '.join(sorted(VALID_MOOD_EMOTIONS))}",
        }

    try:
        alpha = _clamp(float(intensity), 0.1, 1.0)
    except (TypeError, ValueError):
        return {"ok": False, "error": "intensity must be a float between 0.1 and 1.0."}

    clean_reason = sanitize_external_text(reason or "", REASON_MAX_CHARS)
    pid = resolve_persona_id(persona_id)
    target_p, target_a, target_d = EMOTION_PAD_VECTORS[clean_emotion]
    blend = alpha * 0.65

    def _nudge(cur: Dict[str, Any]) -> Dict[str, Any]:
        nxt = dict(cur)
        nxt["pleasure"] = _clamp(float(cur.get("pleasure", 0.0)) * (1.0 - blend) + target_p * blend, -1.0, 1.0)
        nxt["arousal"] = _clamp(float(cur.get("arousal", 0.0)) * (1.0 - blend) + target_a * blend, -1.0, 1.0)
        nxt["dominance"] = _clamp(float(cur.get("dominance", 0.0)) * (1.0 - blend) + target_d * blend, -1.0, 1.0)
        nxt["lastEmotion"] = clean_emotion
        nxt["updatedAt"] = time.time()
        return nxt

    store.refresh_affect_cache(pid)
    updated_affect = store.update_affect_state(pid, _nudge)
    event_id = store.enqueue_external_event(
        "mood_updated",
        {
            "emotion": clean_emotion,
            "intensity": round(alpha, 2),
            "reason": clean_reason,
            "personaId": pid,
            "affectState": updated_affect,
        },
    )
    return {
        "ok": True,
        "eventId": event_id,
        "personaId": pid,
        "emotion": clean_emotion,
        "intensity": round(alpha, 2),
        "affectState": updated_affect,
    }


def handle_remember_fact(
    store: Any,
    *,
    title: str,
    content: str,
    category: str = "external_agent",
    emotional_weight: str = "Neutro",
    persona_id: Optional[str] = None,
    cfg: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    active_cfg = cfg if cfg is not None else load_mcp_server_config()
    denied = _check_opt_in(active_cfg, "allow_remember_fact")
    if denied:
        return {"ok": False, "error": denied}

    clean_title = sanitize_external_text(title, MEMORY_TITLE_MAX_CHARS)
    clean_content = sanitize_external_text(content, MEMORY_CONTENT_MAX_CHARS)
    if not clean_title or not clean_content:
        return {"ok": False, "error": "title and content must be non-empty strings."}

    clean_cat = (category or "external_agent").strip().lower()
    if clean_cat not in ALLOWED_MEMORY_CATEGORIES:
        return {
            "ok": False,
            "error": f"Invalid category '{clean_cat}'. Allowed: {', '.join(sorted(ALLOWED_MEMORY_CATEGORIES))}",
        }

    clean_weight = sanitize_external_text(emotional_weight or "Neutro", 60) or "Neutro"
    pid = resolve_persona_id(persona_id)
    saved = store.add_memory(
        category=clean_cat,
        title=clean_title,
        content=clean_content,
        emotional_weight=clean_weight,
        source="mcp_external",
        confidence=0.85,
        persona_id=pid,
    )
    store.enqueue_external_event(
        "memory_added",
        {
            "memoryId": saved.get("id"),
            "title": saved.get("title", clean_title),
            "personaId": pid,
            "source": "mcp_external",
        },
    )
    return {
        "ok": True,
        "memoryId": saved.get("id"),
        "personaId": pid,
        "category": clean_cat,
        "title": saved.get("title", clean_title),
        "source": "mcp_external",
    }


def handle_get_lab_notes(
    *,
    filename: Optional[str] = None,
    cfg: Optional[Dict[str, bool]] = None,
    notes_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    active_cfg = cfg if cfg is not None else load_mcp_server_config()
    denied = _check_opt_in(active_cfg, "allow_lab_notes")
    if denied:
        return {"ok": False, "error": denied}

    root = notes_dir if notes_dir is not None else get_lab_notes_dir()
    if filename is None or not str(filename).strip():
        if not root.exists():
            return {"ok": True, "notes": []}
        files = sorted(
            p.name
            for p in root.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".md"
        )
        return {"ok": True, "notes": files}

    ok, target = resolve_lab_note_path(filename, notes_dir=root)
    if not ok:
        return {"ok": False, "error": str(target)}
    if not target.exists():
        return {"ok": False, "error": f"Note '{target.name}' does not exist."}
    if not target.is_file() or target.is_symlink():
        return {"ok": False, "error": f"Note '{target.name}' is not a regular file."}
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        body = f.read(MAX_NOTE_BYTES)
    return {"ok": True, "filename": target.name, "content": body}


def build_mcp_client_snippet() -> Dict[str, Any]:
    """Builds a ready-to-paste stdio MCP config snippet for Claude Code / Cursor / Antigravity."""
    script_path = str((config.SERVER_DIR / "scripts" / "amadeus_mcp_server.py").resolve())
    python_exe = str(Path(sys.executable).resolve())
    data_dir = str(config.DATA_DIR.resolve())
    return {
        "mcpServers": {
            "amadeus-mcp": {
                "command": python_exe,
                "args": [script_path],
                "env": {
                    "AMADEUS_DATA_DIR": data_dir,
                },
            }
        }
    }


def build_amadeus_mcp_server(store: Optional[Any] = None):
    """Instantiates the official `mcp >= 2.3.0` MCPServer exposing OpenAmadeus tools."""
    assert_mcp_sdk_safe()
    from mcp.server.mcpserver import MCPServer

    if store is None:
        from app.db.memory_store import memory_store

        store = memory_store

    mcp = MCPServer(
        name="amadeus-mcp",
        version=config.APP_VERSION,
        instructions=(
            "Local OpenAmadeus companion MCP server backed by a single SQLite WAL database. "
            "Requires user opt-in in OpenAmadeus -> Setup -> SYSTEM."
        ),
    )

    @mcp.tool()
    def speak_alert(
        text: str,
        emotion: str = "neutral",
        priority: Literal["low", "normal", "high"] = "normal",
        persona_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Queue a short spoken/subtitle alert for the live OpenAmadeus companion UI (rate-limited)."""
        return handle_speak_alert(
            store,
            text=text,
            emotion=emotion,
            priority=priority,
            persona_id=persona_id,
        )

    @mcp.tool()
    def set_mood(
        emotion: str,
        intensity: float = 0.6,
        reason: str = "",
        persona_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Nudge the active OpenAmadeus persona's PAD affective mood and update the live UI."""
        return handle_set_mood(
            store,
            emotion=emotion,
            intensity=intensity,
            reason=reason,
            persona_id=persona_id,
        )

    @mcp.tool()
    def remember_fact(
        title: str,
        content: str,
        category: str = "external_agent",
        emotional_weight: str = "Neutro",
        persona_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store a durable fact into OpenAmadeus's single-file SQLite + FTS5 + sqlite-vec memory."""
        return handle_remember_fact(
            store,
            title=title,
            content=content,
            category=category,
            emotional_weight=emotional_weight,
            persona_id=persona_id,
        )

    @mcp.tool()
    def get_lab_notes(filename: Optional[str] = None) -> Dict[str, Any]:
        """List or read markdown notes stored inside AMADEUS_DATA_DIR/lab_notes (read-only)."""
        return handle_get_lab_notes(filename=filename)

    return mcp


def is_loopback_host(host: str) -> bool:
    clean = (host or "").strip().lower()
    if clean.startswith("["):
        end = clean.find("]")
        clean = clean[1:end] if end != -1 else clean
    elif ":" in clean:
        clean = clean.split(":", 1)[0]
    return clean in _LOOPBACK_HOSTS


def build_loopback_http_app(mcp_server: Any, bearer_token: str):
    """Wraps stateless Streamable HTTP MCP app with loopback Host/Origin + Bearer token auth."""
    inner_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        host="127.0.0.1",
    )
    expected_auth = f"Bearer {bearer_token}"

    async def _send_error(send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _guarded_asgi(scope, receive, send):
        if scope.get("type") != "http":
            return await inner_app(scope, receive, send)

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        host_hdr = headers.get("host", "")
        if not is_loopback_host(host_hdr):
            return await _send_error(send, 403, "Non-loopback Host header blocked.")

        origin_hdr = headers.get("origin", "").strip()
        if origin_hdr:
            parsed = urlparse(origin_hdr)
            if parsed.scheme not in ("http", "https") or not is_loopback_host(parsed.hostname or ""):
                return await _send_error(send, 403, "Non-loopback Origin header blocked.")

        auth_hdr = headers.get("authorization", "").strip()
        if not hmac.compare_digest(auth_hdr, expected_auth):
            return await _send_error(send, 401, "Missing or invalid Bearer token.")

        return await inner_app(scope, receive, send)

    return _guarded_asgi
