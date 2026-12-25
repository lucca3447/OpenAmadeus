"""Explicit ordered LLM Connection Registry, declarative presets, URL normalization, and health state."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from app.core.config import (
    API_BASE_DEEPSEEK,
    API_BASE_GEMINI,
    API_BASE_GROQ,
    API_BASE_MISTRAL,
    API_BASE_OPENROUTER,
    DEFAULT_LLAMACPP_URL,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_OLLAMA_URL,
    OPENROUTER_DEFAULT_MODEL,
    get_llm_allowed_hosts,
)
from app.core.ssrf import validate_ssrf_url_async
from app.services.llm.gemini import (
    GeminiError,
    clear_provider_cooldown,
    is_target_cooled,
    mark_provider_cooldown,
)

_TRAILING_ENDPOINT_RE = re.compile(r"/(?:chat/completions|completions|models)$", re.I)

_AUTH_ERR_TOKENS = (
    "api key not valid",
    "api_key_invalid",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "invalid authentication",
    "unauthorized",
    "authentication failed",
)


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    label: str
    codec: str  # "openai" | "gemini"
    base_url: str
    is_local: bool = False
    requires_key: bool = True
    dialect: str = "generic"  # "gemini" | "groq" | "openrouter" | "ollama" | "lmstudio" | "llamacpp" | "generic"
    default_model: str = ""
    extra_headers: Tuple[Tuple[str, str], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "codec": self.codec,
            "baseUrl": self.base_url,
            "isLocal": self.is_local,
            "requiresKey": self.requires_key,
            "dialect": self.dialect,
            "defaultModel": self.default_model or None,
        }


PROVIDER_PRESETS: Tuple[ProviderPreset, ...] = (
    ProviderPreset(
        id="gemini",
        label="Google Gemini",
        codec="gemini",
        base_url=API_BASE_GEMINI,
        is_local=False,
        requires_key=True,
        dialect="gemini",
    ),
    ProviderPreset(
        id="groq",
        label="Groq Cloud",
        codec="openai",
        base_url=API_BASE_GROQ,
        is_local=False,
        requires_key=True,
        dialect="groq",
    ),
    ProviderPreset(
        id="openrouter",
        label="OpenRouter",
        codec="openai",
        base_url=API_BASE_OPENROUTER,
        is_local=False,
        requires_key=True,
        dialect="openrouter",
        default_model=OPENROUTER_DEFAULT_MODEL,
        extra_headers=(
            ("HTTP-Referer", "http://localhost:5173"),
            ("X-Title", "OpenAmadeus"),
        ),
    ),
    ProviderPreset(
        id="deepseek",
        label="DeepSeek",
        codec="openai",
        base_url=API_BASE_DEEPSEEK,
        is_local=False,
        requires_key=True,
        dialect="generic",
    ),
    ProviderPreset(
        id="mistral",
        label="Mistral AI",
        codec="openai",
        base_url=API_BASE_MISTRAL,
        is_local=False,
        requires_key=True,
        dialect="generic",
    ),
    ProviderPreset(
        id="ollama",
        label="Ollama Local",
        codec="openai",
        base_url=DEFAULT_OLLAMA_URL,
        is_local=True,
        requires_key=False,
        dialect="ollama",
    ),
    ProviderPreset(
        id="lmstudio",
        label="LM Studio",
        codec="openai",
        base_url=DEFAULT_LMSTUDIO_URL,
        is_local=True,
        requires_key=False,
        dialect="lmstudio",
    ),
    ProviderPreset(
        id="llamacpp",
        label="llama.cpp Server",
        codec="openai",
        base_url=DEFAULT_LLAMACPP_URL,
        is_local=True,
        requires_key=False,
        dialect="llamacpp",
    ),
    ProviderPreset(
        id="custom",
        label="Custom OpenAI-Compatible",
        codec="openai",
        base_url="",
        is_local=False,
        requires_key=False,
        dialect="generic",
    ),
)

PRESETS_BY_ID: Dict[str, ProviderPreset] = {p.id: p for p in PROVIDER_PRESETS}


def get_presets_payload() -> List[Dict[str, Any]]:
    return [p.to_dict() for p in PROVIDER_PRESETS]


@dataclass(frozen=True)
class ProviderTarget:
    provider: str  # preset/logical id ("groq" | "openrouter" | "gemini" | "deepseek" | "local" | "openai_compat" | ...)
    codec: str  # "openai" | "gemini"
    base_url: str
    api_key: str
    label: str
    suffix: str
    cooldown_key: str
    cache_fp: str
    extra_headers: Dict[str, str] = field(default_factory=dict)
    default_model: str = ""
    is_local: bool = False
    runtime: str = "cloud"  # "cloud" | "ollama" | "lmstudio" | "llamacpp" | "custom"
    connection_id: str = ""
    preset_id: str = ""
    dialect: str = "generic"  # "gemini" | "groq" | "openrouter" | "ollama" | "lmstudio" | "llamacpp" | "generic"
    capabilities: Dict[str, bool] = field(default_factory=dict)
    reasoning_level: str = "auto"  # "auto" | "off" | "low" | "medium" | "high"


@dataclass
class ConnectionSpec:
    id: str
    label: str
    codec: str  # "openai" | "gemini"
    base_url: str
    api_key: str = ""
    model: str = ""
    enabled: bool = True
    preset_id: str = ""
    extra_headers: Dict[str, str] = field(default_factory=dict)
    capabilities: Dict[str, bool] = field(default_factory=dict)
    reasoning_level: str = "auto"


@dataclass
class ConnectionHealth:
    status: str = "unknown"  # "ok"|"auth_error"|"rate_limited"|"model_not_found"|"no_models"|"unreachable"|"cooldown"|"unknown"
    code: Optional[int] = None
    message: Optional[str] = None
    checked_at: float = 0.0  # epoch ms
    cooldown_until: float = 0.0  # monotonic sec
    latency_ms: Optional[float] = None
    model: Optional[str] = None
    transient: bool = False

    def to_dict(self) -> Dict[str, Any]:
        now_mono = time.monotonic()
        remaining = round(self.cooldown_until - now_mono, 1) if self.cooldown_until > now_mono else None
        eff_status = self.status
        if self.transient and self.cooldown_until > 0 and remaining is None and eff_status in ("cooldown", "rate_limited"):
            eff_status = "unknown"
        return {
            "status": eff_status,
            "code": self.code,
            "message": self.message,
            "checkedAt": int(self.checked_at) if self.checked_at else None,
            "cooldownRemainingSec": remaining,
            "latencyMs": self.latency_ms,
            "model": self.model,
        }


def key_fingerprint(secret: str) -> str:
    clean = (secret or "").strip()
    if not clean:
        return "nokey"
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:8]


def parse_api_key_list(raw: Any) -> List[str]:
    """Parses comma/newline/semicolon-separated keys or iterables into a deduplicated ordered list."""
    items: List[str] = []
    if isinstance(raw, str):
        parts = re.split(r"[\r\n,;]+", raw)
        items.extend(p.strip() for p in parts if p and p.strip())
    elif isinstance(raw, Iterable):
        for entry in raw:
            if isinstance(entry, str):
                items.extend(parse_api_key_list(entry))
    seen: set[str] = set()
    out: List[str] = []
    for k in items:
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def is_local_host_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


def infer_local_runtime(base_url: str) -> str:
    try:
        port = urlparse(base_url).port
    except ValueError:
        port = None
    if port == 11434:
        return "ollama"
    if port == 1234:
        return "lmstudio"
    if port == 8080:
        return "llamacpp"
    return "custom"


def infer_dialect(preset_id: str, base_url: str, codec: str) -> str:
    """Derives provider dialect strictly from explicit preset/codec/host (never from API key prefix)."""
    if codec == "gemini":
        return "gemini"
    pid = (preset_id or "").strip().lower()
    if pid in PRESETS_BY_ID:
        return PRESETS_BY_ID[pid].dialect
    try:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        host = ""
    if "groq.com" in host:
        return "groq"
    if "openrouter.ai" in host:
        return "openrouter"
    if is_local_host_url(base_url):
        rt = infer_local_runtime(base_url)
        if rt in ("ollama", "lmstudio", "llamacpp"):
            return rt
    return "generic"


async def normalize_and_validate_base_url(
    base_url: Optional[str],
    *,
    codec: str = "openai",
) -> Tuple[Optional[str], Optional[str]]:
    """Safely normalizes an LLM base URL and enforces SSRF policy on every non-loopback target."""
    raw = (base_url or "").strip()
    if not raw:
        if codec == "gemini":
            raw = API_BASE_GEMINI
        else:
            return None, "URL base do servidor LLM está vazia."

    normalized = raw.rstrip("/")
    if codec != "gemini":
        # Strip accidental full endpoint paths pasted by users (e.g. .../v1/chat/completions)
        normalized = _TRAILING_ENDPOINT_RE.sub("", normalized).rstrip("/")
        parsed = urlparse(normalized)
        # Only auto-append /v1 when path is root/empty; preserve custom proxy paths intact.
        if not parsed.path or parsed.path == "/":
            normalized = f"{normalized}/v1"

    allowed_hosts = get_llm_allowed_hosts()
    ok, result = await validate_ssrf_url_async(
        normalized,
        allow_http_local=True,
        allowed_local_port=None,
        allow_local_bridge=bool(allowed_hosts),
        allowed_hosts=allowed_hosts or None,
        require_root_path=False,
    )
    if not ok:
        return None, result or "URL base bloqueada pela política SSRF."
    return result.rstrip("/"), None


def is_auth_error_code(code: int, message: str = "") -> bool:
    if code in (401, 403):
        return True
    if code == 400:
        low = (message or "").lower()
        return any(tok in low for tok in _AUTH_ERR_TOKENS)
    return False


def classify_llm_error(
    code: int,
    message: str = "",
    *,
    is_local: bool = False,
) -> Tuple[str, bool, float]:
    """Returns (health_status, is_transient, cooldown_ttl_sec)."""
    if is_auth_error_code(code, message):
        return "auth_error", False, 0.0
    if code == 429:
        return "rate_limited", True, 90.0
    if code == 404:
        return "model_not_found", False, 0.0
    if code in (500, 502, 503, 504):
        return "cooldown", True, 60.0 if is_local else 120.0
    if code == 0:
        return "unreachable", True, 30.0 if is_local else 90.0
    low = (message or "").lower()
    if "no_models" in low or "nenhum modelo" in low:
        return "no_models", False, 0.0
    if "rate" in low and "limit" in low:
        return "rate_limited", True, 90.0
    return "unknown", False, 0.0


def _sanitize_error_message(msg: str) -> str:
    clean = (msg or "").strip()
    # Redact any bearer/key-like token just in case an upstream echoes it back
    clean = re.sub(r"(?:Bearer\s+)?(?:gsk_|sk-or-|sk-|AIza|AQ\.)[A-Za-z0-9._-]{8,}", "[REDACTED_KEY]", clean)
    return clean[:260]


class ConnectionHealthRegistry:
    """In-memory per-connection health & cooldown tracker (never stores API keys)."""

    def __init__(self) -> None:
        self._records: Dict[str, ConnectionHealth] = {}

    def clear(self) -> None:
        self._records.clear()

    def record_success(
        self,
        conn_key: str,
        *,
        model: str = "",
        latency_ms: Optional[float] = None,
    ) -> ConnectionHealth:
        if not conn_key:
            return ConnectionHealth(status="ok")
        clear_provider_cooldown(conn_key)
        rec = ConnectionHealth(
            status="ok",
            code=200,
            message=None,
            checked_at=time.time() * 1000.0,
            cooldown_until=0.0,
            latency_ms=round(latency_ms, 1) if latency_ms is not None else None,
            model=model or None,
            transient=False,
        )
        self._records[conn_key] = rec
        return rec

    def record_failure(
        self,
        conn_key: str,
        code: int,
        message: str = "",
        *,
        is_local: bool = False,
        model: str = "",
        latency_ms: Optional[float] = None,
        status_override: Optional[str] = None,
    ) -> ConnectionHealth:
        status, transient, ttl = classify_llm_error(code, message, is_local=is_local)
        if status_override:
            status = status_override
            transient = status in ("rate_limited", "cooldown", "unreachable")
        cooldown_until = 0.0
        if transient and ttl > 0 and conn_key:
            mark_provider_cooldown(conn_key, ttl_sec=ttl)
            cooldown_until = time.monotonic() + ttl
        rec = ConnectionHealth(
            status=status,
            code=code if code else None,
            message=_sanitize_error_message(message) or None,
            checked_at=time.time() * 1000.0,
            cooldown_until=cooldown_until,
            latency_ms=round(latency_ms, 1) if latency_ms is not None else None,
            model=model or None,
            transient=transient,
        )
        if conn_key:
            self._records[conn_key] = rec
        return rec

    def get(self, conn_key: str) -> Optional[ConnectionHealth]:
        return self._records.get(conn_key)

    def is_degraded(self, conn_key: str, provider: str = "") -> bool:
        if is_target_cooled(provider, conn_key):
            return True
        rec = self._records.get(conn_key)
        if rec and rec.status == "auth_error":
            return True
        return False

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        return {k: v.to_dict() for k, v in list(self._records.items())}


connection_health = ConnectionHealthRegistry()


_UNSET: Any = object()


class RuntimeConnectionRegistry:
    """In-memory snapshot of SSRF-validated UI LLM connections for background tasks (never persisted to disk)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._targets: List[ProviderTarget] = []
        self._working_models: Dict[str, str] = {}
        self._cognitive_connection_id: Optional[str] = None

    def clear(self) -> None:
        with self._lock:
            self._targets = []
            self._working_models.clear()
            self._cognitive_connection_id = None

    def remember(
        self,
        targets: Sequence[ProviderTarget],
        *,
        cognitive_connection_id: Any = _UNSET,
    ) -> None:
        deduped: List[ProviderTarget] = []
        seen: set[Tuple[str, str, str]] = set()
        for t in targets or ():
            key = (t.codec, t.base_url.rstrip("/"), t.api_key)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(t)
        if not deduped:
            return
        with self._lock:
            self._targets = deduped
            if cognitive_connection_id is not _UNSET:
                self._cognitive_connection_id = (str(cognitive_connection_id or "")).strip() or None

    def get_cognitive_connection_id(self) -> Optional[str]:
        with self._lock:
            return self._cognitive_connection_id

    def record_working_model(self, target: ProviderTarget, model: str) -> None:
        clean = (model or "").strip()
        if not clean or not target or not target.cache_fp:
            return
        with self._lock:
            self._working_models[target.cache_fp] = clean

    def get_targets(self) -> List[ProviderTarget]:
        with self._lock:
            return list(self._targets)

    def get_working_model(self, target: ProviderTarget) -> str:
        if not target or not target.cache_fp:
            return ""
        with self._lock:
            return self._working_models.get(target.cache_fp, "")

    def summary(self) -> List[Dict[str, Any]]:
        """Returns keyless metadata of active runtime UI connections for /api/llm/status and /api/health."""
        with self._lock:
            targets = list(self._targets)
            models = dict(self._working_models)
            cog_id = self._cognitive_connection_id
        return [
            {
                "id": t.connection_id or t.cooldown_key,
                "label": t.label,
                "presetId": t.preset_id or None,
                "codec": t.codec,
                "baseUrl": t.base_url,
                "model": (t.default_model or models.get(t.cache_fp) or None),
                "isLocal": t.is_local,
                "hasKey": bool(t.api_key),
                "enabled": True,
                "isCognitiveSlot": bool(cog_id and t.connection_id == cog_id),
            }
            for t in targets
        ]


runtime_connections = RuntimeConnectionRegistry()


def resolve_env_api_keys(provider: str) -> List[str]:
    mapping = {
        "groq": ("GROQ_API_KEY", "GROQ_API_KEYS"),
        "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS"),
        "gemini": ("GEMINI_API_KEY", "GEMINI_API_KEYS"),
        "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_API_KEYS"),
        "mistral": ("MISTRAL_API_KEY", "MISTRAL_API_KEYS"),
    }
    env_names = mapping.get(provider, ())
    combined: List[str] = []
    for name in env_names:
        combined.extend(parse_api_key_list(os.environ.get(name, "")))
    return parse_api_key_list(combined)


def get_configured_key_counts() -> Dict[str, int]:
    return {
        "gemini": len(resolve_env_api_keys("gemini")),
        "groq": len(resolve_env_api_keys("groq")),
        "openrouter": len(resolve_env_api_keys("openrouter")),
        "deepseek": len(resolve_env_api_keys("deepseek")),
        "mistral": len(resolve_env_api_keys("mistral")),
    }


def resolve_env_connections() -> List[ConnectionSpec]:
    """Migrates explicit .env variables (or AMADEUS_LLM_CONNECTIONS JSON) into ordered ConnectionSpecs."""
    raw_json = (os.environ.get("AMADEUS_LLM_CONNECTIONS") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                out: List[ConnectionSpec] = []
                for idx, item in enumerate(parsed):
                    if not isinstance(item, dict):
                        continue
                    spec = connection_spec_from_obj(item, fallback_id=f"env-json-{idx + 1}")
                    if spec:
                        out.append(spec)
                if out:
                    return out
        except (ValueError, TypeError):
            pass

    conns: List[ConnectionSpec] = []
    env_presets = (
        ("groq", "Groq Cloud"),
        ("openrouter", "OpenRouter"),
        ("gemini", "Google Gemini"),
        ("deepseek", "DeepSeek"),
        ("mistral", "Mistral AI"),
    )
    for pid, default_label in env_presets:
        preset = PRESETS_BY_ID[pid]
        keys = resolve_env_api_keys(pid)
        for idx, key in enumerate(keys):
            suffix = f" #{idx + 1}" if len(keys) > 1 else ""
            conns.append(
                ConnectionSpec(
                    id=f"env-{pid}-{idx + 1}",
                    label=f"{default_label}{suffix} (.env)",
                    codec=preset.codec,
                    base_url=preset.base_url,
                    api_key=key,
                    model=preset.default_model,
                    enabled=True,
                    preset_id=pid,
                    extra_headers=dict(preset.extra_headers),
                )
            )

    local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    local_model = (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    compat_key = (os.environ.get("OPENAI_COMPAT_API_KEY") or "").strip()
    if local_url:
        rt = infer_local_runtime(local_url) if is_local_host_url(local_url) else "custom"
        pid = rt if rt in ("ollama", "lmstudio", "llamacpp") else "custom"
        conns.append(
            ConnectionSpec(
                id="env-local-1",
                label=f"{PRESETS_BY_ID[pid].label} (.env)",
                codec="openai",
                base_url=local_url,
                api_key=compat_key,
                model=local_model,
                enabled=True,
                preset_id=pid,
            )
        )

    compat_url = (os.environ.get("OPENAI_COMPAT_BASE_URL") or "").strip()
    compat_model = (os.environ.get("OPENAI_COMPAT_MODEL") or "").strip()
    if compat_url and compat_url != local_url:
        conns.append(
            ConnectionSpec(
                id="env-compat-1",
                label="Custom OpenAI-Compat (.env)",
                codec="openai",
                base_url=compat_url,
                api_key=compat_key,
                model=compat_model,
                enabled=True,
                preset_id="custom",
            )
        )

    return conns


def get_env_connections_summary() -> List[Dict[str, Any]]:
    """Returns keyless metadata of .env-configured connections for /api/llm/status and /api/health."""
    out: List[Dict[str, Any]] = []
    for c in resolve_env_connections():
        out.append(
            {
                "id": c.id,
                "label": c.label,
                "presetId": c.preset_id or None,
                "codec": c.codec,
                "baseUrl": c.base_url,
                "model": c.model or None,
                "isLocal": is_local_host_url(c.base_url),
                "hasKey": bool(c.api_key),
                "enabled": c.enabled,
            }
        )
    return out


def connection_spec_from_obj(raw: Any, *, fallback_id: str = "conn-1") -> Optional[ConnectionSpec]:
    """Converts a Pydantic model or dict into a normalized ConnectionSpec (never guesses provider by key prefix)."""
    if isinstance(raw, ConnectionSpec):
        return raw

    def _get(name: str, default: Any = None) -> Any:
        if isinstance(raw, dict):
            return raw.get(name, default)
        return getattr(raw, name, default)

    preset_id = str(_get("presetId") or _get("preset_id") or "").strip().lower()
    preset = PRESETS_BY_ID.get(preset_id)

    codec_raw = str(_get("codec") or (preset.codec if preset else "openai")).strip().lower()
    codec = "gemini" if codec_raw == "gemini" else "openai"

    base_url = str(_get("baseUrl") or _get("base_url") or (preset.base_url if preset else "")).strip()
    if not base_url and codec == "gemini":
        base_url = API_BASE_GEMINI
    if not base_url:
        return None

    conn_id = str(_get("id") or fallback_id).strip() or fallback_id
    label = str(_get("label") or (preset.label if preset else "Custom Provider")).strip()
    api_key = str(_get("apiKey") or _get("api_key") or "").strip()
    model = str(_get("model") or "").strip()
    enabled = _get("enabled", True) is not False

    extra_headers: Dict[str, str] = {}
    if preset and preset.extra_headers:
        extra_headers.update(dict(preset.extra_headers))
    raw_headers = _get("extraHeaders") or _get("extra_headers")
    if isinstance(raw_headers, dict):
        for hk, hv in raw_headers.items():
            if isinstance(hk, str) and isinstance(hv, str) and hk.strip():
                extra_headers[hk.strip()] = hv.strip()

    caps: Dict[str, bool] = {}
    raw_caps = _get("capabilities")
    if isinstance(raw_caps, dict):
        for ck in ("vision", "tools", "reasoning"):
            if ck in raw_caps and raw_caps[ck] is not None:
                caps[ck] = bool(raw_caps[ck])
    elif raw_caps is not None:
        for ck in ("vision", "tools", "reasoning"):
            val = getattr(raw_caps, ck, None)
            if val is not None:
                caps[ck] = bool(val)

    raw_reasoning = str(_get("reasoningLevel") or _get("reasoning_level") or "auto").strip().lower()
    reasoning_level = raw_reasoning if raw_reasoning in ("auto", "off", "low", "medium", "high") else "auto"

    return ConnectionSpec(
        id=conn_id,
        label=label,
        codec=codec,
        base_url=base_url,
        api_key=api_key,
        model=model,
        enabled=enabled,
        preset_id=preset_id,
        extra_headers=extra_headers,
        capabilities=caps,
        reasoning_level=reasoning_level,
    )


def build_target_from_connection(conn: ConnectionSpec, validated_url: str) -> ProviderTarget:
    """Builds an executable ProviderTarget strictly from an explicit ConnectionSpec."""
    is_local = is_local_host_url(validated_url)
    dialect = infer_dialect(conn.preset_id, validated_url, conn.codec)
    rt = infer_local_runtime(validated_url) if is_local else "cloud"
    fp = key_fingerprint(f"{validated_url}|{conn.api_key}")
    key_fp = key_fingerprint(conn.api_key)

    if conn.codec == "gemini":
        provider = "gemini"
        suffix = ""
        legacy_fp = conn.api_key[-8:] if len(conn.api_key) >= 8 else (conn.api_key or fp)
        cooldown_key = f"conn:{conn.id}:{key_fp}" if conn.id else f"gemini:{key_fp}"
    elif dialect == "groq":
        provider = "groq"
        suffix = "(Groq LPU)"
        legacy_fp = conn.api_key[-8:] if len(conn.api_key) >= 8 else fp
        cooldown_key = f"conn:{conn.id}:{key_fp}" if conn.id else f"groq:{key_fp}"
    elif dialect == "openrouter":
        provider = "openrouter"
        suffix = "(OpenRouter)"
        legacy_fp = conn.api_key[-8:] if len(conn.api_key) >= 8 else fp
        cooldown_key = f"conn:{conn.id}:{key_fp}" if conn.id else f"openrouter:{key_fp}"
    else:
        provider = "local" if is_local else (conn.preset_id or "openai_compat")
        suffix_map = {
            "ollama": "(Ollama Local)",
            "lmstudio": "(LM Studio)",
            "llamacpp": "(llama.cpp)",
        }
        suffix = suffix_map.get(rt, f"({conn.label})" if conn.label else ("(Local LLM)" if is_local else "(OpenAI-Compat)"))
        legacy_fp = f"{provider}:{fp}"
        cooldown_key = f"conn:{conn.id}:{fp}" if conn.id else f"{provider}:{fp}"

    extra_headers = dict(conn.extra_headers)
    if dialect == "openrouter":
        extra_headers.setdefault("HTTP-Referer", "http://localhost:5173")
        extra_headers.setdefault("X-Title", "OpenAmadeus")

    default_model = conn.model.strip()
    if not default_model and dialect == "openrouter":
        default_model = ""

    return ProviderTarget(
        provider=provider,
        codec=conn.codec,
        base_url=validated_url.rstrip("/"),
        api_key=conn.api_key.strip(),
        label=(conn.label or provider).upper(),
        suffix=suffix,
        cooldown_key=cooldown_key,
        cache_fp=legacy_fp,
        extra_headers=extra_headers,
        default_model=default_model,
        is_local=is_local,
        runtime=rt,
        connection_id=conn.id,
        preset_id=conn.preset_id or provider,
        dialect=dialect,
        capabilities=dict(conn.capabilities),
        reasoning_level=conn.reasoning_level,
    )


def _legacy_detect_provider_from_key(api_key: str) -> str:
    """Isolated legacy adapter ONLY for deprecated ChatRequest(apiKey=...) callers without llmConnections."""
    clean = (api_key or "").strip()
    if clean.startswith("gsk_"):
        return "groq"
    if clean.startswith("sk-or-"):
        return "openrouter"
    return "gemini"


def _legacy_selected_model_hint(selected_model: str, local_model: str) -> Optional[str]:
    sel = (selected_model or "").strip().lower()
    if not sel or sel == "offline":
        return None
    if sel.startswith(("local:", "ollama:", "lmstudio:", "llamacpp:")):
        return "local"
    if local_model and sel == local_model.strip().lower():
        return "local"
    if sel.startswith("gemini"):
        return "gemini"
    if ":free" in sel or sel == OPENROUTER_DEFAULT_MODEL or (
        "/" in sel and not sel.startswith(("openai/gpt-oss", "qwen/", "meta-llama/"))
    ):
        return "openrouter"
    if sel.startswith(("llama-", "openai/gpt-oss", "qwen/", "meta-llama/")):
        return "groq"
    return None


def _legacy_key_to_connection(api_key: str, idx: int) -> ConnectionSpec:
    pid = _legacy_detect_provider_from_key(api_key)
    preset = PRESETS_BY_ID[pid]
    return ConnectionSpec(
        id=f"legacy-{pid}-{idx + 1}",
        label=preset.label,
        codec=preset.codec,
        base_url=preset.base_url,
        api_key=api_key.strip(),
        model="",
        enabled=True,
        preset_id=pid,
        extra_headers=dict(preset.extra_headers),
    )


def migrate_legacy_request_to_connections(req: Any) -> Tuple[List[ConnectionSpec], bool]:
    """Adapts legacy apiKey/apiKeys/llmConfig request fields into ordered ConnectionSpecs.

    Returns (connections, used_legacy_payload).
    """
    explicit_primary = (getattr(req, "apiKey", None) or "").strip()
    explicit_extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    llm_cfg = getattr(req, "llmConfig", None)

    mode = (getattr(llm_cfg, "mode", None) or "auto").strip().lower() if llm_cfg else "auto"
    if mode not in ("auto", "cloud", "local", "openai_compat"):
        mode = "auto"

    cfg_base_url = (getattr(llm_cfg, "baseUrl", None) or "").strip() if llm_cfg else ""
    cfg_local_model = (getattr(llm_cfg, "localModel", None) or "").strip() if llm_cfg else ""
    cfg_custom_key = (getattr(llm_cfg, "customApiKey", None) or "").strip() if llm_cfg else ""

    has_explicit_legacy = bool(
        explicit_primary
        or explicit_extra
        or cfg_base_url
        or cfg_local_model
        or mode in ("local", "openai_compat", "cloud")
    )
    if not has_explicit_legacy:
        return [], False

    allow_fallback = getattr(req, "allowModelFallback", True) is not False
    sel = (getattr(req, "selectedModel", None) or "").strip()

    env_local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    env_local_model = (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    env_custom_key = (os.environ.get("OPENAI_COMPAT_API_KEY") or "").strip()

    raw_local_url = cfg_base_url or env_local_url
    if not raw_local_url and mode == "local":
        raw_local_url = DEFAULT_OLLAMA_URL
    local_model = cfg_local_model or env_local_model
    custom_key = cfg_custom_key or env_custom_key

    local_conn: Optional[ConnectionSpec] = None
    if raw_local_url and mode != "cloud":
        rt = infer_local_runtime(raw_local_url) if is_local_host_url(raw_local_url) else "custom"
        pid = rt if rt in ("ollama", "lmstudio", "llamacpp") else "custom"
        local_conn = ConnectionSpec(
            id="legacy-local",
            label=PRESETS_BY_ID[pid].label,
            codec="openai",
            base_url=raw_local_url,
            api_key=custom_key,
            model=local_model,
            enabled=True,
            preset_id=pid,
        )

    selected_hint = _legacy_selected_model_hint(sel, local_model)
    cloud_conns: List[ConnectionSpec] = []
    if mode != "local" or allow_fallback:
        explicit_all = parse_api_key_list(([explicit_primary] if explicit_primary else []) + explicit_extra)
        if explicit_primary:
            ordered_keys = explicit_all
            if selected_hint in ("gemini", "groq", "openrouter"):
                matching = [k for k in ordered_keys if _legacy_detect_provider_from_key(k) == selected_hint]
                others = [k for k in ordered_keys if _legacy_detect_provider_from_key(k) != selected_hint]
                ordered_keys = matching + others
            cloud_conns = [_legacy_key_to_connection(k, i) for i, k in enumerate(ordered_keys)]
        else:
            env_conns = [c for c in resolve_env_connections() if not is_local_host_url(c.base_url)]
            extra_conns = [_legacy_key_to_connection(k, i + len(env_conns)) for i, k in enumerate(explicit_extra)]
            combined = env_conns + extra_conns
            if selected_hint in ("gemini", "groq", "openrouter") and combined:
                matching = [c for c in combined if c.preset_id == selected_hint]
                others = [c for c in combined if c.preset_id != selected_hint]
                combined = matching + others
            cloud_conns = combined

    ordered: List[ConnectionSpec] = []
    if mode in ("local", "openai_compat"):
        if local_conn:
            ordered.append(local_conn)
        if allow_fallback:
            ordered.extend(cloud_conns)
    elif mode == "cloud":
        ordered.extend(cloud_conns)
    else:
        if selected_hint == "local" and local_conn:
            ordered.append(local_conn)
            if allow_fallback:
                ordered.extend(cloud_conns)
        else:
            ordered.extend(cloud_conns)
            if local_conn and (allow_fallback or not cloud_conns):
                ordered.append(local_conn)

    return ordered, True


async def resolve_connection_targets(
    req: Any,
    *,
    remember_runtime: bool = False,
) -> List[ProviderTarget]:
    """Resolves ordered, SSRF-validated ProviderTargets from explicit connections, legacy fields, or .env."""
    sel = (getattr(req, "selectedModel", None) or "").strip()
    if sel.lower() == "offline":
        return []

    allow_fallback = getattr(req, "allowModelFallback", True) is not False
    selected_conn_id = (getattr(req, "selectedConnectionId", None) or "").strip()

    raw_conns = getattr(req, "llmConnections", None) or []
    specs: List[ConnectionSpec] = []
    used_explicit_registry = False
    used_legacy_payload = False

    if raw_conns:
        used_explicit_registry = True
        for idx, item in enumerate(raw_conns):
            spec = connection_spec_from_obj(item, fallback_id=f"conn-{idx + 1}")
            if spec and spec.enabled:
                specs.append(spec)
    else:
        legacy_specs, used_legacy_payload = migrate_legacy_request_to_connections(req)
        if used_legacy_payload:
            specs = legacy_specs
        else:
            specs = [c for c in resolve_env_connections() if c.enabled]
            # Honor selectedModel hint on .env fallback when no explicit connectionId is given
            if sel and not selected_conn_id and specs:
                hint = _legacy_selected_model_hint(sel, "")
                if hint:
                    matching = [c for c in specs if c.preset_id == hint or (hint == "local" and is_local_host_url(c.base_url))]
                    others = [c for c in specs if c not in matching]
                    specs = matching + others

    # Validate each connection's baseUrl through SSRF guard
    targets: List[ProviderTarget] = []
    for spec in specs:
        validated_url, err = await normalize_and_validate_base_url(spec.base_url, codec=spec.codec)
        if not validated_url:
            if spec.id:
                connection_health.record_failure(
                    f"conn:{spec.id}:{key_fingerprint(spec.api_key)}",
                    0,
                    err or "URL bloqueada pela política SSRF.",
                    is_local=is_local_host_url(spec.base_url),
                    status_override="unreachable",
                )
            continue
        target = build_target_from_connection(spec, validated_url)
        # Keep legacy cooldown_key format for non-registry single-key tests
        if not used_explicit_registry and spec.id.startswith("legacy-") and not target.is_local:
            fp = key_fingerprint(spec.api_key)
            target = ProviderTarget(
                **{**target.__dict__, "cooldown_key": f"{target.provider}:{fp}"}
            )
        targets.append(target)

    # Promote explicitly selected connection to index 0 (preserving order of remaining targets)
    if selected_conn_id and len(targets) > 1:
        picked = [t for t in targets if t.connection_id == selected_conn_id]
        if picked:
            others = [t for t in targets if t.connection_id != selected_conn_id]
            targets = picked + others

    # Remember full validated UI/legacy targets (before strict-mode truncation) for background compute
    if remember_runtime and targets and (used_explicit_registry or used_legacy_payload):
        cognitive_conn_id = (getattr(req, "cognitiveConnectionId", None) or "").strip() or None
        runtime_connections.remember(targets, cognitive_connection_id=cognitive_conn_id)

    # Strict mode locks to the primary endpoint/codec while still permitting same-endpoint key rotation
    if not allow_fallback and targets:
        primary = targets[0]
        targets = [
            t for t in targets
            if t.codec == primary.codec and t.base_url == primary.base_url
        ]

    # Self-healing ordering: move cooled / auth-broken connections behind healthy ones
    if len(targets) > 1:
        healthy = [t for t in targets if not connection_health.is_degraded(t.cooldown_key, t.provider)]
        degraded = [t for t in targets if connection_health.is_degraded(t.cooldown_key, t.provider)]
        targets = healthy + degraded

    return targets


def has_cross_endpoint_backups(req: Any, primary: ProviderTarget) -> bool:
    """True when the request has additional enabled connections pointing to a different endpoint/codec."""
    raw_conns = getattr(req, "llmConnections", None) or []
    if raw_conns:
        for idx, item in enumerate(raw_conns):
            spec = connection_spec_from_obj(item, fallback_id=f"conn-{idx + 1}")
            if not spec or not spec.enabled:
                continue
            if spec.codec != primary.codec or spec.base_url.rstrip("/") != primary.base_url.rstrip("/"):
                return True
        return False

    # Legacy check
    extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    if any(_legacy_detect_provider_from_key(k) != primary.provider for k in extra):
        return True
    llm_cfg = getattr(req, "llmConfig", None)
    cfg_url = (getattr(llm_cfg, "baseUrl", None) or "").strip() if llm_cfg else ""
    mode = (getattr(llm_cfg, "mode", None) or "auto").strip().lower() if llm_cfg else "auto"
    if cfg_url and mode != "cloud" and not primary.is_local:
        return True
    return False
