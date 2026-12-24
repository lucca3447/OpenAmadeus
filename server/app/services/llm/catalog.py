"""Unified backend LLM model discovery, capability inference, TTL caching, and catalog builder."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

from app.core.config import (
    GROQ_FALLBACK_MODELS,
    OPENROUTER_DEFAULT_MODEL,
    OPENROUTER_FREE_MODELS,
    PREFERRED_GEMINI_MODELS,
)
from app.services.llm.gemini import GeminiError, score_model
from app.services.llm.registry import (
    ConnectionHealth,
    ProviderTarget,
    connection_health,
    get_presets_payload,
    infer_local_runtime,
    is_auth_error_code,
    is_local_host_url,
    key_fingerprint,
)

CLOUD_DISCOVERY_TTL_SEC = 600.0
LOCAL_DISCOVERY_TTL_SEC = 30.0

_NON_CHAT_RE = re.compile(
    r"(embed|embedding|rerank|whisper|tts|kokoro|stable-diffusion|flux|sdxl|nomic-embed|bge-|e5-|mxbai-embed|all-minilm|snowflake-arctic-embed|moderation|orpheus|safeguard|prompt-guard|allam|aqa)",
    re.I,
)
_VISION_HINT_RE = re.compile(
    r"(vision|vl\b|vlm|llava|pixtral|minicpm|moondream|qwen.*vl|gemma[-_]?[34]|llama-4|scout|maverick|internvl|molmo|bakllava|granite-vision|gpt-4o|gpt-4\.1|claude-3|claude-4|gemini)",
    re.I,
)
_REASONING_HINT_RE = re.compile(
    r"(deepseek-r1|deepseek-reasoner|\bqwq\b|\bo1\b|\bo3\b|\bo4\b|thinking|reasoner|qwen3|gpt-oss|gemini-2\.5|gemini-3)",
    re.I,
)
_PARAM_SIZE_RE = re.compile(r"(?:^|[-_:/\s])(\d+(?:\.\d+)?)\s*b(?:\b|[-_:.])", re.I)


@dataclass
class CatalogModelEntry:
    id: str
    label: str
    connection_id: str = ""
    connection_label: str = ""
    preset_id: str = ""
    codec: str = "openai"
    is_local: bool = False
    is_free: Optional[bool] = None
    is_recommended: bool = False
    loaded: bool = False
    size_mb: Optional[int] = None
    vram_mb: Optional[int] = None
    estimated_vram_mb: Optional[int] = None
    capabilities: Dict[str, bool] = field(default_factory=lambda: {"vision": False, "tools": True, "reasoning": False})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "connectionId": self.connection_id or None,
            "connectionLabel": self.connection_label or None,
            "presetId": self.preset_id or None,
            "codec": self.codec,
            "isLocal": self.is_local,
            "isFree": self.is_free,
            "isRecommended": self.is_recommended,
            "loaded": self.loaded,
            "sizeMb": self.size_mb,
            "vramMb": self.vram_mb,
            "estimatedVramMb": self.estimated_vram_mb,
            "visionLikely": bool(self.capabilities.get("vision")),
            "capabilities": dict(self.capabilities),
        }


@dataclass
class DiscoveryResult:
    ok: bool
    source: str  # "live" | "cache" | "pinned" | "emergency_fallback" | "error"
    models: List[CatalogModelEntry] = field(default_factory=list)
    runtime: str = "cloud"
    health: Optional[ConnectionHealth] = None
    error: Optional[str] = None
    error_code: Optional[int] = None
    latency_ms: float = 0.0


# Key: (codec, base_url, key_fp, include_non_chat) -> (monotonic_ts, DiscoveryResult)
_DISCOVERY_CACHE: Dict[Tuple[str, str, str, bool], Tuple[float, DiscoveryResult]] = {}


def clear_discovery_cache() -> None:
    _DISCOVERY_CACHE.clear()


def estimate_model_vram_mb(
    model_name: str,
    *,
    size_mb: Optional[int] = None,
    vram_mb: Optional[int] = None,
) -> int:
    """Conservative VRAM estimate in MB for a local LLM (prefers live Ollama /api/ps vram_mb)."""
    if vram_mb is not None and vram_mb > 0:
        return int(vram_mb)
    if size_mb is not None and size_mb > 0:
        return int(round(size_mb * 1.15))
    low = (model_name or "").lower()
    # Explicit verified GGUF Q4 footprints (ADR-05, v0.8.5 — Gemma 4 E4B deferred to v0.10.0)
    if "qwen3.5" in low and "4b" in low:
        return 4100
    if "qwen3-vl" in low and "4b" in low:
        return 5400
    if "qwen3.5" in low and "9b" in low:
        return 7700
    if "minicpm-v" in low and ("4.5" in low or "8b" in low):
        return 7300
    m = _PARAM_SIZE_RE.search(low)
    if m:
        try:
            params_b = float(m.group(1))
            if params_b <= 2.0:
                return 1800
            if params_b <= 4.5:
                return 3200
            if params_b <= 9.0:
                return 5800
            if params_b <= 15.0:
                return 9600
            if params_b <= 24.0:
                return 14500
            return 19000
        except ValueError:
            pass
    return 4500


def infer_model_capabilities(
    model_id: str,
    *,
    codec: str = "openai",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, bool]:
    """Infers {vision, tools, reasoning} from live provider metadata with regex fallback."""
    mid = (model_id or "").strip()
    low = mid.lower()
    if codec == "gemini":
        is_chat = "embedding" not in low and "aqa" not in low
        return {
            "vision": is_chat,
            "tools": is_chat,
            "reasoning": bool(_REASONING_HINT_RE.search(low)),
        }

    vision = bool(_VISION_HINT_RE.search(low))
    tools = True
    reasoning = bool(_REASONING_HINT_RE.search(low))

    if isinstance(meta, dict):
        # OpenRouter architecture / supported_parameters
        arch = meta.get("architecture")
        if isinstance(arch, dict):
            in_mods = arch.get("input_modalities")
            if isinstance(in_mods, list):
                vision = any(str(x).lower() == "image" for x in in_mods)
            else:
                mod_str = str(arch.get("modality") or "").lower()
                if mod_str:
                    vision = "image" in mod_str or vision

        sup_params = meta.get("supported_parameters")
        if isinstance(sup_params, list):
            lower_params = {str(p).lower() for p in sup_params}
            tools = "tools" in lower_params
            if "reasoning" in lower_params or "include_reasoning" in lower_params:
                reasoning = True

        # Generic capabilities dict (some OpenAI-compat gateways)
        caps = meta.get("capabilities")
        if isinstance(caps, dict):
            if "vision" in caps:
                vision = bool(caps["vision"])
            if "tools" in caps or "function_calling" in caps:
                tools = bool(caps.get("tools", caps.get("function_calling", tools)))
            if "reasoning" in caps:
                reasoning = bool(caps["reasoning"])

        # LM Studio v0 metadata
        if str(meta.get("type") or "").lower() == "vlm":
            vision = True

    return {"vision": vision, "tools": tools, "reasoning": reasoning}


def format_model_label(model_id: str, target: ProviderTarget, *, is_free: Optional[bool] = None) -> str:
    if model_id == OPENROUTER_DEFAULT_MODEL:
        return "OpenRouter Auto (Free)"
    if target.dialect == "groq":
        if "llama-3.3-70b" in model_id:
            return "Llama 3.3 70B (Versatile)"
        if "llama-3.1-8b" in model_id:
            return "Llama 3.1 8B (Instant)"
        if "gpt-oss-120b" in model_id:
            return "GPT-OSS 120B"
        if "gpt-oss-20b" in model_id:
            return "GPT-OSS 20B"
        return re.sub(r"^(?:meta-llama/|openai/|qwen/)", "", model_id, flags=re.I)
    if target.dialect == "openrouter":
        clean = model_id.replace(":free", "")
        short = clean.split("/", 1)[-1] if "/" in clean else clean
        return f"{short} (Free)" if is_free else short
    if target.codec == "gemini":
        return model_id
    if target.is_local:
        return model_id
    return model_id


def _score_groq_model(model_id: str) -> int:
    score = 0
    low = model_id.lower()
    if "llama-3.3-70b" in low:
        score += 160
    elif "70b" in low:
        score += 110
    elif "120b" in low:
        score += 100
    elif "27b" in low or "32b" in low:
        score += 85
    elif "20b" in low:
        score += 70
    elif "8b" in low:
        score += 50
    if "llama" in low:
        score += 30
    if "versatile" in low:
        score += 20
    if "qwen" in low:
        score += 20
    if "gpt-oss" in low:
        score += 10
    if "instant" in low:
        score += 10
    return score


def _score_openrouter_model(model_id: str, is_free: bool) -> Tuple[int, int]:
    low = model_id.lower()
    if low == OPENROUTER_DEFAULT_MODEL:
        return (2, 1000)
    tier = 1 if is_free else 0
    s = 0
    if "gemma-4" in low:
        s += 100
    elif "gemma" in low:
        s += 80
    if "liquid" in low or "lfm" in low:
        s += 90
    if "nemotron" in low:
        s += 85
    if "qwen" in low:
        s += 75
    if "deepseek" in low:
        s += 72
    if "llama" in low:
        s += 65
    if "mistral" in low:
        s += 60
    return (tier, s)


def _root_origin(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _make_entry(
    mid: str,
    target: ProviderTarget,
    *,
    meta: Optional[Dict[str, Any]] = None,
    is_free: Optional[bool] = None,
    is_recommended: bool = False,
    loaded: bool = False,
    size_mb: Optional[int] = None,
    vram_mb: Optional[int] = None,
) -> CatalogModelEntry:
    caps = infer_model_capabilities(mid, codec=target.codec, meta=meta)
    # Apply explicit connection-level capability overrides if present
    for k, v in (target.capabilities or {}).items():
        if k in caps:
            caps[k] = bool(v)
    est_vram = estimate_model_vram_mb(mid, size_mb=size_mb, vram_mb=vram_mb) if target.is_local else None
    return CatalogModelEntry(
        id=mid,
        label=format_model_label(mid, target, is_free=is_free),
        connection_id=target.connection_id,
        connection_label=target.label,
        preset_id=target.preset_id,
        codec=target.codec,
        is_local=target.is_local,
        is_free=is_free,
        is_recommended=is_recommended,
        loaded=loaded,
        size_mb=size_mb,
        vram_mb=vram_mb,
        estimated_vram_mb=est_vram,
        capabilities=caps,
    )


def _ensure_pinned_first(models: List[CatalogModelEntry], target: ProviderTarget) -> List[CatalogModelEntry]:
    pinned = (target.default_model or "").strip()
    if not pinned:
        return models
    existing = next((m for m in models if m.id == pinned), None)
    rest = [m for m in models if m.id != pinned]
    if existing:
        existing.is_recommended = True
        return [existing, *rest]
    is_free = True if (target.dialect == "openrouter" and (pinned == OPENROUTER_DEFAULT_MODEL or pinned.endswith(":free"))) else None
    pinned_entry = _make_entry(pinned, target, is_free=is_free, is_recommended=True)
    return [pinned_entry, *rest]


def _emergency_fallback_models(target: ProviderTarget) -> List[CatalogModelEntry]:
    if target.codec == "gemini":
        ids = list(PREFERRED_GEMINI_MODELS)
        entries = [_make_entry(mid, target, is_recommended=(i == 0)) for i, mid in enumerate(ids)]
        return _ensure_pinned_first(entries, target)
    if target.dialect == "openrouter":
        ids = list(OPENROUTER_FREE_MODELS)
        if OPENROUTER_DEFAULT_MODEL not in ids:
            ids.insert(0, OPENROUTER_DEFAULT_MODEL)
        entries = [_make_entry(mid, target, is_free=True, is_recommended=(i == 0)) for i, mid in enumerate(ids)]
        return _ensure_pinned_first(entries, target)
    if target.dialect == "groq":
        entries = [_make_entry(mid, target, is_recommended=(i == 0)) for i, mid in enumerate(GROQ_FALLBACK_MODELS)]
        return _ensure_pinned_first(entries, target)
    if target.default_model:
        return [_make_entry(target.default_model, target, is_recommended=True)]
    return []


async def _discover_gemini_live(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    *,
    timeout_sec: float,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    url = f"{target.base_url.rstrip('/')}/models?pageSize=1000"
    headers = {"Content-Type": "application/json", "x-goog-api-key": target.api_key}
    try:
        res = await client.get(url, headers=headers, timeout=timeout_sec)
    except Exception as exc:
        lat = (time.perf_counter() - t0) * 1000.0
        err_msg = f"Erro de conexão (GEMINI): {type(exc).__name__}"
        health = connection_health.record_failure(target.cooldown_key, 0, err_msg, is_local=target.is_local, latency_ms=lat)
        fallback = _emergency_fallback_models(target)
        return DiscoveryResult(
            ok=bool(fallback),
            source="emergency_fallback" if fallback else "error",
            models=fallback,
            runtime=target.runtime,
            health=health,
            error=err_msg,
            error_code=0,
            latency_ms=lat,
        )

    lat = (time.perf_counter() - t0) * 1000.0
    if res.status_code != 200:
        err_msg = res.text[:240]
        try:
            body = res.json()
            if isinstance(body, dict):
                err_msg = (body.get("error") or {}).get("message") or err_msg
        except ValueError:
            pass
        health = connection_health.record_failure(target.cooldown_key, res.status_code, err_msg, is_local=target.is_local, latency_ms=lat)
        # Never mask auth/invalid-key errors with emergency fallback lists!
        if is_auth_error_code(res.status_code, err_msg):
            return DiscoveryResult(
                ok=False,
                source="error",
                models=[],
                runtime=target.runtime,
                health=health,
                error=err_msg,
                error_code=res.status_code,
                latency_ms=lat,
            )
        fallback = _emergency_fallback_models(target)
        return DiscoveryResult(
            ok=bool(fallback),
            source="emergency_fallback" if fallback else "error",
            models=fallback,
            runtime=target.runtime,
            health=health,
            error=err_msg,
            error_code=res.status_code,
            latency_ms=lat,
        )

    try:
        data = res.json()
    except ValueError as exc:
        err_msg = f"Resposta JSON inválida do Gemini: {exc}"
        health = connection_health.record_failure(target.cooldown_key, 502, err_msg, latency_ms=lat)
        fallback = _emergency_fallback_models(target)
        return DiscoveryResult(
            ok=bool(fallback),
            source="emergency_fallback" if fallback else "error",
            models=fallback,
            runtime=target.runtime,
            health=health,
            error=err_msg,
            error_code=502,
            latency_ms=lat,
        )

    usable = [
        m["name"].replace("models/", "")
        for m in data.get("models", [])
        if isinstance(m, dict)
        and "generateContent" in (m.get("supportedGenerationMethods") or [])
        and str(m.get("name") or "").replace("models/", "").startswith("gemini")
        and not re.search(r"tts|image|audio|live|embedding", str(m.get("name") or ""), re.I)
    ]

    ordered: List[str] = []
    for pref in PREFERRED_GEMINI_MODELS:
        if pref in usable and pref not in ordered:
            ordered.append(pref)
    flash = [m for m in usable if "flash" in m and m not in ordered]
    flash.sort(key=score_model, reverse=True)
    ordered.extend(flash)
    remaining = [m for m in usable if m not in ordered]
    remaining.sort(key=score_model, reverse=True)
    ordered.extend(remaining)

    entries = [_make_entry(mid, target, is_recommended=(i == 0)) for i, mid in enumerate(ordered)]
    entries = _ensure_pinned_first(entries, target)
    if not entries:
        health = connection_health.record_failure(
            target.cooldown_key, 404, "Nenhum modelo Gemini disponível.", latency_ms=lat, status_override="no_models"
        )
        return DiscoveryResult(ok=False, source="error", models=[], runtime=target.runtime, health=health, error="Nenhum modelo Gemini disponível.", error_code=404, latency_ms=lat)

    health = connection_health.record_success(target.cooldown_key, model=entries[0].id, latency_ms=lat)
    return DiscoveryResult(ok=True, source="live", models=entries, runtime=target.runtime, health=health, latency_ms=lat)


async def _discover_openai_live(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    *,
    timeout_sec: float,
    include_non_chat: bool = False,
) -> DiscoveryResult:
    t0 = time.perf_counter()
    normalized = target.base_url.rstrip("/")
    headers: Dict[str, str] = dict(target.extra_headers)
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"

    is_local = target.is_local or is_local_host_url(normalized)
    runtime = target.runtime if target.runtime != "cloud" else (infer_local_runtime(normalized) if is_local else "cloud")
    origin = _root_origin(normalized)

    models_by_id: Dict[str, CatalogModelEntry] = {}
    errors: List[str] = []
    http_status: Optional[int] = None
    http_err_msg: str = ""

    # 1. Standard OpenAI-compatible /models
    try:
        res = await client.get(f"{normalized}/models", headers=headers, timeout=timeout_sec)
        if res.status_code == 200:
            payload = res.json()
            raw_items = payload.get("data") if isinstance(payload, dict) else None
            if raw_items is None and isinstance(payload, list):
                raw_items = payload
            for item in raw_items or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or "").strip()
                if not mid:
                    continue
                if target.dialect == "groq" and item.get("active", True) is False:
                    continue
                is_free: Optional[bool] = None
                if target.dialect == "openrouter":
                    pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
                    is_free = (
                        mid == OPENROUTER_DEFAULT_MODEL
                        or mid.endswith(":free")
                        or (str(pricing.get("prompt", "")) == "0" and str(pricing.get("completion", "")) == "0")
                    )
                models_by_id[mid] = _make_entry(mid, target, meta=item, is_free=is_free)
        else:
            http_status = res.status_code
            try:
                body = res.json()
                if isinstance(body, dict):
                    http_err_msg = str((body.get("error") or {}).get("message") or res.text[:220])
                else:
                    http_err_msg = res.text[:220]
            except ValueError:
                http_err_msg = res.text[:220]
            errors.append(f"HTTP {res.status_code}")
    except (httpx.HTTPError, ValueError) as exc:
        http_status = 0
        http_err_msg = type(exc).__name__
        errors.append(http_err_msg)

    lat = (time.perf_counter() - t0) * 1000.0

    # Immediately surface auth failures without masking with emergency fallbacks
    if http_status is not None and is_auth_error_code(http_status, http_err_msg):
        health = connection_health.record_failure(
            target.cooldown_key, http_status, http_err_msg or f"HTTP {http_status}", is_local=is_local, latency_ms=lat
        )
        return DiscoveryResult(
            ok=False,
            source="error",
            models=[],
            runtime=runtime,
            health=health,
            error=http_err_msg or f"HTTP {http_status}",
            error_code=http_status,
            latency_ms=lat,
        )

    # 2. Enrich with Ollama /api/tags & /api/ps when loopback
    if is_local and (runtime == "ollama" or not models_by_id):
        try:
            tags_res = await client.get(f"{origin}/api/tags", timeout=min(timeout_sec, 1.5))
            if tags_res.status_code == 200:
                runtime = "ollama"
                for m in tags_res.json().get("models") or []:
                    if not isinstance(m, dict):
                        continue
                    mid = str(m.get("name") or m.get("model") or "").strip()
                    if not mid:
                        continue
                    size_bytes = m.get("size")
                    size_mb = int(size_bytes // (1024 * 1024)) if isinstance(size_bytes, (int, float)) and size_bytes > 0 else None
                    if mid not in models_by_id:
                        models_by_id[mid] = _make_entry(mid, target, size_mb=size_mb)
                    elif size_mb is not None:
                        models_by_id[mid].size_mb = size_mb
                        models_by_id[mid].estimated_vram_mb = estimate_model_vram_mb(
                            mid, size_mb=size_mb, vram_mb=models_by_id[mid].vram_mb
                        )
        except (httpx.HTTPError, ValueError):
            pass

        if runtime == "ollama":
            try:
                ps_res = await client.get(f"{origin}/api/ps", timeout=min(timeout_sec, 1.5))
                if ps_res.status_code == 200:
                    for m in ps_res.json().get("models") or []:
                        if not isinstance(m, dict):
                            continue
                        mid = str(m.get("name") or m.get("model") or "").strip()
                        if not mid:
                            continue
                        vram_bytes = m.get("size_vram")
                        vram_mb = int(vram_bytes // (1024 * 1024)) if isinstance(vram_bytes, (int, float)) and vram_bytes > 0 else None
                        if mid not in models_by_id:
                            models_by_id[mid] = _make_entry(mid, target, loaded=True, vram_mb=vram_mb)
                        else:
                            models_by_id[mid].loaded = True
                            if vram_mb is not None:
                                models_by_id[mid].vram_mb = vram_mb
                                models_by_id[mid].estimated_vram_mb = estimate_model_vram_mb(
                                    mid, size_mb=models_by_id[mid].size_mb, vram_mb=vram_mb
                                )
            except (httpx.HTTPError, ValueError):
                pass

    # 3. Enrich with LM Studio /api/v0/models when applicable
    if is_local and runtime == "lmstudio":
        try:
            lms_res = await client.get(f"{origin}/api/v0/models", timeout=min(timeout_sec, 1.5))
            if lms_res.status_code == 200:
                for m in lms_res.json().get("data") or []:
                    if not isinstance(m, dict):
                        continue
                    mid = str(m.get("id") or "").strip()
                    if not mid:
                        continue
                    mtype = str(m.get("type") or "").lower()
                    if not include_non_chat and mtype == "embeddings":
                        models_by_id.pop(mid, None)
                        continue
                    loaded = str(m.get("state") or "").lower() == "loaded"
                    if mid not in models_by_id:
                        models_by_id[mid] = _make_entry(mid, target, meta=m, loaded=loaded)
                    else:
                        models_by_id[mid].loaded = loaded
                        if mtype == "vlm":
                            models_by_id[mid].capabilities["vision"] = True
        except (httpx.HTTPError, ValueError):
            pass

    entries = [
        e for e in models_by_id.values()
        if include_non_chat or not _NON_CHAT_RE.search(e.id)
    ]

    # Dialect-specific ordering
    if target.dialect == "openrouter":
        if entries:
            if not any(e.id == OPENROUTER_DEFAULT_MODEL for e in entries):
                entries.insert(
                    0,
                    _make_entry(
                        OPENROUTER_DEFAULT_MODEL,
                        target,
                        is_free=True,
                        is_recommended=True,
                    ),
                )
            entries.sort(key=lambda e: _score_openrouter_model(e.id, bool(e.is_free)), reverse=True)
    elif target.dialect == "groq":
        entries.sort(key=lambda e: _score_groq_model(e.id), reverse=True)
    elif is_local:
        entries.sort(key=lambda e: (not e.loaded, not e.capabilities.get("vision"), e.id.lower()))
    else:
        entries.sort(key=lambda e: e.id.lower())

    if entries:
        entries[0].is_recommended = True
        entries = _ensure_pinned_first(entries, target)
        health = connection_health.record_success(target.cooldown_key, model=entries[0].id, latency_ms=lat)
        return DiscoveryResult(ok=True, source="live", models=entries, runtime=runtime, health=health, latency_ms=lat)

    # No live models returned: support manual pinned override (e.g. proxies without /v1/models)
    if target.default_model:
        pinned_entries = [_make_entry(target.default_model, target, is_recommended=True)]
        # On 404/405 (gateway doesn't implement /models), don't poison health if pinned model exists
        if http_status in (404, 405, None):
            return DiscoveryResult(
                ok=True,
                source="pinned",
                models=pinned_entries,
                runtime=runtime,
                health=connection_health.get(target.cooldown_key),
                latency_ms=lat,
            )

    # Transient failure on known cloud presets -> last-resort emergency fallback
    if not is_local and target.dialect in ("openrouter", "groq") and errors:
        fallback = _emergency_fallback_models(target)
        err_msg = f"Descoberta indisponível ({', '.join(errors)}); usando fallback de emergência."
        return DiscoveryResult(
            ok=bool(fallback),
            source="emergency_fallback" if fallback else "error",
            models=fallback,
            runtime=runtime,
            health=connection_health.get(target.cooldown_key),
            error=err_msg,
            error_code=http_status,
            latency_ms=lat,
        )

    err_msg = (
        f"Servidor LLM inacessível ({', '.join(errors)})."
        if errors
        else "Nenhum modelo disponível neste endpoint (informe um Model ID manualmente)."
    )
    status_ov = "no_models" if not errors else None
    health = connection_health.record_failure(
        target.cooldown_key,
        http_status or 0,
        err_msg,
        is_local=is_local,
        latency_ms=lat,
        status_override=status_ov,
    )
    return DiscoveryResult(
        ok=False,
        source="error",
        models=[],
        runtime=runtime,
        health=health,
        error=err_msg,
        error_code=http_status,
        latency_ms=lat,
    )


async def discover_connection_models(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    *,
    force: bool = False,
    include_non_chat: bool = False,
    timeout_sec: Optional[float] = None,
) -> DiscoveryResult:
    """Single Backend Source of Truth for model discovery & capability inference with TTL caching."""
    cache_key = (target.codec, target.base_url.rstrip("/"), key_fingerprint(target.api_key), include_non_chat)
    ttl = LOCAL_DISCOVERY_TTL_SEC if target.is_local else CLOUD_DISCOVERY_TTL_SEC
    now = time.monotonic()

    if not force and cache_key in _DISCOVERY_CACHE:
        cached_at, cached_res = _DISCOVERY_CACHE[cache_key]
        if (now - cached_at) < ttl:
            # Re-bind connection_id/label/pinned model in case user edited label or pinned model
            rebound = [
                CatalogModelEntry(**{**m.__dict__, "connection_id": target.connection_id, "connection_label": target.label})
                for m in cached_res.models
            ]
            rebound = _ensure_pinned_first(rebound, target)
            return DiscoveryResult(
                ok=cached_res.ok,
                source="cache",
                models=rebound,
                runtime=cached_res.runtime,
                health=connection_health.get(target.cooldown_key) or cached_res.health,
                error=cached_res.error,
                error_code=cached_res.error_code,
                latency_ms=0.0,
            )

    eff_timeout = timeout_sec if timeout_sec is not None else (3.0 if target.is_local else 10.0)
    if target.codec == "gemini":
        res = await _discover_gemini_live(client, target, timeout_sec=eff_timeout)
    else:
        res = await _discover_openai_live(client, target, timeout_sec=eff_timeout, include_non_chat=include_non_chat)

    # Cache live/pinned results (never cache transient errors or auth errors so fixing a key recovers instantly)
    if res.ok and res.source in ("live", "pinned"):
        _DISCOVERY_CACHE[cache_key] = (now, res)

    return res


def get_candidate_ids_for_turn(
    discovery: DiscoveryResult,
    target: ProviderTarget,
    *,
    preferred: str = "",
) -> List[str]:
    """Extracts ordered model IDs for chat execution; OpenRouter prefers zero-cost models unless paid is explicitly requested."""
    if not discovery.ok and discovery.error_code is not None and is_auth_error_code(discovery.error_code, discovery.error or ""):
        raise GeminiError(discovery.error_code, f"[{target.label}] {discovery.error or 'Invalid API key'}")

    models = list(discovery.models)
    if target.dialect == "openrouter":
        explicit_choice = (preferred or target.default_model or "").strip()
        free_ids = [m.id for m in models if m.is_free]
        if explicit_choice and not explicit_choice.endswith(":free") and explicit_choice != OPENROUTER_DEFAULT_MODEL:
            # User explicitly selected a paid model -> try it first, then free fallbacks
            ordered = [explicit_choice] + [mid for mid in free_ids if mid != explicit_choice]
        else:
            ordered = free_ids or [OPENROUTER_DEFAULT_MODEL]
        return ordered

    return [m.id for m in models]


async def build_catalog_snapshot(
    client: httpx.AsyncClient,
    targets: Sequence[ProviderTarget],
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Concurrently builds the unified frontend catalog snapshot across all enabled targets."""

    async def _one(t: ProviderTarget) -> Tuple[ProviderTarget, DiscoveryResult]:
        res = await discover_connection_models(
            client,
            t,
            force=force_refresh,
            timeout_sec=3.0 if t.is_local else 8.0,
        )
        return t, res

    pairs = await asyncio.gather(*(_one(t) for t in targets)) if targets else []

    conn_summaries: List[Dict[str, Any]] = []
    flat_models: List[Dict[str, Any]] = []

    for target, res in pairs:
        # Cap catalog entries per connection for snappy UI dropdowns (prioritizing free/loaded/recommended)
        max_items = 20 if target.dialect == "openrouter" else 16
        display_models = res.models[:max_items]
        model_dicts = [m.to_dict() for m in display_models]
        health_dict = (res.health or connection_health.get(target.cooldown_key) or ConnectionHealth()).to_dict()

        conn_summaries.append(
            {
                "id": target.connection_id,
                "label": target.label,
                "presetId": target.preset_id or None,
                "codec": target.codec,
                "baseUrl": target.base_url,
                "isLocal": target.is_local,
                "runtime": res.runtime,
                "source": res.source,
                "ok": res.ok,
                "health": health_dict,
                "error": res.error,
                "models": model_dicts,
            }
        )
        flat_models.extend(model_dicts)

    return {
        "ok": True,
        "presets": get_presets_payload(),
        "connections": conn_summaries,
        "models": flat_models,
    }
