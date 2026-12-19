"""Unified LLM provider targets, multi-key parsing, SSRF validation, and local LLM auto-discovery."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

from app.core.config import (
    API_BASE_GEMINI,
    API_BASE_GROQ,
    API_BASE_OPENROUTER,
    DEFAULT_LLAMACPP_URL,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_OLLAMA_URL,
    get_llm_allowed_hosts,
)
from app.core.ssrf import validate_ssrf_url_async
from app.services.llm.gemini import is_target_cooled

_NON_CHAT_RE = re.compile(
    r"(embed|embedding|rerank|whisper|tts|kokoro|stable-diffusion|flux|sdxl|nomic-embed|bge-|e5-|mxbai-embed|all-minilm|snowflake-arctic-embed)",
    re.I,
)
_VISION_HINT_RE = re.compile(
    r"(vision|vl\b|vlm|llava|pixtral|minicpm|moondream|qwen.*vl|gemma[-_]?[34]|llama-4|scout|maverick|internvl|molmo|bakllava|granite-vision)",
    re.I,
)
_PARAM_SIZE_RE = re.compile(r"(?:^|[-_:/\s])(\d+(?:\.\d+)?)\s*b(?:\b|[-_:.])", re.I)

LOCAL_PRESETS: Tuple[Tuple[str, str], ...] = (
    ("ollama", DEFAULT_OLLAMA_URL),
    ("lmstudio", DEFAULT_LMSTUDIO_URL),
    ("llamacpp", DEFAULT_LLAMACPP_URL),
)


@dataclass(frozen=True)
class ProviderTarget:
    provider: str  # "groq" | "openrouter" | "gemini" | "local" | "openai_compat"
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


def key_fingerprint(secret: str) -> str:
    clean = (secret or "").strip()
    if not clean:
        return "nokey"
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:8]


def detect_provider_from_key(api_key: str) -> str:
    clean = (api_key or "").strip()
    if clean.startswith("gsk_"):
        return "groq"
    if clean.startswith("sk-or-"):
        return "openrouter"
    return "gemini"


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


def resolve_env_api_keys(provider: str) -> List[str]:
    mapping = {
        "groq": ("GROQ_API_KEY", "GROQ_API_KEYS"),
        "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS"),
        "gemini": ("GEMINI_API_KEY", "GEMINI_API_KEYS"),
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
    }


def is_local_host_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


def infer_local_runtime(base_url: str) -> str:
    try:
        parsed = urlparse(base_url)
        port = parsed.port
    except ValueError:
        port = None
    if port == 11434:
        return "ollama"
    if port == 1234:
        return "lmstudio"
    if port == 8080:
        return "llamacpp"
    return "custom"


async def validate_llm_base_url(base_url: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """SSRF-validates and normalizes an OpenAI-compatible LLM base URL."""
    raw = (base_url or "").strip()
    if not raw:
        return None, "URL base do servidor LLM está vazia."
    normalized = raw.rstrip("/")
    parsed = urlparse(normalized)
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


def _root_origin(v1_url: str) -> str:
    parsed = urlparse(v1_url)
    return f"{parsed.scheme}://{parsed.netloc}"


async def list_openai_compat_models(
    client: httpx.AsyncClient,
    base_url: Optional[str],
    *,
    api_key: str = "",
    timeout_sec: float = 3.0,
    include_non_chat: bool = False,
) -> Dict[str, Any]:
    """Discovers models on a validated OpenAI-compatible / Ollama / LM Studio endpoint."""
    normalized, err = await validate_llm_base_url(base_url)
    if not normalized:
        return {"ok": False, "baseUrl": base_url or "", "models": [], "error": err}

    headers: Dict[str, str] = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    runtime = infer_local_runtime(normalized)
    origin = _root_origin(normalized)

    models_by_id: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    # 1. Standard OpenAI /v1/models
    try:
        res = await client.get(f"{normalized}/models", headers=headers, timeout=timeout_sec)
        if res.status_code == 200:
            payload = res.json()
            for item in payload.get("data") or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or "").strip()
                if not mid:
                    continue
                models_by_id[mid] = {
                    "id": mid,
                    "visionLikely": bool(_VISION_HINT_RE.search(mid)),
                    "loaded": False,
                    "sizeMb": None,
                    "vramMb": None,
                    "estimatedVramMb": estimate_model_vram_mb(mid),
                }
        else:
            errors.append(f"HTTP {res.status_code}")
    except (httpx.HTTPError, ValueError) as exc:
        errors.append(type(exc).__name__)

    # 2. Enrich with Ollama /api/tags & /api/ps when loopback or Ollama port
    if is_local_host_url(normalized) and (runtime == "ollama" or not models_by_id):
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
                    entry = models_by_id.setdefault(
                        mid,
                        {
                            "id": mid,
                            "visionLikely": bool(_VISION_HINT_RE.search(mid)),
                            "loaded": False,
                            "sizeMb": size_mb,
                            "vramMb": None,
                            "estimatedVramMb": estimate_model_vram_mb(mid, size_mb=size_mb),
                        },
                    )
                    if size_mb is not None:
                        entry["sizeMb"] = size_mb
                        entry["estimatedVramMb"] = estimate_model_vram_mb(mid, size_mb=size_mb, vram_mb=entry.get("vramMb"))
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
                        entry = models_by_id.setdefault(
                            mid,
                            {
                                "id": mid,
                                "visionLikely": bool(_VISION_HINT_RE.search(mid)),
                                "loaded": True,
                                "sizeMb": None,
                                "vramMb": vram_mb,
                                "estimatedVramMb": estimate_model_vram_mb(mid, vram_mb=vram_mb),
                            },
                        )
                        entry["loaded"] = True
                        if vram_mb is not None:
                            entry["vramMb"] = vram_mb
                            entry["estimatedVramMb"] = estimate_model_vram_mb(mid, size_mb=entry.get("sizeMb"), vram_mb=vram_mb)
            except (httpx.HTTPError, ValueError):
                pass

    # 3. Enrich with LM Studio /api/v0/models when applicable
    if is_local_host_url(normalized) and runtime == "lmstudio":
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
                    vision = mtype == "vlm" or bool(_VISION_HINT_RE.search(mid))
                    entry = models_by_id.setdefault(
                        mid,
                        {
                            "id": mid,
                            "visionLikely": vision,
                            "loaded": loaded,
                            "sizeMb": None,
                            "vramMb": None,
                            "estimatedVramMb": estimate_model_vram_mb(mid),
                        },
                    )
                    entry["loaded"] = loaded
                    entry["visionLikely"] = bool(entry["visionLikely"] or vision)
        except (httpx.HTTPError, ValueError):
            pass

    models = [
        m
        for m in models_by_id.values()
        if include_non_chat or not _NON_CHAT_RE.search(m["id"])
    ]
    models.sort(key=lambda m: (not m["loaded"], not m["visionLikely"], m["id"].lower()))

    if not models and errors:
        return {
            "ok": False,
            "baseUrl": normalized,
            "runtime": runtime,
            "isLocal": is_local_host_url(normalized),
            "models": [],
            "error": f"Servidor LLM inacessível ({', '.join(errors)}).",
        }

    return {
        "ok": True,
        "baseUrl": normalized,
        "runtime": runtime,
        "isLocal": is_local_host_url(normalized),
        "models": models,
        "error": None,
    }


async def discover_local_llm_endpoints(
    client: httpx.AsyncClient,
    *,
    base_url: Optional[str] = None,
    api_key: str = "",
    timeout_sec: float = 1.5,
) -> Dict[str, Any]:
    """Discovers models on an explicit base_url or concurrently probes Ollama, LM Studio, and llama.cpp."""
    if (base_url or "").strip():
        single = await list_openai_compat_models(client, base_url, api_key=api_key, timeout_sec=max(timeout_sec, 3.0))
        return {
            "ok": single["ok"],
            "endpoints": [single] if single["ok"] else [],
            "baseUrl": single.get("baseUrl", ""),
            "runtime": single.get("runtime", "custom"),
            "models": single.get("models", []),
            "error": single.get("error"),
        }

    async def _probe(preset_name: str, preset_url: str) -> Dict[str, Any]:
        res = await list_openai_compat_models(client, preset_url, timeout_sec=timeout_sec)
        res["runtime"] = res.get("runtime") or preset_name
        return res

    results = await asyncio.gather(*(_probe(name, url) for name, url in LOCAL_PRESETS))
    reachable = [r for r in results if r.get("ok")]
    if not reachable:
        return {
            "ok": False,
            "endpoints": [],
            "baseUrl": "",
            "runtime": "none",
            "models": [],
            "error": "Nenhum servidor local (Ollama :11434, LM Studio :1234 ou llama.cpp :8080) respondeu.",
        }

    # Prefer endpoint with loaded models, then most models
    reachable.sort(
        key=lambda r: (
            not any(m.get("loaded") for m in r.get("models", [])),
            -len(r.get("models", [])),
        )
    )
    primary = reachable[0]
    return {
        "ok": True,
        "endpoints": reachable,
        "baseUrl": primary["baseUrl"],
        "runtime": primary["runtime"],
        "models": primary["models"],
        "error": None,
    }


def build_cloud_target(api_key: str) -> ProviderTarget:
    clean = api_key.strip()
    provider = detect_provider_from_key(clean)
    fp = key_fingerprint(clean)
    legacy_fp = clean[-8:] if len(clean) >= 8 else clean
    if provider == "groq":
        return ProviderTarget(
            provider="groq",
            codec="openai",
            base_url=API_BASE_GROQ,
            api_key=clean,
            label="GROQ",
            suffix="(Groq LPU)",
            cooldown_key=f"groq:{fp}",
            cache_fp=legacy_fp,
            extra_headers={},
            is_local=False,
            runtime="cloud",
        )
    if provider == "openrouter":
        return ProviderTarget(
            provider="openrouter",
            codec="openai",
            base_url=API_BASE_OPENROUTER,
            api_key=clean,
            label="OPENROUTER",
            suffix="(OpenRouter)",
            cooldown_key=f"openrouter:{fp}",
            cache_fp=legacy_fp,
            extra_headers={
                "HTTP-Referer": "http://localhost:5173",
                "X-Title": "OpenAmadeus",
            },
            is_local=False,
            runtime="cloud",
        )
    return ProviderTarget(
        provider="gemini",
        codec="gemini",
        base_url=API_BASE_GEMINI,
        api_key=clean,
        label="GEMINI",
        suffix="",
        cooldown_key=f"gemini:{fp}",
        cache_fp=legacy_fp,
        extra_headers={},
        is_local=False,
        runtime="cloud",
    )


def build_local_target(
    base_url: str,
    *,
    api_key: str = "",
    default_model: str = "",
    runtime: Optional[str] = None,
) -> ProviderTarget:
    is_local = is_local_host_url(base_url)
    rt = runtime or (infer_local_runtime(base_url) if is_local else "custom")
    provider = "local" if is_local else "openai_compat"
    fp = key_fingerprint(f"{base_url}|{api_key}")
    label = rt.upper() if is_local and rt != "custom" else ("LOCAL" if is_local else "OPENAI-COMPAT")
    suffix_map = {
        "ollama": "(Ollama Local)",
        "lmstudio": "(LM Studio)",
        "llamacpp": "(llama.cpp)",
    }
    suffix = suffix_map.get(rt, "(Local LLM)" if is_local else "(OpenAI-Compat)")
    return ProviderTarget(
        provider=provider,
        codec="openai",
        base_url=base_url.rstrip("/"),
        api_key=api_key.strip(),
        label=label,
        suffix=suffix,
        cooldown_key=f"{provider}:{fp}",
        cache_fp=f"{provider}:{fp}",
        extra_headers={},
        default_model=(default_model or "").strip(),
        is_local=is_local,
        runtime=rt,
    )


def _selected_model_provider_hint(selected_model: str, local_model: str) -> Optional[str]:
    sel = (selected_model or "").strip()
    low = sel.lower()
    if not low or low == "offline":
        return None
    if low.startswith(("local:", "ollama:", "lmstudio:", "llamacpp:")):
        return "local"
    if local_model and low == local_model.strip().lower():
        return "local"
    if low.startswith("gemini"):
        return "gemini"
    if ":free" in low or ("/" in low and not low.startswith(("openai/gpt-oss", "qwen/", "meta-llama/"))):
        return "openrouter"
    if low.startswith(("llama-", "openai/gpt-oss", "qwen/", "meta-llama/")):
        return "groq"
    return None


def strip_local_model_prefix(model: str) -> str:
    clean = (model or "").strip()
    for prefix in ("local:", "ollama:", "lmstudio:", "llamacpp:"):
        if clean.lower().startswith(prefix):
            return clean[len(prefix):].strip()
    return clean


def _collect_cloud_keys(req: Any, selected_hint: Optional[str]) -> List[str]:
    explicit_primary = (getattr(req, "apiKey", None) or "").strip()
    explicit_extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    explicit_all = parse_api_key_list(([explicit_primary] if explicit_primary else []) + explicit_extra)

    env_order = ["groq", "openrouter", "gemini"]
    if selected_hint == "gemini":
        env_order = ["gemini", "groq", "openrouter"]
    elif selected_hint == "openrouter":
        env_order = ["openrouter", "groq", "gemini"]

    if explicit_primary:
        # Explicit browser primary key overrides .env; keep explicit backup keys in priority order.
        if selected_hint in ("gemini", "groq", "openrouter"):
            matching = [k for k in explicit_all if detect_provider_from_key(k) == selected_hint]
            others = [k for k in explicit_all if detect_provider_from_key(k) != selected_hint]
            return matching + others
        return explicit_all

    env_keys: List[str] = []
    for prov in env_order:
        env_keys.extend(resolve_env_api_keys(prov))
    combined = parse_api_key_list(env_keys + explicit_extra)
    if selected_hint in ("gemini", "groq", "openrouter") and combined:
        matching = [k for k in combined if detect_provider_from_key(k) == selected_hint]
        others = [k for k in combined if detect_provider_from_key(k) != selected_hint]
        return matching + others
    return combined


async def resolve_provider_targets(req: Any) -> List[ProviderTarget]:
    """Resolves ordered ProviderTarget list honoring mode, selectedModel, multi-key rotation, and SSRF."""
    sel = (getattr(req, "selectedModel", None) or "").strip()
    if sel.lower() == "offline":
        return []

    allow_fallback = getattr(req, "allowModelFallback", True) is not False
    llm_cfg = getattr(req, "llmConfig", None)
    mode = (getattr(llm_cfg, "mode", None) or "auto").strip().lower() if llm_cfg else "auto"
    if mode not in ("auto", "cloud", "local", "openai_compat"):
        mode = "auto"

    cfg_base_url = (getattr(llm_cfg, "baseUrl", None) or "").strip() if llm_cfg else ""
    cfg_local_model = (getattr(llm_cfg, "localModel", None) or "").strip() if llm_cfg else ""
    cfg_custom_key = (getattr(llm_cfg, "customApiKey", None) or "").strip() if llm_cfg else ""

    env_local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    env_local_model = (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    env_custom_key = (os.environ.get("OPENAI_COMPAT_API_KEY") or "").strip()

    raw_local_url = cfg_base_url or env_local_url
    if not raw_local_url and mode == "local":
        raw_local_url = DEFAULT_OLLAMA_URL
    local_model = cfg_local_model or env_local_model
    custom_key = cfg_custom_key or env_custom_key

    local_target: Optional[ProviderTarget] = None
    if raw_local_url and mode != "cloud":
        validated_url, _ = await validate_llm_base_url(raw_local_url)
        if validated_url:
            local_target = build_local_target(
                validated_url,
                api_key=custom_key,
                default_model=local_model,
            )

    selected_hint = _selected_model_provider_hint(sel, local_model)
    cloud_keys = _collect_cloud_keys(req, selected_hint) if mode != "local" or allow_fallback else []
    cloud_targets = [build_cloud_target(k) for k in cloud_keys]

    targets: List[ProviderTarget] = []
    if mode in ("local", "openai_compat"):
        if local_target:
            targets.append(local_target)
        if allow_fallback:
            targets.extend(cloud_targets)
    elif mode == "cloud":
        targets.extend(cloud_targets)
    else:
        # mode == "auto": selectedModel first; otherwise Cloud-first -> Local fallback
        if selected_hint == "local" and local_target:
            targets.append(local_target)
            if allow_fallback:
                targets.extend(cloud_targets)
        else:
            targets.extend(cloud_targets)
            if local_target and (allow_fallback or not cloud_targets):
                targets.append(local_target)

    if not allow_fallback and targets:
        # Strict model lock preserves same-provider backup keys (keeps locked model intact).
        primary_provider = targets[0].provider
        targets = [t for t in targets if t.provider == primary_provider]

    if len(targets) > 1:
        healthy = [t for t in targets if not is_target_cooled(t.provider, t.cooldown_key)]
        cooled = [t for t in targets if is_target_cooled(t.provider, t.cooldown_key)]
        targets = healthy + cooled

    return targets


def has_cross_provider_backups(req: Any, primary_provider: str) -> bool:
    """True when the request has backup keys or local LLM configured for a different provider."""
    extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    if any(detect_provider_from_key(k) != primary_provider for k in extra):
        return True
    llm_cfg = getattr(req, "llmConfig", None)
    cfg_url = (getattr(llm_cfg, "baseUrl", None) or "").strip() if llm_cfg else ""
    mode = (getattr(llm_cfg, "mode", None) or "auto").strip().lower() if llm_cfg else "auto"
    if cfg_url and mode != "cloud" and primary_provider not in ("local", "openai_compat"):
        return True
    return False
