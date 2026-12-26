"""Compatibility facade & local auto-discovery helpers backed by registry.py and catalog.py."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

import httpx

from app.core.config import (
    DEFAULT_LLAMACPP_URL,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_OLLAMA_URL,
)
from app.services.llm.catalog import (
    discover_connection_models,
    estimate_model_vram_mb,
)
from app.services.llm.registry import (
    PRESETS_BY_ID,
    ConnectionSpec,
    ProviderTarget,
    _legacy_detect_provider_from_key,
    build_target_from_connection,
    get_configured_key_counts,
    has_cross_endpoint_backups,
    infer_local_runtime,
    is_local_host_url,
    key_fingerprint,
    normalize_and_validate_base_url,
    parse_api_key_list,
    resolve_connection_targets,
    resolve_env_api_keys,
    runtime_connections,
)

LOCAL_PRESETS: Tuple[Tuple[str, str], ...] = (
    ("ollama", DEFAULT_OLLAMA_URL),
    ("lmstudio", DEFAULT_LMSTUDIO_URL),
    ("llamacpp", DEFAULT_LLAMACPP_URL),
)


def detect_provider_from_key(api_key: str) -> str:
    """Deprecated legacy helper; new routing uses explicit Connection Registry (registry.py)."""
    return _legacy_detect_provider_from_key(api_key)


async def validate_llm_base_url(
    base_url: Optional[str],
    *,
    codec: str = "openai",
) -> Tuple[Optional[str], Optional[str]]:
    """SSRF-validates and normalizes an LLM base URL."""
    return await normalize_and_validate_base_url(base_url, codec=codec)


def build_cloud_target(api_key: str) -> ProviderTarget:
    """Legacy single-key target builder (used by deprecated callers & tests)."""
    clean = (api_key or "").strip()
    pid = _legacy_detect_provider_from_key(clean)
    preset = PRESETS_BY_ID[pid]
    spec = ConnectionSpec(
        id="",
        label=preset.label,
        codec=preset.codec,
        base_url=preset.base_url,
        api_key=clean,
        enabled=True,
        preset_id=pid,
        extra_headers=dict(preset.extra_headers),
    )
    target = build_target_from_connection(spec, preset.base_url)
    fp = key_fingerprint(clean)
    return ProviderTarget(**{**target.__dict__, "cooldown_key": f"{target.provider}:{fp}"})


def build_local_target(
    base_url: str,
    *,
    api_key: str = "",
    default_model: str = "",
    runtime: Optional[str] = None,
) -> ProviderTarget:
    is_local = is_local_host_url(base_url)
    rt = runtime or (infer_local_runtime(base_url) if is_local else "custom")
    pid = rt if rt in ("ollama", "lmstudio", "llamacpp") else ("local" if is_local else "custom")
    label = rt.upper() if is_local and rt != "custom" else ("LOCAL" if is_local else "OPENAI-COMPAT")
    spec = ConnectionSpec(
        id="",
        label=label,
        codec="openai",
        base_url=base_url.rstrip("/"),
        api_key=api_key.strip(),
        model=(default_model or "").strip(),
        enabled=True,
        preset_id=pid if pid in PRESETS_BY_ID else "custom",
    )
    target = build_target_from_connection(spec, base_url.rstrip("/"))
    if runtime:
        target = ProviderTarget(**{**target.__dict__, "runtime": runtime})
    return target


def strip_local_model_prefix(model: str) -> str:
    clean = (model or "").strip()
    for prefix in ("local:", "ollama:", "lmstudio:", "llamacpp:"):
        if clean.lower().startswith(prefix):
            return clean[len(prefix):].strip()
    return clean


async def list_openai_compat_models(
    client: httpx.AsyncClient,
    base_url: Optional[str],
    *,
    api_key: str = "",
    timeout_sec: float = 3.0,
    include_non_chat: bool = False,
) -> Dict[str, Any]:
    """Discovers models on a validated OpenAI-compatible / Ollama / LM Studio endpoint via catalog.py."""
    normalized, err = await validate_llm_base_url(base_url, codec="openai")
    if not normalized:
        return {"ok": False, "baseUrl": base_url or "", "models": [], "error": err}

    target = build_local_target(normalized, api_key=api_key)
    res = await discover_connection_models(
        client,
        target,
        force=True,
        include_non_chat=include_non_chat,
        timeout_sec=timeout_sec,
    )
    return {
        "ok": res.ok,
        "baseUrl": normalized,
        "runtime": res.runtime,
        "isLocal": is_local_host_url(normalized),
        "models": [m.to_dict() for m in res.models],
        "error": res.error if not res.ok else None,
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
        single = await list_openai_compat_models(
            client, base_url, api_key=api_key, timeout_sec=max(timeout_sec, 3.0)
        )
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


async def resolve_provider_targets(
    req: Any,
    *,
    remember_runtime: bool = False,
) -> List[ProviderTarget]:
    """Delegates to the unified Connection Registry target resolver."""
    return await resolve_connection_targets(req, remember_runtime=remember_runtime)


def has_cross_provider_backups(req: Any, primary_or_provider: Any) -> bool:
    if isinstance(primary_or_provider, ProviderTarget):
        return has_cross_endpoint_backups(req, primary_or_provider)
    primary_provider = str(primary_or_provider or "")
    extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    if any(_legacy_detect_provider_from_key(k) != primary_provider for k in extra):
        return True
    llm_cfg = getattr(req, "llmConfig", None)
    cfg_url = (getattr(llm_cfg, "baseUrl", None) or "").strip() if llm_cfg else ""
    mode = (getattr(llm_cfg, "mode", None) or "auto").strip().lower() if llm_cfg else "auto"
    if cfg_url and mode != "cloud" and primary_provider not in ("local", "openai_compat"):
        return True
    return False


def build_llamacpp_launch_guard(
    model: str = "",
    *,
    cpu_vision_active: bool = True,
    vram_tier: str = "6gb",
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Builds hardened llama.cpp flags and sanitized env without mutating the caller's env."""
    from app.services.vram_profile import build_llamacpp_server_flags, sanitize_llamacpp_env

    flags = build_llamacpp_server_flags(
        model,
        cpu_vision_active=cpu_vision_active,
        vram_tier=vram_tier,
    )
    sanitized_env, warnings = sanitize_llamacpp_env(env, model)
    blocked = ["GGML_CUDA_GRAPH_OPT"] if warnings else []
    return {
        "flags": list(flags),
        "sanitizedEnv": sanitized_env,
        "blockedEnvVars": blocked,
        "warnings": warnings,
    }


def inspect_llamacpp_runtime_guard(
    model: str = "",
    *,
    cpu_vision_active: bool = True,
    vram_tier: str = "6gb",
) -> Dict[str, Any]:
    """Inspects GGML_CUDA_GRAPH_OPT in os.environ for llama.cpp safety without mutating the parent process."""
    from app.services.vram_profile import build_llamacpp_server_flags, is_qwen35_model, sanitize_llamacpp_env

    raw_cuda_graph_opt = os.environ.get("GGML_CUDA_GRAPH_OPT")
    probe_env = {"GGML_CUDA_GRAPH_OPT": raw_cuda_graph_opt} if raw_cuda_graph_opt is not None else {}
    _, warnings = sanitize_llamacpp_env(probe_env, model)
    flags = build_llamacpp_server_flags(
        model,
        cpu_vision_active=cpu_vision_active,
        vram_tier=vram_tier,
    )
    return {
        "model": (model or "").strip(),
        "isQwen35": is_qwen35_model(model),
        "cudaGraphOptEnv": raw_cuda_graph_opt,
        "blockedEnvVars": ["GGML_CUDA_GRAPH_OPT"] if warnings else [],
        "flags": list(flags),
        "warnings": warnings,
    }
