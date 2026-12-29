"""Unified LLM status, catalog discovery, connection testing, local endpoint probe, and VRAM Guard endpoints."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Literal, Optional

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.core.config import (
    DEFAULT_LLAMACPP_URL,
    DEFAULT_LMSTUDIO_URL,
    DEFAULT_OLLAMA_URL,
    OPENROUTER_DEFAULT_MODEL,
)
from app.schemas.chat import LlmConnectionInput, OpenAniModeLiteral, VramProfileLiteral
from app.services.llm.catalog import (
    build_catalog_snapshot,
    discover_connection_models,
    get_candidate_ids_for_turn,
)
from app.services.llm.codecs import gemini_complete_turn, openai_complete_turn
from app.services.llm.gemini import GeminiError, get_active_cooldowns
from app.services.llm.registry import (
    ConnectionSpec,
    build_target_from_connection,
    connection_health,
    connection_spec_from_obj,
    get_configured_key_counts,
    get_env_connections_summary,
    get_presets_payload,
    is_auth_error_code,
    is_local_host_url,
    normalize_and_validate_base_url,
    resolve_env_connections,
    runtime_connections,
)
from app.services.llm.targets import (
    build_cloud_target,
    discover_local_llm_endpoints,
    inspect_llamacpp_runtime_guard,
)
from app.services.cognitive_worker import cognitive_worker
from app.services.metrics import metrics_registry
from app.services.vram_profile import vram_coordinator

router = APIRouter()


class LocalDiscoverRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    apiKey: Optional[str] = Field(default=None, max_length=256)


class LlmCatalogRequest(BaseModel):
    connections: List[LlmConnectionInput] = Field(default_factory=list, max_length=20)
    forceRefresh: bool = False


class LlmTestRequest(BaseModel):
    connection: Optional[LlmConnectionInput] = None
    # Legacy fields kept for backward compatibility
    mode: Optional[Literal["cloud", "local", "openai_compat"]] = None
    apiKey: Optional[str] = Field(default=None, max_length=512)
    baseUrl: Optional[str] = Field(default=None, max_length=320)
    model: Optional[str] = Field(default=None, max_length=200)


class VramProfileUpdateRequest(BaseModel):
    profile: Optional[VramProfileLiteral] = None
    autoOffloadLocalTts: Optional[bool] = None
    autoOffloadLocalVision: Optional[bool] = None
    openAniMode: Optional[OpenAniModeLiteral] = None
    ttsEngine: Optional[str] = Field(default=None, max_length=32)
    qwenMode: Optional[str] = Field(default=None, max_length=32)
    qwenRemoteUrl: Optional[str] = Field(default=None, max_length=320)


@router.get("/llm/status")
async def llm_status() -> Dict[str, Any]:
    key_counts = get_configured_key_counts()
    env_local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    env_local_model = (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    vram_snap = vram_coordinator.snapshot()
    active_llamacpp_model = str(vram_snap.get("local_llm_model") or env_local_model or "")
    llamacpp_guard = inspect_llamacpp_runtime_guard(
        active_llamacpp_model,
        cpu_vision_active=True,
        vram_tier=str(vram_snap.get("vram_tier") or "6gb"),
    )
    llamacpp_guard["kvReprocessCount"] = metrics_registry.get_llamacpp_kv_reprocess_count()
    return {
        "ok": True,
        "presets": get_presets_payload(),
        "envConnections": get_env_connections_summary(),
        "runtimeConnections": runtime_connections.summary(),
        "connectionHealth": connection_health.snapshot(),
        "backgroundWorker": cognitive_worker.health_snapshot(),
        "configuredProviders": {
            "gemini": key_counts["gemini"] > 0,
            "groq": key_counts["groq"] > 0,
            "openrouter": key_counts["openrouter"] > 0,
            "deepseek": key_counts["deepseek"] > 0,
            "mistral": key_counts["mistral"] > 0,
            "local": bool(env_local_url),
        },
        "configuredKeyCounts": key_counts,
        "localDefaults": {
            "ollama": DEFAULT_OLLAMA_URL,
            "lmstudio": DEFAULT_LMSTUDIO_URL,
            "llamacpp": DEFAULT_LLAMACPP_URL,
            "envUrl": env_local_url or None,
            "envModel": env_local_model or None,
        },
        "cooldowns": get_active_cooldowns(),
        "llamacppGuard": llamacpp_guard,
        "vram": vram_snap,
    }


@router.post("/llm/catalog")
async def llm_catalog(req: LlmCatalogRequest) -> Dict[str, Any]:
    """Single backend source of truth for live model discovery, capabilities, and connection health."""
    specs: List[ConnectionSpec] = []
    if req.connections:
        for idx, item in enumerate(req.connections):
            spec = connection_spec_from_obj(item, fallback_id=f"conn-{idx + 1}")
            if spec and spec.enabled:
                specs.append(spec)
    else:
        specs = [c for c in resolve_env_connections() if c.enabled]

    targets = []
    invalid_entries: List[Dict[str, Any]] = []
    for spec in specs:
        validated_url, err = await normalize_and_validate_base_url(spec.base_url, codec=spec.codec)
        if not validated_url:
            invalid_entries.append(
                {
                    "id": spec.id,
                    "label": spec.label,
                    "presetId": spec.preset_id or None,
                    "codec": spec.codec,
                    "baseUrl": spec.base_url,
                    "isLocal": is_local_host_url(spec.base_url),
                    "runtime": "custom",
                    "source": "error",
                    "ok": False,
                    "health": {
                        "status": "unreachable",
                        "code": None,
                        "message": err or "URL bloqueada pela política SSRF.",
                        "checkedAt": int(time.time() * 1000.0),
                        "cooldownRemainingSec": None,
                        "latencyMs": None,
                        "model": None,
                    },
                    "error": err or "URL bloqueada pela política SSRF.",
                    "models": [],
                }
            )
            continue
        targets.append(build_target_from_connection(spec, validated_url))

    if req.connections and targets:
        runtime_connections.remember(targets)

    async with httpx.AsyncClient() as client:
        snap = await build_catalog_snapshot(client, targets, force_refresh=req.forceRefresh)

    if invalid_entries:
        snap["connections"] = [*snap["connections"], *invalid_entries]
    return snap


@router.post("/llm/local/discover")
async def llm_local_discover(req: LocalDiscoverRequest) -> Dict[str, Any]:
    async with httpx.AsyncClient() as client:
        return await discover_local_llm_endpoints(
            client,
            base_url=req.baseUrl,
            api_key=req.apiKey or "",
        )


@router.post("/llm/test")
async def llm_test_connection(req: LlmTestRequest) -> Dict[str, Any]:
    """Tests an explicit LLM connection (or legacy payload) against its pinned or first live-discovered model."""
    t0 = time.perf_counter()

    # Build ProviderTarget from explicit connection or legacy fields
    spec: Optional[ConnectionSpec] = None
    if req.connection is not None:
        spec = connection_spec_from_obj(req.connection, fallback_id=req.connection.id or "test-conn")
        if spec is None:
            return {"ok": False, "error": "URL base da conexão está vazia.", "latencyMs": None}
        validated_url, err = await normalize_and_validate_base_url(spec.base_url, codec=spec.codec)
        if not validated_url:
            health = connection_health.record_failure(
                f"conn:{spec.id}", 0, err or "URL bloqueada pela política SSRF.", status_override="unreachable"
            )
            return {
                "ok": False,
                "connectionId": spec.id,
                "codec": spec.codec,
                "error": err,
                "health": health.to_dict(),
                "latencyMs": None,
            }
        target = build_target_from_connection(spec, validated_url)
    elif req.mode == "cloud":
        key = (req.apiKey or "").strip()
        if not key:
            return {"ok": False, "error": "Informe uma API key para testar.", "latencyMs": None}
        target = build_cloud_target(key)
        if (req.model or "").strip():
            target = type(target)(**{**target.__dict__, "default_model": (req.model or "").strip()})
    else:
        validated_url, err = await normalize_and_validate_base_url(req.baseUrl or DEFAULT_OLLAMA_URL, codec="openai")
        if not validated_url:
            return {"ok": False, "provider": "local", "error": err, "latencyMs": None}
        spec = ConnectionSpec(
            id="legacy-test",
            label="LOCAL",
            codec="openai",
            base_url=validated_url,
            api_key=(req.apiKey or "").strip(),
            model=(req.model or "").strip(),
            enabled=True,
        )
        target = build_target_from_connection(spec, validated_url)

    async with httpx.AsyncClient() as client:
        model = (target.default_model or (req.model or "").strip()).strip()
        discovered_models: List[Dict[str, Any]] = []

        if not model:
            disc = await discover_connection_models(
                client,
                target,
                force=True,
                timeout_sec=4.0 if target.is_local else 10.0,
            )
            discovered_models = [m.to_dict() for m in disc.models[:20]]
            if not disc.ok and disc.error_code is not None and is_auth_error_code(disc.error_code, disc.error or ""):
                lat = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": False,
                    "connectionId": target.connection_id or None,
                    "provider": target.provider,
                    "codec": target.codec,
                    "runtime": target.runtime,
                    "baseUrl": target.base_url,
                    "model": None,
                    "latencyMs": lat,
                    "health": (disc.health.to_dict() if disc.health else None),
                    "error": (disc.error or f"HTTP {disc.error_code}")[:260],
                }
            try:
                cands = get_candidate_ids_for_turn(disc, target)
            except GeminiError as exc:
                lat = round((time.perf_counter() - t0) * 1000.0, 1)
                health = connection_health.record_failure(
                    target.cooldown_key, exc.code, exc.message, is_local=target.is_local, latency_ms=lat
                )
                return {
                    "ok": False,
                    "connectionId": target.connection_id or None,
                    "provider": target.provider,
                    "codec": target.codec,
                    "runtime": target.runtime,
                    "baseUrl": target.base_url,
                    "model": None,
                    "latencyMs": lat,
                    "health": health.to_dict(),
                    "error": exc.message[:260],
                }
            if cands:
                model = cands[0]
            elif target.dialect == "openrouter":
                model = OPENROUTER_DEFAULT_MODEL
            else:
                lat = round((time.perf_counter() - t0) * 1000.0, 1)
                err_msg = disc.error or "Nenhum modelo encontrado. Informe o Model ID manualmente."
                health = disc.health or connection_health.record_failure(
                    target.cooldown_key, 404, err_msg, is_local=target.is_local, latency_ms=lat, status_override="no_models"
                )
                return {
                    "ok": False,
                    "connectionId": target.connection_id or None,
                    "provider": target.provider,
                    "codec": target.codec,
                    "runtime": target.runtime,
                    "baseUrl": target.base_url,
                    "model": None,
                    "latencyMs": lat,
                    "health": health.to_dict(),
                    "error": err_msg[:260],
                }

        try:
            if target.codec == "gemini":
                txt, _ = await gemini_complete_turn(
                    client,
                    target.api_key,
                    model,
                    "Reply briefly.",
                    [{"role": "user", "parts": [{"text": "Reply with OK."}]}],
                    max_output_tokens=16,
                    timeout_sec=15.0,
                    base_url=target.base_url,
                )
            else:
                txt, _ = await openai_complete_turn(
                    client,
                    target,
                    model,
                    [{"role": "user", "content": "Reply with OK."}],
                    max_tokens=16,
                    timeout_sec=25.0 if target.is_local else 15.0,
                )
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            health = connection_health.record_success(target.cooldown_key, model=model, latency_ms=lat)
            return {
                "ok": True,
                "connectionId": target.connection_id or None,
                "provider": target.provider,
                "codec": target.codec,
                "runtime": target.runtime,
                "baseUrl": target.base_url,
                "model": model,
                "reply": (txt or "").strip()[:120],
                "latencyMs": lat,
                "health": health.to_dict(),
                "discoveredModels": discovered_models,
                "error": None,
            }
        except GeminiError as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 1)
            health = connection_health.record_failure(
                target.cooldown_key, exc.code, exc.message, is_local=target.is_local, model=model, latency_ms=lat
            )
            return {
                "ok": False,
                "connectionId": target.connection_id or None,
                "provider": target.provider,
                "codec": target.codec,
                "runtime": target.runtime,
                "baseUrl": target.base_url,
                "model": model,
                "latencyMs": lat,
                "health": health.to_dict(),
                "discoveredModels": discovered_models,
                "error": exc.message[:260],
            }


@router.post("/llm/vram-profile")
async def update_vram_profile(req: VramProfileUpdateRequest) -> Dict[str, Any]:
    decision = vram_coordinator.update_settings(
        profile=req.profile,
        auto_offload_local_tts=req.autoOffloadLocalTts,
        auto_offload_local_vision=req.autoOffloadLocalVision,
        openani_mode=req.openAniMode,
        tts_engine=req.ttsEngine,
        qwen_mode=req.qwenMode,
        qwen_remote_url=req.qwenRemoteUrl,
    )
    unloaded_qwen = False
    if not decision.allow_local_qwen_tts and decision.qwen_local_running:
        unloaded_qwen = await vram_coordinator.unload_local_qwen_if_running()
        decision = vram_coordinator.evaluate(force_gpu_probe=True)
    if req.openAniMode is not None:
        try:
            from app.services.openani_manager import openani_manager

            await openani_manager.apply_policy_change(decision)
            decision = vram_coordinator.evaluate()
        except Exception:
            pass
    return {
        "ok": True,
        "unloadedLocalQwen": unloaded_qwen,
        "vram": decision.to_dict(),
    }
