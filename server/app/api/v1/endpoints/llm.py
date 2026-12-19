"""Unified LLM status, local endpoint discovery, connectivity testing, and VRAM Guard endpoints."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Literal, Optional

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.core.config import DEFAULT_LLAMACPP_URL, DEFAULT_LMSTUDIO_URL, DEFAULT_OLLAMA_URL
from app.services.llm.codecs import gemini_complete_turn, openai_complete_turn
from app.services.llm.gemini import GeminiError, get_active_cooldowns
from app.services.llm.targets import (
    build_cloud_target,
    build_local_target,
    discover_local_llm_endpoints,
    get_configured_key_counts,
    list_openai_compat_models,
    validate_llm_base_url,
)
from app.services.vram_profile import vram_coordinator

router = APIRouter()


class LocalDiscoverRequest(BaseModel):
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    apiKey: Optional[str] = Field(default=None, max_length=256)


class LlmTestRequest(BaseModel):
    mode: Literal["cloud", "local", "openai_compat"] = "local"
    apiKey: Optional[str] = Field(default=None, max_length=256)
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    model: Optional[str] = Field(default=None, max_length=160)


class VramProfileUpdateRequest(BaseModel):
    profile: Optional[Literal["auto", "balanced_8gb", "gpu_abundant", "cloud_cpu", "manual"]] = None
    autoOffloadLocalTts: Optional[bool] = None
    autoOffloadLocalVision: Optional[bool] = None


@router.get("/llm/status")
async def llm_status() -> Dict[str, Any]:
    key_counts = get_configured_key_counts()
    env_local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    env_local_model = (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    return {
        "ok": True,
        "configuredProviders": {
            "gemini": key_counts["gemini"] > 0,
            "groq": key_counts["groq"] > 0,
            "openrouter": key_counts["openrouter"] > 0,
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
        "vram": vram_coordinator.snapshot(),
    }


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
    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        if req.mode == "cloud":
            key = (req.apiKey or "").strip()
            if not key:
                return {"ok": False, "error": "Informe uma API key para testar.", "latencyMs": None}
            target = build_cloud_target(key)
            model = (req.model or "").strip()
            if not model:
                if target.provider == "groq":
                    model = "llama-3.1-8b-instant"
                elif target.provider == "openrouter":
                    model = "google/gemma-4-31b-it:free"
                else:
                    model = "gemini-2.5-flash-lite"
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
                    )
                else:
                    txt, _ = await openai_complete_turn(
                        client,
                        target,
                        model,
                        [{"role": "user", "content": "Reply with OK."}],
                        max_tokens=16,
                        timeout_sec=15.0,
                    )
                return {
                    "ok": True,
                    "provider": target.provider,
                    "model": model,
                    "reply": (txt or "").strip()[:120],
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
                    "error": None,
                }
            except GeminiError as exc:
                return {
                    "ok": False,
                    "provider": target.provider,
                    "model": model,
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
                    "error": exc.message[:260],
                }

        validated_url, err = await validate_llm_base_url(req.baseUrl or DEFAULT_OLLAMA_URL)
        if not validated_url:
            return {"ok": False, "provider": "local", "error": err, "latencyMs": None}

        model = (req.model or "").strip()
        if not model:
            disc = await list_openai_compat_models(client, validated_url, api_key=req.apiKey or "", timeout_sec=3.0)
            models = disc.get("models") or []
            if not models:
                return {
                    "ok": False,
                    "provider": "local",
                    "baseUrl": validated_url,
                    "error": disc.get("error") or "Nenhum modelo encontrado no servidor.",
                    "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            model = str(models[0]["id"])

        target = build_local_target(validated_url, api_key=req.apiKey or "", default_model=model)
        try:
            txt, _ = await openai_complete_turn(
                client,
                target,
                model,
                [{"role": "user", "content": "Reply with OK."}],
                max_tokens=16,
                timeout_sec=25.0,
            )
            return {
                "ok": True,
                "provider": target.provider,
                "runtime": target.runtime,
                "baseUrl": validated_url,
                "model": model,
                "reply": (txt or "").strip()[:120],
                "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": None,
            }
        except GeminiError as exc:
            return {
                "ok": False,
                "provider": target.provider,
                "runtime": target.runtime,
                "baseUrl": validated_url,
                "model": model,
                "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": exc.message[:260],
            }


@router.post("/llm/vram-profile")
async def update_vram_profile(req: VramProfileUpdateRequest) -> Dict[str, Any]:
    decision = vram_coordinator.update_settings(
        profile=req.profile,
        auto_offload_local_tts=req.autoOffloadLocalTts,
        auto_offload_local_vision=req.autoOffloadLocalVision,
    )
    unloaded_qwen = False
    if not decision.allow_local_qwen_tts and decision.qwen_local_running:
        unloaded_qwen = await vram_coordinator.unload_local_qwen_if_running()
        decision = vram_coordinator.evaluate(force_gpu_probe=True)
    return {
        "ok": True,
        "unloadedLocalQwen": unloaded_qwen,
        "vram": decision.to_dict(),
    }
