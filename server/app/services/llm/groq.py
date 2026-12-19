"""Groq discovery compatibility wrapper backed by catalog.py."""

from __future__ import annotations

from typing import List

import httpx

from app.core.config import API_BASE_GROQ, GROQ_FALLBACK_MODELS
from app.services.llm.catalog import clear_discovery_cache, discover_connection_models
from app.services.llm.registry import ConnectionSpec, build_target_from_connection


def clear_groq_model_cache() -> None:
    clear_discovery_cache()


async def get_groq_candidate_models(
    client: httpx.AsyncClient,
    api_key: str,
    force: bool = False,
) -> List[str]:
    """Queries Groq's /openai/v1/models via the unified catalog cache."""
    spec = ConnectionSpec(
        id="groq-compat",
        label="Groq Cloud",
        codec="openai",
        base_url=API_BASE_GROQ,
        api_key=(api_key or "").strip(),
        preset_id="groq",
    )
    target = build_target_from_connection(spec, API_BASE_GROQ)
    res = await discover_connection_models(client, target, force=force, timeout_sec=15.0)
    ids = [m.id for m in res.models]
    return ids or list(GROQ_FALLBACK_MODELS)
