"""Tier-2 Local VLM client (Ollama / LM Studio / OpenAI-compatible HTTP endpoints)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

from app.core.config import DEFAULT_LOCAL_VISION_URL, get_vision_allowed_hosts
from app.core.ssrf import validate_ssrf_url_async
from app.services.emotion_service import is_scratchpad_or_reasoning, strip_thinking_tags
from app.services.llm.gemini import GeminiError
from app.services.llm.providers import ImageInput, build_openai_messages, is_no_comment_reply
from app.services.llm.streaming import openai_delta, stream_candidates

logger = logging.getLogger(__name__)

_LOCAL_VISION_HINT_RE = re.compile(
    r"(vl\b|vision|llava|minicpm|moondream|gemma[-_]?[34]|qwen.*vl|pixtral|internvl|molmo|bakllava|granite-vision|llama-4)",
    re.I,
)

# Verified minimal 1x1 solid PNG used by 1-click "Test Vision" endpoint
_TINY_TEST_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


def is_likely_vision_model(model_id: str) -> bool:
    return bool(_LOCAL_VISION_HINT_RE.search(model_id or ""))


async def validate_local_vision_base_url(base_url: Optional[str]) -> Tuple[bool, str]:
    """Validates local/LAN/HTTPS OpenAI-compatible Vision URL against SSRF policy."""
    raw = (base_url or DEFAULT_LOCAL_VISION_URL).strip()
    allowed_hosts = get_vision_allowed_hosts()
    ok, result = await validate_ssrf_url_async(
        raw,
        allow_http_local=True,
        allowed_local_port=None,
        allow_local_bridge=bool(allowed_hosts),
        allowed_hosts=allowed_hosts or None,
        require_root_path=False,
    )
    if not ok:
        return False, result
    return True, result.rstrip("/")


def _openai_v1_root(validated_base: str) -> str:
    clean = validated_base.rstrip("/")
    if clean.endswith("/v1"):
        return clean
    return f"{clean}/v1"


def _origin_root(validated_base: str) -> str:
    parsed = urlparse(validated_base)
    return f"{parsed.scheme}://{parsed.netloc}"


async def list_local_vision_models(
    client: httpx.AsyncClient,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Discovers models from an OpenAI-compatible /v1/models endpoint with Ollama /api/tags fallback."""
    ok, normalized_or_err = await validate_local_vision_base_url(base_url)
    if not ok:
        return {"ok": False, "baseUrl": base_url or DEFAULT_LOCAL_VISION_URL, "models": [], "error": normalized_or_err}

    v1_root = _openai_v1_root(normalized_or_err)
    origin = _origin_root(normalized_or_err)
    discovered: List[str] = []
    last_error: Optional[str] = None

    try:
        res = await client.get(f"{v1_root}/models", timeout=5.0)
        if res.status_code == 200:
            payload = res.json()
            for item in payload.get("data") or []:
                mid = item.get("id") if isinstance(item, dict) else None
                if isinstance(mid, str) and mid.strip():
                    discovered.append(mid.strip())
        else:
            last_error = f"HTTP {res.status_code} from {v1_root}/models"
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"

    if not discovered:
        try:
            res = await client.get(f"{origin}/api/tags", timeout=5.0)
            if res.status_code == 200:
                payload = res.json()
                for item in payload.get("models") or []:
                    mid = item.get("name") if isinstance(item, dict) else None
                    if isinstance(mid, str) and mid.strip():
                        discovered.append(mid.strip())
                last_error = None
        except Exception as exc:
            if not last_error:
                last_error = f"{type(exc).__name__}: {exc}"

    seen = set()
    entries: List[Dict[str, Any]] = []
    for mid in discovered:
        if mid in seen:
            continue
        seen.add(mid)
        entries.append({"id": mid, "visionLikely": is_likely_vision_model(mid)})

    entries.sort(key=lambda e: (not e["visionLikely"], e["id"].lower()))
    return {
        "ok": len(entries) > 0,
        "baseUrl": v1_root,
        "models": entries,
        "error": None if entries else (last_error or "No local models found."),
    }


async def test_local_vision_endpoint(
    client: httpx.AsyncClient,
    base_url: Optional[str],
    model: str,
) -> Dict[str, Any]:
    """Probes the local VLM endpoint with a 1x1 PNG to verify multimodal inference works."""
    ok, normalized_or_err = await validate_local_vision_base_url(base_url)
    if not ok:
        return {"ok": False, "error": normalized_or_err, "latency_ms": None}
    clean_model = (model or "").strip()
    if not clean_model:
        return {"ok": False, "error": "Select or enter a local vision model name first.", "latency_ms": None}

    v1_root = _openai_v1_root(normalized_or_err)
    messages = build_openai_messages(
        "Respond concisely.",
        [],
        "Reply with OK.",
        images=[{"mimeType": "image/png", "data": _TINY_TEST_PNG_B64}],
    )
    t0 = time.perf_counter()
    try:
        res = await client.post(
            f"{v1_root}/chat/completions",
            headers={"Content-Type": "application/json"},
            json={"model": clean_model, "messages": messages, "max_tokens": 16, "temperature": 0.1},
            timeout=25.0,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if res.status_code != 200:
            return {
                "ok": False,
                "model": clean_model,
                "latency_ms": latency_ms,
                "error": f"HTTP {res.status_code}: {res.text[:240]}",
            }
        data = res.json()
        content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
        return {
            "ok": True,
            "model": clean_model,
            "latency_ms": latency_ms,
            "reply": str(content).strip()[:120],
        }
    except Exception as exc:
        return {
            "ok": False,
            "model": clean_model,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": f"{type(exc).__name__}: {exc}",
        }


async def complete_local_vlm(
    client: httpx.AsyncClient,
    base_url: Optional[str],
    model: str,
    system_prompt: str,
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    *,
    images: Optional[Sequence[ImageInput]] = None,
    max_tokens: int = 1024,
    timeout_sec: float = 60.0,
    silent_no_comment: bool = False,
) -> Tuple[str, str, float]:
    """Executes non-streaming multimodal completion on a local OpenAI-compatible VLM."""
    ok, normalized_or_err = await validate_local_vision_base_url(base_url)
    if not ok:
        raise GeminiError(400, f"[LOCAL VLM] URL bloqueada pela política SSRF: {normalized_or_err}")
    clean_model = (model or "").strip()
    if not clean_model:
        raise GeminiError(400, "[LOCAL VLM] Nenhum modelo local selecionado em Setup → VISION.")

    v1_root = _openai_v1_root(normalized_or_err)
    messages = build_openai_messages(system_prompt, history_turns, effective_user_prompt, images=images)
    t0 = time.perf_counter()
    try:
        res = await client.post(
            f"{v1_root}/chat/completions",
            headers={"Content-Type": "application/json"},
            json={
                "model": clean_model,
                "messages": messages,
                "temperature": 0.75,
                "max_tokens": max_tokens,
            },
            timeout=timeout_sec,
        )
    except httpx.HTTPError as exc:
        raise GeminiError(0, f"[LOCAL VLM • {clean_model}] Falha ao conectar em {v1_root}: {type(exc).__name__}: {exc}") from exc

    if res.status_code != 200:
        raise GeminiError(res.status_code, f"[LOCAL VLM • {clean_model}] {res.text[:320]}")

    try:
        data = res.json()
    except ValueError as exc:
        raise GeminiError(502, f"[LOCAL VLM • {clean_model}] Resposta JSON inválida: {exc}") from exc

    content_val = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    clean_candidate = strip_thinking_tags(content_val if isinstance(content_val, str) else "")
    llm_ms = (time.perf_counter() - t0) * 1000.0

    if silent_no_comment and is_no_comment_reply(clean_candidate):
        return "[NO_COMMENT]", f"{clean_model} (Local VLM)", llm_ms
    if not clean_candidate or is_scratchpad_or_reasoning(clean_candidate):
        raise GeminiError(502, f"[LOCAL VLM • {clean_model}] Resposta vazia ou raciocínio interno sem diálogo.")

    return clean_candidate, f"{clean_model} (Local VLM)", llm_ms


async def stream_local_vlm(
    client: httpx.AsyncClient,
    base_url: Optional[str],
    model: str,
    system_prompt: str,
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    *,
    images: Optional[Sequence[ImageInput]] = None,
    max_tokens: int = 1024,
) -> AsyncIterator[Tuple[str, Any]]:
    """Streams deltas from a local OpenAI-compatible VLM endpoint."""
    ok, normalized_or_err = await validate_local_vision_base_url(base_url)
    if not ok:
        raise GeminiError(400, f"[LOCAL VLM] URL bloqueada pela política SSRF: {normalized_or_err}")
    clean_model = (model or "").strip()
    if not clean_model:
        raise GeminiError(400, "[LOCAL VLM] Nenhum modelo local selecionado em Setup → VISION.")

    v1_root = _openai_v1_root(normalized_or_err)
    messages = build_openai_messages(system_prompt, history_turns, effective_user_prompt, images=images)

    def _make_body(m: str) -> Dict[str, Any]:
        return {
            "model": m,
            "messages": messages,
            "temperature": 0.75,
            "max_tokens": max_tokens,
            "stream": True,
        }

    async for event in stream_candidates(
        client,
        lambda _m: f"{v1_root}/chat/completions",
        {"Content-Type": "application/json"},
        _make_body,
        [clean_model],
        False,
        (),
        openai_delta,
        "LOCAL VLM",
        collect_tool_calls=False,
    ):
        yield event
