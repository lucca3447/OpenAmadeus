"""Two-codec LLM adapter built on official openai and google-genai SDKs.

Both SDKs reuse the caller's httpx.AsyncClient and disable internal SDK retries
so v0.6.2 TTFT fail-fast budgets and granular cooldowns remain authoritative.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import logging
import re
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

import httpx
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    classify_param_400_error,
    get_model_param_compat,
    next_thinking_level_downgrade,
    normalize_reasoning_level,
    record_model_param_compat,
    resolve_reasoning_level,
)
from app.services.llm.targets import ProviderTarget
from app.services.metrics import metrics_registry
from app.services.vram_profile import detect_llamacpp_kv_reprocess

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_THINKING_TTFT_CEILING_SEC = 28.0
_LLAMACPP_ZONE1_CACHE_MAX_ENTRIES = 128
_LLAMACPP_SEEN_ZONE1_KEYS: "OrderedDict[Tuple[str, str, str], None]" = OrderedDict()
_LLAMACPP_ZONE1_LOCK = threading.Lock()


def reset_llamacpp_zone1_cache() -> None:
    with _LLAMACPP_ZONE1_LOCK:
        _LLAMACPP_SEEN_ZONE1_KEYS.clear()


def _is_llamacpp_target(target: ProviderTarget) -> bool:
    return (
        getattr(target, "dialect", None) == "llamacpp"
        or getattr(target, "runtime", None) == "llamacpp"
        or getattr(target, "provider", None) == "llamacpp"
    )


def _llamacpp_zone1_prefix_hash(messages: Sequence[Dict[str, Any]]) -> str:
    if not messages:
        return ""
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system":
        return ""
    content = first.get("content")
    if isinstance(content, str):
        raw = content
    elif isinstance(content, list):
        raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    else:
        raw = str(content or "")
    if not raw:
        return ""
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def _has_seen_llamacpp_zone1(key: Tuple[str, str, str]) -> bool:
    with _LLAMACPP_ZONE1_LOCK:
        return key in _LLAMACPP_SEEN_ZONE1_KEYS


def _mark_llamacpp_zone1_seen(key: Tuple[str, str, str]) -> None:
    with _LLAMACPP_ZONE1_LOCK:
        if key in _LLAMACPP_SEEN_ZONE1_KEYS:
            _LLAMACPP_SEEN_ZONE1_KEYS.move_to_end(key)
        else:
            _LLAMACPP_SEEN_ZONE1_KEYS[key] = None
            while len(_LLAMACPP_SEEN_ZONE1_KEYS) > _LLAMACPP_ZONE1_CACHE_MAX_ENTRIES:
                _LLAMACPP_SEEN_ZONE1_KEYS.popitem(last=False)


def _extract_llamacpp_timings(obj: Any) -> Optional[Dict[str, Any]]:
    if obj is None:
        return None
    timings = getattr(obj, "timings", None)
    if timings is None:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            timings = extra.get("timings")
    if timings is None and isinstance(obj, dict):
        timings = obj.get("timings")
    return timings if isinstance(timings, dict) else None


def _check_llamacpp_timings_reprocess(
    model: str,
    messages: Sequence[Dict[str, Any]],
    obj: Any,
    *,
    was_seen_before_turn: bool,
) -> bool:
    timings = _extract_llamacpp_timings(obj)
    if not timings:
        return False
    prompt_n = timings.get("prompt_n")
    cache_n = timings.get("cache_n")
    if not isinstance(prompt_n, (int, float)) or not isinstance(cache_n, (int, float)):
        return False
    if len(messages) > 2 and was_seen_before_turn and prompt_n > 0 and cache_n == 0:
        metrics_registry.record_llamacpp_kv_reprocess()
        logger.warning(
            "[llama.cpp KV Guard] Detected full prompt re-processing on consecutive turn (model=%s, prompt_n=%s, cache_n=0).",
            model,
            prompt_n,
        )
        return True
    return False


def _extract_openai_reasoning(obj: Any) -> str:
    """Extracts provider-specific reasoning_content / reasoning strings from OpenAI SDK delta/message objects."""
    if obj is None:
        return ""
    extra = getattr(obj, "model_extra", None)
    for field in ("reasoning_content", "reasoning"):
        val = getattr(obj, field, None)
        if not isinstance(val, str) and isinstance(extra, dict):
            val = extra.get(field)
        if isinstance(val, str) and val:
            return val
    return ""


@contextmanager
def _real_httpx_async_client():
    """Temporarily restores httpx.AsyncClient class when unit tests monkey-patch it with a factory function."""
    patched = httpx.AsyncClient
    if patched is not _REAL_ASYNC_CLIENT:
        httpx.AsyncClient = _REAL_ASYNC_CLIENT
    try:
        yield
    finally:
        if patched is not _REAL_ASYNC_CLIENT:
            httpx.AsyncClient = patched


def _build_openai_sync(client: httpx.AsyncClient, target: ProviderTarget) -> openai.AsyncOpenAI:
    headers = dict(target.extra_headers) if target.extra_headers else None
    return openai.AsyncOpenAI(
        api_key=target.api_key or "not-needed",
        base_url=target.base_url,
        default_headers=headers,
        http_client=client,
        max_retries=0,
    )

_UNSUPPORTED_TOOLS_RE = re.compile(
    r"(does not support tools|does not support function|tools? (?:is|are) not supported|tool_choice|tool use is not supported|no endpoints found that support tool use|function calling is not supported|unknown field.*tools|tools is not allowed)",
    re.I,
)


def is_unsupported_tools_error(code: int, message: str) -> bool:
    if code != 400:
        return False
    return bool(_UNSUPPORTED_TOOLS_RE.search(message or ""))


def apply_groq_latency_params(
    payload: Dict[str, Any],
    model: str,
    *,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    provider: str = "groq",
) -> Dict[str, Any]:
    """Configures Groq reasoning_effort per model with RAM downgrade cache awareness."""
    compat = get_model_param_compat(provider, model)
    if compat.get("omit_reasoning_effort"):
        return payload

    req_level = normalize_reasoning_level(reasoning_level)
    low = (model or "").lower()
    if req_level == "auto" and enable_reasoning:
        return payload
    if req_level in ("low", "medium", "high"):
        if "qwen3" in low or "gpt-oss" in low or "deepseek" in low or "r1" in low:
            payload["reasoning_effort"] = req_level
        return payload

    # req_level is "off" or ("auto" with enable_reasoning=False)
    if "qwen3" in low:
        payload["reasoning_effort"] = "low" if compat.get("min_reasoning_effort") == "low" else "none"
    elif "gpt-oss" in low:
        payload["reasoning_effort"] = "low"
    return payload


def build_openai_client(
    client: httpx.AsyncClient,
    target: ProviderTarget,
) -> openai.AsyncOpenAI:
    with _real_httpx_async_client():
        return _build_openai_sync(client, target)


def build_openai_completion_kwargs(
    target: ProviderTarget,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: float = 0.85,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    stream: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    extra_body: Dict[str, Any] = {}
    dialect = getattr(target, "dialect", None) or target.provider
    provider_key = target.provider or dialect
    compat = get_model_param_compat(provider_key, model)
    t_lvl = normalize_reasoning_level(getattr(target, "reasoning_level", None))
    r_lvl = normalize_reasoning_level(reasoning_level)
    explicit_level = t_lvl if t_lvl != "auto" else r_lvl
    eff = resolve_reasoning_level(
        target_level=t_lvl,
        request_level=r_lvl,
        enable_reasoning=enable_reasoning,
    )
    want_reasoning = eff in ("low", "medium", "high")

    if dialect in ("groq", "openrouter"):
        kwargs["presence_penalty"] = 0.4
        kwargs["frequency_penalty"] = 0.4
    if dialect == "groq":
        apply_groq_latency_params(
            extra_body,
            model,
            enable_reasoning=want_reasoning,
            reasoning_level=explicit_level,
            provider=provider_key,
        )
    elif dialect == "openrouter":
        if not compat.get("omit_include_reasoning"):
            extra_body["include_reasoning"] = want_reasoning
        if eff in ("low", "medium", "high") and not compat.get("omit_reasoning_effort"):
            extra_body["reasoning"] = {"effort": eff}
    elif dialect == "ollama":
        if not compat.get("omit_think") and not want_reasoning:
            extra_body["think"] = False
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def _downgrade_openai_kwargs_on_400(
    kwargs: Dict[str, Any],
    provider_key: str,
    model: str,
    err: GeminiError,
) -> bool:
    """Silently downgrades rejected reasoning params on OpenAI-compat 400 and caches in RAM."""
    kind = classify_param_400_error(err.code, err.message)
    if not kind:
        return False
    extra = kwargs.get("extra_body")
    if not isinstance(extra, dict) or not extra:
        return False

    changed = False
    if kind in ("reasoning_effort", "thinking"):
        cur_eff = extra.get("reasoning_effort")
        if cur_eff == "none":
            extra["reasoning_effort"] = "low"
            record_model_param_compat(provider_key, model, min_reasoning_effort="low")
            changed = True
        elif "reasoning_effort" in extra:
            extra.pop("reasoning_effort", None)
            record_model_param_compat(provider_key, model, omit_reasoning_effort=True)
            changed = True
        if "reasoning" in extra:
            extra.pop("reasoning", None)
            record_model_param_compat(provider_key, model, omit_reasoning_effort=True)
            changed = True
        if "include_reasoning" in extra and not changed:
            extra.pop("include_reasoning", None)
            record_model_param_compat(provider_key, model, omit_include_reasoning=True)
            changed = True
        if "think" in extra and not changed:
            extra.pop("think", None)
            record_model_param_compat(provider_key, model, omit_think=True)
            changed = True

    if not extra:
        kwargs.pop("extra_body", None)
    if changed:
        logger.info(
            "[OpenAmadeus Core] Auto-downgraded %s for (%s, %s) after HTTP 400.",
            kind,
            provider_key,
            model,
        )
    return changed


def _openai_error_to_gemini_error(exc: Exception, label: str, model: str) -> GeminiError:
    if isinstance(exc, openai.APIStatusError):
        body = ""
        try:
            body = exc.response.text if exc.response is not None else str(exc)
        except Exception:
            body = str(exc)
        return GeminiError(int(exc.status_code), f"[{label} • {model}] {body}")
    if isinstance(exc, (openai.APITimeoutError, asyncio.TimeoutError)):
        return GeminiError(504, f"[{label} • {model}] Timeout aguardando resposta.")
    if isinstance(exc, (openai.APIConnectionError, httpx.HTTPError)):
        return GeminiError(0, f"Erro de conexão ({label}): {type(exc).__name__}: {exc}")
    return GeminiError(502, f"[{label} • {model}] {type(exc).__name__}: {exc}")


def _parse_openai_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls or []):
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, dict):
            fn = tc.get("function") or {}
        name = getattr(fn, "name", None) if not isinstance(fn, dict) else fn.get("name")
        if not name:
            continue
        raw_args = getattr(fn, "arguments", "") if not isinstance(fn, dict) else fn.get("arguments", "")
        call_id = (getattr(tc, "id", None) if not isinstance(tc, dict) else tc.get("id")) or f"call_{idx}"
        stripped = str(raw_args or "").strip()
        if not stripped:
            calls.append({"id": str(call_id), "name": str(name), "arguments": {}, "parse_error": None})
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                calls.append({"id": str(call_id), "name": str(name), "arguments": obj, "parse_error": None})
            else:
                calls.append(
                    {
                        "id": str(call_id),
                        "name": str(name),
                        "arguments": {},
                        "parse_error": "Tool arguments JSON must be an object.",
                        "raw_arguments": stripped,
                    }
                )
        except json.JSONDecodeError as exc:
            calls.append(
                {
                    "id": str(call_id),
                    "name": str(name),
                    "arguments": {},
                    "parse_error": f"Malformed JSON arguments: {exc.msg}",
                    "raw_arguments": stripped,
                }
            )
    return calls


async def openai_complete_turn(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: float = 0.85,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_sec: float = 35.0,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Single non-streaming completion via openai.AsyncOpenAI; returns (text, tool_calls)."""
    sdk = build_openai_client(client, target)
    provider_key = target.provider or getattr(target, "dialect", "openai")
    is_llamacpp = _is_llamacpp_target(target)
    zone1_hash = _llamacpp_zone1_prefix_hash(messages) if is_llamacpp else ""
    zone1_key = (target.base_url, model, zone1_hash) if (is_llamacpp and zone1_hash) else None
    was_seen_before_turn = _has_seen_llamacpp_zone1(zone1_key) if zone1_key else False
    kwargs = build_openai_completion_kwargs(
        target,
        model,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_reasoning=enable_reasoning,
        reasoning_level=reasoning_level,
        stream=False,
        tools=tools,
    )
    resp = None
    for _attempt in range(3):
        try:
            with _real_httpx_async_client():
                resp = await asyncio.wait_for(sdk.chat.completions.create(**kwargs), timeout=timeout_sec)
            break
        except Exception as exc:
            err = _openai_error_to_gemini_error(exc, target.label, model)
            if is_llamacpp and detect_llamacpp_kv_reprocess(err.message):
                metrics_registry.record_llamacpp_kv_reprocess()
            if kwargs.get("tools") and is_unsupported_tools_error(err.code, err.message):
                kwargs.pop("tools", None)
                kwargs.pop("tool_choice", None)
                continue
            if _downgrade_openai_kwargs_on_400(kwargs, provider_key, model, err):
                continue
            raise err from exc

    if is_llamacpp:
        _check_llamacpp_timings_reprocess(
            model,
            messages,
            resp,
            was_seen_before_turn=was_seen_before_turn,
        )
        if zone1_key is not None:
            _mark_llamacpp_zone1_seen(zone1_key)

    choices = getattr(resp, "choices", None) or []
    if not choices:
        return "", []
    msg = getattr(choices[0], "message", None)
    text = getattr(msg, "content", None) or ""
    if not isinstance(text, str):
        text = ""
    tool_calls = _parse_openai_tool_calls(getattr(msg, "tool_calls", None))
    return text, tool_calls


async def openai_stream_turn(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: float = 0.85,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    tools: Optional[List[Dict[str, Any]]] = None,
    ttft_budget: Optional[float] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    """Streaming completion via openai.AsyncOpenAI yielding ('delta', text) and ('tool_calls', calls)."""
    sdk = build_openai_client(client, target)
    provider_key = target.provider or getattr(target, "dialect", "openai")
    is_llamacpp = _is_llamacpp_target(target)
    zone1_hash = _llamacpp_zone1_prefix_hash(messages) if is_llamacpp else ""
    zone1_key = (target.base_url, model, zone1_hash) if (is_llamacpp and zone1_hash) else None
    was_seen_before_turn = _has_seen_llamacpp_zone1(zone1_key) if zone1_key else False
    kv_reprocess_recorded = False
    kwargs = build_openai_completion_kwargs(
        target,
        model,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_reasoning=enable_reasoning,
        reasoning_level=reasoning_level,
        stream=True,
        tools=tools,
    )
    t0 = time.monotonic()

    async def _open_stream(call_kwargs: Dict[str, Any]):
        with _real_httpx_async_client():
            coro = sdk.chat.completions.create(**call_kwargs)
            return await (asyncio.wait_for(coro, timeout=ttft_budget) if ttft_budget is not None else coro)

    stream = None
    for _attempt in range(3):
        try:
            stream = await _open_stream(kwargs)
            break
        except Exception as exc:
            err = _openai_error_to_gemini_error(exc, target.label, model)
            if is_llamacpp and not kv_reprocess_recorded and detect_llamacpp_kv_reprocess(err.message):
                metrics_registry.record_llamacpp_kv_reprocess()
                kv_reprocess_recorded = True
            if kwargs.get("tools") and is_unsupported_tools_error(err.code, err.message):
                kwargs.pop("tools", None)
                kwargs.pop("tool_choice", None)
                continue
            if _downgrade_openai_kwargs_on_400(kwargs, provider_key, model, err):
                continue
            raise err from exc

    started = False
    saw_thought = False
    stream_completed_ok = False
    tc_acc: Dict[int, Dict[str, str]] = {}
    stream_iter = stream.__aiter__()
    try:
        while True:
            try:
                if not started and ttft_budget is not None:
                    eff_budget = max(ttft_budget, _THINKING_TTFT_CEILING_SEC) if saw_thought else ttft_budget
                    remaining = eff_budget - (time.monotonic() - t0)
                    if remaining <= 0:
                        raise asyncio.TimeoutError("TTFT budget exceeded")
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                else:
                    chunk = await stream_iter.__anext__()
            except StopAsyncIteration:
                stream_completed_ok = True
                break
            except asyncio.TimeoutError:
                raise GeminiError(504, f"[{target.label} • {model}] Timeout aguardando primeiro token.")
            except Exception as exc:
                err = _openai_error_to_gemini_error(exc, target.label, model)
                if is_llamacpp and not kv_reprocess_recorded and detect_llamacpp_kv_reprocess(err.message):
                    metrics_registry.record_llamacpp_kv_reprocess()
                    kv_reprocess_recorded = True
                raise err from exc

            if is_llamacpp and not kv_reprocess_recorded:
                if _check_llamacpp_timings_reprocess(
                    model,
                    messages,
                    chunk,
                    was_seen_before_turn=was_seen_before_turn,
                ):
                    kv_reprocess_recorded = True

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            for item in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(item, "index", 0) or 0)
                slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                tc_id = getattr(item, "id", None)
                if tc_id and not slot["id"]:
                    slot["id"] = str(tc_id)
                fn = getattr(item, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None) and not slot["name"]:
                        slot["name"] = str(fn.name)
                    if getattr(fn, "arguments", None) is not None:
                        slot["arguments"] += str(fn.arguments)
                started = True

            reasoning = _extract_openai_reasoning(delta)
            if reasoning:
                # Keep started=False so thinking-only streams still trigger candidate fallback/retry.
                saw_thought = True
                yield ("thought", reasoning)

            content = getattr(delta, "content", None)
            if isinstance(content, str) and content:
                started = True
                yield ("delta", content)
    finally:
        if is_llamacpp and zone1_key is not None and (stream_completed_ok or started):
            _mark_llamacpp_zone1_seen(zone1_key)
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            try:
                await close_fn()
            except Exception:
                pass

    if tc_acc:
        finalized = _parse_openai_tool_calls(
            [
                {"id": slot["id"] or f"call_{idx}", "function": {"name": slot["name"], "arguments": slot["arguments"]}}
                for idx, slot in sorted(tc_acc.items())
                if slot["name"]
            ]
        )
        if finalized:
            yield ("tool_calls", finalized)


async def openai_list_models(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    *,
    timeout_sec: float = 10.0,
) -> List[str]:
    sdk = build_openai_client(client, target)
    try:
        page = await asyncio.wait_for(sdk.models.list(), timeout=timeout_sec)
    except Exception as exc:
        raise _openai_error_to_gemini_error(exc, target.label, "models") from exc
    return [str(m.id).strip() for m in (getattr(page, "data", None) or []) if getattr(m, "id", None)]


# ---------------------------------------------------------------------------
# Gemini Codec (google-genai SDK, v1beta, shared httpx.AsyncClient, retries=1)
# ---------------------------------------------------------------------------


def build_gemini_client(
    client: httpx.AsyncClient,
    api_key: str,
    *,
    base_url: Optional[str] = None,
) -> genai.Client:
    from app.core.config import API_BASE_GEMINI

    patched = httpx.AsyncClient
    if patched is not _REAL_ASYNC_CLIENT:
        httpx.AsyncClient = _REAL_ASYNC_CLIENT
    try:
        http_opts_kwargs: Dict[str, Any] = {
            "api_version": "v1beta",
            "httpx_async_client": client,
            "retry_options": genai_types.HttpRetryOptions(attempts=1),
        }
        clean_base = (base_url or "").strip().rstrip("/")
        if clean_base and clean_base != API_BASE_GEMINI.rstrip("/"):
            # Strip trailing /v1beta so google-genai appends api_version cleanly without duplicating
            http_opts_kwargs["base_url"] = re.sub(r"/v1beta$", "", clean_base, flags=re.I)
        return genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(**http_opts_kwargs),
        )
    finally:
        if patched is not _REAL_ASYNC_CLIENT:
            httpx.AsyncClient = patched


def _decode_thought_signature(sig: Any) -> Optional[bytes]:
    if isinstance(sig, bytes):
        return sig
    if isinstance(sig, str) and sig:
        try:
            return base64.b64decode(sig)
        except Exception:
            return sig.encode("utf-8")
    return None


def _encode_thought_signature(sig: Any) -> Optional[str]:
    if isinstance(sig, bytes) and sig:
        return base64.b64encode(sig).decode("ascii")
    if isinstance(sig, str) and sig:
        return sig
    return None


def _dict_contents_to_genai(
    contents: Sequence[Dict[str, Any]],
    *,
    strip_media_resolution: bool = False,
) -> List[genai_types.Content]:
    out: List[genai_types.Content] = []
    for item in contents:
        role = str(item.get("role") or "user")
        parts: List[genai_types.Part] = []
        for p in item.get("parts") or []:
            if not isinstance(p, dict):
                continue
            if "text" in p and p["text"] is not None:
                parts.append(genai_types.Part(text=str(p["text"])))
            elif "inlineData" in p and isinstance(p["inlineData"], dict):
                inl = p["inlineData"]
                raw_data = inl.get("data") or ""
                data_bytes = base64.b64decode(raw_data) if isinstance(raw_data, str) else bytes(raw_data)
                part_kwargs: Dict[str, Any] = {
                    "inline_data": genai_types.Blob(
                        mime_type=str(inl.get("mimeType") or "image/png"),
                        data=data_bytes,
                    )
                }
                res_hint = "" if strip_media_resolution else str(p.get("mediaResolution") or "").strip().lower()
                if (
                    res_hint in ("low", "medium", "high")
                    and hasattr(genai_types, "PartMediaResolution")
                    and hasattr(genai_types, "PartMediaResolutionLevel")
                ):
                    enum_name = f"MEDIA_RESOLUTION_{res_hint.upper()}"
                    enum_val = getattr(genai_types.PartMediaResolutionLevel, enum_name, None)
                    if enum_val is not None:
                        part_kwargs["media_resolution"] = genai_types.PartMediaResolution(level=enum_val)
                parts.append(genai_types.Part(**part_kwargs))
            elif "functionCall" in p and isinstance(p["functionCall"], dict):
                fc = p["functionCall"]
                sig_bytes = _decode_thought_signature(p.get("thoughtSignature"))
                parts.append(
                    genai_types.Part(
                        function_call=genai_types.FunctionCall(
                            name=str(fc.get("name") or ""),
                            args=fc.get("args") if isinstance(fc.get("args"), dict) else {},
                        ),
                        thought_signature=sig_bytes,
                    )
                )
            elif "functionResponse" in p and isinstance(p["functionResponse"], dict):
                fr = p["functionResponse"]
                resp_obj = fr.get("response")
                parts.append(
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            name=str(fr.get("name") or ""),
                            response=resp_obj if isinstance(resp_obj, dict) else {"result": resp_obj},
                        )
                    )
                )
        if parts:
            out.append(genai_types.Content(role=role, parts=parts))
    return out


def _build_genai_config(
    model: str,
    system_prompt: str,
    *,
    temperature: float = 0.85,
    max_output_tokens: int = 4096,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    provider: str = "gemini",
    thinking_level_override: Optional[str] = None,
    omit_thinking_override: bool = False,
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[genai_types.GenerateContentConfig, Optional[str], bool]:
    raw_cfg = build_gemini_generation_config(
        model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        enable_reasoning=enable_reasoning,
        reasoning_level=reasoning_level,
        provider=provider,
        thinking_level_override=thinking_level_override,
        omit_thinking_override=omit_thinking_override,
    )
    eff_level = resolve_reasoning_level(request_level=reasoning_level, enable_reasoning=enable_reasoning)
    low_model = (model or "").lower()
    compat = get_model_param_compat(provider, low_model)
    allow_thinking_cfg = bool(
        not omit_thinking_override
        and not compat.get("omit_thinking_config")
        and low_model
        and (
            re.search(r"gemini-(?:2\.5|3(?:\.\d+)?)", low_model)
            or ("gemini-" in low_model and "latest" in low_model)
        )
    )
    want_thoughts = bool(
        allow_thinking_cfg
        and eff_level in ("low", "medium", "high")
        and "latest" not in low_model
    )
    thinking_cfg = None
    active_thinking_level: Optional[str] = None
    has_thinking_cfg = False
    if "thinkingConfig" in raw_cfg:
        tc = raw_cfg["thinkingConfig"]
        active_thinking_level = tc.get("thinkingLevel")
        tc_kwargs: Dict[str, Any] = {
            "thinking_budget": tc.get("thinkingBudget"),
            "thinking_level": active_thinking_level,
            "include_thoughts": True if want_thoughts else False,
        }
        thinking_cfg = genai_types.ThinkingConfig(**tc_kwargs)
        has_thinking_cfg = True
    elif want_thoughts:
        thinking_cfg = genai_types.ThinkingConfig(include_thoughts=True)
        has_thinking_cfg = True
    elif allow_thinking_cfg:
        thinking_cfg = genai_types.ThinkingConfig(include_thoughts=False)
        has_thinking_cfg = True

    sdk_tools: Optional[List[genai_types.Tool]] = None
    if gemini_tools:
        decls: List[genai_types.FunctionDeclaration] = []
        for tgroup in gemini_tools:
            for fd in (tgroup.get("functionDeclarations") or []):
                decls.append(
                    genai_types.FunctionDeclaration(
                        name=str(fd.get("name") or ""),
                        description=str(fd.get("description") or ""),
                        parameters_json_schema=fd.get("parameters"),
                    )
                )
        if decls:
            sdk_tools = [genai_types.Tool(function_declarations=decls)]

    cfg = genai_types.GenerateContentConfig(
        system_instruction=system_prompt if system_prompt else None,
        temperature=raw_cfg.get("temperature", temperature),
        max_output_tokens=raw_cfg.get("maxOutputTokens", max_output_tokens),
        thinking_config=thinking_cfg,
        tools=sdk_tools,
    )
    return cfg, active_thinking_level, has_thinking_cfg


def _step_gemini_downgrade_on_400(
    provider: str,
    model: str,
    err: GeminiError,
    active_thinking_level: Optional[str],
    has_thinking_cfg: bool,
    strip_media_resolution: bool,
) -> Optional[Tuple[Optional[str], bool, bool]]:
    """
    Computes next silent downgrade state (thinking_level_override, omit_thinking_override, strip_media_resolution)
    on HTTP 400 parameter rejection and caches compatibility in RAM for (provider, model).
    Returns None when no further downgrade is possible.
    """
    kind = classify_param_400_error(err.code, err.message)
    if not kind:
        return None

    if kind == "media_resolution" and not strip_media_resolution:
        record_model_param_compat(provider, model, omit_media_resolution=True)
        logger.info("[OpenAmadeus Core] Auto-downgraded media_resolution for (%s, %s) after HTTP 400.", provider, model)
        return None, False, True

    if kind in ("thinking_level", "thinking") and active_thinking_level:
        next_lvl = next_thinking_level_downgrade(active_thinking_level)
        if next_lvl:
            if active_thinking_level == "MINIMAL":
                record_model_param_compat(provider, model, min_thinking_level=next_lvl)
            else:
                record_model_param_compat(provider, model, max_thinking_level=next_lvl)
            logger.info(
                "[OpenAmadeus Core] Auto-downgraded thinkingLevel %s -> %s for (%s, %s) after HTTP 400.",
                active_thinking_level,
                next_lvl,
                provider,
                model,
            )
            return next_lvl, False, strip_media_resolution
        record_model_param_compat(provider, model, omit_thinking_config=True)
        logger.info(
            "[OpenAmadeus Core] Auto-downgraded thinkingLevel %s -> omit for (%s, %s) after HTTP 400.",
            active_thinking_level,
            provider,
            model,
        )
        return None, True, strip_media_resolution

    if kind in ("thinking_budget", "thinking", "thinking_level") and has_thinking_cfg:
        record_model_param_compat(provider, model, omit_thinking_config=True, omit_thinking_budget=True)
        logger.info("[OpenAmadeus Core] Auto-omitted thinkingConfig for (%s, %s) after HTTP 400.", provider, model)
        return None, True, strip_media_resolution

    return None


def _extract_gemini_parts_full(response: Any) -> Tuple[str, str, List[Dict[str, Any]]]:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "", "", []
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    texts: List[str] = []
    thoughts: List[str] = []
    calls: List[Dict[str, Any]] = []
    for part in parts:
        txt = getattr(part, "text", None)
        if getattr(part, "thought", False):
            if txt:
                thoughts.append(str(txt))
            continue
        if txt:
            texts.append(str(txt))
        fc = getattr(part, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            raw_args = getattr(fc, "args", None)
            entry: Dict[str, Any] = {
                "id": f"call_{len(calls)}",
                "name": str(fc.name),
                "arguments": dict(raw_args) if isinstance(raw_args, dict) else {},
                "parse_error": None,
            }
            sig = _encode_thought_signature(getattr(part, "thought_signature", None))
            if sig:
                entry["thought_signature"] = sig
            calls.append(entry)
    return "".join(texts), "".join(thoughts), calls


def _extract_gemini_parts(response: Any) -> Tuple[str, List[Dict[str, Any]]]:
    text, _thought, calls = _extract_gemini_parts_full(response)
    return text, calls


def _genai_error_to_gemini_error(exc: Exception, model: str) -> GeminiError:
    if isinstance(exc, genai_errors.APIError):
        code = int(getattr(exc, "code", 502) or 502)
        msg = str(getattr(exc, "message", None) or exc)
        return GeminiError(code, f"[GEMINI • {model}] {msg}")
    if isinstance(exc, asyncio.TimeoutError):
        return GeminiError(504, f"[GEMINI • {model}] Timeout aguardando resposta.")
    if isinstance(exc, httpx.HTTPError):
        return GeminiError(0, f"Erro de conexão (GEMINI): {type(exc).__name__}: {exc}")
    return GeminiError(502, f"[GEMINI • {model}] {type(exc).__name__}: {exc}")


async def gemini_complete_turn(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    contents: Sequence[Dict[str, Any]],
    *,
    temperature: float = 0.85,
    max_output_tokens: int = 4096,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    provider: str = "gemini",
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
    timeout_sec: float = 35.0,
    base_url: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Single non-streaming completion via google-genai SDK; returns (text, tool_calls)."""
    sdk = build_gemini_client(client, api_key, base_url=base_url)
    compat = get_model_param_compat(provider, model)
    strip_media_res = bool(compat.get("omit_media_resolution"))
    thinking_override: Optional[str] = None
    omit_thinking = False

    resp = None
    for _attempt in range(4):
        sdk_contents = _dict_contents_to_genai(contents, strip_media_resolution=strip_media_res)
        cfg, active_level, has_thinking = _build_genai_config(
            model,
            system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            enable_reasoning=enable_reasoning,
            reasoning_level=reasoning_level,
            provider=provider,
            thinking_level_override=thinking_override,
            omit_thinking_override=omit_thinking,
            gemini_tools=gemini_tools,
        )
        try:
            resp = await asyncio.wait_for(
                sdk.aio.models.generate_content(model=model, contents=sdk_contents, config=cfg),
                timeout=timeout_sec,
            )
            break
        except Exception as exc:
            err = _genai_error_to_gemini_error(exc, model)
            step = _step_gemini_downgrade_on_400(
                provider, model, err, active_level, has_thinking, strip_media_res
            )
            if step is not None:
                thinking_override, omit_thinking, strip_media_res = step
                continue
            raise err from exc
    return _extract_gemini_parts(resp)


async def gemini_stream_turn(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    contents: Sequence[Dict[str, Any]],
    *,
    temperature: float = 0.85,
    max_output_tokens: int = 4096,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    provider: str = "gemini",
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
    ttft_budget: Optional[float] = None,
    base_url: Optional[str] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    """Streaming completion via google-genai SDK yielding ('delta', text) and ('tool_calls', calls)."""
    sdk = build_gemini_client(client, api_key, base_url=base_url)
    compat = get_model_param_compat(provider, model)
    strip_media_res = bool(compat.get("omit_media_resolution"))
    thinking_override: Optional[str] = None
    omit_thinking = False

    t0 = time.monotonic()
    stream_iter = None
    first_chunk: Any = None
    has_first_chunk = False
    for _attempt in range(4):
        sdk_contents = _dict_contents_to_genai(contents, strip_media_resolution=strip_media_res)
        cfg, active_level, has_thinking = _build_genai_config(
            model,
            system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            enable_reasoning=enable_reasoning,
            reasoning_level=reasoning_level,
            provider=provider,
            thinking_level_override=thinking_override,
            omit_thinking_override=omit_thinking,
            gemini_tools=gemini_tools,
        )
        try:
            coro = sdk.aio.models.generate_content_stream(model=model, contents=sdk_contents, config=cfg)
            stream = await (asyncio.wait_for(coro, timeout=ttft_budget) if ttft_budget is not None else coro)
            stream_iter = stream.__aiter__()
            # google-genai may raise HTTP 400 lazily on the first __anext__() call.
            if ttft_budget is not None:
                remaining = ttft_budget - (time.monotonic() - t0)
                if remaining <= 0:
                    raise asyncio.TimeoutError("TTFT budget exceeded")
                first_chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
            else:
                first_chunk = await stream_iter.__anext__()
            has_first_chunk = True
            break
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            raise GeminiError(504, f"[GEMINI • {model}] Timeout aguardando primeiro token.")
        except Exception as exc:
            err = _genai_error_to_gemini_error(exc, model)
            step = _step_gemini_downgrade_on_400(
                provider, model, err, active_level, has_thinking, strip_media_res
            )
            if step is not None:
                thinking_override, omit_thinking, strip_media_res = step
                continue
            raise err from exc

    started = False
    saw_thought = False
    collected_calls: List[Dict[str, Any]] = []
    while True:
        if has_first_chunk:
            chunk = first_chunk
            has_first_chunk = False
        else:
            try:
                if not started and ttft_budget is not None:
                    eff_budget = max(ttft_budget, _THINKING_TTFT_CEILING_SEC) if saw_thought else ttft_budget
                    remaining = eff_budget - (time.monotonic() - t0)
                    if remaining <= 0:
                        raise asyncio.TimeoutError("TTFT budget exceeded")
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                else:
                    chunk = await stream_iter.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                raise GeminiError(504, f"[GEMINI • {model}] Timeout aguardando primeiro token.")
            except Exception as exc:
                raise _genai_error_to_gemini_error(exc, model) from exc

        text, thought, calls = _extract_gemini_parts_full(chunk)
        if thought:
            # Keep started=False so thinking-only streams still trigger candidate fallback/retry.
            saw_thought = True
            if normalize_reasoning_level(reasoning_level) != "off":
                yield ("thought", thought)
        if calls:
            started = True
            for c in calls:
                c["id"] = f"call_{len(collected_calls)}"
                collected_calls.append(c)
        if text:
            started = True
            yield ("delta", text)

    if collected_calls:
        yield ("tool_calls", collected_calls)
