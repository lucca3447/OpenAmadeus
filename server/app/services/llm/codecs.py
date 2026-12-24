"""Two-codec LLM adapter built on official openai and google-genai SDKs.

Both SDKs reuse the caller's httpx.AsyncClient and disable internal SDK retries
so v0.6.2 TTFT fail-fast budgets and granular cooldowns remain authoritative.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import contextmanager
import json
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

import httpx
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.services.llm.gemini import GeminiError, build_gemini_generation_config
from app.services.llm.targets import ProviderTarget

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_THINKING_TTFT_CEILING_SEC = 28.0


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
) -> Dict[str, Any]:
    """Disables or minimizes hidden chain-of-thought on Groq reasoning models unless deep reasoning is requested."""
    if enable_reasoning:
        return payload
    low = (model or "").lower()
    if "qwen3" in low:
        payload["reasoning_effort"] = "none"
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
    if dialect in ("groq", "openrouter"):
        kwargs["presence_penalty"] = 0.4
        kwargs["frequency_penalty"] = 0.4
    if dialect == "groq":
        apply_groq_latency_params(extra_body, model, enable_reasoning=enable_reasoning)
    elif dialect == "openrouter":
        extra_body["include_reasoning"] = bool(enable_reasoning)
    elif dialect == "ollama" and not enable_reasoning:
        extra_body["think"] = False
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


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
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_sec: float = 35.0,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Single non-streaming completion via openai.AsyncOpenAI; returns (text, tool_calls)."""
    sdk = build_openai_client(client, target)
    kwargs = build_openai_completion_kwargs(
        target,
        model,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_reasoning=enable_reasoning,
        stream=False,
        tools=tools,
    )
    try:
        with _real_httpx_async_client():
            resp = await asyncio.wait_for(sdk.chat.completions.create(**kwargs), timeout=timeout_sec)
    except Exception as exc:
        err = _openai_error_to_gemini_error(exc, target.label, model)
        if tools and is_unsupported_tools_error(err.code, err.message):
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            try:
                with _real_httpx_async_client():
                    resp = await asyncio.wait_for(sdk.chat.completions.create(**kwargs), timeout=timeout_sec)
            except Exception as retry_exc:
                raise _openai_error_to_gemini_error(retry_exc, target.label, model) from retry_exc
        else:
            raise err from exc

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
    tools: Optional[List[Dict[str, Any]]] = None,
    ttft_budget: Optional[float] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    """Streaming completion via openai.AsyncOpenAI yielding ('delta', text) and ('tool_calls', calls)."""
    sdk = build_openai_client(client, target)
    kwargs = build_openai_completion_kwargs(
        target,
        model,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_reasoning=enable_reasoning,
        stream=True,
        tools=tools,
    )
    t0 = time.monotonic()

    async def _open_stream(call_kwargs: Dict[str, Any]):
        with _real_httpx_async_client():
            coro = sdk.chat.completions.create(**call_kwargs)
            return await (asyncio.wait_for(coro, timeout=ttft_budget) if ttft_budget is not None else coro)

    try:
        stream = await _open_stream(kwargs)
    except Exception as exc:
        err = _openai_error_to_gemini_error(exc, target.label, model)
        if tools and is_unsupported_tools_error(err.code, err.message):
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            try:
                stream = await _open_stream(kwargs)
            except Exception as retry_exc:
                raise _openai_error_to_gemini_error(retry_exc, target.label, model) from retry_exc
        else:
            raise err from exc

    started = False
    saw_thought = False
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
                break
            except asyncio.TimeoutError:
                raise GeminiError(504, f"[{target.label} • {model}] Timeout aguardando primeiro token.")
            except Exception as exc:
                raise _openai_error_to_gemini_error(exc, target.label, model) from exc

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


def _dict_contents_to_genai(contents: Sequence[Dict[str, Any]]) -> List[genai_types.Content]:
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
                res_hint = str(p.get("mediaResolution") or "").strip().lower()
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
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
) -> genai_types.GenerateContentConfig:
    raw_cfg = build_gemini_generation_config(
        model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        enable_reasoning=enable_reasoning,
    )
    low_model = (model or "").lower()
    want_thoughts = bool(
        enable_reasoning
        and low_model
        and "latest" not in low_model
        and re.search(r"gemini-(?:2\.5|3(?:\.\d+)?)", low_model)
    )
    thinking_cfg = None
    if "thinkingConfig" in raw_cfg:
        tc = raw_cfg["thinkingConfig"]
        tc_kwargs: Dict[str, Any] = {
            "thinking_budget": tc.get("thinkingBudget"),
            "thinking_level": tc.get("thinkingLevel"),
        }
        if want_thoughts:
            tc_kwargs["include_thoughts"] = True
        thinking_cfg = genai_types.ThinkingConfig(**tc_kwargs)
    elif want_thoughts:
        thinking_cfg = genai_types.ThinkingConfig(include_thoughts=True)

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

    return genai_types.GenerateContentConfig(
        system_instruction=system_prompt if system_prompt else None,
        temperature=raw_cfg.get("temperature", temperature),
        max_output_tokens=raw_cfg.get("maxOutputTokens", max_output_tokens),
        thinking_config=thinking_cfg,
        tools=sdk_tools,
    )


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
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
    timeout_sec: float = 35.0,
    base_url: Optional[str] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Single non-streaming completion via google-genai SDK; returns (text, tool_calls)."""
    sdk = build_gemini_client(client, api_key, base_url=base_url)
    sdk_contents = _dict_contents_to_genai(contents)
    cfg = _build_genai_config(
        model,
        system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        enable_reasoning=enable_reasoning,
        gemini_tools=gemini_tools,
    )
    try:
        resp = await asyncio.wait_for(
            sdk.aio.models.generate_content(model=model, contents=sdk_contents, config=cfg),
            timeout=timeout_sec,
        )
    except Exception as exc:
        raise _genai_error_to_gemini_error(exc, model) from exc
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
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
    ttft_budget: Optional[float] = None,
    base_url: Optional[str] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    """Streaming completion via google-genai SDK yielding ('delta', text) and ('tool_calls', calls)."""
    sdk = build_gemini_client(client, api_key, base_url=base_url)
    sdk_contents = _dict_contents_to_genai(contents)
    cfg = _build_genai_config(
        model,
        system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        enable_reasoning=enable_reasoning,
        gemini_tools=gemini_tools,
    )
    t0 = time.monotonic()
    try:
        coro = sdk.aio.models.generate_content_stream(model=model, contents=sdk_contents, config=cfg)
        stream = await (asyncio.wait_for(coro, timeout=ttft_budget) if ttft_budget is not None else coro)
    except Exception as exc:
        raise _genai_error_to_gemini_error(exc, model) from exc

    started = False
    saw_thought = False
    collected_calls: List[Dict[str, Any]] = []
    stream_iter = stream.__aiter__()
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
            break
        except asyncio.TimeoutError:
            raise GeminiError(504, f"[GEMINI • {model}] Timeout aguardando primeiro token.")
        except Exception as exc:
            raise _genai_error_to_gemini_error(exc, model) from exc

        text, thought, calls = _extract_gemini_parts_full(chunk)
        if thought:
            # Keep started=False so thinking-only streams still trigger candidate fallback/retry.
            saw_thought = True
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
