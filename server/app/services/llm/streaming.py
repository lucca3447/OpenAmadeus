"""Provider streaming primitives for /chat/stream (v0.2.2).

Each generator yields ("model", name) once the provider accepted a candidate, then
("delta", text) per token chunk. Candidate fallback only happens BEFORE the first token.
"""
import asyncio
import json
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from app.core.config import API_BASE_GEMINI
from app.services.llm.gemini import GeminiError, clear_model_cooldown, mark_model_cooldown

Event = Tuple[str, Any]


def _collect_chunk_tool_calls(
    chunk: Dict[str, Any],
    openai_acc: Dict[int, Dict[str, str]],
    gemini_acc: List[Dict[str, Any]],
) -> bool:
    found = False
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        delta = (choices[0] or {}).get("delta") or {}
        for item in delta.get("tool_calls") or []:
            if not isinstance(item, dict):
                continue
            found = True
            idx = int(item.get("index") or 0)
            slot = openai_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if item.get("id") and not slot["id"]:
                slot["id"] = str(item["id"])
            fn = item.get("function") or {}
            if isinstance(fn, dict):
                if fn.get("name") and not slot["name"]:
                    slot["name"] = str(fn["name"])
                if fn.get("arguments") is not None:
                    slot["arguments"] += str(fn["arguments"])

    parts = (((chunk.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    for part in parts:
        if not isinstance(part, dict) or part.get("thought"):
            continue
        fc = part.get("functionCall")
        if isinstance(fc, dict) and fc.get("name"):
            found = True
            raw_args = fc.get("args")
            call_id = f"call_{len(gemini_acc)}"
            thought_sig = part.get("thoughtSignature")
            if isinstance(raw_args, dict):
                entry: Dict[str, Any] = {
                    "id": call_id,
                    "name": str(fc["name"]),
                    "arguments": raw_args,
                    "parse_error": None,
                }
            elif isinstance(raw_args, str):
                stripped = raw_args.strip()
                try:
                    obj = json.loads(stripped) if stripped else {}
                    if isinstance(obj, dict):
                        entry = {
                            "id": call_id,
                            "name": str(fc["name"]),
                            "arguments": obj,
                            "parse_error": None,
                        }
                    else:
                        entry = {
                            "id": call_id,
                            "name": str(fc["name"]),
                            "arguments": {},
                            "parse_error": "Tool arguments JSON must be an object.",
                            "raw_arguments": raw_args,
                        }
                except json.JSONDecodeError as exc:
                    entry = {
                        "id": call_id,
                        "name": str(fc["name"]),
                        "arguments": {},
                        "parse_error": f"Malformed JSON arguments: {exc.msg}",
                        "raw_arguments": raw_args,
                    }
            else:
                entry = {
                    "id": call_id,
                    "name": str(fc["name"]),
                    "arguments": {},
                    "parse_error": None if raw_args is None else "Tool arguments must be a JSON object.",
                }
            if isinstance(thought_sig, str) and thought_sig:
                entry["thought_signature"] = thought_sig
            gemini_acc.append(entry)
    return found


def _finalize_collected_tool_calls(
    openai_acc: Dict[int, Dict[str, str]],
    gemini_acc: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for idx in sorted(openai_acc):
        slot = openai_acc[idx]
        if not slot["name"]:
            continue
        raw_args = slot["arguments"].strip()
        call_id = slot["id"] or f"call_{idx}"
        if not raw_args:
            calls.append({"id": call_id, "name": slot["name"], "arguments": {}, "parse_error": None})
            continue
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                calls.append({"id": call_id, "name": slot["name"], "arguments": obj, "parse_error": None})
            else:
                calls.append(
                    {
                        "id": call_id,
                        "name": slot["name"],
                        "arguments": {},
                        "parse_error": "Tool arguments JSON must be an object.",
                        "raw_arguments": raw_args,
                    }
                )
        except json.JSONDecodeError as exc:
            calls.append(
                {
                    "id": call_id,
                    "name": slot["name"],
                    "arguments": {},
                    "parse_error": f"Malformed JSON arguments: {exc.msg}",
                    "raw_arguments": raw_args,
                }
            )
    calls.extend(gemini_acc)
    return calls


async def _sse_data(res: httpx.Response) -> AsyncIterator[dict]:
    async for line in res.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


async def stream_candidates(
    client: httpx.AsyncClient,
    url_for,
    headers: Dict[str, str],
    body_for,
    candidates: List[str],
    allow_fallback: bool,
    retry_codes: Tuple[int, ...],
    delta_of,
    label: str,
    *,
    collect_tool_calls: bool = False,
    retry_check: Optional[Callable[[int, str], bool]] = None,
    first_token_timeout_sec: Optional[float] = None,
    last_candidate_timeout_sec: Optional[float] = None,
) -> AsyncIterator[Event]:
    """Generic candidate loop: POST streaming request per model, extract text with delta_of(chunk)."""
    last_err: Optional[GeminiError] = None
    total_candidates = len(candidates)
    for idx, model in enumerate(candidates):
        started = False
        openai_tc_acc: Dict[int, Dict[str, str]] = {}
        gemini_fc_acc: List[Dict[str, Any]] = []
        has_more = allow_fallback and (idx + 1 < total_candidates)
        ttft_budget = first_token_timeout_sec if has_more else (last_candidate_timeout_sec or first_token_timeout_sec)
        t_cand0 = time.monotonic()
        try:
            # Guard connection + response headers + hidden-thinking stalls before the first visible token.
            stream_ctx = client.stream("POST", url_for(model), headers=headers, json=body_for(model))
            res = await (
                asyncio.wait_for(stream_ctx.__aenter__(), timeout=ttft_budget)
                if ttft_budget is not None
                else stream_ctx.__aenter__()
            )
            try:
                if res.status_code != 200:
                    err_body = (await res.aread()).decode("utf-8", "ignore")
                    err = GeminiError(res.status_code, f"[{label} • {model}] {err_body}")
                    is_retryable = res.status_code in retry_codes or (
                        retry_check is not None and retry_check(res.status_code, err_body)
                    )
                    if allow_fallback and is_retryable:
                        mark_model_cooldown(model)
                        last_err = err
                        yield ("fallback", f"{model}:{res.status_code}")
                        continue
                    raise err
                sse_iter = _sse_data(res).__aiter__()
                while True:
                    if not started and ttft_budget is not None:
                        remaining = ttft_budget - (time.monotonic() - t_cand0)
                        if remaining <= 0:
                            raise asyncio.TimeoutError("TTFT budget exceeded")
                        try:
                            chunk = await asyncio.wait_for(sse_iter.__anext__(), timeout=remaining)
                        except StopAsyncIteration:
                            break
                    else:
                        try:
                            chunk = await sse_iter.__anext__()
                        except StopAsyncIteration:
                            break
                    if collect_tool_calls and _collect_chunk_tool_calls(chunk, openai_tc_acc, gemini_fc_acc):
                        if not started:
                            started = True
                            clear_model_cooldown(model)
                            yield ("model", model)
                    text = delta_of(chunk)
                    if not text:
                        continue
                    if not started:
                        started = True
                        clear_model_cooldown(model)
                        yield ("model", model)
                    yield ("delta", text)
            finally:
                await stream_ctx.__aexit__(None, None, None)
            collected_tools = (
                _finalize_collected_tool_calls(openai_tc_acc, gemini_fc_acc)
                if collect_tool_calls
                else []
            )
            if collected_tools:
                yield ("tool_calls", collected_tools)
                return
            if started:
                return
            last_err = GeminiError(502, f"[{label} • {model}] Resposta vazia.")
            if not allow_fallback:
                raise last_err
            mark_model_cooldown(model)
            yield ("fallback", f"{model}:empty")
        except asyncio.TimeoutError:
            last_err = GeminiError(504, f"[{label} • {model}] Timeout aguardando primeiro token.")
            mark_model_cooldown(model)
            if not allow_fallback:
                raise last_err
            yield ("fallback", f"{model}:ttft_timeout")
        except (asyncio.CancelledError, GeneratorExit):
            if not started and (time.monotonic() - t_cand0) >= 3.0:
                mark_model_cooldown(model, ttl_sec=60.0)
            raise
        except httpx.HTTPError as e:
            if started:
                raise GeminiError(0, f"Conexão com o provedor interrompida: {e}")
            last_err = GeminiError(0, f"Sem conexão com o provedor: {e}")
            if not allow_fallback:
                raise last_err
            mark_model_cooldown(model)
            yield ("fallback", f"{model}:network")
    if last_err:
        raise last_err
    raise GeminiError(502, f"[{label}] Nenhum modelo candidato disponível.")


def openai_delta(chunk: Dict[str, Any]) -> str:
    choice = (chunk.get("choices") or [{}])[0]
    content = (choice.get("delta") or {}).get("content")
    return content if isinstance(content, str) else ""


def gemini_delta(chunk: Dict[str, Any]) -> str:
    parts = (((chunk.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def gemini_stream_url(model: str) -> str:
    return f"{API_BASE_GEMINI}/models/{model}:streamGenerateContent?alt=sse"


async def stream_target_candidates(
    client: httpx.AsyncClient,
    target: Any,
    candidates: List[str],
    allow_fallback: bool,
    *,
    messages: Optional[List[Dict[str, Any]]] = None,
    system_prompt: str = "",
    gemini_contents: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    gemini_tools: Optional[List[Dict[str, Any]]] = None,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    first_token_timeout_sec: Optional[float] = None,
    last_candidate_timeout_sec: Optional[float] = None,
) -> AsyncIterator[Event]:
    """Unified 2-codec SDK candidate loop with v0.6.2 TTFT fail-fast and model cooldowns."""
    from app.services.llm.codecs import gemini_stream_turn, openai_stream_turn
    from app.services.llm.gemini import is_gemini_retryable_400
    from app.services.llm.registry import is_auth_error_code

    retry_codes = (400, 404, 429, 502, 503, 504) if target.codec == "openai" and target.dialect != "openrouter" else (404, 429, 502, 503, 504)
    last_err: Optional[GeminiError] = None
    total_candidates = len(candidates)

    for idx, model in enumerate(candidates):
        started = False
        has_more = allow_fallback and (idx + 1 < total_candidates)
        ttft_budget = first_token_timeout_sec if has_more else (last_candidate_timeout_sec or first_token_timeout_sec)
        t_cand0 = time.monotonic()
        try:
            if target.codec == "gemini":
                gemini_max_tokens = (
                    max(max_tokens, 1024) if "latest" in model.lower() else max(max_tokens, 4096)
                )
                turn_iter = gemini_stream_turn(
                    client,
                    target.api_key,
                    model,
                    system_prompt,
                    gemini_contents or [],
                    max_output_tokens=gemini_max_tokens,
                    enable_reasoning=enable_reasoning,
                    reasoning_level=reasoning_level,
                    provider=target.provider or "gemini",
                    gemini_tools=gemini_tools,
                    ttft_budget=ttft_budget,
                    base_url=target.base_url,
                )
            else:
                turn_iter = openai_stream_turn(
                    client,
                    target,
                    model,
                    messages or [],
                    max_tokens=max_tokens,
                    enable_reasoning=enable_reasoning,
                    reasoning_level=reasoning_level,
                    tools=tools,
                    ttft_budget=ttft_budget,
                )

            collected_tools: List[Dict[str, Any]] = []
            async for ev_kind, ev_val in turn_iter:
                if ev_kind == "tool_calls":
                    collected_tools = list(ev_val)
                    if not started:
                        started = True
                        clear_model_cooldown(model)
                        yield ("model", model)
                elif ev_kind == "thought" and ev_val:
                    # Forward thought chunks without setting started=True so thinking-only streams still fall back.
                    yield ("thought", ev_val)
                elif ev_kind == "delta" and ev_val:
                    if not started:
                        started = True
                        clear_model_cooldown(model)
                        yield ("model", model)
                    yield ("delta", ev_val)

            if collected_tools:
                yield ("tool_calls", collected_tools)
                return
            if started:
                return
            last_err = GeminiError(502, f"[{target.label} • {model}] Resposta vazia.")
            if not allow_fallback:
                raise last_err
            mark_model_cooldown(model)
            yield ("fallback", f"{model}:empty")
        except (asyncio.CancelledError, GeneratorExit):
            if not started and (time.monotonic() - t_cand0) >= 3.0:
                mark_model_cooldown(model, ttl_sec=60.0)
            raise
        except GeminiError as err:
            if started or is_auth_error_code(err.code, err.message):
                raise
            last_err = err
            is_retryable = (
                err.code in retry_codes
                or err.code == 0
                or (target.codec == "gemini" and is_gemini_retryable_400(err.code, err.message))
                or any(
                    tok in (err.message or "").lower()
                    for tok in ("decommissioned", "unavailable for free", "rate_limit", "rate-limited", "rate limit")
                )
            )
            if allow_fallback and is_retryable:
                mark_model_cooldown(model)
                yield ("fallback", f"{model}:{err.code or 'net'}")
                continue
            raise

    if last_err:
        raise last_err
    raise GeminiError(502, f"[{target.label}] Nenhum modelo candidato disponível.")
