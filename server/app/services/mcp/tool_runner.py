"""Bounded MCP tool-calling loop, policy enforcement, and HITL approval builder."""

import asyncio
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx

from app.core.config import MCP_MAX_TOOL_STEPS, MCP_TOOL_TIMEOUT_SEC
from app.core.media_policy import validate_allowed_media_url
from app.db.memory_store import memory_store
from app.schemas.tools import ToolCallRequest, ToolExecutionEvent
from app.services.emotion_service import is_scratchpad_or_reasoning, strip_thinking_tags
from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    gemini_request,
    is_gemini_retryable_400,
)
from app.services.mcp.approval_copy import (  # noqa: F401 - re-exported for callers/tests
    build_approval_prompt_reply,
    build_approval_resolution_reply,
)
from app.services.mcp.mcp_client import MCPRegistry, mcp_registry
from app.services.metrics import MetricsRegistry, metrics_registry


def _tools_metrics_state() -> Dict[str, int]:
    snap = mcp_registry.state_snapshot()
    try:
        pending = memory_store.count_pending_tool_approvals()
    except Exception:
        pending = 0
    snap["pending_approvals"] = pending
    return snap


metrics_registry.set_tools_state_provider(_tools_metrics_state)


def _normalize_tool_call(raw: Any, fallback_idx: int) -> ToolCallRequest:
    if isinstance(raw, ToolCallRequest):
        return raw
    if isinstance(raw, dict):
        return ToolCallRequest(
            id=str(raw.get("id") or f"call_{fallback_idx}"),
            name=str(raw.get("name") or ""),
            arguments=raw.get("arguments") if isinstance(raw.get("arguments"), dict) else {},
            parse_error=raw.get("parse_error"),
            raw_arguments=raw.get("raw_arguments"),
        )
    return ToolCallRequest(id=f"call_{fallback_idx}", name="", parse_error="Invalid tool call payload.")


async def execute_tool_batch(
    tool_calls: List[Any],
    session_id: Optional[str],
    registry: MCPRegistry = mcp_registry,
    store: Any = memory_store,
    metrics: MetricsRegistry = metrics_registry,
    *,
    allow_auto_open_media: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Enforces fail-closed policy and schema validation on every model-emitted tool call."""
    llm_results: List[Dict[str, Any]] = []
    tool_events: List[Dict[str, Any]] = []
    pending_approvals: List[Dict[str, Any]] = []

    for idx, raw_tc in enumerate(tool_calls):
        tc = _normalize_tool_call(raw_tc, idx)
        spec = registry.get_tool(tc.name)
        server_id = spec.server_id if spec else "unknown"
        mcp_name = spec.mcp_name if spec else tc.name
        risk = spec.risk_level if spec else "blocked"

        if tc.parse_error:
            ev = ToolExecutionEvent(
                tool_name=tc.name,
                server_id=server_id,
                mcp_name=mcp_name,
                risk_level=risk,
                status="invalid_args",
                error=tc.parse_error,
            ).model_dump()
            metrics.record_tool_event(ev)
            tool_events.append(ev)
            llm_results.append({"id": tc.id, "name": tc.name, "content": f"[TOOL_ERROR] {tc.parse_error}"})
            continue

        if spec is None or spec.risk_level == "blocked":
            err = f"Tool '{tc.name}' is blocked by local policy or not registered."
            ev = ToolExecutionEvent(
                tool_name=tc.name,
                server_id=server_id,
                mcp_name=mcp_name,
                risk_level="blocked",
                status="blocked",
                error=err,
            ).model_dump()
            metrics.record_tool_event(ev)
            tool_events.append(ev)
            llm_results.append({"id": tc.id, "name": tc.name, "content": f"[TOOL_ERROR] {err}"})
            continue

        valid, val_err = registry.validate_arguments(spec, tc.arguments)
        if not valid:
            ev = ToolExecutionEvent(
                tool_name=spec.full_name,
                server_id=spec.server_id,
                mcp_name=spec.mcp_name,
                risk_level=spec.risk_level,
                status="invalid_args",
                error=val_err,
            ).model_dump()
            metrics.record_tool_event(ev)
            tool_events.append(ev)
            llm_results.append({"id": tc.id, "name": spec.full_name, "content": f"[TOOL_ERROR] {val_err}"})
            continue

        is_allowlisted_media_open = False
        if registry.is_verified_web_media_open(spec):
            url_ok, url_reason = validate_allowed_media_url(tc.arguments.get("url"))
            if not url_ok:
                err = f"Media URL blocked by security allowlist: {url_reason}"
                ev = ToolExecutionEvent(
                    tool_name=spec.full_name,
                    server_id=spec.server_id,
                    mcp_name=spec.mcp_name,
                    risk_level="blocked",
                    status="blocked",
                    error=err,
                ).model_dump()
                metrics.record_tool_event(ev)
                tool_events.append(ev)
                llm_results.append({"id": tc.id, "name": spec.full_name, "content": f"[TOOL_ERROR] {err}"})
                continue
            is_allowlisted_media_open = True

        if spec.risk_level == "read_only" or (allow_auto_open_media and is_allowlisted_media_open):
            res = await registry.call_tool(spec.full_name, tc.arguments, timeout_sec=MCP_TOOL_TIMEOUT_SEC)
            ev = ToolExecutionEvent(
                tool_name=spec.full_name,
                server_id=spec.server_id,
                mcp_name=spec.mcp_name,
                risk_level=spec.risk_level,
                status=res["status"],
                latency_ms=res["latency_ms"],
                preview=res["raw_preview"],
                error=res["error"],
            ).model_dump()
            metrics.record_tool_event(ev)
            tool_events.append(ev)
            llm_results.append({"id": tc.id, "name": spec.full_name, "content": res["output"]})
            continue

        # Mutating tool: fail-closed HITL pause — never execute automatically
        # shortcut: mutating tool pauses turn cleanly and records outcome on approval; resume mid-loop generation only if multi-step post-approval chaining is needed.
        def _create_approval() -> Dict[str, Any]:
            with store.connection_scope():
                return store.create_tool_approval(
                    session_id=session_id,
                    server_id=spec.server_id,
                    tool_name=spec.full_name,
                    mcp_name=spec.mcp_name,
                    arguments=tc.arguments,
                    risk_level=spec.risk_level,
                )

        approval = await asyncio.to_thread(_create_approval)
        ev = ToolExecutionEvent(
            tool_name=spec.full_name,
            server_id=spec.server_id,
            mcp_name=spec.mcp_name,
            risk_level=spec.risk_level,
            status="approval_required",
            approval_id=approval["id"],
        ).model_dump()
        metrics.record_tool_event(ev)
        tool_events.append(ev)
        pending_approvals.append(approval)
        llm_results.append(
            {
                "id": tc.id,
                "name": spec.full_name,
                "content": f"[APPROVAL_REQUIRED id={approval['id']}] Operator confirmation required.",
            }
        )

    return llm_results, tool_events, pending_approvals


def append_openai_tool_exchange(
    messages: List[Dict[str, Any]],
    assistant_text: str,
    raw_tool_calls: List[Dict[str, Any]],
    llm_results: List[Dict[str, Any]],
) -> None:
    messages.append(
        {
            "role": "assistant",
            "content": assistant_text or None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for tc in raw_tool_calls
            ],
        }
    )
    for res in llm_results:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": res["id"],
                "content": res["content"],
            }
        )


def append_gemini_tool_exchange(
    contents: List[Dict[str, Any]],
    assistant_text: str,
    raw_tool_calls: List[Dict[str, Any]],
    llm_results: List[Dict[str, Any]],
) -> None:
    model_parts: List[Dict[str, Any]] = []
    if assistant_text:
        model_parts.append({"text": assistant_text})
    for tc in raw_tool_calls:
        fc_part: Dict[str, Any] = {"functionCall": {"name": tc["name"], "args": tc.get("arguments") or {}}}
        if tc.get("thought_signature"):
            fc_part["thoughtSignature"] = tc["thought_signature"]
        model_parts.append(fc_part)
    contents.append({"role": "model", "parts": model_parts})
    contents.append(
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "name": res["name"],
                        "response": {"result": res["content"]},
                    }
                }
                for res in llm_results
            ],
        }
    )


def _extract_openai_tool_calls(choice_msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(choice_msg.get("tool_calls") or []):
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        call_id = str(item.get("id") or f"call_{idx}")
        if isinstance(raw_args, dict):
            out.append({"id": call_id, "name": name, "arguments": raw_args, "parse_error": None})
        elif isinstance(raw_args, str):
            stripped = raw_args.strip()
            try:
                obj = json.loads(stripped) if stripped else {}
                if isinstance(obj, dict):
                    out.append({"id": call_id, "name": name, "arguments": obj, "parse_error": None})
                else:
                    out.append({"id": call_id, "name": name, "arguments": {}, "parse_error": "Tool arguments JSON must be an object."})
            except json.JSONDecodeError as exc:
                out.append({"id": call_id, "name": name, "arguments": {}, "parse_error": f"Malformed JSON arguments: {exc.msg}"})
        else:
            out.append({"id": call_id, "name": name, "arguments": {}, "parse_error": None})
    return out


_LEAKED_CALL_PREFIX_RE = re.compile(r"(?i)<call:(?:default_api:)?([A-Za-z0-9_.-]+)\s*\{")
_LEAKED_KEY_RE = re.compile(r'(?:^|,)\s*("?[A-Za-z_][A-Za-z0-9_]*"?)\s*:')


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Finds the matching '}' for a '{' at open_idx, ignoring braces inside quotes or Gemma <|\"|> delimiters."""
    depth = 0
    in_dq = False
    in_gemma_q = False
    escaped = False
    i = open_idx
    n = len(text)
    while i < n:
        if not in_dq and text.startswith('<|"|>', i):
            in_gemma_q = not in_gemma_q
            i += 5
            continue
        ch = text[i]
        if in_dq:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
        elif not in_gemma_q:
            if ch == '"':
                in_dq = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def strip_leaked_text_tool_calls(text: str) -> str:
    """Removes leaked Gemini/Gemma `<call:...>` blocks from assistant text."""
    if not text or "<call:" not in text.lower():
        return text or ""
    out: List[str] = []
    pos = 0
    low = text.lower()
    while True:
        idx = low.find("<call:", pos)
        if idx == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:idx])
        brace_idx = text.find("{", idx)
        if brace_idx == -1:
            break  # unclosed trailing <call:...
        end_brace = _find_matching_brace(text, brace_idx)
        if end_brace == -1:
            break  # truncated <call:...{...
        after = end_brace + 1
        while after < len(text) and text[after].isspace():
            after += 1
        if after < len(text) and text[after] == ">":
            after += 1
        elif low.startswith("</call>", after):
            after += 7
        pos = after
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()


def _resolve_registered_tool(raw_name: str, registry: MCPRegistry):
    spec = registry.get_tool(raw_name)
    if spec is not None:
        return spec
    if "__" not in raw_name:
        matches = [t for t in registry.list_tools() if t.mcp_name == raw_name]
        if len(matches) == 1:
            return matches[0]
    return None


def _coerce_leaked_arg_value(raw_val: str, prop_schema: Dict[str, Any]) -> Any:
    val = raw_val.strip()
    if val.startswith('<|"|>') and val.endswith('<|"|>') and len(val) >= 10:
        val = val[5:-5]
    elif len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1]
    expected_type = prop_schema.get("type") if isinstance(prop_schema, dict) else None
    if expected_type == "boolean":
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    elif expected_type == "integer":
        try:
            return int(val)
        except ValueError:
            pass
    elif expected_type == "number":
        try:
            return float(val)
        except ValueError:
            pass
    return val


def _parse_leaked_call_args(raw_args_body: str, spec: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    normalized = raw_args_body.replace('<|"|>', '"').strip()
    try:
        parsed = json.loads(normalized)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass

    inner = raw_args_body.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    if not inner:
        return {}, None

    props = (spec.input_schema or {}).get("properties") if getattr(spec, "input_schema", None) else {}
    if not isinstance(props, dict):
        props = {}
    known_keys = set(props.keys())

    candidates = list(_LEAKED_KEY_RE.finditer(inner))
    if known_keys:
        matched = [m for m in candidates if m.group(1).strip('"') in known_keys]
    else:
        matched = candidates

    if not matched:
        return {}, "Could not parse leaked tool call arguments."

    result: Dict[str, Any] = {}
    for idx, m in enumerate(matched):
        key = m.group(1).strip('"')
        val_start = m.end()
        val_end = matched[idx + 1].start() if idx + 1 < len(matched) else len(inner)
        raw_val = inner[val_start:val_end]
        result[key] = _coerce_leaked_arg_value(raw_val, props.get(key) or {})
    return result, None


def extract_leaked_text_tool_calls(text: str, registry: MCPRegistry) -> List[Dict[str, Any]]:
    """Recovers registered tool calls leaked as `<call:default_api:name{...}>` text by Flash-Lite/Gemma."""
    if not text or "<call:" not in text.lower() or not registry.has_tools():
        return []
    out: List[Dict[str, Any]] = []
    pos = 0
    while True:
        m = _LEAKED_CALL_PREFIX_RE.search(text, pos)
        if not m:
            break
        brace_start = m.end() - 1
        brace_end = _find_matching_brace(text, brace_start)
        if brace_end == -1:
            break
        pos = brace_end + 1
        spec = _resolve_registered_tool(m.group(1), registry)
        if spec is None:
            continue
        raw_args = text[brace_start : brace_end + 1]
        args, parse_err = _parse_leaked_call_args(raw_args, spec)
        out.append(
            {
                "id": f"call_leaked_{len(out)}",
                "name": spec.full_name,
                "arguments": args,
                "parse_error": parse_err,
            }
        )
    return out


def _extract_gemini_function_calls(parts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict) or part.get("thought"):
            continue
        fc = part.get("functionCall")
        if isinstance(fc, dict) and fc.get("name"):
            raw_args = fc.get("args")
            entry: Dict[str, Any] = {
                "id": f"call_{len(out)}",
                "name": str(fc["name"]),
                "arguments": raw_args if isinstance(raw_args, dict) else {},
                "parse_error": None if (raw_args is None or isinstance(raw_args, dict)) else "Tool arguments must be an object.",
            }
            thought_sig = part.get("thoughtSignature")
            if isinstance(thought_sig, str) and thought_sig:
                entry["thought_signature"] = thought_sig
            out.append(entry)
    return out


async def run_non_streaming_tool_loop(
    *,
    client: httpx.AsyncClient,
    provider: str,
    api_key: str,
    system_prompt: str,
    messages_or_contents: List[Dict[str, Any]],
    candidates: List[str],
    allow_fallback: bool,
    session_id: Optional[str],
    lang: str,
    model_discovery_ms: float = 0.0,
    max_steps: int = MCP_MAX_TOOL_STEPS,
    allow_auto_open_media: bool = False,
    canonical_voice: bool = False,
    registry: MCPRegistry = mcp_registry,
    store: Any = memory_store,
    metrics: MetricsRegistry = metrics_registry,
) -> Tuple[str, str, str, int, float, float, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Runs bounded tool-calling loop for /api/chat across Groq, OpenRouter, and Gemini."""
    is_groq = provider == "groq"
    is_openrouter = provider == "openrouter"
    openai_tools = registry.to_openai_tools()
    gemini_decls = registry.to_gemini_declarations()

    fallback_attempts = 0
    tool_events: List[Dict[str, Any]] = []
    pending_approvals: List[Dict[str, Any]] = []
    used_model = ""
    selected_gemini_model = ""
    locked_candidate: Optional[str] = None
    t_llm0 = time.perf_counter()

    for step in range(max_steps + 1):
        include_tools = step < max_steps
        step_candidates = [locked_candidate] if locked_candidate else candidates
        last_err: Optional[GeminiError] = None
        step_text = ""
        step_tool_calls: List[Dict[str, Any]] = []

        for candidate in step_candidates:
            try:
                if is_groq or is_openrouter:
                    url = (
                        "https://api.groq.com/openai/v1/chat/completions"
                        if is_groq
                        else "https://openrouter.ai/api/v1/chat/completions"
                    )
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    }
                    if is_openrouter:
                        headers["HTTP-Referer"] = "http://localhost:5173"
                        headers["X-Title"] = "OpenAmadeus"
                    body: Dict[str, Any] = {
                        "model": candidate,
                        "messages": messages_or_contents,
                        "temperature": 0.85,
                        "max_tokens": 2048,
                        "presence_penalty": 0.4,
                        "frequency_penalty": 0.4,
                    }
                    if is_openrouter:
                        body["include_reasoning"] = False
                    if include_tools and openai_tools:
                        body["tools"] = openai_tools
                        body["tool_choice"] = "auto"

                    try:
                        res = await client.post(url, headers=headers, json=body)
                    except httpx.HTTPError as http_err:
                        last_err = GeminiError(0, f"Erro de conexão ({candidate}): {type(http_err).__name__}: {http_err}")
                        if allow_fallback:
                            fallback_attempts += 1
                            continue
                        raise last_err
                    if res.status_code != 200:
                        err_body = res.text
                        if not allow_fallback:
                            raise GeminiError(res.status_code, f"[MODO FIXO • {candidate}] {err_body}")
                        is_retryable = (
                            res.status_code in (400, 404, 429, 502, 503)
                            or "decommissioned" in err_body.lower()
                            or "rate_limit" in err_body.lower()
                            or "rate limit" in err_body.lower()
                        )
                        if is_retryable:
                            fallback_attempts += 1
                            last_err = GeminiError(res.status_code, err_body)
                            continue
                        raise GeminiError(res.status_code, err_body)

                    try:
                        data = res.json()
                    except ValueError as json_err:
                        last_err = GeminiError(502, f"JSON inválido ({candidate}): {json_err}")
                        if allow_fallback:
                            fallback_attempts += 1
                            continue
                        raise last_err
                    choice_msg = (data.get("choices") or [{}])[0].get("message") or {}
                    step_tool_calls = _extract_openai_tool_calls(choice_msg) if include_tools else []
                    raw_content = choice_msg.get("content")
                    raw_str = raw_content if isinstance(raw_content, str) else ""
                    if include_tools and not step_tool_calls and raw_str:
                        step_tool_calls = extract_leaked_text_tool_calls(raw_str, registry)
                    step_text = strip_thinking_tags(strip_leaked_text_tool_calls(raw_str))

                    if not step_tool_calls and (not step_text or is_scratchpad_or_reasoning(step_text)):
                        if not allow_fallback:
                            raise GeminiError(502, f"[MODO FIXO • {candidate}] Resposta vazia ou raciocínio interno.")
                        last_err = GeminiError(502, f"[{candidate}] Resposta vazia ou raciocínio interno.")
                        fallback_attempts += 1
                        continue

                    locked_candidate = candidate
                    used_model = f"{candidate} (Groq LPU)" if is_groq else f"{candidate.replace(':free', '')} (OpenRouter)"
                    last_err = None
                    break
                else:
                    payload: Dict[str, Any] = {
                        "contents": messages_or_contents,
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "generationConfig": build_gemini_generation_config(candidate),
                    }
                    if include_tools and gemini_decls:
                        payload["tools"] = [{"functionDeclarations": gemini_decls}]
                    try:
                        data = await gemini_request(
                            client, "POST", f"models/{candidate}:generateContent", api_key, payload
                        )
                    except GeminiError as exc:
                        last_err = exc
                        if allow_fallback and (
                            exc.code in (0, 404, 429, 503) or is_gemini_retryable_400(exc.code, exc.message)
                        ):
                            fallback_attempts += 1
                            continue
                        raise

                    cand = (data.get("candidates") or [{}])[0]
                    parts = (cand.get("content") or {}).get("parts") or []
                    step_tool_calls = _extract_gemini_function_calls(parts) if include_tools else []
                    raw_gemini_text = "".join(
                        p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")
                    ).strip()
                    if include_tools and not step_tool_calls and raw_gemini_text:
                        step_tool_calls = extract_leaked_text_tool_calls(raw_gemini_text, registry)
                    step_text = strip_leaked_text_tool_calls(raw_gemini_text)
                    if not step_tool_calls and not step_text:
                        if not allow_fallback:
                            raise GeminiError(502, f"[MODO FIXO GEMINI • {candidate}] Resposta vazia.")
                        last_err = GeminiError(502, f"[GEMINI • {candidate}] Resposta vazia.")
                        fallback_attempts += 1
                        continue

                    locked_candidate = candidate
                    selected_gemini_model = candidate
                    used_model = candidate
                    last_err = None
                    break
            except GeminiError as exc:
                last_err = exc
                is_retryable_err = exc.code in (0, 404, 429, 502, 503) or (
                    exc.code == 400 if (is_groq or is_openrouter) else is_gemini_retryable_400(exc.code, exc.message)
                )
                if allow_fallback and is_retryable_err:
                    fallback_attempts += 1
                    continue
                raise

        if last_err and not step_text and not step_tool_calls:
            raise last_err

        if not step_tool_calls:
            llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
            return (
                step_text,
                used_model,
                selected_gemini_model,
                fallback_attempts,
                model_discovery_ms,
                llm_total_ms,
                tool_events,
                pending_approvals,
            )

        llm_results, batch_events, batch_approvals = await execute_tool_batch(
            step_tool_calls,
            session_id,
            registry=registry,
            store=store,
            metrics=metrics,
            allow_auto_open_media=allow_auto_open_media,
        )
        tool_events.extend(batch_events)
        if batch_approvals:
            pending_approvals.extend(batch_approvals)
            confirm_reply = build_approval_prompt_reply(
                batch_approvals, lang=lang, with_tag=True, canonical_voice=canonical_voice
            )
            llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
            return (
                confirm_reply,
                used_model,
                selected_gemini_model,
                fallback_attempts,
                model_discovery_ms,
                llm_total_ms,
                tool_events,
                pending_approvals,
            )

        if is_groq or is_openrouter:
            append_openai_tool_exchange(messages_or_contents, step_text, step_tool_calls, llm_results)
        else:
            append_gemini_tool_exchange(messages_or_contents, step_text, step_tool_calls, llm_results)

        if step + 1 == max_steps:
            metrics.record_tool_loop_limit()

    llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
    return (
        step_text or "Concluí a verificação das ferramentas.",
        used_model,
        selected_gemini_model,
        fallback_attempts,
        model_discovery_ms,
        llm_total_ms,
        tool_events,
        pending_approvals,
    )
