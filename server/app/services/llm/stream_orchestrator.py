"""SSE sentence-level streaming and tool-loop orchestration mixin for LLMOrchestrator."""

import asyncio
from datetime import datetime
import json
import logging
import time
from typing import Any, Dict, List, Optional
import httpx

from app.core.config import LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC, MCP_MAX_TOOL_STEPS
from app.db.memory_store import memory_store
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.emotion_service import (
    infer_pose_and_camera,
    infer_sentence_shift,
    parse_tags,
)
from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    clear_provider_cooldown,
    is_gemini_retryable_400,
    mark_provider_cooldown,
)
from app.services.llm.providers import (
    build_gemini_contents as _build_gemini_contents,
    build_openai_messages as _build_openai_messages,
    detect_provider,
    discover_candidates,
    is_provider_failover_error as _is_provider_failover_error,
    is_vision_capable_model,
    order_candidates,
    resolve_api_keys as _resolve_api_keys,
)
from app.services.vision.local_vlm import stream_local_vlm
from app.services.llm.sentence_stream import SentenceStream
from app.services.llm.streaming import gemini_delta, gemini_stream_url, openai_delta, stream_candidates
from app.services.mcp.mcp_client import mcp_registry
from app.services.mcp.tool_runner import (
    append_gemini_tool_exchange,
    append_openai_tool_exchange,
    build_approval_prompt_reply,
    execute_tool_batch,
    extract_leaked_text_tool_calls,
    strip_leaked_text_tool_calls,
)
from app.services.metrics import metrics_registry

logger = logging.getLogger(__name__)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


class StreamOrchestratorMixin:
    """Streaming chat (meta -> sentence* -> done/error) and SSE framing mixin."""

    @staticmethod
    def _order_candidates(candidates: List[str], cached: Optional[str], preferred: str) -> List[str]:
        return order_candidates(candidates, cached, preferred)

    def _directive_meta(self, directive: str, user_ctx: Optional[str]) -> Dict[str, Any]:
        _, emotion, _ = parse_tags(directive, user_message=user_ctx)
        pose, camera = infer_pose_and_camera(directive, emotion, user_message=user_ctx)
        return {"event": "meta", "emotion": emotion, "pose": pose, "camera": camera}

    async def stream_chat(self, req: ChatRequest):
        """
        Async generator of events: meta -> sentence* -> done (or error after speech started).
        Offline / autonomous system events reuse handle_chat and emit a single sentence.
        """
        allow_fallback = req.allowModelFallback if req.allowModelFallback is not None else True
        base_api_keys = _resolve_api_keys(req)
        vroute = self._resolve_vision_route(req, base_api_keys, allow_fallback)
        api_keys = vroute["effective_keys"]
        api_key = api_keys[0] if api_keys else ""
        is_local_vision = vroute["is_local_vision"]
        system_event = (req.systemEvent or "").strip()
        user_ctx = None if system_event else req.message

        if (
            (not api_key and not is_local_vision)
            or system_event in ("call_greeting", "idle_stage_1", "idle_stage_2", "vision_proactive")
            or bool(getattr(req, "silentNoComment", False))
        ):
            res = await self.handle_chat(req)
            if not res.error and not res.noComment:
                yield {"event": "meta", "emotion": res.emotion, "pose": res.pose, "camera": res.camera}
                sent_ev: Dict[str, Any] = {"event": "sentence", "text": res.response, "index": 0}
                if res.ttsResponse:
                    sent_ev["ttsText"] = res.ttsResponse
                yield sent_ev
            yield {"event": "done", "response": res.model_dump()}
            return

        t_start = time.perf_counter()
        t_rag0 = time.perf_counter()
        ctx, system_prompt = await asyncio.to_thread(
            self._prepare_turn_context,
            req,
            True,
            char_budget=vroute["char_budget"],
            redact_secrets=vroute["redact_secrets"],
        )
        (
            _persona, session_id, history_turns, _context_summary, _sys, is_system_event,
            _search_query, _semantic_matches, recalled_ids, _gap_seconds, _last_session_topic,
            effective_user_prompt, visual_parts,
        ) = ctx
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0
        req_lang = (req.lang or "pt").strip().lower()[:2]

        provider = "local_vlm" if is_local_vision else detect_provider(api_key)
        cold_start = (
            False
            if is_local_vision
            else metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
        )
        active_keys = api_keys if allow_fallback else api_keys[:1]
        preferred = (req.selectedModel or "").strip() if req.selectedModel and req.selectedModel != "offline" else ""
        images = vroute["images"]
        require_vision = vroute["require_vision"]
        secrets_redacted = int(visual_parts["secrets_redacted"])

        splitter = SentenceStream()
        raw, used_model, gemini_model = "", "", ""
        spoken: List[str] = []
        first_emotion = "neutral"
        cur_meta: Dict[str, str] = {"emotion": "neutral", "pose": "default", "camera": "closeup"}
        shifted_this_sentence = False
        pending_ja_queue: List[str] = []
        meta_sent = False
        completed = False
        recorded_metric = False
        model_discovery_ms = 0.0
        fallback_attempts = 0
        fallback_hops: List[str] = []
        llm_ttft_ms: Optional[float] = None
        llm_first_sentence_ms: Optional[float] = None
        llm_total_ms: Optional[float] = None
        ja_tags_count = 0

        def _reset_stream_state() -> None:
            nonlocal splitter, raw, used_model, gemini_model, first_emotion, cur_meta
            nonlocal shifted_this_sentence, meta_sent, llm_ttft_ms, llm_first_sentence_ms, ja_tags_count
            splitter = SentenceStream()
            raw, used_model, gemini_model = "", "", ""
            first_emotion = "neutral"
            cur_meta = {"emotion": "neutral", "pose": "default", "camera": "closeup"}
            shifted_this_sentence = False
            pending_ja_queue.clear()
            meta_sent = False
            llm_ttft_ms = None
            llm_first_sentence_ms = None
            ja_tags_count = 0

        def handle(events):
            """Turns splitter events into outgoing events, guaranteeing one meta before the 1st sentence and per-sentence visual shifts."""
            nonlocal meta_sent, first_emotion, cur_meta, shifted_this_sentence, llm_first_sentence_ms, ja_tags_count
            out = []
            for kind, val in events:
                if kind == "directive":
                    meta = self._directive_meta(val, user_ctx)
                    cur_meta = {"emotion": meta["emotion"], "pose": meta["pose"], "camera": meta["camera"]}
                    if not meta_sent:
                        first_emotion = meta["emotion"]
                        meta_sent = True
                        out.append(meta)
                    else:
                        shifted_this_sentence = True
                elif kind == "ja":
                    if val.strip():
                        logger.debug('[%s] [StreamChat] tag=ja | "%s"', _ts(), val.strip())
                        pending_ja_queue.append(val.strip())
                elif kind == "sentence":
                    if not meta_sent:
                        pose, camera = infer_pose_and_camera("", "neutral", user_message=user_ctx)
                        cur_meta = {"emotion": "neutral", "pose": pose, "camera": camera}
                        out.append({"event": "meta", **cur_meta})
                        meta_sent = True
                    elif spoken and not shifted_this_sentence:
                        cur_meta = infer_sentence_shift(val, len(spoken), cur_meta["emotion"], cur_meta["pose"], cur_meta["camera"])
                    shifted_this_sentence = False
                    spoken.append(val)
                    if llm_first_sentence_ms is None:
                        llm_first_sentence_ms = (time.perf_counter() - t_start) * 1000.0
                    sent_payload: Dict[str, Any] = {"event": "sentence", "text": val, "index": len(spoken) - 1, **cur_meta}
                    if pending_ja_queue:
                        sent_payload["ttsText"] = " ".join(pending_ja_queue)
                        pending_ja_queue.clear()
                        ja_tags_count += 1
                    logger.debug(
                        '[%s] [StreamChat] sentence[%s] has_ja=%s | text="%s"',
                        _ts(),
                        sent_payload["index"],
                        "ttsText" in sent_payload,
                        val,
                    )
                    out.append(sent_payload)
            return out

        def _flush_pending_ja() -> List[Dict[str, Any]]:
            nonlocal ja_tags_count
            if not pending_ja_queue or not spoken:
                pending_ja_queue.clear()
                return []
            tts_tail = " ".join(pending_ja_queue)
            pending_ja_queue.clear()
            ja_tags_count += 1
            return [{"event": "sentence", "text": "", "ttsText": tts_tail, "index": len(spoken), **cur_meta}]

        def _record_stream(status: str) -> Dict[str, Any]:
            nonlocal recorded_metric
            recorded_metric = True
            return metrics_registry.record_chat({
                "status": status,
                "provider": provider,
                "model": used_model,
                "stream": True,
                "cold_start": cold_start,
                "rag_ms": rag_ms,
                "model_discovery_ms": model_discovery_ms,
                "llm_fallback_attempts": fallback_attempts,
                "fallback_hops": list(fallback_hops),
                "llm_ttft_ms": llm_ttft_ms,
                "llm_first_sentence_ms": llm_first_sentence_ms,
                "llm_total_ms": llm_total_ms,
                "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "sentences_count": len(spoken),
                "recalled_count": len(recalled_ids),
                "canonical_ja_tags": ja_tags_count,
                "lang": req_lang,
            })

        try:
            tools_active = mcp_registry.has_tools() and not is_system_event and not is_local_vision
            tool_events: List[Dict[str, Any]] = []
            pending_approvals: List[Dict[str, Any]] = []
            max_loop_steps = MCP_MAX_TOOL_STEPS if tools_active else 0
            is_groq = False
            is_openrouter = False
            final_locked_raw_model: Optional[str] = None

            if is_local_vision:
                vcfg = vroute["vcfg"]
                async with self._llm_client(60.0) as client:
                    t_llm0 = time.perf_counter()
                    source = stream_local_vlm(
                        client,
                        getattr(vcfg, "localBaseUrl", None),
                        getattr(vcfg, "localModel", None) or "",
                        system_prompt or "",
                        history_turns,
                        effective_user_prompt,
                        images=images,
                    )
                    async for kind, val in source:
                        if kind == "model":
                            final_locked_raw_model = val
                            used_model = f"{val} (Local VLM)"
                            continue
                        if kind != "delta":
                            continue
                        if llm_ttft_ms is None:
                            llm_ttft_ms = (time.perf_counter() - t_llm0) * 1000.0
                        raw += val
                        for out in handle(splitter.feed(val)):
                            yield out
                    for out in handle(splitter.flush()):
                        yield out
                    for out in _flush_pending_ja():
                        yield out
                    llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
                    if not spoken:
                        raise GeminiError(502, "[LOCAL VLM] Resposta vazia ou raciocínio interno sem diálogo.")
            else:
                async with self._llm_client(45.0 if require_vision else 35.0) as client:
                    for prov_idx, current_key in enumerate(active_keys):
                        _reset_stream_state()
                        api_key = current_key
                        provider = detect_provider(api_key)
                        is_groq = provider == "groq"
                        is_openrouter = provider == "openrouter"
                        if prov_idx > 0:
                            cold_start = metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
                        effective_preferred = (
                            ""
                            if (prov_idx > 0 or vroute["is_dedicated_cloud"])
                            else preferred
                        )
                        if require_vision and effective_preferred and not is_vision_capable_model(provider, effective_preferred):
                            effective_preferred = ""
                        effective_allow_fb = allow_fallback or (require_vision and not effective_preferred)

                        openai_tools = mcp_registry.to_openai_tools() if tools_active and (is_groq or is_openrouter) else []
                        gemini_decls = mcp_registry.to_gemini_declarations() if tools_active and not (is_groq or is_openrouter) else []
                        locked_raw_model: Optional[str] = None

                        try:
                            candidates, disc_ms = await discover_candidates(
                                client,
                                provider,
                                api_key,
                                self.model_cache,
                                effective_allow_fb,
                                effective_preferred,
                                require_vision=require_vision,
                                strict_vision=require_vision,
                            )
                            if disc_ms > 0:
                                model_discovery_ms = disc_ms

                            if require_vision and not candidates:
                                no_vis_err = GeminiError(
                                    400,
                                    f"[VISÃO] Nenhum modelo com suporte a imagem disponível em '{provider}'.",
                                )
                                if allow_fallback and prov_idx + 1 < len(active_keys):
                                    fallback_attempts += 1
                                    continue
                                raise no_vis_err

                            if is_groq or is_openrouter:
                                messages = _build_openai_messages(system_prompt or "", history_turns, effective_user_prompt, images=images)
                                body: Dict[str, Any] = {
                                    "messages": messages, "temperature": 0.85, "max_tokens": 2048,
                                    "presence_penalty": 0.4, "frequency_penalty": 0.4, "stream": True,
                                }
                                if is_groq:
                                    label, url = "GROQ", "https://api.groq.com/openai/v1/chat/completions"
                                    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                                    retry = (400, 404, 429, 502, 503)
                                else:
                                    label, url = "OPENROUTER", "https://openrouter.ai/api/v1/chat/completions"
                                    headers = {
                                        "Authorization": f"Bearer {api_key}",
                                        "Content-Type": "application/json",
                                        "HTTP-Referer": "http://localhost:5173",
                                        "X-Title": "OpenAmadeus",
                                    }
                                    retry = (404, 429, 502, 503)
                                    body["include_reasoning"] = False
                            else:
                                contents = _build_gemini_contents(history_turns, effective_user_prompt, images=images)
                                payload: Dict[str, Any] = {
                                    "contents": contents,
                                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                                }

                            t_llm0 = time.perf_counter()
                            empty_retry_done = False
                            enable_reasoning = bool(getattr(req, "enableReasoning", False))
                            is_last_provider = (prov_idx + 1 >= len(active_keys))
                            if not effective_allow_fb or enable_reasoning:
                                first_tok_timeout: Optional[float] = None
                                last_cand_timeout: Optional[float] = None
                            elif require_vision:
                                first_tok_timeout = 14.0
                                last_cand_timeout = 30.0 if is_last_provider else 14.0
                            else:
                                first_tok_timeout = LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC
                                last_cand_timeout = 22.0 if is_last_provider else LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC
                            for step in range(max_loop_steps + 2):
                                include_tools = step < max_loop_steps
                                step_candidates = [locked_raw_model] if locked_raw_model else candidates
                                if is_groq or is_openrouter:
                                    from app.services.llm.providers import apply_groq_latency_params

                                    def make_openai_body(m: str, inc: bool = include_tools) -> Dict[str, Any]:
                                        req_body = {**body, "model": m}
                                        if is_groq:
                                            apply_groq_latency_params(req_body, m, enable_reasoning=enable_reasoning)
                                        else:
                                            req_body["include_reasoning"] = enable_reasoning
                                        if inc and openai_tools:
                                            req_body["tools"] = openai_tools
                                            req_body["tool_choice"] = "auto"
                                        return req_body

                                    source = stream_candidates(
                                        client, lambda m: url, headers, make_openai_body,
                                        step_candidates, effective_allow_fb, retry, openai_delta, label,
                                        collect_tool_calls=include_tools,
                                        first_token_timeout_sec=first_tok_timeout,
                                        last_candidate_timeout_sec=last_cand_timeout,
                                    )
                                else:
                                    def make_gemini_body(m: str, inc: bool = include_tools) -> Dict[str, Any]:
                                        req_body: Dict[str, Any] = {
                                            **payload,
                                            "generationConfig": build_gemini_generation_config(
                                                m, enable_reasoning=enable_reasoning
                                            ),
                                        }
                                        if inc and gemini_decls:
                                            req_body["tools"] = [{"functionDeclarations": gemini_decls}]
                                        return req_body

                                    source = stream_candidates(
                                        client, gemini_stream_url,
                                        {"Content-Type": "application/json", "x-goog-api-key": api_key},
                                        make_gemini_body, step_candidates, effective_allow_fb, (503, 429, 404), gemini_delta, "GEMINI",
                                        collect_tool_calls=include_tools,
                                        retry_check=is_gemini_retryable_400,
                                        first_token_timeout_sec=first_tok_timeout,
                                        last_candidate_timeout_sec=last_cand_timeout,
                                    )

                                step_raw = ""
                                step_tool_calls: Optional[List[Dict[str, Any]]] = None
                                async for kind, val in source:
                                    if kind == "fallback":
                                        fallback_attempts += 1
                                        if len(fallback_hops) < 8:
                                            fallback_hops.append(str(val))
                                        continue
                                    if kind == "model":
                                        clear_provider_cooldown(provider)
                                        locked_raw_model = val
                                        final_locked_raw_model = val
                                        used_model = f"{val} (Groq LPU)" if is_groq else (
                                            f"{val.replace(':free', '')} (OpenRouter)" if is_openrouter else val)
                                        if not require_vision:
                                            if is_groq or is_openrouter:
                                                self.model_cache[api_key[-8:]] = val
                                            else:
                                                gemini_model = val
                                                self.model_cache[api_key[-8:]] = val
                                        continue
                                    if kind == "tool_calls":
                                        step_tool_calls = val
                                        continue
                                    if llm_ttft_ms is None:
                                        llm_ttft_ms = (time.perf_counter() - t_llm0) * 1000.0
                                    raw += val
                                    step_raw += val
                                    for out in handle(splitter.feed(val)):
                                        yield out

                                for out in handle(splitter.flush()):
                                    yield out
                                for out in _flush_pending_ja():
                                    yield out

                                if include_tools and not step_tool_calls and step_raw:
                                    step_tool_calls = extract_leaked_text_tool_calls(step_raw, mcp_registry)

                                if not step_tool_calls:
                                    # Guard against sporadic empty or thinking-only streams (e.g. Gemini Flash / Qwen3)
                                    if not spoken and not empty_retry_done and not pending_approvals:
                                        empty_retry_done = True
                                        raw = ""
                                        splitter = SentenceStream()
                                        pending_ja_queue.clear()
                                        if effective_allow_fb and locked_raw_model and len(candidates) > 1:
                                            from app.services.llm.gemini import mark_model_cooldown
                                            mark_model_cooldown(locked_raw_model)
                                            candidates = [c for c in candidates if c != locked_raw_model]
                                            locked_raw_model = None
                                            fallback_attempts += 1
                                        logger.warning(
                                            "[OpenAmadeus Core] Empty/thinking-only stream on '%s'; retrying once...",
                                            used_model or provider,
                                        )
                                        continue
                                    break

                                clean_step_raw = strip_leaked_text_tool_calls(step_raw)
                                llm_results, batch_events, batch_approvals = await execute_tool_batch(
                                    step_tool_calls,
                                    session_id,
                                    registry=mcp_registry,
                                    store=memory_store,
                                    metrics=metrics_registry,
                                    allow_auto_open_media=bool(getattr(req, "allowAutoOpenMedia", False)),
                                )
                                tool_events.extend(batch_events)
                                for ev in batch_events:
                                    yield {"event": "tool_status", **ev}

                                if batch_approvals:
                                    pending_approvals.extend(batch_approvals)
                                    for appr in batch_approvals:
                                        yield {"event": "tool_approval_required", "approval": appr}
                                    confirm_reply = build_approval_prompt_reply(
                                        batch_approvals,
                                        lang=req_lang,
                                        with_tag=(not meta_sent),
                                        canonical_voice=bool(getattr(req, "canonicalVoice", False)),
                                    )
                                    raw = strip_leaked_text_tool_calls(raw)
                                    if raw and not raw.endswith((" ", "\n")):
                                        raw += " "
                                    raw += confirm_reply
                                    for out in handle(splitter.feed(confirm_reply)):
                                        yield out
                                    for out in handle(splitter.flush()):
                                        yield out
                                    pending_ja_queue.clear()
                                    break

                                if is_groq or is_openrouter:
                                    append_openai_tool_exchange(messages, clean_step_raw, step_tool_calls, llm_results)
                                else:
                                    append_gemini_tool_exchange(contents, clean_step_raw, step_tool_calls, llm_results)

                                if step + 1 == max_loop_steps:
                                    metrics_registry.record_tool_loop_limit()

                            llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
                            if not spoken:
                                raise GeminiError(502, "Resposta vazia ou raciocínio interno sem diálogo.")
                            break
                        except httpx.HTTPError as http_err:
                            prov_err = GeminiError(0, f"Erro de conexão ({provider}): {type(http_err).__name__}: {http_err}")
                            if (
                                allow_fallback
                                and prov_idx + 1 < len(active_keys)
                                and not spoken
                                and not tool_events
                                and not pending_approvals
                            ):
                                mark_provider_cooldown(provider)
                                fallback_attempts += 1
                                if len(fallback_hops) < 8:
                                    fallback_hops.append(f"{provider}:http")
                                logger.warning(
                                    "[OpenAmadeus Core] Provider '%s' HTTP error (%s); failing over...",
                                    provider,
                                    type(http_err).__name__,
                                )
                                continue
                            raise prov_err
                        except GeminiError as prov_err:
                            if (
                                allow_fallback
                                and prov_idx + 1 < len(active_keys)
                                and not spoken
                                and not tool_events
                                and not pending_approvals
                                and _is_provider_failover_error(prov_err)
                            ):
                                mark_provider_cooldown(provider)
                                fallback_attempts += 1
                                if len(fallback_hops) < 8:
                                    fallback_hops.append(f"{provider}:{prov_err.code or 'net'}")
                                logger.warning(
                                    "[OpenAmadeus Core] Provider '%s' exhausted (%s); failing over to next .env provider...",
                                    provider,
                                    prov_err.code,
                                )
                                continue
                            raise

            logger.debug('[%s] [StreamChat] done model="%s" sentences=%d', _ts(), used_model, len(spoken))
            response = await self._finalize_chat(
                req, raw, is_system_event, session_id, recalled_ids, used_model,
                suppress_learned=bool(pending_approvals),
            )
            if allow_fallback and not require_vision and preferred and final_locked_raw_model and final_locked_raw_model != preferred:
                response.fallbackModel = final_locked_raw_model
            response.visionModelUsed = used_model if require_vision else None
            response.secretsRedactedCount = secrets_redacted
            response.toolEvents = tool_events
            response.pendingApprovals = pending_approvals
            response.metrics = _record_stream("ok")
            if bool(images) or visual_parts["file_attachments"] > 0 or secrets_redacted > 0:
                metrics_registry.record_vision({
                    "route": vroute["mode"],
                    "model": used_model,
                    "images": len(images),
                    "screen_frames": visual_parts["screen_frames"],
                    "camera_frames": visual_parts["camera_frames"],
                    "file_attachments": visual_parts["file_attachments"],
                    "proactive": False,
                    "no_comment": False,
                    "secrets_redacted": secrets_redacted,
                    "latency_ms": (time.perf_counter() - t_start) * 1000.0,
                })
            completed = True
            yield {"event": "done", "response": response.model_dump()}

        except GeminiError as e:
            completed = not spoken
            err_msg = f"[ERRO {e.code or 'REDE'}] {e.message}"
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(
                    response=err_msg,
                    emotion="serious",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    error=err_msg,
                    metrics=recorded,
                )
                yield {"event": "done", "response": err.model_dump()}
        except Exception as e:  # noqa: BLE001
            completed = not spoken
            err_msg = f"[ERRO] {e}"
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(
                    response=err_msg,
                    emotion="serious",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    error=err_msg,
                    metrics=recorded,
                )
                yield {"event": "done", "response": err.model_dump()}
        finally:
            if not recorded_metric:
                _record_stream("aborted")
            if not completed and spoken:
                try:
                    await asyncio.shield(
                        asyncio.to_thread(
                            memory_store.save_message,
                            session_id,
                            "amadeus",
                            " ".join(spoken),
                            first_emotion,
                            recalled_ids,
                        )
                    )
                except asyncio.CancelledError:
                    pass

    async def stream_chat_sse(self, req: ChatRequest):
        """SSE framing for stream_chat: `event: <name>` + `data: <json>`."""
        async for ev in self.stream_chat(req):
            name = ev["event"]
            yield f"event: {name}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
