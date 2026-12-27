"""SSE sentence-level streaming and tool-loop orchestration mixin for LLMOrchestrator."""

import asyncio
from datetime import datetime
import json
import logging
import time
from typing import Any, Dict, List, Optional
import uuid
import httpx

from app.core.config import (
    LLM_LOCAL_LAST_CANDIDATE_TIMEOUT_SEC,
    LLM_LOCAL_TTFT_TIMEOUT_SEC,
    LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC,
    MCP_MAX_TOOL_STEPS,
)
from app.db.hybrid_search import PrefetchedRagBundle
from app.db.memory_store import memory_store
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.persona_service import resolve_persona_id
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
from app.services.llm.registry import connection_health, runtime_connections
from app.services.llm.targets import (
    ProviderTarget,
    has_cross_provider_backups as _has_cross_provider_backups,
    resolve_provider_targets as _resolve_provider_targets,
)
from app.services.vram_profile import vram_coordinator
from app.services.vision.local_vlm import stream_local_vlm
from app.services.vision.inspect_tool import (
    build_turn_visual_context,
    reset_turn_visual_context,
    set_turn_visual_context,
)
from app.services.vision.world_state import world_state_buffer as session_perception_store
from app.services.llm.sentence_stream import MAX_THINKING_CHARS, SentenceStream
from app.services.llm.streaming import (
    gemini_delta,
    gemini_stream_url,
    openai_delta,
    stream_candidates,
    stream_target_candidates,
)
from app.services.mcp.mcp_client import mcp_registry
from app.services.mcp.tool_runner import (
    append_gemini_tool_exchange,
    append_openai_tool_exchange,
    build_approval_prompt_reply,
    build_running_tool_status_events,
    execute_tool_batch,
    extract_leaked_text_tool_calls,
    strip_leaked_text_tool_calls,
)
from app.services.metrics import metrics_registry

logger = logging.getLogger(__name__)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _build_emotion_events(
    cur_meta: Dict[str, Any],
    pending_shifts: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build sentence-relative emotion clock events.

    Contract: `audioClockMs` and every `emotionEvents[i].offsetMs` are always offsets in
    milliseconds relative to the acoustic start of that sentence on the client `AudioContext`
    (never an absolute turn timestamp or wall-clock time).
    """
    raw_items: List[Dict[str, Any]] = []
    if pending_shifts:
        for shift in pending_shifts:
            if isinstance(shift, dict):
                raw_items.append(shift)
    if not raw_items:
        raw_items.append(cur_meta)

    events: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        raw_offset = item.get("offsetMs")
        if isinstance(raw_offset, (int, float)) and raw_offset >= 0:
            offset_ms = int(raw_offset)
        else:
            offset_ms = 0 if idx == 0 else idx * 350
        events.append({
            "emotion": str(item.get("emotion") or cur_meta.get("emotion") or "neutral"),
            "pose": str(item.get("pose") or cur_meta.get("pose") or "default"),
            "camera": str(item.get("camera") or cur_meta.get("camera") or "closeup"),
            "offsetMs": offset_ms,
        })
    return events


class StreamOrchestratorMixin:
    """Streaming chat (meta -> sentence* -> done/error) and SSE framing mixin."""

    @staticmethod
    def _order_candidates(candidates: List[str], cached: Optional[str], preferred: str) -> List[str]:
        return order_candidates(candidates, cached, preferred)

    def _directive_meta(self, directive: str, user_ctx: Optional[str]) -> Dict[str, Any]:
        _, emotion, _ = parse_tags(directive, user_message=user_ctx)
        pose, camera = infer_pose_and_camera(directive, emotion, user_message=user_ctx)
        return {"event": "meta", "emotion": emotion, "pose": pose, "camera": camera}

    async def stream_chat(
        self,
        req: ChatRequest,
        *,
        prefetched_rag: Optional[PrefetchedRagBundle] = None,
    ):
        """
        Async generator of events: meta -> sentence* -> done (or error after speech started).
        Offline / autonomous system events reuse handle_chat and emit a single sentence.
        """
        allow_fallback = req.allowModelFallback if req.allowModelFallback is not None else True
        lcfg = getattr(req, "llmConfig", None)
        system_event = (req.systemEvent or "").strip()
        user_ctx = None if system_event else req.message
        base_targets = await _resolve_provider_targets(req, remember_runtime=True)

        # Delegate autonomous system events / silent checks / offline directly to handle_chat
        # BEFORE evaluating dHash so session_perception_store runs exactly once per request.
        vcfg = getattr(req, "visionConfig", None)
        maybe_local_vlm = bool(vcfg and getattr(vcfg, "mode", "auto") == "local" and (getattr(req, "images", None) or getattr(req, "requireVision", False)))
        if (
            (not base_targets and not maybe_local_vlm)
            or system_event in ("call_greeting", "idle_stage_1", "idle_stage_2", "vision_proactive")
            or bool(getattr(req, "silentNoComment", False))
        ):
            res = await self.handle_chat(req)
            if not res.error and not res.noComment:
                fallback_turn_id = f"turn_{uuid.uuid4().hex[:12]}"
                fallback_meta = {
                    "emotion": res.emotion or "neutral",
                    "pose": res.pose or "default",
                    "camera": res.camera or "closeup",
                }
                fallback_events = _build_emotion_events(fallback_meta)
                if res.thinking:
                    yield {"event": "thinking", "text": res.thinking}
                yield {
                    "event": "meta",
                    **fallback_meta,
                    "turnId": fallback_turn_id,
                    "sentenceIdx": -1,
                    "audioClockMs": 0,
                    "emotionEvents": fallback_events,
                }
                sent_ev: Dict[str, Any] = {
                    "event": "sentence",
                    "text": res.response,
                    "index": 0,
                    **fallback_meta,
                    "turnId": fallback_turn_id,
                    "sentenceIdx": 0,
                    "audioClockMs": 0,
                    "emotionEvents": fallback_events,
                }
                if res.ttsResponse:
                    sent_ev["ttsText"] = res.ttsResponse
                yield sent_ev
            yield {"event": "done", "response": res.model_dump()}
            return

        perception = self._evaluate_perception(req)
        vroute = self._resolve_vision_route(
            req, base_targets, allow_fallback, images_override=perception["kept_images"]
        )
        active_targets: List[ProviderTarget] = list(vroute["effective_targets"])
        is_local_vision = vroute["is_local_vision"]
        if not active_targets and not is_local_vision:
            res = await self.handle_chat(req)
            if not res.error and not res.noComment:
                fallback_turn_id = f"turn_{uuid.uuid4().hex[:12]}"
                fallback_meta = {
                    "emotion": res.emotion or "neutral",
                    "pose": res.pose or "default",
                    "camera": res.camera or "closeup",
                }
                fallback_events = _build_emotion_events(fallback_meta)
                yield {
                    "event": "meta",
                    **fallback_meta,
                    "turnId": fallback_turn_id,
                    "sentenceIdx": -1,
                    "audioClockMs": 0,
                    "emotionEvents": fallback_events,
                }
                sent_ev = {
                    "event": "sentence",
                    "text": res.response,
                    "index": 0,
                    **fallback_meta,
                    "turnId": fallback_turn_id,
                    "sentenceIdx": 0,
                    "audioClockMs": 0,
                    "emotionEvents": fallback_events,
                }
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
            perception=perception,
            prefetched_rag=prefetched_rag,
        )
        (
            _persona, session_id, history_turns, _context_summary, _sys, is_system_event,
            _search_query, _semantic_matches, recalled_ids, _gap_seconds, _last_session_topic,
            effective_user_prompt, visual_parts,
        ) = ctx
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0
        req_lang = (req.lang or "pt").strip().lower()[:2]
        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        self._truncation_registry.register_turn(turn_id, session_id)
        yield {"event": "turn", "turnId": turn_id, "sessionId": session_id}

        first_target = active_targets[0] if active_targets else None
        provider = "local_vlm" if is_local_vision else (first_target.provider if first_target else "offline")
        cold_start = (
            False
            if (is_local_vision or first_target is None)
            else metrics_registry.mark_llm_cold_start(first_target.cooldown_key)
        )
        preferred = (req.selectedModel or "").strip() if req.selectedModel and req.selectedModel != "offline" else ""
        images = vroute["images"]
        require_vision = vroute["require_vision"]
        secrets_redacted = int(visual_parts["secrets_redacted"])

        splitter = SentenceStream()
        raw, used_model, gemini_model = "", "", ""
        spoken: List[str] = []
        thinking_parts: List[str] = []
        thinking_chars = 0
        thinking_emitted = False
        first_emotion = "neutral"
        cur_meta: Dict[str, str] = {"emotion": "neutral", "pose": "default", "camera": "closeup"}
        shifted_this_sentence = False
        pending_shifts: List[Dict[str, Any]] = []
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

        def _emit_thinking(chunk: str) -> Optional[Dict[str, Any]]:
            nonlocal thinking_chars, thinking_emitted
            if not chunk or thinking_chars >= MAX_THINKING_CHARS:
                return None
            piece = chunk
            if not thinking_parts:
                piece = piece.lstrip("\r\n")
                if not piece or not piece.strip():
                    return None
            remaining = MAX_THINKING_CHARS - thinking_chars
            piece = piece[:remaining]
            if not piece:
                return None
            thinking_parts.append(piece)
            thinking_chars += len(piece)
            thinking_emitted = True
            return {"event": "thinking", "text": piece}

        def _clear_thinking() -> Optional[Dict[str, Any]]:
            nonlocal thinking_chars, thinking_emitted
            thinking_parts.clear()
            thinking_chars = 0
            if thinking_emitted:
                thinking_emitted = False
                return {"event": "thinking_reset"}
            return None

        def _reset_stream_state() -> None:
            nonlocal splitter, raw, used_model, gemini_model, first_emotion, cur_meta
            nonlocal shifted_this_sentence, meta_sent, llm_ttft_ms, llm_first_sentence_ms, ja_tags_count
            nonlocal thinking_chars, thinking_emitted
            splitter = SentenceStream()
            raw, used_model, gemini_model = "", "", ""
            thinking_parts.clear()
            thinking_chars = 0
            thinking_emitted = False
            first_emotion = "neutral"
            cur_meta = {"emotion": "neutral", "pose": "default", "camera": "closeup"}
            shifted_this_sentence = False
            pending_shifts.clear()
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
                if kind == "thought":
                    th_ev = _emit_thinking(val)
                    if th_ev is not None:
                        out.append(th_ev)
                elif kind == "directive":
                    meta = self._directive_meta(val, user_ctx)
                    cur_meta = {"emotion": meta["emotion"], "pose": meta["pose"], "camera": meta["camera"]}
                    if not meta_sent:
                        first_emotion = meta["emotion"]
                        meta_sent = True
                        out.append({
                            **meta,
                            "turnId": turn_id,
                            "sentenceIdx": -1,
                            "audioClockMs": 0,
                            "emotionEvents": _build_emotion_events(cur_meta),
                        })
                    else:
                        shifted_this_sentence = True
                        pending_shifts.append(dict(cur_meta))
                elif kind == "ja":
                    if val.strip():
                        logger.debug('[%s] [StreamChat] tag=ja | "%s"', _ts(), val.strip())
                        pending_ja_queue.append(val.strip())
                elif kind == "sentence":
                    if not meta_sent:
                        pose, camera = infer_pose_and_camera("", "neutral", user_message=user_ctx)
                        cur_meta = {"emotion": "neutral", "pose": pose, "camera": camera}
                        out.append({
                            "event": "meta",
                            **cur_meta,
                            "turnId": turn_id,
                            "sentenceIdx": -1,
                            "audioClockMs": 0,
                            "emotionEvents": _build_emotion_events(cur_meta),
                        })
                        meta_sent = True
                    elif spoken and not shifted_this_sentence:
                        cur_meta = infer_sentence_shift(val, len(spoken), cur_meta["emotion"], cur_meta["pose"], cur_meta["camera"])
                    shifted_this_sentence = False
                    sentence_emotion_events = _build_emotion_events(cur_meta, pending_shifts)
                    pending_shifts.clear()
                    spoken.append(val)
                    if llm_first_sentence_ms is None:
                        llm_first_sentence_ms = (time.perf_counter() - t_start) * 1000.0
                    sent_idx = len(spoken) - 1
                    sent_payload: Dict[str, Any] = {
                        "event": "sentence",
                        "text": val,
                        "index": sent_idx,
                        **cur_meta,
                        "turnId": turn_id,
                        "sentenceIdx": sent_idx,
                        "audioClockMs": 0,
                        "emotionEvents": sentence_emotion_events,
                    }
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
            tail_idx = len(spoken)
            return [{
                "event": "sentence",
                "text": "",
                "ttsText": tts_tail,
                "index": tail_idx,
                **cur_meta,
                "turnId": turn_id,
                "sentenceIdx": tail_idx,
                "audioClockMs": 0,
                "emotionEvents": _build_emotion_events(cur_meta),
            }]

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
                "rag_speculative_provided": prefetched_rag is not None,
            })

        visual_ctx_token = set_turn_visual_context(
            build_turn_visual_context(req, session_id=session_id, base_targets=base_targets)
        )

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
                await vram_coordinator.prepare_for_local_llm(
                    model=getattr(vcfg, "localModel", None) or "",
                    base_url=getattr(vcfg, "localBaseUrl", None) or "",
                    profile_override=getattr(lcfg, "vramProfile", None) if lcfg else None,
                    auto_offload_local_tts_override=getattr(lcfg, "autoOffloadLocalTts", None) if lcfg else None,
                )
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
                        if kind == "thought":
                            th_ev = _emit_thinking(val)
                            if th_ev is not None:
                                yield th_ev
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
                has_any_local = any(t.is_local for t in active_targets)
                async with self._llm_client(60.0 if has_any_local else (45.0 if require_vision else 35.0)) as client:
                    for prov_idx, current_target in enumerate(active_targets):
                        if prov_idx > 0:
                            reset_ev = _clear_thinking()
                            if reset_ev is not None:
                                yield reset_ev
                        _reset_stream_state()
                        provider = current_target.provider
                        api_key = current_target.api_key
                        is_openai_codec = current_target.codec == "openai"
                        is_groq = provider == "groq"
                        is_openrouter = provider == "openrouter"
                        if prov_idx > 0:
                            cold_start = metrics_registry.mark_llm_cold_start(current_target.cooldown_key)
                        same_provider_rotation = prov_idx > 0 and current_target.provider == active_targets[0].provider
                        effective_preferred = (
                            ""
                            if ((prov_idx > 0 and not same_provider_rotation) or vroute["is_dedicated_cloud"])
                            else preferred
                        )
                        if require_vision and effective_preferred and not is_vision_capable_model(provider, effective_preferred):
                            effective_preferred = ""
                        effective_allow_fb = allow_fallback or (require_vision and not effective_preferred)

                        if current_target.is_local:
                            await vram_coordinator.prepare_for_local_llm(
                                model=effective_preferred or current_target.default_model,
                                base_url=current_target.base_url,
                                profile_override=getattr(lcfg, "vramProfile", None) if lcfg else None,
                                auto_offload_local_tts_override=getattr(lcfg, "autoOffloadLocalTts", None) if lcfg else None,
                            )

                        openai_tools = mcp_registry.to_openai_tools() if tools_active and is_openai_codec else []
                        gemini_decls = mcp_registry.to_gemini_declarations() if tools_active and not is_openai_codec else []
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
                                target=current_target,
                            )
                            if disc_ms > 0:
                                model_discovery_ms = disc_ms

                            if require_vision and not candidates:
                                no_vis_err = GeminiError(
                                    400,
                                    f"[VISÃO] Nenhum modelo com suporte a imagem disponível em '{provider}'.",
                                )
                                if allow_fallback and prov_idx + 1 < len(active_targets):
                                    fallback_attempts += 1
                                    continue
                                raise no_vis_err

                            messages: List[Dict[str, Any]] = []
                            contents: List[Dict[str, Any]] = []
                            if is_openai_codec:
                                messages = _build_openai_messages(system_prompt or "", history_turns, effective_user_prompt, images=images)
                            else:
                                contents = _build_gemini_contents(history_turns, effective_user_prompt, images=images)

                            t_llm0 = time.perf_counter()
                            empty_retry_done = False
                            enable_reasoning = bool(getattr(req, "enableReasoning", False))
                            target_reasoning_level = (
                                current_target.reasoning_level
                                if getattr(current_target, "reasoning_level", "auto") != "auto"
                                else (getattr(req, "reasoningLevel", None) or "auto")
                            )
                            is_deep_reasoning = target_reasoning_level in ("low", "medium", "high") or (
                                target_reasoning_level == "auto" and enable_reasoning
                            )
                            is_last_provider = (prov_idx + 1 >= len(active_targets))
                            if not effective_allow_fb or is_deep_reasoning:
                                first_tok_timeout: Optional[float] = None
                                last_cand_timeout: Optional[float] = None
                            elif current_target.is_local:
                                first_tok_timeout = LLM_LOCAL_TTFT_TIMEOUT_SEC
                                last_cand_timeout = LLM_LOCAL_LAST_CANDIDATE_TIMEOUT_SEC if is_last_provider else LLM_LOCAL_TTFT_TIMEOUT_SEC
                            elif require_vision:
                                first_tok_timeout = 14.0
                                last_cand_timeout = 30.0 if is_last_provider else 14.0
                            else:
                                first_tok_timeout = LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC
                                last_cand_timeout = 22.0 if is_last_provider else LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC

                            for step in range(max_loop_steps + 2):
                                include_tools = step < max_loop_steps
                                step_candidates = [locked_raw_model] if locked_raw_model else candidates
                                source = stream_target_candidates(
                                    client,
                                    current_target,
                                    step_candidates,
                                    effective_allow_fb,
                                    messages=messages if is_openai_codec else None,
                                    system_prompt=system_prompt or "",
                                    gemini_contents=contents if not is_openai_codec else None,
                                    tools=(openai_tools if include_tools and openai_tools else None),
                                    gemini_tools=(
                                        [{"functionDeclarations": gemini_decls}]
                                        if include_tools and gemini_decls
                                        else None
                                    ),
                                    max_tokens=2048,
                                    enable_reasoning=enable_reasoning,
                                    reasoning_level=target_reasoning_level,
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
                                        reset_ev = _clear_thinking()
                                        if reset_ev is not None:
                                            yield reset_ev
                                        continue
                                    if kind == "thought":
                                        th_ev = _emit_thinking(val)
                                        if th_ev is not None:
                                            yield th_ev
                                        continue
                                    if kind == "model":
                                        clear_provider_cooldown(current_target.cooldown_key)
                                        clear_provider_cooldown(provider)
                                        locked_raw_model = val
                                        final_locked_raw_model = val
                                        if is_openai_codec:
                                            clean_name = val if (is_groq or current_target.is_local) else val.replace(":free", "")
                                            used_model = f"{clean_name} {current_target.suffix}".strip()
                                        else:
                                            used_model = val
                                        if not require_vision:
                                            if not is_openai_codec:
                                                gemini_model = val
                                            self.model_cache[current_target.cache_fp] = val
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
                                        reset_ev = _clear_thinking()
                                        if reset_ev is not None:
                                            yield reset_ev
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
                                allow_auto_media = bool(getattr(req, "allowAutoOpenMedia", False))
                                for running_ev in build_running_tool_status_events(
                                    step_tool_calls,
                                    registry=mcp_registry,
                                    allow_auto_open_media=allow_auto_media,
                                ):
                                    yield {"event": "tool_status", **running_ev}
                                llm_results, batch_events, batch_approvals = await execute_tool_batch(
                                    step_tool_calls,
                                    session_id,
                                    registry=mcp_registry,
                                    store=memory_store,
                                    metrics=metrics_registry,
                                    allow_auto_open_media=allow_auto_media,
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

                                if is_openai_codec:
                                    append_openai_tool_exchange(messages, clean_step_raw, step_tool_calls, llm_results)
                                else:
                                    append_gemini_tool_exchange(contents, clean_step_raw, step_tool_calls, llm_results)

                                if step + 1 == max_loop_steps:
                                    metrics_registry.record_tool_loop_limit()

                            llm_total_ms = (time.perf_counter() - t_llm0) * 1000.0
                            if not spoken:
                                raise GeminiError(502, "Resposta vazia ou raciocínio interno sem diálogo.")
                            connection_health.record_success(
                                current_target.cooldown_key,
                                model=used_model,
                                latency_ms=llm_total_ms,
                            )
                            raw_ok_model = final_locked_raw_model or gemini_model or (used_model.split(" ")[0] if used_model else "")
                            if raw_ok_model:
                                runtime_connections.record_working_model(current_target, raw_ok_model)
                            if not current_target.is_local:
                                vram_coordinator.clear_local_llm_active()
                            break
                        except httpx.HTTPError as http_err:
                            prov_err = GeminiError(0, f"Erro de conexão ({provider}): {type(http_err).__name__}: {http_err}")
                            connection_health.record_failure(
                                current_target.cooldown_key, 0, prov_err.message, is_local=current_target.is_local
                            )
                            same_endpoint_next = (
                                prov_idx + 1 < len(active_targets)
                                and current_target.codec == active_targets[prov_idx + 1].codec
                                and current_target.base_url == active_targets[prov_idx + 1].base_url
                            )
                            can_failover_next = prov_idx + 1 < len(active_targets) and (
                                allow_fallback or same_endpoint_next
                            )
                            if (
                                can_failover_next
                                and not spoken
                                and not tool_events
                                and not pending_approvals
                            ):
                                mark_provider_cooldown(current_target.cooldown_key)
                                fallback_attempts += 1
                                if len(fallback_hops) < 8:
                                    fallback_hops.append(f"{provider}:http")
                                logger.warning(
                                    "[OpenAmadeus Core] Target '%s' HTTP error (%s); failing over...",
                                    current_target.cooldown_key,
                                    type(http_err).__name__,
                                )
                                continue
                            if not allow_fallback and _has_cross_provider_backups(req, current_target):
                                raise GeminiError(
                                    prov_err.code,
                                    f"{prov_err.message} (Modo FIXO bloqueou failover para outros provedores configurados — ative Cascata em Setup > Córtex.)",
                                )
                            raise prov_err
                        except GeminiError as prov_err:
                            connection_health.record_failure(
                                current_target.cooldown_key, prov_err.code, prov_err.message, is_local=current_target.is_local
                            )
                            same_endpoint_next = (
                                prov_idx + 1 < len(active_targets)
                                and current_target.codec == active_targets[prov_idx + 1].codec
                                and current_target.base_url == active_targets[prov_idx + 1].base_url
                            )
                            can_failover_next = prov_idx + 1 < len(active_targets) and (
                                allow_fallback or same_endpoint_next
                            )
                            if (
                                can_failover_next
                                and not spoken
                                and not tool_events
                                and not pending_approvals
                                and _is_provider_failover_error(prov_err)
                            ):
                                fallback_attempts += 1
                                if len(fallback_hops) < 8:
                                    fallback_hops.append(f"{provider}:{prov_err.code or 'net'}")
                                logger.warning(
                                    "[OpenAmadeus Core] Target '%s' exhausted (%s); failing over to next target...",
                                    current_target.cooldown_key,
                                    prov_err.code,
                                )
                                continue
                            if (
                                not allow_fallback
                                and _is_provider_failover_error(prov_err)
                                and _has_cross_provider_backups(req, current_target)
                            ):
                                raise GeminiError(
                                    prov_err.code,
                                    f"{prov_err.message} (Modo FIXO bloqueou failover para outros provedores configurados — ative Cascata em Setup > Córtex.)",
                                )
                            raise

            final_thinking = "".join(thinking_parts).strip() or None
            logger.debug('[%s] [StreamChat] done model="%s" sentences=%d', _ts(), used_model, len(spoken))
            response = await self._finalize_chat(
                req, raw, is_system_event, session_id, recalled_ids, used_model,
                suppress_learned=bool(pending_approvals),
                thinking=final_thinking,
                turn_id=turn_id,
            )
            if visual_parts["screen_frames"] > 0 or visual_parts["camera_frames"] > 0:
                session_perception_store.record_visual_observation(
                    session_id,
                    had_fresh_screen=visual_parts["screen_frames"] > 0,
                    had_fresh_camera=visual_parts["camera_frames"] > 0,
                    active_window=visual_parts["safe_window"],
                    assistant_reply=response.response,
                    explicit_visual_turn=bool(perception.get("explicit_visual_turn")),
                )
            if allow_fallback and not require_vision and preferred and final_locked_raw_model and final_locked_raw_model != preferred:
                response.fallbackModel = final_locked_raw_model
            response.visionModelUsed = used_model if require_vision else None
            response.secretsRedactedCount = secrets_redacted
            response.toolEvents = tool_events
            response.pendingApprovals = pending_approvals
            response.metrics = _record_stream("ok")
            if bool(images) or visual_parts["file_attachments"] > 0 or secrets_redacted > 0 or perception["suppressed_count"] > 0:
                metrics_registry.record_vision({
                    "route": vroute["mode"],
                    "model": used_model,
                    "images": len(images),
                    "screen_frames": visual_parts["screen_frames"],
                    "camera_frames": visual_parts["camera_frames"],
                    "file_attachments": visual_parts["file_attachments"],
                    "proactive": False,
                    "no_comment": False,
                    "dhash_suppressed": perception["suppressed_count"],
                    "secrets_redacted": secrets_redacted,
                    "latency_ms": (time.perf_counter() - t_start) * 1000.0,
                })
            completed = True
            yield {"event": "done", "response": response.model_dump()}

        except GeminiError as e:
            completed = not spoken
            err_msg = f"[ERRO {e.code or 'REDE'}] {e.message}"
            logger.warning("[OpenAmadeus Core] Stream turn failed after fallbacks: %s", err_msg)
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(
                    response="",
                    emotion="neutral",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    error=err_msg,
                    metrics=recorded,
                )
                yield {"event": "done", "response": err.model_dump()}
        except Exception as e:  # noqa: BLE001
            completed = not spoken
            err_msg = f"[ERRO] {e}"
            logger.warning("[OpenAmadeus Core] Stream turn unexpected error: %s", err_msg)
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(
                    response="",
                    emotion="neutral",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    error=err_msg,
                    metrics=recorded,
                )
                yield {"event": "done", "response": err.model_dump()}
        finally:
            reset_turn_visual_context(visual_ctx_token)
            if not recorded_metric:
                _record_stream("aborted")
            if not completed and spoken:
                should_save, content_to_save = self._truncation_registry.resolve_for_persist(
                    turn_id, " ".join(spoken)
                )
                if should_save and content_to_save.strip():
                    try:
                        await asyncio.shield(
                            asyncio.to_thread(
                                memory_store.save_message,
                                session_id,
                                "amadeus",
                                content_to_save,
                                first_emotion,
                                recalled_ids,
                                resolve_persona_id(getattr(req, "personaId", None)),
                                turn_id,
                            )
                        )
                    except asyncio.CancelledError:
                        pass

    async def stream_chat_sse(self, req: ChatRequest):
        """SSE framing for stream_chat: `event: <name>` + `data: <json>`."""
        async for ev in self.stream_chat(req):
            name = ev["event"]
            yield f"event: {name}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
