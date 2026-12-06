import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient
logger = logging.getLogger(__name__)

from app.core.config import MAX_HISTORY_MESSAGES, MCP_MAX_TOOL_STEPS
from app.schemas.chat import ChatRequest, ChatResponse
from app.db.memory_store import memory_store
from app.services.persona_service import load_persona
from app.services.affect_engine import (
    pad_distance_from_baseline,
    update_affect,
)
from app.services.emotion_service import (
    infer_lead_expression,
    infer_pose_and_camera,
    infer_sentence_shift,
    parse_tags,
)
from app.services.offline_simulator import offline_simulator
from app.services.metrics import metrics_registry
from app.services.mcp.mcp_client import mcp_registry
from app.services.mcp.tool_runner import (
    append_gemini_tool_exchange,
    append_openai_tool_exchange,
    build_approval_prompt_reply,
    execute_tool_batch,
    extract_leaked_text_tool_calls,
    run_non_streaming_tool_loop,
    strip_leaked_text_tool_calls,
)
from app.services.llm.gemini import GeminiError, build_gemini_generation_config, is_gemini_retryable_400
from app.services.llm.prompts import (  # noqa: F401 - re-exported for tests/evals compatibility
    LOREBOOK,
    _build_call_telemetry,
    _build_system_event_prompt,
    _format_hiatus,
    _offline_system_event_reply,
    build_system_prompt,
    match_lorebook,
)
from app.services.llm.providers import (
    build_gemini_contents as _build_gemini_contents,
    build_openai_messages as _build_openai_messages,
    complete_chat,
    detect_provider,
    discover_candidates,
    is_no_comment_reply,
    is_provider_failover_error as _is_provider_failover_error,
    order_candidates,
    resolve_api_key as _resolve_api_key,
    resolve_api_keys as _resolve_api_keys,
)
from app.services.llm.sentence_stream import extract_ja_tts
from app.services.llm.stream_orchestrator import StreamOrchestratorMixin, _ts  # noqa: F401

_model_cache: Dict[str, str] = {}


class LLMOrchestrator(StreamOrchestratorMixin):
    def __init__(self):
        self.model_cache = _model_cache
        self._http_client: Optional[httpx.AsyncClient] = None
        self._http_client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._http_client_timeout: float = 35.0

    @asynccontextmanager
    async def _llm_client(self, timeout_sec: float = 35.0):
        """Reuses a keep-alive httpx.AsyncClient in production while honoring mocked httpx.AsyncClient in tests."""
        if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec)) as client:
                yield client
            return
        loop = asyncio.get_running_loop()
        needs_new = (
            self._http_client is None
            or self._http_client.is_closed
            or self._http_client_loop is not loop
            or abs(self._http_client_timeout - timeout_sec) > 0.1
        )
        if needs_new:
            if self._http_client is not None and not self._http_client.is_closed and self._http_client_loop is loop:
                await self._http_client.aclose()
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec))
            self._http_client_loop = loop
            self._http_client_timeout = timeout_sec
        yield self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            try:
                await self._http_client.aclose()
            except RuntimeError:
                pass
        self._http_client = None
        self._http_client_loop = None

    def _resolve_history_turns(self, session_id: str, client_history: List[Any]) -> List[Dict[str, str]]:
        """
        Reads prior conversation turns from SQLite (single source of truth on backend),
        falling back to client-supplied history only when the session has no prior DB messages.
        """
        db_msgs = memory_store.get_session_messages(session_id)
        if db_msgs:
            turns = []
            for m in db_msgs[-MAX_HISTORY_MESSAGES:]:
                is_user = m.get("sender") == "user"
                text = m.get("content", "")
                emo = m.get("emotion")
                if not is_user and emo and "<!--emotion:" not in text:
                    pose_h, cam_h = infer_pose_and_camera(text, emo)
                    text = f"<!--emotion:{emo},pose:{pose_h},camera:{cam_h}--> {text}"
                turns.append({"role": "user" if is_user else "assistant", "content": text})
            return turns
        return [
            {
                "role": "user" if t.role == "user" else "assistant",
                "content": t.content,
            }
            for t in (client_history or [])[-MAX_HISTORY_MESSAGES:]
        ]

    def _prepare_context(self, req: ChatRequest):
        """Shared by /chat and /chat/stream: session, history, semantic recall and the user-turn prompt."""
        persona = load_persona(req.personaId or "kurisu")

        session_id = req.sessionId
        if not session_id:
            session_id = memory_store.create_session()

        history_turns = self._resolve_history_turns(session_id, req.history)
        context_summary = memory_store.get_session_context_summary(session_id)
        system_event = (req.systemEvent or "").strip()
        is_system_event = system_event in ("call_greeting", "idle_stage_1", "idle_stage_2")

        persona_id = getattr(req, "personaId", None) or "kurisu"
        req_lang_code = (req.lang or "pt").strip().lower()[:2]
        affect_state = memory_store.get_affect_state(persona_id=persona_id, lang=req_lang_code)
        search_query = req.message
        if is_system_event and history_turns:
            search_query = next((t["content"] for t in reversed(history_turns) if t["role"] == "user"), req.message)
        semantic_matches = match_lorebook(search_query) + memory_store.search_memories(
            search_query, max_kurisu=2, max_learned=2, affect_state=affect_state
        )
        recalled_ids = [m["id"] for m in semantic_matches]

        if not is_system_event:
            memory_store.save_message(session_id, sender="user", content=req.message)

        temporal_ctx = memory_store.get_temporal_and_episodic_context(session_id, is_system_event=is_system_event)
        gap_seconds = temporal_ctx.get("gapSeconds")
        last_session_topic = temporal_ctx.get("lastSessionTopic") or ""
        effective_user_prompt = (
            _build_system_event_prompt(
                system_event,
                history_turns,
                gap_seconds,
                last_session_topic,
                lang=req.lang or "pt",
                canonical_voice=bool(getattr(req, "canonicalVoice", False)),
            )
            if is_system_event
            else req.message
        )
        return (
            persona, session_id, history_turns, context_summary, system_event, is_system_event,
            search_query, semantic_matches, recalled_ids, gap_seconds, last_session_topic,
            effective_user_prompt,
        )

    def _prepare_turn_context(self, req: ChatRequest, build_prompt: bool = True):
        """Runs context preparation and optional system prompt assembly in a single SQLite connection."""
        with memory_store.connection_scope():
            ctx = self._prepare_context(req)
            system_prompt = None
            if build_prompt:
                (
                    persona, _sid, history_turns, context_summary, _sys, _is_sys,
                    search_query, semantic_matches, _rec, gap_seconds, last_session_topic, _eff,
                ) = ctx
                system_prompt = self._build_system_prompt(
                    req, persona, semantic_matches, search_query, history_turns,
                    context_summary, gap_seconds, last_session_topic,
                )
            return ctx, system_prompt

    def _persist_turn_result(
        self,
        session_id: str,
        clean_text: str,
        emotion: str,
        recalled_ids: List[str],
        learned: Optional[Any],
        persona_id: str = "kurisu",
        user_message: Optional[str] = None,
        is_system_event: bool = False,
        lang: str = "pt",
    ) -> Dict[str, Any]:
        with memory_store.connection_scope():
            if learned:
                logger.info("[OpenAmadeus Core] Auto-consolidating memory: %s", learned.title)
                saved = memory_store.add_memory(
                    category="user",
                    title=learned.title,
                    content=learned.content,
                    emotional_weight=learned.emotionalWeight or "Factual",
                    source="learned",
                )
                learned.id = saved["id"]

            if recalled_ids:
                memory_store.touch_recalled_memories(recalled_ids)

            persisted_affect = memory_store.update_affect_state(
                persona_id,
                lambda cur: update_affect(
                    cur,
                    user_message=user_message or "",
                    reply_emotion=emotion,
                    is_system_event=is_system_event,
                    lang=lang,
                ),
                lang=lang,
            )

            memory_store.save_message(
                session_id,
                sender="amadeus",
                content=clean_text,
                emotion=emotion,
                recalled=recalled_ids,
            )
            return persisted_affect

    def _build_system_prompt(
        self,
        req,
        persona,
        semantic_matches,
        search_query,
        history_turns,
        context_summary,
        gap_seconds,
        last_session_topic,
        *,
        silent_no_comment: bool = False,
    ) -> str:
        eff_silent = silent_no_comment or bool(getattr(req, "silentNoComment", False))
        return build_system_prompt(
            req,
            persona,
            semantic_matches,
            search_query,
            history_turns,
            context_summary,
            gap_seconds,
            last_session_topic,
            mem_store=memory_store,
            mcp_reg=mcp_registry,
            silent_no_comment=eff_silent,
        )

    async def _finalize_chat(
        self,
        req,
        raw_reply,
        is_system_event,
        session_id,
        recalled_ids,
        used_model,
        suppress_learned: bool = False,
    ) -> ChatResponse:
        """Parses tags, infers pose/camera, persists the turn and returns the ChatResponse."""
        user_ctx_for_tags = None if is_system_event else req.message
        persona_id = getattr(req, "personaId", None) or "kurisu"
        lang_code = (req.lang or "pt").strip().lower()[:2]
        tts_resp = extract_ja_tts(raw_reply) if getattr(req, "canonicalVoice", False) else None
        clean_text, emotion, learned = parse_tags(raw_reply, user_message=user_ctx_for_tags)
        if is_system_event or suppress_learned:
            learned = None

        has_explicit_tag = bool(re.search(r"<!--[^>]*\bemotion\s*:", raw_reply or "", re.IGNORECASE))
        if emotion == "neutral" and not has_explicit_tag:
            cur_affect = await asyncio.to_thread(memory_store.get_affect_state, persona_id=persona_id, lang=lang_code)
            if pad_distance_from_baseline(cur_affect["pleasure"], cur_affect["arousal"], cur_affect["dominance"]) >= 0.45:
                emotion = str(cur_affect.get("dominantEmotion") or "neutral")

        pose, camera = infer_pose_and_camera(raw_reply, emotion, user_message=user_ctx_for_tags)
        lead_emotion, lead_pose = infer_lead_expression(raw_reply, clean_text, emotion, pose, user_message=user_ctx_for_tags)

        affect_snapshot = await asyncio.to_thread(
            self._persist_turn_result,
            session_id,
            clean_text,
            emotion,
            recalled_ids,
            learned,
            persona_id,
            user_ctx_for_tags,
            is_system_event,
            lang_code,
        )

        return ChatResponse(
            response=clean_text,
            ttsResponse=tts_resp or None,
            emotion=emotion,
            pose=pose,
            camera=camera,
            leadEmotion=lead_emotion,
            leadPose=lead_pose,
            recalledMemories=recalled_ids,
            sessionId=session_id,
            model=used_model,
            learnedMemory=learned,
            affectState=affect_snapshot,
        )

    async def handle_chat(self, req: ChatRequest) -> ChatResponse:
        t_start = time.perf_counter()
        api_keys = _resolve_api_keys(req)
        api_key = api_keys[0] if api_keys else ""
        t_rag0 = time.perf_counter()
        ctx, system_prompt = await asyncio.to_thread(self._prepare_turn_context, req, bool(api_key))
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0
        (
            persona, session_id, history_turns, _context_summary, system_event, is_system_event,
            _search_query, semantic_matches, recalled_ids, gap_seconds, last_session_topic,
            effective_user_prompt,
        ) = ctx
        req_lang = (req.lang or "pt").strip().lower()[:2]

        allow_model_fallback = req.allowModelFallback if req.allowModelFallback is not None else True
        allow_offline_fallback = req.allowOfflineSimulatorFallback if req.allowOfflineSimulatorFallback is not None else True
        preferred_model = (req.selectedModel or "").strip() if req.selectedModel and req.selectedModel != "offline" else ""
        images = getattr(req, "images", None)
        require_vision = bool(getattr(req, "requireVision", False)) or bool(images)
        silent_no_comment = bool(getattr(req, "silentNoComment", False))

        if not api_key:
            if not allow_offline_fallback:
                err_msg = "[MODO ESTRITO DE LLM] Nenhuma chave de API configurada e as respostas do Simulador Offline foram bloqueadas."
                recorded = metrics_registry.record_chat({
                    "status": "error", "provider": "offline", "model": "", "stream": False,
                    "rag_ms": rag_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                    "recalled_count": len(recalled_ids), "lang": req_lang,
                })
                return ChatResponse(
                    response=err_msg,
                    emotion="serious",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    error=err_msg,
                    metrics=recorded,
                )

            lang_code = req_lang
            canonical_voice = bool(getattr(req, "canonicalVoice", False)) and lang_code != "ja"

            def _run_offline():
                with memory_store.connection_scope():
                    tts_resp = None
                    if is_system_event:
                        clean_text, emotion = _offline_system_event_reply(system_event, history_turns, gap_seconds, last_session_topic, req.lang or "pt")
                        if canonical_voice:
                            tts_resp, _ = _offline_system_event_reply(system_event, history_turns, gap_seconds, last_session_topic, "ja")
                        learned = None
                    else:
                        clean_text, emotion, learned = offline_simulator(req.message, persona, semantic_matches, lang=req.lang or "pt")
                        if canonical_voice:
                            tts_resp, _, _ = offline_simulator(req.message, persona, semantic_matches, lang="ja")
                    pose, camera = infer_pose_and_camera(clean_text, emotion, None if is_system_event else req.message)
                    lead_emotion, lead_pose = infer_lead_expression(clean_text, clean_text, emotion, pose, None if is_system_event else req.message)
                    affect_snapshot = self._persist_turn_result(
                        session_id,
                        clean_text,
                        emotion,
                        recalled_ids,
                        learned,
                        persona_id=req.personaId or "kurisu",
                        user_message=None if is_system_event else req.message,
                        is_system_event=is_system_event,
                        lang=lang_code,
                    )
                    return clean_text, tts_resp, emotion, pose, camera, lead_emotion, lead_pose, learned, affect_snapshot

            clean_text, tts_resp, emotion, pose, camera, lead_emotion, lead_pose, learned, affect_snapshot = await asyncio.to_thread(_run_offline)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            recorded = metrics_registry.record_chat({
                "status": "ok", "provider": "offline", "model": "Simulador Local (ChromaDB + SQLite)",
                "stream": False, "cold_start": False, "rag_ms": rag_ms, "model_discovery_ms": 0.0,
                "llm_fallback_attempts": 0, "llm_ttft_ms": 0.0, "llm_first_sentence_ms": total_ms,
                "llm_total_ms": 0.0, "total_ms": total_ms, "sentences_count": 1,
                "recalled_count": len(recalled_ids), "canonical_ja_tags": 1 if tts_resp else 0, "lang": req_lang,
            })
            return ChatResponse(
                response=clean_text,
                ttsResponse=tts_resp,
                emotion=emotion,
                pose=pose,
                camera=camera,
                leadEmotion=lead_emotion,
                leadPose=lead_pose,
                recalledMemories=recalled_ids,
                sessionId=session_id,
                learnedMemory=learned,
                model="Simulador Local (ChromaDB + SQLite)",
                metrics=recorded,
                affectState=affect_snapshot,
            )

        active_keys = api_keys if allow_model_fallback else api_keys[:1]
        provider = detect_provider(api_key)
        cold_start = metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
        model_discovery_ms = 0.0
        fallback_attempts = 0
        llm_total_ms: Optional[float] = None

        try:
            raw_reply = ""
            used_model = ""
            selected_gemini_model = ""
            tool_events: List[Dict[str, Any]] = []
            pending_approvals: List[Dict[str, Any]] = []
            tools_active = mcp_registry.has_tools() and not is_system_event
            is_groq = provider == "groq"
            is_openrouter = provider == "openrouter"

            for prov_idx, current_key in enumerate(active_keys):
                api_key = current_key
                provider = detect_provider(api_key)
                is_groq = provider == "groq"
                is_openrouter = provider == "openrouter"
                if prov_idx > 0:
                    cold_start = metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
                effective_preferred = preferred_model if prov_idx == 0 else ""

                try:
                    raw_reply = ""
                    used_model = ""
                    selected_gemini_model = ""
                    tool_events = []
                    pending_approvals = []

                    async with self._llm_client(35.0) as client:
                        candidates, disc_ms = await discover_candidates(
                            client,
                            provider,
                            api_key,
                            self.model_cache,
                            allow_model_fallback,
                            effective_preferred,
                            require_vision=require_vision,
                        )
                        if disc_ms > 0:
                            model_discovery_ms = disc_ms

                        if tools_active:
                            msgs_or_contents = (
                                _build_openai_messages(system_prompt or "", history_turns, effective_user_prompt, images=images)
                                if provider in ("groq", "openrouter")
                                else _build_gemini_contents(history_turns, effective_user_prompt, images=images)
                            )
                            (
                                raw_reply,
                                used_model,
                                selected_gemini_model,
                                loop_fallbacks,
                                model_discovery_ms,
                                llm_total_ms,
                                tool_events,
                                pending_approvals,
                            ) = await run_non_streaming_tool_loop(
                                client=client,
                                provider=provider,
                                api_key=api_key,
                                system_prompt=system_prompt,
                                messages_or_contents=msgs_or_contents,
                                candidates=candidates,
                                allow_fallback=allow_model_fallback,
                                session_id=session_id,
                                lang=req_lang,
                                model_discovery_ms=model_discovery_ms,
                                allow_auto_open_media=bool(getattr(req, "allowAutoOpenMedia", False)),
                                canonical_voice=bool(getattr(req, "canonicalVoice", False)),
                            )
                            fallback_attempts += loop_fallbacks
                            if is_groq and used_model:
                                self.model_cache[api_key[-8:]] = used_model.split(" ")[0]
                            elif selected_gemini_model:
                                self.model_cache[api_key[-8:]] = selected_gemini_model
                        else:
                            raw_reply, used_model, selected_gemini_model, comp_fallbacks, llm_total_ms = await complete_chat(
                                client,
                                provider,
                                api_key,
                                system_prompt or "",
                                history_turns,
                                effective_user_prompt,
                                candidates,
                                allow_model_fallback,
                                self.model_cache,
                                images=images,
                                timeout_sec=35.0,
                                silent_no_comment=silent_no_comment,
                            )
                            fallback_attempts += comp_fallbacks
                    break
                except httpx.HTTPError as http_err:
                    prov_err = GeminiError(0, f"Erro de conexão ({provider}): {type(http_err).__name__}: {http_err}")
                    if allow_model_fallback and prov_idx + 1 < len(active_keys):
                        fallback_attempts += 1
                        logger.warning(
                            "[OpenAmadeus Core] Provider '%s' HTTP error (%s); failing over...",
                            provider,
                            type(http_err).__name__,
                        )
                        continue
                    raise prov_err
                except GeminiError as prov_err:
                    if (
                        allow_model_fallback
                        and prov_idx + 1 < len(active_keys)
                        and _is_provider_failover_error(prov_err)
                    ):
                        fallback_attempts += 1
                        logger.warning(
                            "[OpenAmadeus Core] Provider '%s' exhausted (%s); failing over to next .env provider...",
                            provider,
                            prov_err.code,
                        )
                        continue
                    raise

            if silent_no_comment and is_no_comment_reply(raw_reply):
                total_ms = (time.perf_counter() - t_start) * 1000.0
                recorded = metrics_registry.record_chat({
                    "status": "ok", "provider": provider, "model": used_model, "stream": False,
                    "cold_start": cold_start, "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms,
                    "llm_fallback_attempts": fallback_attempts, "llm_ttft_ms": llm_total_ms,
                    "llm_first_sentence_ms": total_ms, "llm_total_ms": llm_total_ms,
                    "total_ms": total_ms, "sentences_count": 0, "recalled_count": len(recalled_ids),
                    "canonical_ja_tags": 0, "lang": req_lang,
                })
                return ChatResponse(
                    response="[NO_COMMENT]",
                    emotion="neutral",
                    recalledMemories=recalled_ids,
                    sessionId=session_id,
                    model=used_model,
                    metrics=recorded,
                )

            response = await self._finalize_chat(
                req, raw_reply, is_system_event, session_id, recalled_ids, used_model,
                suppress_learned=bool(pending_approvals),
            )
            response.toolEvents = tool_events
            response.pendingApprovals = pending_approvals
            total_ms = (time.perf_counter() - t_start) * 1000.0
            response.metrics = metrics_registry.record_chat({
                "status": "ok",
                "provider": provider,
                "model": used_model,
                "stream": False,
                "cold_start": cold_start,
                "rag_ms": rag_ms,
                "model_discovery_ms": model_discovery_ms,
                "llm_fallback_attempts": fallback_attempts,
                "llm_ttft_ms": llm_total_ms,
                "llm_first_sentence_ms": total_ms,
                "llm_total_ms": llm_total_ms,
                "total_ms": total_ms,
                "sentences_count": 1,
                "recalled_count": len(recalled_ids),
                "canonical_ja_tags": 1 if response.ttsResponse else 0,
                "lang": req_lang,
            })
            return response

        except GeminiError as e:
            logger.error("[Core Error]: %s", e)
            err_msg = f"[ERRO {e.code or 'REDE'}] {e.message}"
            recorded = metrics_registry.record_chat({
                "status": "error", "provider": provider, "model": "", "stream": False, "cold_start": cold_start,
                "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms, "llm_fallback_attempts": fallback_attempts,
                "llm_total_ms": llm_total_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "recalled_count": len(recalled_ids), "lang": req_lang,
            })
            return ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)
        except Exception as e:
            logger.error("[General Error]: %s", e)
            err_msg = f"[ERRO] {str(e)}"
            recorded = metrics_registry.record_chat({
                "status": "error", "provider": provider, "model": "", "stream": False, "cold_start": cold_start,
                "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms, "llm_fallback_attempts": fallback_attempts,
                "llm_total_ms": llm_total_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "recalled_count": len(recalled_ids), "lang": req_lang,
            })
            return ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)

orchestrator = LLMOrchestrator()
