import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
import re
import time
from typing import Any, Dict, List, Optional
import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient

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
from app.services.llm.sentence_stream import SentenceStream, extract_ja_tts
from app.services.llm.streaming import gemini_delta, gemini_stream_url, openai_delta, stream_candidates

_model_cache: Dict[str, str] = {}


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


class LLMOrchestrator:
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
                print(f"[OpenAmadeus Core] Auto-consolidating memory: {learned.title}")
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
                        print(f"[OpenAmadeus Core] Provider '{provider}' HTTP error ({type(http_err).__name__}); failing over...")
                        continue
                    raise prov_err
                except GeminiError as prov_err:
                    if (
                        allow_model_fallback
                        and prov_idx + 1 < len(active_keys)
                        and _is_provider_failover_error(prov_err)
                    ):
                        fallback_attempts += 1
                        print(
                            f"[OpenAmadeus Core] Provider '{provider}' exhausted ({prov_err.code}); "
                            "failing over to next .env provider..."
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
            print(f"[Core Error]: {e}")
            err_msg = f"[ERRO {e.code or 'REDE'}] {e.message}"
            recorded = metrics_registry.record_chat({
                "status": "error", "provider": provider, "model": "", "stream": False, "cold_start": cold_start,
                "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms, "llm_fallback_attempts": fallback_attempts,
                "llm_total_ms": llm_total_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "recalled_count": len(recalled_ids), "lang": req_lang,
            })
            return ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)
        except Exception as e:
            print(f"[General Error]: {e}")
            err_msg = f"[ERRO] {str(e)}"
            recorded = metrics_registry.record_chat({
                "status": "error", "provider": provider, "model": "", "stream": False, "cold_start": cold_start,
                "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms, "llm_fallback_attempts": fallback_attempts,
                "llm_total_ms": llm_total_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "recalled_count": len(recalled_ids), "lang": req_lang,
            })
            return ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)

    # ------------------------------------------------------------------ streaming (v0.2.2)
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
        api_keys = _resolve_api_keys(req)
        api_key = api_keys[0] if api_keys else ""
        system_event = (req.systemEvent or "").strip()
        user_ctx = None if system_event else req.message

        if not api_key or system_event in ("call_greeting", "idle_stage_1", "idle_stage_2"):
            res = await self.handle_chat(req)
            if not res.error:
                yield {"event": "meta", "emotion": res.emotion, "pose": res.pose, "camera": res.camera}
                sent_ev: Dict[str, Any] = {"event": "sentence", "text": res.response, "index": 0}
                if res.ttsResponse:
                    sent_ev["ttsText"] = res.ttsResponse
                yield sent_ev
            yield {"event": "done", "response": res.model_dump()}
            return

        t_start = time.perf_counter()
        t_rag0 = time.perf_counter()
        ctx, system_prompt = await asyncio.to_thread(self._prepare_turn_context, req, True)
        (
            _persona, session_id, history_turns, _context_summary, _sys, is_system_event,
            _search_query, _semantic_matches, recalled_ids, _gap_seconds, _last_session_topic,
            effective_user_prompt,
        ) = ctx
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0
        req_lang = (req.lang or "pt").strip().lower()[:2]

        provider = detect_provider(api_key)
        cold_start = metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
        allow_fallback = req.allowModelFallback if req.allowModelFallback is not None else True
        active_keys = api_keys if allow_fallback else api_keys[:1]
        preferred = (req.selectedModel or "").strip() if req.selectedModel and req.selectedModel != "offline" else ""
        images = getattr(req, "images", None)
        require_vision = bool(getattr(req, "requireVision", False)) or bool(images)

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
                        print(f'[{_ts()}] [StreamChat] tag=ja | "{val.strip()}"')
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
                    print(f'[{_ts()}] [StreamChat] sentence[{sent_payload["index"]}] has_ja={"ttsText" in sent_payload} | text="{val}"')
                    out.append(sent_payload)
            return out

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
            tools_active = mcp_registry.has_tools() and not is_system_event
            tool_events: List[Dict[str, Any]] = []
            pending_approvals: List[Dict[str, Any]] = []
            max_loop_steps = MCP_MAX_TOOL_STEPS if tools_active else 0
            is_groq = False
            is_openrouter = False
            final_locked_raw_model: Optional[str] = None

            async with self._llm_client(35.0) as client:
                for prov_idx, current_key in enumerate(active_keys):
                    _reset_stream_state()
                    api_key = current_key
                    provider = detect_provider(api_key)
                    is_groq = provider == "groq"
                    is_openrouter = provider == "openrouter"
                    if prov_idx > 0:
                        cold_start = metrics_registry.mark_llm_cold_start(f"{provider}:{api_key[-8:]}")
                    effective_preferred = preferred if prov_idx == 0 else ""

                    openai_tools = mcp_registry.to_openai_tools() if tools_active and (is_groq or is_openrouter) else []
                    gemini_decls = mcp_registry.to_gemini_declarations() if tools_active and not (is_groq or is_openrouter) else []
                    locked_raw_model: Optional[str] = None

                    try:
                        candidates, disc_ms = await discover_candidates(
                            client,
                            provider,
                            api_key,
                            self.model_cache,
                            allow_fallback,
                            effective_preferred,
                            require_vision=require_vision,
                        )
                        if disc_ms > 0:
                            model_discovery_ms = disc_ms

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
                        for step in range(max_loop_steps + 1):
                            include_tools = step < max_loop_steps
                            step_candidates = [locked_raw_model] if locked_raw_model else candidates
                            if is_groq or is_openrouter:
                                def make_openai_body(m: str, inc: bool = include_tools) -> Dict[str, Any]:
                                    req_body = {**body, "model": m}
                                    if inc and openai_tools:
                                        req_body["tools"] = openai_tools
                                        req_body["tool_choice"] = "auto"
                                    return req_body

                                source = stream_candidates(
                                    client, lambda m: url, headers, make_openai_body,
                                    step_candidates, allow_fallback, retry, openai_delta, label,
                                    collect_tool_calls=include_tools,
                                )
                            else:
                                def make_gemini_body(m: str, inc: bool = include_tools) -> Dict[str, Any]:
                                    req_body: Dict[str, Any] = {
                                        **payload,
                                        "generationConfig": build_gemini_generation_config(m),
                                    }
                                    if inc and gemini_decls:
                                        req_body["tools"] = [{"functionDeclarations": gemini_decls}]
                                    return req_body

                                source = stream_candidates(
                                    client, gemini_stream_url,
                                    {"Content-Type": "application/json", "x-goog-api-key": api_key},
                                    make_gemini_body, step_candidates, allow_fallback, (503, 429, 404), gemini_delta, "GEMINI",
                                    collect_tool_calls=include_tools,
                                    retry_check=is_gemini_retryable_400,
                                )

                            step_raw = ""
                            step_tool_calls: Optional[List[Dict[str, Any]]] = None
                            async for kind, val in source:
                                if kind == "fallback":
                                    fallback_attempts += 1
                                    continue
                                if kind == "model":
                                    locked_raw_model = val
                                    final_locked_raw_model = val
                                    used_model = f"{val} (Groq LPU)" if is_groq else (
                                        f"{val.replace(':free', '')} (OpenRouter)" if is_openrouter else val)
                                    if is_groq:
                                        self.model_cache[api_key[-8:]] = val
                                    elif not is_openrouter:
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
                            pending_ja_queue.clear()

                            if include_tools and not step_tool_calls and step_raw:
                                step_tool_calls = extract_leaked_text_tool_calls(step_raw, mcp_registry)

                            if not step_tool_calls:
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
                            fallback_attempts += 1
                            print(f"[OpenAmadeus Core] Provider '{provider}' HTTP error ({type(http_err).__name__}); failing over...")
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
                            fallback_attempts += 1
                            print(
                                f"[OpenAmadeus Core] Provider '{provider}' exhausted ({prov_err.code}); "
                                "failing over to next .env provider..."
                            )
                            continue
                        raise

            print(f'[{_ts()}] [StreamChat] done model="{used_model}" sentences={len(spoken)}')
            response = await self._finalize_chat(
                req, raw, is_system_event, session_id, recalled_ids, used_model,
                suppress_learned=bool(pending_approvals),
            )
            if allow_fallback and preferred and final_locked_raw_model and final_locked_raw_model != preferred:
                response.fallbackModel = final_locked_raw_model
            response.toolEvents = tool_events
            response.pendingApprovals = pending_approvals
            response.metrics = _record_stream("ok")
            completed = True
            yield {"event": "done", "response": response.model_dump()}

        except GeminiError as e:
            completed = not spoken
            err_msg = f"[ERRO {e.code or 'REDE'}] {e.message}"
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids,
                                   sessionId=session_id, error=err_msg, metrics=recorded)
                yield {"event": "done", "response": err.model_dump()}
        except Exception as e:  # noqa: BLE001
            completed = not spoken
            err_msg = f"[ERRO] {e}"
            recorded = _record_stream("error")
            if spoken:
                yield {"event": "error", "message": err_msg}
            else:
                err = ChatResponse(response=err_msg, emotion="serious", recalledMemories=recalled_ids,
                                   sessionId=session_id, error=err_msg, metrics=recorded)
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


orchestrator = LLMOrchestrator()
