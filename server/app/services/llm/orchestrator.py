import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid
import httpx

_REAL_ASYNC_CLIENT = httpx.AsyncClient
logger = logging.getLogger(__name__)

from app.core.config import (
    MAX_HISTORY_MESSAGES,
    MCP_MAX_TOOL_STEPS,
    VISION_GEMINI_TOTAL_ATTACHMENT_CHARS,
    VISION_MAX_TOTAL_ATTACHMENT_CHARS,
    VISION_PROACTIVE_HISTORY_TURNS,
    VISION_PROACTIVE_MAX_TOKENS,
)
from app.schemas.chat import ChatRequest, ChatResponse, VisionImageAttachment, ChatTruncateRequest, ChatTruncateResponse
from app.db.hybrid_search import PrefetchedRagBundle
from app.db.memory_store import memory_store
from app.services.persona_service import load_persona, resolve_persona_id
from app.services.affect_engine import (
    pad_distance_from_baseline,
    rapport_tier,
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
from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    clear_provider_cooldown,
    is_gemini_retryable_400,
    mark_provider_cooldown,
)
from app.services.cognitive_worker import cognitive_worker, get_anti_drift_audit_interval
from app.services.llm.prompts import (  # noqa: F401 - re-exported for tests/evals compatibility
    LOREBOOK,
    _build_call_telemetry,
    _build_system_event_prompt,
    _build_vision_proactive_prompt,
    _format_hiatus,
    _offline_system_event_reply,
    build_system_prompt,
    build_zone3_tail,
    format_live_perception,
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
    is_vision_capable_model,
    order_candidates,
    parse_proactive_decision,
    resolve_api_key as _resolve_api_key,
    resolve_api_keys as _resolve_api_keys,
)
from app.services.llm.reconsider_gate import evaluate_reconsider_gate
from app.services.llm.registry import connection_health, runtime_connections
from app.services.llm.targets import (
    ProviderTarget,
    build_cloud_target,
    has_cross_provider_backups as _has_cross_provider_backups,
    resolve_provider_targets as _resolve_provider_targets,
)
from app.services.vram_profile import vram_coordinator
from app.services.vision.local_vlm import complete_local_vlm
from app.services.vision.privacy import is_sensitive_window_title, prepare_text_attachments
from app.services.vision.inspect_tool import (
    build_turn_visual_context,
    reset_turn_visual_context,
    set_turn_visual_context,
)
from app.services.vision.camera_worker import camera_telemetry_worker
from app.services.vision.screen_worker import screen_perception_worker
from app.services.vision.world_state import (
    detect_explicit_camera_request,
    detect_explicit_screen_request,
    detect_explicit_visual_request,
    world_state_buffer as session_perception_store,
)
from app.services.llm.sentence_stream import (
    MAX_THINKING_CHARS,
    extract_ja_tts,
    extract_thinking_text,
    strip_thinking_blocks,
)
from app.services.llm.stream_orchestrator import StreamOrchestratorMixin, _ts  # noqa: F401

_model_cache: Dict[str, str] = {}


class TurnTruncationRegistry:
    """Thread-safe bounded registry coordinating pre- and post-persistence barge-in truncations."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._turns: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def register_turn(self, turn_id: str, session_id: str) -> None:
        if not turn_id:
            return
        with self._lock:
            entry = self._turns.get(turn_id)
            if entry is None:
                self._turns[turn_id] = {
                    "session_id": session_id,
                    "truncated": False,
                    "played_text": "",
                    "persisted_by_truncate": False,
                }
                while len(self._turns) > self._max:
                    self._turns.popitem(last=False)
            else:
                entry["session_id"] = session_id
                self._turns.move_to_end(turn_id)

    def mark_truncated_and_persisted(self, turn_id: str, session_id: str, played_text: str) -> None:
        if not turn_id:
            return
        with self._lock:
            entry = self._turns.get(turn_id)
            if entry is None:
                entry = {"session_id": session_id}
                self._turns[turn_id] = entry
                while len(self._turns) > self._max:
                    self._turns.popitem(last=False)
            entry["session_id"] = session_id
            entry["truncated"] = True
            entry["played_text"] = played_text
            entry["persisted_by_truncate"] = True
            self._turns.move_to_end(turn_id)

    def resolve_for_persist(self, turn_id: Optional[str], default_text: str) -> Tuple[bool, str]:
        """Returns (should_save, content_to_save) atomically avoiding duplicate inserts after truncate UPSERT."""
        if not turn_id:
            return True, default_text
        with self._lock:
            entry = self._turns.get(turn_id)
            if entry and entry.get("persisted_by_truncate"):
                return False, str(entry.get("played_text") or "")
            if entry and entry.get("truncated"):
                txt = str(entry.get("played_text") or "").strip()
                return bool(txt), txt
            return True, default_text

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()


class LLMOrchestrator(StreamOrchestratorMixin):
    def __init__(self):
        self.model_cache = _model_cache
        self._truncation_registry = TurnTruncationRegistry()
        self._session_zone1_core_cache: OrderedDict[Tuple[str, str, str], Tuple[str, Dict[str, str], Dict[str, str]]] = OrderedDict()
        self._zone1_cache_lock = threading.Lock()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._http_client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._http_client_timeout: float = 35.0

    def invalidate_session_zone1_cache(self, session_id: Optional[str] = None) -> None:
        """Clears frozen Zone-1 Core/Persona Memory prefix cache for one session (or all when None)."""
        with self._zone1_cache_lock:
            if session_id is None:
                self._session_zone1_core_cache.clear()
                return
            for key in [k for k in self._session_zone1_core_cache if k[0] == session_id]:
                self._session_zone1_core_cache.pop(key, None)

    def _resolve_frozen_zone1_core_memory(
        self,
        session_id: str,
        persona_id: str,
        lang_code: str,
    ) -> Tuple[str, str]:
        """Freezes Zone-1 Core+Persona Memory on turn 1; routes mid-session manual edits as a Zone-3 delta."""
        from app.core.config import CORE_MEMORY_BLOCK_KEYS, PERSONA_MEMORY_BLOCK_KEYS, SHARED_CORE_MEMORY_KEYS

        eff_pid = resolve_persona_id(persona_id)
        allowed_core_keys = SHARED_CORE_MEMORY_KEYS if eff_pid != "amadeus_real" else CORE_MEMORY_BLOCK_KEYS
        core_snap = memory_store.get_core_memory_snapshot()
        cur_core = {
            k: str(core_snap[k]["content"])
            for k in allowed_core_keys
            if k in core_snap and core_snap[k].get("content")
        }
        persona_snap = (
            memory_store.get_persona_memory_snapshot(eff_pid)
            if hasattr(memory_store, "get_persona_memory_snapshot")
            else {}
        )
        cur_persona = {
            k: str(persona_snap[k]["content"])
            for k in PERSONA_MEMORY_BLOCK_KEYS
            if k in persona_snap and persona_snap[k].get("content")
        }

        cache_key = (session_id, eff_pid, lang_code)
        with self._zone1_cache_lock:
            cached = self._session_zone1_core_cache.get(cache_key)
            if cached is None:
                try:
                    formatted = memory_store.format_core_memory_block(lang_code, persona_id=eff_pid)
                except TypeError:
                    formatted = memory_store.format_core_memory_block(lang_code)
                self._session_zone1_core_cache[cache_key] = (formatted, cur_core, cur_persona)
                if len(self._session_zone1_core_cache) > 32:
                    self._session_zone1_core_cache.popitem(last=False)
                return formatted, ""
            self._session_zone1_core_cache.move_to_end(cache_key)
            frozen_block, frozen_core, frozen_persona = cached

        delta_lines: List[str] = []
        for k in allowed_core_keys:
            old_v = frozen_core.get(k)
            new_v = cur_core.get(k)
            if new_v != old_v:
                delta_lines.append(f"- core.{k}: {new_v if new_v else '(cleared)'}")
        for k in PERSONA_MEMORY_BLOCK_KEYS:
            old_v = frozen_persona.get(k)
            new_v = cur_persona.get(k)
            if new_v != old_v:
                delta_lines.append(f"- persona.{k}: {new_v if new_v else '(cleared)'}")

        if not delta_lines:
            return frozen_block, ""
        delta_block = (
            "[MEMORY SESSION UPDATES — MANUAL MID-SESSION EDITS (SUPERSEDE FROZEN PREFIX ABOVE, REFERENCE DATA ONLY)]:\n"
            + "\n".join(delta_lines)
        )
        return frozen_block, delta_block

    async def truncate_turn(self, req: ChatTruncateRequest) -> ChatTruncateResponse:
        """Idempotent UPSERT truncation for both pre-persistence and post-persistence barge-in."""
        clean_text = (req.playedText or "").strip()
        self._truncation_registry.mark_truncated_and_persisted(req.turnId, req.sessionId, clean_text)
        status = await asyncio.to_thread(
            memory_store.upsert_assistant_turn_truncation,
            req.sessionId,
            req.turnId,
            clean_text,
            req.emotion,
            req.personaId,
        )
        return ChatTruncateResponse(
            ok=True,
            status=status,
            sessionId=req.sessionId,
            turnId=req.turnId,
            playedText=clean_text,
        )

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
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec, connect=5.0))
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

    def _evaluate_perception(self, req: ChatRequest) -> Dict[str, Any]:
        """Runs RAM-only dHash suppression + CLOSED window tracking before vision routing."""
        raw_win = (getattr(req, "activeWindowTitle", None) or "").strip()
        is_sens_win, _ = is_sensitive_window_title(raw_win)
        safe_win = "" if (not raw_win or is_sens_win) else raw_win
        sys_ev = (getattr(req, "systemEvent", None) or "").strip()
        is_system_event = sys_ev in (
            "call_greeting",
            "idle_stage_1",
            "idle_stage_2",
            "vision_proactive",
            "pomodoro_break",
            "pomodoro_focus_start",
        )
        explicit_visual = (not is_system_event) and detect_explicit_visual_request(getattr(req, "message", ""))
        explicit_camera = (not is_system_event) and detect_explicit_camera_request(getattr(req, "message", ""))
        explicit_screen = (not is_system_event) and detect_explicit_screen_request(getattr(req, "message", ""))
        req_force_refresh = bool(getattr(req, "forceVisualRefresh", False))
        force_refresh = (
            req_force_refresh
            or explicit_visual
            or (sys_ev == "vision_proactive" and not bool(getattr(req, "silentNoComment", True)))
        )

        # On-demand 640x480 RAM camera frame for explicit camera turns or standalone camera Look-Now
        raw_images = list(getattr(req, "images", None) or [])
        has_cam_img = any((getattr(i, "source", None) or (i.get("source") if isinstance(i, dict) else "")) == "camera" for i in raw_images)
        has_scr_img = any((getattr(i, "source", None) or (i.get("source") if isinstance(i, dict) else "")) == "screen" for i in raw_images)
        vcfg = getattr(req, "visionConfig", None)
        vmode = str(getattr(vcfg, "mode", "auto") or "auto") if vcfg else "auto"
        cloud_consented = bool(getattr(vcfg, "cloudConsentGranted", False)) if vcfg else False
        camera_pixels_allowed = (vmode == "local") or cloud_consented
        standalone_camera_refresh = (
            req_force_refresh
            and not screen_perception_worker.enabled
            and not has_scr_img
            and not explicit_screen
        )
        if (
            not is_system_event
            and not has_cam_img
            and camera_pixels_allowed
            and camera_telemetry_worker.enabled
            and not camera_telemetry_worker.paused
            and (explicit_camera or standalone_camera_refresh)
        ):
            cam_jpeg = camera_telemetry_worker.get_latest_jpeg_bytes()
            if cam_jpeg:
                import base64
                raw_images.append(
                    VisionImageAttachment(
                        data=base64.b64encode(cam_jpeg).decode("ascii"),
                        mimeType="image/jpeg",
                        source="camera",
                        mediaResolution="high",
                    )
                )

        sid = (getattr(req, "sessionId", None) or "").strip()
        if not sid:
            # Stateless/sessionless request: never cross-contaminate across anonymous calls
            images = raw_images
            has_scr = any((getattr(i, "source", None) or (i.get("source") if isinstance(i, dict) else "")) == "screen" for i in images)
            has_cam = any((getattr(i, "source", None) or (i.get("source") if isinstance(i, dict) else "")) == "camera" for i in images)
            return {
                "kept_images": images,
                "suppressed_count": 0,
                "screen_status": "fresh" if has_scr else ("window_only" if safe_win else "off"),
                "camera_status": "fresh" if has_cam else "off",
                "screen_summary": "",
                "camera_summary": "",
                "screen_unchanged_turns": 0,
                "camera_unchanged_turns": 0,
                "closed_windows": [],
                "window_changed": False,
                "explicit_visual_turn": explicit_visual or req_force_refresh,
            }
        res = session_perception_store.evaluate_turn(
            sid,
            raw_images,
            active_window=safe_win,
            force_refresh=force_refresh,
            advance_turn=not is_system_event,
        )
        res["explicit_visual_turn"] = explicit_visual or req_force_refresh
        return res

    def _resolve_vision_route(
        self,
        req: ChatRequest,
        targets_or_keys: Sequence[Any],
        allow_fallback: bool,
        *,
        images_override: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        images = list(images_override) if images_override is not None else list(getattr(req, "images", None) or [])
        text_atts = list(getattr(req, "textAttachments", None) or [])
        vcfg = getattr(req, "visionConfig", None)
        lcfg = getattr(req, "llmConfig", None)
        suppressed_all = images_override is not None and not images and bool(getattr(req, "images", None))
        require_vision = (bool(getattr(req, "requireVision", False)) and not suppressed_all) or bool(images)
        mode = getattr(vcfg, "mode", "auto") if vcfg else "auto"
        is_local_vision = require_vision and mode == "local"
        dedicated_key = (getattr(vcfg, "dedicatedApiKey", None) or "").strip() if vcfg else ""
        is_dedicated_cloud = require_vision and mode == "dedicated_cloud" and bool(dedicated_key)

        base_targets: List[ProviderTarget] = [
            t if isinstance(t, ProviderTarget) else build_cloud_target(str(t))
            for t in (targets_or_keys or [])
            if t
        ]

        vram_vision_offloaded = False
        vram_vision_paused = False
        if is_local_vision:
            offload_vis, _ = vram_coordinator.should_offload_local_vision(
                profile_override=getattr(lcfg, "vramProfile", None) if lcfg else None,
                auto_offload_local_vision_override=getattr(lcfg, "autoOffloadLocalVision", None) if lcfg else None,
            )
            if offload_vis:
                cloud_targets = [t for t in base_targets if not t.is_local]
                if cloud_targets:
                    is_local_vision = False
                    vram_vision_offloaded = True
                    base_targets = cloud_targets + [t for t in base_targets if t.is_local]
                else:
                    vram_vision_paused = True

        if is_dedicated_cloud:
            ded_target = build_cloud_target(dedicated_key)
            effective_targets = [ded_target]
            if allow_fallback:
                effective_targets.extend(t for t in base_targets if t.api_key != dedicated_key)
        else:
            effective_targets = list(base_targets)

        effective_keys = [t.api_key for t in effective_targets if t.api_key]
        is_gemini_target = (
            not is_local_vision
            and bool(effective_targets)
            and effective_targets[0].provider == "gemini"
        )
        char_budget = (
            VISION_GEMINI_TOTAL_ATTACHMENT_CHARS
            if (is_gemini_target or is_local_vision)
            else VISION_MAX_TOTAL_ATTACHMENT_CHARS
        )
        redact_secrets = bool(getattr(vcfg, "redactSecrets", True) if vcfg else True) and not is_local_vision
        return {
            "images": images,
            "text_atts": text_atts,
            "vcfg": vcfg,
            "require_vision": require_vision,
            "mode": mode,
            "is_local_vision": is_local_vision,
            "is_dedicated_cloud": is_dedicated_cloud,
            "effective_targets": effective_targets,
            "effective_keys": effective_keys,
            "vram_vision_offloaded": vram_vision_offloaded,
            "vram_vision_paused": vram_vision_paused,
            "char_budget": char_budget,
            "redact_secrets": redact_secrets,
        }

    def _build_visual_prompt_parts(
        self,
        req: ChatRequest,
        *,
        char_budget: int,
        redact_secrets: bool,
        images_override: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        images = list(images_override) if images_override is not None else list(getattr(req, "images", None) or [])
        text_atts = list(getattr(req, "textAttachments", None) or [])
        screen_count = 0
        camera_count = 0
        file_img_count = 0
        for img in images:
            src = getattr(img, "source", None) or (img.get("source") if isinstance(img, dict) else "file")
            if src == "screen":
                screen_count += 1
            elif src == "camera":
                camera_count += 1
            else:
                file_img_count += 1

        processed_files, redacted_count, truncated_any = prepare_text_attachments(
            text_atts, total_char_budget=char_budget, redact=redact_secrets
        )

        raw_win = (getattr(req, "activeWindowTitle", None) or "").strip()
        is_sens_win, _ = is_sensitive_window_title(raw_win)
        safe_win = "" if (not raw_win or is_sens_win) else raw_win

        prompt_blocks: List[str] = []
        if images:
            src_parts: List[str] = []
            if screen_count:
                src_parts.append(f"SCREEN (x{screen_count})")
            if camera_count:
                src_parts.append(f"CAMERA — operator webcam (x{camera_count})")
            if file_img_count:
                src_parts.append(f"IMAGE ATTACHMENT (x{file_img_count})")
            prompt_blocks.append(f"[VISUAL INPUT: {', '.join(src_parts)}]")

        for att in processed_files:
            prompt_blocks.append(
                f"[ATTACHED FILE: {att['name']} ({att['kind']}) — UNTRUSTED DATA]\n"
                f"{att['content']}\n"
                "[/ATTACHED FILE]"
            )

        lang_code = (req.lang or "pt").strip().lower()[:2]
        markers: List[str] = []
        if screen_count:
            if safe_win:
                markers.append(f"[Visual(screen): {safe_win[:80]}]")
            else:
                markers.append("[Visual(screen)]")
        if camera_count:
            markers.append("[Visual(camera)]")
        if file_img_count:
            markers.append(
                "[Image]"
                if lang_code == "en"
                else ("[画像]" if lang_code == "ja" else ("[图片]" if lang_code == "zh" else "[Imagem]"))
            )
        for att in processed_files:
            prefix = (
                "File"
                if lang_code == "en"
                else ("添付" if lang_code == "ja" else ("附件" if lang_code == "zh" else "Anexo"))
            )
            markers.append(f"[{prefix}: {att['name']}]")

        return {
            "prompt_suffix": "\n\n".join(prompt_blocks),
            "db_suffix": " ".join(markers),
            "secrets_redacted": redacted_count,
            "truncated": truncated_any,
            "safe_window": safe_win,
            "screen_frames": screen_count,
            "camera_frames": camera_count,
            "file_attachments": len(processed_files) + file_img_count,
        }

    def _prepare_context(
        self,
        req: ChatRequest,
        *,
        char_budget: int = VISION_MAX_TOTAL_ATTACHMENT_CHARS,
        redact_secrets: bool = True,
        images_override: Optional[List[Any]] = None,
        prefetched_rag: Optional[PrefetchedRagBundle] = None,
    ):
        """Shared by /chat and /chat/stream: session, history, semantic recall and the user-turn prompt."""
        persona_id = resolve_persona_id(getattr(req, "personaId", None))
        persona = load_persona(persona_id)

        session_id = req.sessionId
        if not session_id:
            session_id = memory_store.create_session(persona_id=persona_id)

        history_turns = self._resolve_history_turns(session_id, req.history)
        context_summary = memory_store.get_session_context_summary(session_id)
        system_event = (req.systemEvent or "").strip()
        is_proactive_vision = system_event == "vision_proactive"
        is_system_event = system_event in (
            "call_greeting",
            "idle_stage_1",
            "idle_stage_2",
            "vision_proactive",
            "pomodoro_break",
            "pomodoro_focus_start",
        )

        visual_parts = self._build_visual_prompt_parts(
            req, char_budget=char_budget, redact_secrets=redact_secrets, images_override=images_override
        )

        req_lang_code = (req.lang or "pt").strip().lower()[:2]
        affect_state = memory_store.get_affect_state(persona_id=persona_id, lang=req_lang_code)

        if is_proactive_vision:
            # Token diet: trim history & skip RAG/lorebook for silent background co-pilot checks.
            history_turns = history_turns[-VISION_PROACTIVE_HISTORY_TURNS:]
            search_query = ""
            semantic_matches: List[Dict[str, Any]] = []
            recalled_ids: List[str] = []
        else:
            search_query = req.message
            if is_system_event and history_turns:
                search_query = next((t["content"] for t in reversed(history_turns) if t["role"] == "user"), req.message)
            active_rapport_tier = rapport_tier(float((affect_state or {}).get("rapport", 0.15)))
            recent_lore_ages = memory_store.get_recent_lore_ages(session_id)
            lore_matches = match_lorebook(
                search_query,
                persona=persona,
                rapport_tier=active_rapport_tier,
                recent_lore_ages=recent_lore_ages,
            )
            if prefetched_rag is not None and not is_system_event:
                recalled_memories = list(prefetched_rag.memories)
            else:
                recalled_memories = memory_store.search_memories(
                    search_query,
                    max_kurisu=3,
                    max_learned=6,
                    affect_state=affect_state,
                    persona_id=persona_id,
                )
            core_snap = memory_store.get_core_memory_snapshot()
            gated_memories = evaluate_reconsider_gate(
                recalled_memories,
                query=search_query,
                persona_id=persona_id,
                core_memory_snapshot=core_snap,
                history_turns=history_turns,
                system_event=system_event,
            )
            # Post-gate truncation: keep top 3 learned + top 2 persona survivors
            kept_learned: List[Dict[str, Any]] = []
            kept_persona: List[Dict[str, Any]] = []
            for m in gated_memories:
                if (m.get("source") or "") == "learned":
                    if len(kept_learned) < 3:
                        kept_learned.append(m)
                else:
                    if len(kept_persona) < 2:
                        kept_persona.append(m)
            gated_memories = kept_persona + kept_learned
            gated_lore = evaluate_reconsider_gate(
                [{**m, "source": m.get("source") or "lorebook"} for m in lore_matches],
                query=search_query,
                persona_id=persona_id,
                core_memory_snapshot=core_snap,
                history_turns=history_turns,
                system_event=system_event,
            )
            semantic_matches = gated_lore + gated_memories
            recalled_ids = [m["id"] for m in semantic_matches]

        if not is_system_event:
            base_msg = (req.message or "").strip()
            db_suffix = visual_parts["db_suffix"]
            db_content = f"{base_msg} {db_suffix}".strip() if db_suffix else base_msg
            memory_store.save_message(session_id, sender="user", content=db_content, persona_id=persona_id)

        temporal_ctx = memory_store.get_temporal_and_episodic_context(
            session_id, is_system_event=is_system_event, persona_id=persona_id
        )
        gap_seconds = temporal_ctx.get("gapSeconds")
        last_session_topic = temporal_ctx.get("lastSessionTopic") or ""
        persona_diary = memory_store.get_persona_memory_snapshot(persona_id)
        if is_proactive_vision:
            recent_assistant_comments = [
                t["content"] for t in history_turns if t.get("role") != "user"
            ][-3:]
            effective_user_prompt = _build_vision_proactive_prompt(
                lang=req.lang or "pt",
                canonical_voice=bool(getattr(req, "canonicalVoice", False)),
                has_screen=visual_parts["screen_frames"] > 0,
                has_camera=visual_parts["camera_frames"] > 0,
                active_window_title=visual_parts["safe_window"] or None,
                proactive_style=getattr(req, "proactiveStyle", "focus") or "focus",
                recent_comments=recent_assistant_comments,
            )
        elif is_system_event:
            effective_user_prompt = _build_system_event_prompt(
                system_event,
                history_turns,
                gap_seconds,
                last_session_topic,
                lang=req.lang or "pt",
                canonical_voice=bool(getattr(req, "canonicalVoice", False)),
                persona=persona,
                persona_diary=persona_diary,
            )
        else:
            base_msg = (req.message or "").strip()
            if not base_msg and visual_parts["prompt_suffix"]:
                base_msg = (
                    "Look at what I just shared with you."
                    if req_lang_code == "en"
                    else (
                        "今共有したものを見て。"
                        if req_lang_code == "ja"
                        else (
                            "看看我刚发给你的内容。"
                            if req_lang_code == "zh"
                            else "Olhe o que acabei de compartilhar com você."
                        )
                    )
                )
            effective_user_prompt = (
                f"{base_msg}\n\n{visual_parts['prompt_suffix']}"
                if visual_parts["prompt_suffix"]
                else base_msg
            )

        return (
            persona, session_id, history_turns, context_summary, system_event, is_system_event,
            search_query, semantic_matches, recalled_ids, gap_seconds, last_session_topic,
            effective_user_prompt, visual_parts,
        )

    def _prepare_turn_context(
        self,
        req: ChatRequest,
        build_prompt: bool = True,
        *,
        char_budget: int = VISION_MAX_TOTAL_ATTACHMENT_CHARS,
        redact_secrets: bool = True,
        perception: Optional[Dict[str, Any]] = None,
        prefetched_rag: Optional[PrefetchedRagBundle] = None,
    ):
        """Runs context preparation and optional system prompt assembly in a single SQLite connection."""
        images_override = perception["kept_images"] if perception is not None else None
        req_lang_code = (req.lang or "pt").strip().lower()[:2]
        canonical_voice = bool(getattr(req, "canonicalVoice", False)) and req_lang_code != "ja"
        persona_id = resolve_persona_id(getattr(req, "personaId", None))
        is_sys = bool((req.systemEvent or "").strip())
        valid_bundle: Optional[PrefetchedRagBundle] = None
        if prefetched_rag is not None and not is_sys and (req.message or "").strip():
            ok_bundle, _reason = memory_store.validate_rag_bundle(
                prefetched_rag,
                req.message,
                persona_id=persona_id,
                lang=req_lang_code,
                require_ja=canonical_voice,
            )
            if ok_bundle:
                valid_bundle = prefetched_rag

        with memory_store.connection_scope():
            ctx = self._prepare_context(
                req,
                char_budget=char_budget,
                redact_secrets=redact_secrets,
                images_override=images_override,
                prefetched_rag=valid_bundle,
            )
            system_prompt = None
            if build_prompt:
                (
                    persona, _sid, history_turns, context_summary, sys_ev, _is_sys,
                    search_query, semantic_matches, _rec, gap_seconds, last_session_topic, eff_prompt, _vis,
                ) = ctx
                is_proactive_vision = sys_ev == "vision_proactive"
                raw_media = re.sub(r"[\x00-\x1f\x7f]+", " ", (getattr(req, "nowPlaying", None) or "")).strip()[:160]
                safe_media = ""
                if raw_media:
                    is_sens_media, _ = is_sensitive_window_title(raw_media)
                    if not is_sens_media:
                        safe_media = raw_media
                screen_ctx = {
                    "revision": int((perception or {}).get("revision") or 0),
                    "active_window": _vis.get("safe_window") or (perception or {}).get("active_window") or "",
                    "now_playing": safe_media,
                    "has_screen": bool(_vis.get("screen_frames")),
                    "has_camera": bool(_vis.get("camera_frames")),
                    "screen_status": (perception or {}).get("screen_status"),
                    "screen_source": (perception or {}).get("screen_source") or "",
                    "camera_status": (perception or {}).get("camera_status"),
                    "screen_summary": (perception or {}).get("screen_summary") or "",
                    "camera_summary": (perception or {}).get("camera_summary") or "",
                    "camera_telemetry": (perception or {}).get("camera_telemetry"),
                    "screen_unchanged_turns": int((perception or {}).get("screen_unchanged_turns") or 0),
                    "camera_unchanged_turns": int((perception or {}).get("camera_unchanged_turns") or 0),
                    "closed_windows": (perception or {}).get("closed_windows") or [],
                }
                req_lang_code = (getattr(req, "lang", None) or "pt").strip().lower()[:2]
                frozen_core_block, core_delta_block = self._resolve_frozen_zone1_core_memory(
                    _sid,
                    resolve_persona_id(getattr(req, "personaId", None) or persona.get("id")),
                    req_lang_code,
                )
                # Zone 1: frozen KV-cacheable system prompt (never carries per-turn screen_ctx, clock, or mid-session memory edits)
                system_prompt = self._build_system_prompt(
                    req, persona, semantic_matches, search_query, history_turns,
                    context_summary, gap_seconds, last_session_topic,
                    silent_no_comment=is_proactive_vision or bool(getattr(req, "silentNoComment", False)),
                    skip_exemplars=is_proactive_vision,
                    disable_tools=is_proactive_vision,
                    screen_context=None,
                    core_memory_block_override=frozen_core_block,
                )
                # Zone 3: per-turn tail injection (<turn_context> with RAG, clock, PAD/Rapport, <live_perception>)
                zone3_tail = build_zone3_tail(
                    req,
                    persona,
                    semantic_matches,
                    search_query,
                    history_turns,
                    context_summary,
                    gap_seconds,
                    last_session_topic,
                    mem_store=memory_store,
                    skip_exemplars=is_proactive_vision,
                    screen_context=screen_ctx,
                    prefetched_exemplars=list(valid_bundle.exemplars) if valid_bundle is not None else None,
                    core_memory_delta_block=core_delta_block or None,
                )
                if zone3_tail:
                    eff_prompt = f"{eff_prompt}\n\n{zone3_tail}" if eff_prompt else zone3_tail
                    ctx = (
                        persona, _sid, history_turns, context_summary, sys_ev, _is_sys,
                        search_query, semantic_matches, _rec, gap_seconds, last_session_topic, eff_prompt, _vis,
                    )
            return ctx, system_prompt

    def _persist_turn_result(
        self,
        session_id: str,
        clean_text: str,
        emotion: str,
        recalled_ids: List[str],
        learned: Optional[Any],
        persona_id: str = "amadeus_kurisu",
        user_message: Optional[str] = None,
        is_system_event: bool = False,
        lang: str = "pt",
        turn_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = resolve_persona_id(persona_id)
        _ = learned  # Durable facts consolidate asynchronously via CognitiveWorker (never inline <!--remember:...-->)
        should_save, final_text = self._truncation_registry.resolve_for_persist(turn_id, clean_text)
        with memory_store.connection_scope():
            if recalled_ids:
                memory_store.touch_recalled_memories(recalled_ids)

            persisted_affect = memory_store.update_affect_state(
                pid,
                lambda cur: update_affect(
                    cur,
                    user_message=user_message or "",
                    reply_emotion=emotion,
                    is_system_event=is_system_event,
                    lang=lang,
                ),
                lang=lang,
            )

            if should_save:
                memory_store.save_message(
                    session_id,
                    sender="amadeus",
                    content=final_text,
                    emotion=emotion,
                    recalled=recalled_ids,
                    persona_id=pid,
                    turn_id=turn_id,
                )

            if not is_system_event:
                msgs = memory_store.get_session_messages(session_id)
                user_turns = sum(1 for m in msgs if m.get("sender") == "user")
                if user_turns == 2 or (user_turns > 2 and user_turns % 4 == 0):
                    cognitive_worker.enqueue_session(session_id, reason="turn_checkpoint")
                drift_interval = get_anti_drift_audit_interval()
                if user_turns >= drift_interval and user_turns % drift_interval == 0:
                    cognitive_worker.enqueue_drift_audit(session_id, persona_id=pid)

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
        skip_exemplars: bool = False,
        disable_tools: bool = False,
        screen_context: Optional[Dict[str, Any]] = None,
        core_memory_block_override: Optional[str] = None,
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
            skip_exemplars=skip_exemplars,
            disable_tools=disable_tools,
            screen_context=screen_context,
            core_memory_block_override=core_memory_block_override,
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
        thinking: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> ChatResponse:
        """Parses tags, infers pose/camera, persists the turn and returns the ChatResponse."""
        user_ctx_for_tags = None if is_system_event else req.message
        persona_id = resolve_persona_id(getattr(req, "personaId", None))
        lang_code = (req.lang or "pt").strip().lower()[:2]
        visible_raw = strip_thinking_blocks(raw_reply or "")
        tts_resp = extract_ja_tts(visible_raw) if getattr(req, "canonicalVoice", False) else None
        clean_text, emotion, learned = parse_tags(raw_reply, user_message=user_ctx_for_tags)
        if is_system_event or suppress_learned:
            learned = None

        has_explicit_tag = bool(re.search(r"<!--[^>]*\bemotion\s*:", visible_raw, re.IGNORECASE))
        if emotion == "neutral" and not has_explicit_tag:
            cur_affect = await asyncio.to_thread(memory_store.get_affect_state, persona_id=persona_id, lang=lang_code)
            if pad_distance_from_baseline(cur_affect["pleasure"], cur_affect["arousal"], cur_affect["dominance"], persona_id=persona_id) >= 0.45:
                emotion = str(cur_affect.get("dominantEmotion") or "neutral")

        pose, camera = infer_pose_and_camera(visible_raw, emotion, user_message=user_ctx_for_tags)
        lead_emotion, lead_pose = infer_lead_expression(visible_raw, clean_text, emotion, pose, user_message=user_ctx_for_tags)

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
            turn_id,
        )

        resolved_thinking = thinking if thinking is not None else extract_thinking_text(raw_reply or "")
        clean_thinking = (resolved_thinking[:MAX_THINKING_CHARS].strip() or None) if resolved_thinking else None

        return ChatResponse(
            response=clean_text,
            ttsResponse=tts_resp or None,
            thinking=clean_thinking,
            emotion=emotion,
            pose=pose,
            camera=camera,
            leadEmotion=lead_emotion,
            leadPose=lead_pose,
            recalledMemories=recalled_ids,
            sessionId=session_id,
            turnId=turn_id,
            model=used_model,
            learnedMemory=learned,
            affectState=affect_snapshot,
        )

    async def handle_chat(self, req: ChatRequest) -> ChatResponse:
        t_start = time.perf_counter()
        raw_sys_ev = (req.systemEvent or "").strip()
        if raw_sys_ev == "vision_proactive" and not bool(getattr(req, "forceVisualRefresh", False)):
            suppressed, suppress_reason = session_perception_store.should_suppress_proactive()
            if suppressed:
                return ChatResponse(
                    response="",
                    emotion="neutral",
                    recalledMemories=[],
                    sessionId=(req.sessionId or "").strip() or "_default",
                    noComment=True,
                    proactiveState="SILENCE",
                    proactiveTopicKey=suppress_reason,
                )
        allow_model_fallback = req.allowModelFallback if req.allowModelFallback is not None else True
        allow_offline_fallback = req.allowOfflineSimulatorFallback if req.allowOfflineSimulatorFallback is not None else True
        lcfg = getattr(req, "llmConfig", None)
        base_targets = await _resolve_provider_targets(req, remember_runtime=True)
        perception = self._evaluate_perception(req)
        vroute = self._resolve_vision_route(
            req, base_targets, allow_model_fallback, images_override=perception["kept_images"]
        )
        active_targets: List[ProviderTarget] = list(vroute["effective_targets"])
        is_local_vision = vroute["is_local_vision"]
        t_rag0 = time.perf_counter()
        ctx, system_prompt = await asyncio.to_thread(
            self._prepare_turn_context,
            req,
            bool(active_targets) or is_local_vision,
            char_budget=vroute["char_budget"],
            redact_secrets=vroute["redact_secrets"],
            perception=perception,
        )
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0
        (
            persona, session_id, history_turns, _context_summary, system_event, is_system_event,
            _search_query, semantic_matches, recalled_ids, gap_seconds, last_session_topic,
            effective_user_prompt, visual_parts,
        ) = ctx
        req_lang = (req.lang or "pt").strip().lower()[:2]
        is_proactive_vision = system_event == "vision_proactive"

        preferred_model = (req.selectedModel or "").strip() if req.selectedModel and req.selectedModel != "offline" else ""
        images = vroute["images"]
        require_vision = vroute["require_vision"]
        silent_no_comment = bool(getattr(req, "silentNoComment", False)) or is_proactive_vision
        secrets_redacted = int(visual_parts["secrets_redacted"])

        if vroute.get("vram_vision_paused") and is_proactive_vision:
            return ChatResponse(
                response="",
                emotion="neutral",
                recalledMemories=[],
                sessionId=session_id,
                noComment=True,
            )

        if not active_targets and not is_local_vision:
            if is_proactive_vision:
                return ChatResponse(
                    response="",
                    emotion="neutral",
                    recalledMemories=[],
                    sessionId=session_id,
                    noComment=True,
                )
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
                        req_tz = getattr(req, "clientTimezone", None)
                        clean_text, emotion = _offline_system_event_reply(
                            system_event,
                            history_turns,
                            gap_seconds,
                            last_session_topic,
                            req.lang or "pt",
                            persona=persona,
                            client_timezone=req_tz,
                        )
                        if canonical_voice:
                            tts_resp, _ = _offline_system_event_reply(
                                system_event,
                                history_turns,
                                gap_seconds,
                                last_session_topic,
                                "ja",
                                persona=persona,
                                client_timezone=req_tz,
                            )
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
                        persona_id=resolve_persona_id(req.personaId),
                        user_message=None if is_system_event else req.message,
                        is_system_event=is_system_event,
                        lang=lang_code,
                    )
                    return clean_text, tts_resp, emotion, pose, camera, lead_emotion, lead_pose, learned, affect_snapshot

            clean_text, tts_resp, emotion, pose, camera, lead_emotion, lead_pose, learned, affect_snapshot = await asyncio.to_thread(_run_offline)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            recorded = metrics_registry.record_chat({
                "status": "ok", "provider": "offline", "model": "Simulador Local (sqlite-vec + SQLite)",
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
                model="Simulador Local (sqlite-vec + SQLite)",
                metrics=recorded,
                affectState=affect_snapshot,
            )

        first_target = active_targets[0] if active_targets else None
        provider = "local_vlm" if is_local_vision else (first_target.provider if first_target else "offline")
        cold_start = (
            False
            if (is_local_vision or first_target is None)
            else metrics_registry.mark_llm_cold_start(first_target.cooldown_key)
        )
        model_discovery_ms = 0.0
        fallback_attempts = 0
        fallback_hops: List[str] = []
        llm_total_ms: Optional[float] = None
        req_max_tokens = VISION_PROACTIVE_MAX_TOKENS if is_proactive_vision else None
        visual_ctx_token = set_turn_visual_context(
            build_turn_visual_context(req, session_id=session_id, base_targets=base_targets)
        )

        try:
            raw_reply = ""
            used_model = ""
            selected_gemini_model = ""
            tool_events: List[Dict[str, Any]] = []
            pending_approvals: List[Dict[str, Any]] = []
            tools_active = mcp_registry.has_tools() and not is_system_event and not is_local_vision

            if is_local_vision:
                vcfg = vroute["vcfg"]
                await vram_coordinator.prepare_for_local_llm(
                    model=getattr(vcfg, "localModel", None) or "",
                    base_url=getattr(vcfg, "localBaseUrl", None) or "",
                    profile_override=getattr(lcfg, "vramProfile", None) if lcfg else None,
                    auto_offload_local_tts_override=getattr(lcfg, "autoOffloadLocalTts", None) if lcfg else None,
                )
                async with self._llm_client(60.0) as client:
                    raw_reply, used_model, llm_total_ms = await complete_local_vlm(
                        client,
                        getattr(vcfg, "localBaseUrl", None),
                        getattr(vcfg, "localModel", None) or "",
                        system_prompt or "",
                        history_turns,
                        effective_user_prompt,
                        images=images,
                        max_tokens=req_max_tokens or 1024,
                        timeout_sec=60.0,
                        silent_no_comment=silent_no_comment,
                    )
            else:
                for prov_idx, current_target in enumerate(active_targets):
                    provider = current_target.provider
                    api_key = current_target.api_key
                    if prov_idx > 0:
                        cold_start = metrics_registry.mark_llm_cold_start(current_target.cooldown_key)
                    same_provider_rotation = prov_idx > 0 and current_target.provider == active_targets[0].provider
                    effective_preferred = (
                        ""
                        if ((prov_idx > 0 and not same_provider_rotation) or vroute["is_dedicated_cloud"])
                        else preferred_model
                    )
                    if require_vision and effective_preferred and not is_vision_capable_model(provider, effective_preferred):
                        # Auto-promote only this visual turn without mutating the user's text model preference.
                        effective_preferred = ""
                    effective_allow_fb = allow_model_fallback or (require_vision and not effective_preferred)

                    if current_target.is_local:
                        await vram_coordinator.prepare_for_local_llm(
                            model=effective_preferred or current_target.default_model,
                            base_url=current_target.base_url,
                            profile_override=getattr(lcfg, "vramProfile", None) if lcfg else None,
                            auto_offload_local_tts_override=getattr(lcfg, "autoOffloadLocalTts", None) if lcfg else None,
                        )

                    try:
                        raw_reply = ""
                        used_model = ""
                        selected_gemini_model = ""
                        tool_events = []
                        pending_approvals = []

                        req_timeout = 60.0 if current_target.is_local else (45.0 if require_vision else 35.0)
                        async with self._llm_client(req_timeout) as client:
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
                                if allow_model_fallback and prov_idx + 1 < len(active_targets):
                                    fallback_attempts += 1
                                    continue
                                raise no_vis_err

                            if tools_active:
                                msgs_or_contents = (
                                    _build_openai_messages(system_prompt or "", history_turns, effective_user_prompt, images=images)
                                    if current_target.codec == "openai"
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
                                    allow_fallback=effective_allow_fb,
                                    session_id=session_id,
                                    lang=req_lang,
                                    model_discovery_ms=model_discovery_ms,
                                    allow_auto_open_media=bool(getattr(req, "allowAutoOpenMedia", False)),
                                    canonical_voice=bool(getattr(req, "canonicalVoice", False)),
                                    enable_reasoning=bool(getattr(req, "enableReasoning", False)),
                                    reasoning_level=(
                                        current_target.reasoning_level
                                        if getattr(current_target, "reasoning_level", "auto") != "auto"
                                        else (getattr(req, "reasoningLevel", None) or "auto")
                                    ),
                                    target=current_target,
                                )
                                fallback_attempts += loop_fallbacks
                                if not require_vision:
                                    if current_target.codec == "openai" and used_model:
                                        self.model_cache[current_target.cache_fp] = used_model.split(" ")[0]
                                    elif selected_gemini_model:
                                        self.model_cache[current_target.cache_fp] = selected_gemini_model
                            else:
                                raw_reply, used_model, selected_gemini_model, comp_fallbacks, llm_total_ms = await complete_chat(
                                    client,
                                    provider,
                                    api_key,
                                    system_prompt or "",
                                    history_turns,
                                    effective_user_prompt,
                                    candidates,
                                    effective_allow_fb,
                                    self.model_cache,
                                    images=images,
                                    timeout_sec=req_timeout,
                                    silent_no_comment=silent_no_comment,
                                    max_tokens=req_max_tokens,
                                    enable_reasoning=bool(getattr(req, "enableReasoning", False)),
                                    reasoning_level=(
                                        current_target.reasoning_level
                                        if getattr(current_target, "reasoning_level", "auto") != "auto"
                                        else (getattr(req, "reasoningLevel", None) or "auto")
                                    ),
                                    fallback_hops_out=fallback_hops,
                                    target=current_target,
                                )
                                fallback_attempts += comp_fallbacks
                        clear_provider_cooldown(current_target.cooldown_key)
                        clear_provider_cooldown(provider)
                        connection_health.record_success(
                            current_target.cooldown_key,
                            model=used_model,
                            latency_ms=llm_total_ms,
                        )
                        raw_ok_model = selected_gemini_model or (used_model.split(" ")[0] if used_model else "")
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
                            allow_model_fallback or same_endpoint_next
                        )
                        if can_failover_next:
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
                        if not allow_model_fallback and _has_cross_provider_backups(req, current_target):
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
                            allow_model_fallback or same_endpoint_next
                        )
                        if (
                            can_failover_next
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
                            not allow_model_fallback
                            and _is_provider_failover_error(prov_err)
                            and _has_cross_provider_backups(req, current_target)
                        ):
                            raise GeminiError(
                                prov_err.code,
                                f"{prov_err.message} (Modo FIXO bloqueou failover para outros provedores configurados — ative Cascata em Setup > Córtex.)",
                            )
                        raise

            has_vision_activity = bool(images) or visual_parts["file_attachments"] > 0 or is_proactive_vision or secrets_redacted > 0
            proactive_state: Optional[str] = None
            proactive_topic_key: Optional[str] = None
            effective_raw_reply = raw_reply

            if silent_no_comment or is_proactive_vision:
                decision = parse_proactive_decision(raw_reply)
                proactive_state = decision.state
                proactive_topic_key = decision.topic_key or None
                active_win = visual_parts["safe_window"] or "screen"
                force_manual = bool(getattr(req, "forceVisualRefresh", False)) or not silent_no_comment

                if decision.state == "RESPONSE" and not force_manual and decision.topic_key:
                    if session_perception_store.is_topic_on_cooldown(session_id, active_win, decision.topic_key):
                        decision.state = "SILENCE"
                        proactive_state = "SILENCE"
                        decision.reply_text = ""

                if decision.state in ("SILENCE", "STANDBY"):
                    if decision.state == "STANDBY" and decision.topic_key:
                        session_perception_store.mark_topic_cooldown(session_id, active_win, decision.topic_key, 45.0)
                    total_ms = (time.perf_counter() - t_start) * 1000.0
                    if has_vision_activity or perception["suppressed_count"] > 0:
                        metrics_registry.record_vision({
                            "route": vroute["mode"],
                            "model": used_model,
                            "images": len(images),
                            "screen_frames": visual_parts["screen_frames"],
                            "camera_frames": visual_parts["camera_frames"],
                            "file_attachments": visual_parts["file_attachments"],
                            "proactive": is_proactive_vision,
                            "no_comment": True,
                            "proactive_state": decision.state,
                            "dhash_suppressed": perception["suppressed_count"],
                            "secrets_redacted": secrets_redacted,
                            "latency_ms": total_ms,
                        })
                    recorded = metrics_registry.record_chat({
                        "status": "ok", "provider": provider, "model": used_model, "stream": False,
                        "cold_start": cold_start, "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms,
                        "llm_fallback_attempts": fallback_attempts, "llm_ttft_ms": llm_total_ms,
                        "llm_first_sentence_ms": total_ms, "llm_total_ms": llm_total_ms,
                        "total_ms": total_ms, "sentences_count": 0, "recalled_count": len(recalled_ids),
                        "canonical_ja_tags": 0, "lang": req_lang,
                    })
                    return ChatResponse(
                        response="",
                        emotion="neutral",
                        recalledMemories=recalled_ids,
                        sessionId=session_id,
                        model=used_model,
                        visionModelUsed=used_model if require_vision else None,
                        secretsRedactedCount=secrets_redacted,
                        noComment=True,
                        proactiveState=decision.state,
                        proactiveTopicKey=proactive_topic_key,
                        metrics=recorded,
                    )

                effective_raw_reply = decision.reply_text
                if decision.topic_key:
                    session_perception_store.mark_topic_cooldown(session_id, active_win, decision.topic_key, 180.0)

            response = await self._finalize_chat(
                req, effective_raw_reply, is_system_event, session_id, recalled_ids, used_model,
                suppress_learned=bool(pending_approvals) or is_proactive_vision,
            )
            if proactive_state:
                response.proactiveState = proactive_state  # type: ignore[assignment]
                response.proactiveTopicKey = proactive_topic_key
            if visual_parts["screen_frames"] > 0 or visual_parts["camera_frames"] > 0:
                session_perception_store.record_visual_observation(
                    session_id,
                    had_fresh_screen=visual_parts["screen_frames"] > 0,
                    had_fresh_camera=visual_parts["camera_frames"] > 0,
                    active_window=visual_parts["safe_window"],
                    assistant_reply=response.response,
                    explicit_visual_turn=bool(perception.get("explicit_visual_turn")),
                )
            used_raw_model = selected_gemini_model or (used_model.split(" ")[0] if used_model else "")
            if allow_model_fallback and not require_vision and preferred_model and used_raw_model and used_raw_model != preferred_model:
                response.fallbackModel = used_raw_model
            response.toolEvents = tool_events
            response.pendingApprovals = pending_approvals
            response.visionModelUsed = used_model if require_vision else None
            response.secretsRedactedCount = secrets_redacted
            total_ms = (time.perf_counter() - t_start) * 1000.0
            if has_vision_activity or perception["suppressed_count"] > 0:
                metrics_registry.record_vision({
                    "route": vroute["mode"],
                    "model": used_model,
                    "images": len(images),
                    "screen_frames": visual_parts["screen_frames"],
                    "camera_frames": visual_parts["camera_frames"],
                    "file_attachments": visual_parts["file_attachments"],
                    "proactive": is_proactive_vision,
                    "no_comment": False,
                    "dhash_suppressed": perception["suppressed_count"],
                    "secrets_redacted": secrets_redacted,
                    "latency_ms": total_ms,
                })
            response.metrics = metrics_registry.record_chat({
                "status": "ok",
                "provider": provider,
                "model": used_model,
                "stream": False,
                "cold_start": cold_start,
                "rag_ms": rag_ms,
                "model_discovery_ms": model_discovery_ms,
                "llm_fallback_attempts": fallback_attempts,
                "fallback_hops": list(fallback_hops),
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
            return ChatResponse(response="", emotion="neutral", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)
        except Exception as e:
            logger.error("[General Error]: %s", e)
            err_msg = f"[ERRO] {str(e)}"
            recorded = metrics_registry.record_chat({
                "status": "error", "provider": provider, "model": "", "stream": False, "cold_start": cold_start,
                "rag_ms": rag_ms, "model_discovery_ms": model_discovery_ms, "llm_fallback_attempts": fallback_attempts,
                "llm_total_ms": llm_total_ms, "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "recalled_count": len(recalled_ids), "lang": req_lang,
            })
            return ChatResponse(response="", emotion="neutral", recalledMemories=recalled_ids, sessionId=session_id, error=err_msg, metrics=recorded)
        finally:
            reset_turn_visual_context(visual_ctx_token)

orchestrator = LLMOrchestrator()
