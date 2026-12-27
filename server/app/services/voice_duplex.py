"""Thin, fail-closed loopback WebSocket facade for full-duplex voice (/api/voice/ws).

Reuses LocalSTTService, SmartTurnDetector, PrefetchedRagBundle, and LLMOrchestrator.stream_chat()
without duplicating LLM/tool/memory orchestration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

from fastapi import WebSocket, WebSocketDisconnect

from app.db.hybrid_search import PrefetchedRagBundle
from app.db.memory_store import memory_store
from app.schemas.chat import ChatRequest, ChatTruncateRequest
from app.services.llm.orchestrator import orchestrator
from app.services.local_stt import LocalSTTService, is_hallucination_text, normalize_transcript_lore
from app.services.persona_service import resolve_persona_id
from app.services.sensors.media_sensor import is_media_playing_cached
from app.services.turn_detector import (
    MAX_PCM_BYTES as SMART_TURN_MAX_PCM_BYTES,
    pcm16le_bytes_to_float32,
    smart_turn_detector,
)
from app.services.vision.world_state import world_state_buffer
from app.services.wake_word_service import WakeStreamSession, wake_word_service

logger = logging.getLogger(__name__)

# Hard protocol limits (fail-closed)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174,"
    "http://localhost:8000,http://127.0.0.1:8000"
)
WS_MAX_CONCURRENT_SESSIONS = 4
WS_MAX_TEXT_FRAME_BYTES = 64 * 1024
WS_MAX_BINARY_FRAME_BYTES = 32 * 1024
WS_MAX_TURN_AUDIO_BYTES = 16000 * 2 * 30  # 30s @ 16 kHz PCM16LE mono (960,000 bytes)
WS_MAX_WAKE_PHRASES_CHARS = 256

# Speculative RAG gating (Option B: Moonshine EN only)
SPECULATIVE_MIN_AUDIO_BYTES = 16000 * 2 * 1  # >= 1.0 s of speech
SPECULATIVE_TAIL_AUDIO_BYTES = 16000 * 2 * 6  # trailing 6.0 s window
SPECULATIVE_THROTTLE_SEC = 0.60  # 550-650 ms window
SPECULATIVE_MIN_CHARS = 12
SPECULATIVE_MIN_TOKENS = 3

BACKCHANNEL_NOD_DURATION_MS = 420
BACKCHANNEL_ANTICIPATE_DURATION_MS = 150

_active_sessions_lock = threading.Lock()
_active_sessions_count = 0


def _get_allowed_origins() -> set[str]:
    """Honors explicit CORS_ORIGINS strictly (matching main.py), falling back to defaults only when unset."""
    raw = (os.environ.get("CORS_ORIGINS") or "").strip()
    source = raw if raw else DEFAULT_ALLOWED_ORIGINS
    return {o.strip().rstrip("/") for o in source.split(",") if o.strip()}


def _is_loopback_host(host: Optional[str]) -> bool:
    if not host:
        return False
    norm = host.strip().lower()
    if norm.startswith("::ffff:"):
        norm = norm[7:]
    return norm in LOOPBACK_HOSTS


def _is_origin_allowed(origin: Optional[str]) -> bool:
    clean = (origin or "").strip().rstrip("/")
    if not clean:
        return True
    return clean in _get_allowed_origins()


def _passes_speculative_rag_floor(text: str) -> bool:
    clean = (text or "").strip()
    if not clean or is_hallucination_text(clean):
        return False
    return len(clean) >= SPECULATIVE_MIN_CHARS or len(clean.split()) >= SPECULATIVE_MIN_TOKENS


class VoiceDuplexSession:
    """Per-connection full-duplex voice coordinator with strict bounds and guaranteed cleanup."""

    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self._send_lock = asyncio.Lock()

        # Session defaults (updated via session.config)
        self.session_id: str = ""
        self.persona_id: str = "amadeus_kurisu"
        self.lang: str = "pt"
        self.stt_engine: str = "auto"
        self.smart_turn_enabled: bool = True
        self.canonical_voice: bool = False
        self.media_playing_hint: bool = False
        self.wake_word_enabled: bool = False
        self.wake_word_phrases: str = "amadeus, kurisu"
        self.wake_word_window_sec: int = 15

        # Explicit audio stream state: standby NEVER acquires voice_busy
        self._audio_mode: str = "idle"  # "idle" | "wake_standby" | "utterance"
        self._wake_stream: Optional[WakeStreamSession] = None
        self._wake_active_phrases: tuple[str, ...] = ()

        # Active utterance / turn state
        self._turn_seq: int = 0
        self._audio_buf = bytearray()
        self._voice_busy_token: Optional[str] = None
        self._active_turn_id: Optional[str] = None
        self._active_turn_session_id: Optional[str] = None

        # Speculative Moonshine EN state
        self._spec_task: Optional[asyncio.Task[None]] = None
        self._spec_cancel = threading.Event()
        self._last_spec_at: float = 0.0
        self._last_spec_query: str = ""
        self._prefetched_bundle: Optional[PrefetchedRagBundle] = None

        # Active Smart Turn & LLM generation tasks
        self._turn_check_task: Optional[asyncio.Task[None]] = None
        self._gen_task: Optional[asyncio.Task[None]] = None
        self._gen_turn_seq: int = 0

    async def send_json(self, payload: Dict[str, Any]) -> None:
        async with self._send_lock:
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    def _acquire_voice_busy(self, reason: str = "ws_speech", ttl_sec: float = 15.0) -> None:
        if self._voice_busy_token is not None:
            world_state_buffer.end_voice_busy(self._voice_busy_token)
        self._voice_busy_token = world_state_buffer.begin_voice_busy(reason=reason, ttl_sec=ttl_sec)

    def _release_voice_busy(self) -> None:
        if self._voice_busy_token is not None:
            tok = self._voice_busy_token
            self._voice_busy_token = None
            world_state_buffer.end_voice_busy(tok)

    def _cancel_speculative(self) -> None:
        self._spec_cancel.set()
        if self._spec_task is not None and not self._spec_task.done():
            self._spec_task.cancel()
        self._spec_task = None

    async def _cancel_generation(self) -> None:
        task = self._gen_task
        self._gen_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def _cancel_turn_check(self) -> None:
        if self._turn_check_task is not None and not self._turn_check_task.done():
            self._turn_check_task.cancel()
        self._turn_check_task = None

    def _maybe_schedule_speculative(self) -> None:
        # Option B: ONLY lightweight moonshine EN runs windowed partial decode + speculative RAG.
        resolved = LocalSTTService.resolve_engine(lang=self.lang, requested_engine=self.stt_engine)
        if resolved != "moonshine":
            return
        if len(self._audio_buf) < SPECULATIVE_MIN_AUDIO_BYTES:
            return
        if self._spec_task is not None and not self._spec_task.done():
            return
        now = time.monotonic()
        if (now - self._last_spec_at) < SPECULATIVE_THROTTLE_SEC:
            return

        self._last_spec_at = now
        self._spec_cancel = threading.Event()
        cancel_ev = self._spec_cancel
        turn_seq = self._turn_seq
        tail_pcm = bytes(self._audio_buf[-SPECULATIVE_TAIL_AUDIO_BYTES:])
        self._spec_task = asyncio.create_task(
            self._run_speculative_partial(turn_seq, tail_pcm, cancel_ev),
            name=f"ws-spec-{turn_seq}",
        )

    async def _run_speculative_partial(
        self,
        turn_seq: int,
        pcm_bytes: bytes,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            res = await LocalSTTService.transcribe_pcm16(
                pcm_bytes,
                lang=self.lang,
                engine="moonshine",
                is_partial=True,
                cancel_event=cancel_ev,
            )
            if cancel_ev.is_set() or turn_seq != self._turn_seq:
                return
            partial_text = normalize_transcript_lore(str(res.get("text") or ""), lang=self.lang)
            if not partial_text:
                return
            await self.send_json(
                {
                    "type": "stt.partial",
                    "turnSeq": turn_seq,
                    "text": partial_text,
                    "engine": res.get("engine") or "moonshine",
                }
            )
            if not _passes_speculative_rag_floor(partial_text):
                return
            if partial_text.lower() == self._last_spec_query:
                return
            self._last_spec_query = partial_text.lower()

            req_lang = (self.lang or "en").strip().lower()[:2]
            req_ja = bool(self.canonical_voice) and req_lang != "ja"
            bundle = await asyncio.to_thread(
                memory_store.prepare_rag_bundle,
                partial_text,
                persona_id=resolve_persona_id(self.persona_id),
                lang=req_lang,
                require_ja=req_ja,
            )
            if not cancel_ev.is_set() and turn_seq == self._turn_seq:
                self._prefetched_bundle = bundle
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug("[VoiceWS] speculative partial error (non-fatal): %s", exc)

    def _reset_wake_stream(self) -> None:
        if self._wake_stream is not None:
            wake_word_service.close_stream_session(self._wake_stream)
            self._wake_stream = None
        self._wake_active_phrases = ()

    def _configure_wake_stream(self) -> Dict[str, Any]:
        self._reset_wake_stream()
        avail = wake_word_service.is_available()
        if not self.wake_word_enabled or not avail:
            if self._audio_mode == "wake_standby":
                self._audio_mode = "idle"
            return {
                "available": avail,
                "active": False,
                "standby": False,
                "backend": wake_word_service.backend.backend_name if avail else "fallback_text",
                "activePhrases": [],
            }

        media_playing = bool(self.media_playing_hint) or is_media_playing_cached()
        stream = wake_word_service.create_stream_session(
            self.wake_word_phrases,
            persona_id=self.persona_id,
            media_playing=media_playing,
        )
        if stream is None:
            if self._audio_mode == "wake_standby":
                self._audio_mode = "idle"
            return {
                "available": avail,
                "active": False,
                "standby": False,
                "backend": "fallback_text",
                "activePhrases": [],
            }

        self._wake_stream = stream
        self._wake_active_phrases = stream.active_phrases
        return {
            "available": True,
            "active": True,
            "standby": self._audio_mode == "wake_standby",
            "backend": wake_word_service.backend.backend_name,
            "activePhrases": list(stream.active_phrases),
        }

    async def _handle_binary(self, data: bytes) -> None:
        if len(data) > WS_MAX_BINARY_FRAME_BYTES:
            await self.send_json(
                {
                    "type": "error",
                    "code": "binary_frame_too_large",
                    "message": f"Binary PCM frame exceeds {WS_MAX_BINARY_FRAME_BYTES} bytes.",
                }
            )
            await self.ws.close(code=1009)
            raise WebSocketDisconnect(code=1009)
        if not data:
            return

        if self._audio_mode == "wake_standby":
            # Critical invariant: wake-word standby NEVER acquires voice_busy or buffers STT audio
            if self._wake_stream is None:
                return
            media_playing = bool(self.media_playing_hint) or is_media_playing_cached()
            detection = await asyncio.to_thread(
                wake_word_service.feed_pcm16,
                self._wake_stream,
                data,
                media_playing=media_playing,
            )
            if detection is not None and self._audio_mode == "wake_standby":
                self._audio_mode = "idle"
                await self.send_json(
                    {
                        "type": "wake.triggered",
                        "keyword": detection.keyword,
                        "rawPhrase": detection.raw_phrase,
                        "backend": detection.backend,
                        "windowSec": self.wake_word_window_sec,
                        "mediaCalibrated": detection.media_calibrated,
                        "ts": detection.timestamp,
                    }
                )
            return

        # Ignore stray binary frames arriving in "idle" (e.g. in-flight standby frames right after wake.triggered)
        if self._audio_mode != "utterance":
            return

        if self._voice_busy_token is None:
            self._acquire_voice_busy(reason="ws_speech", ttl_sec=15.0)
        self._audio_buf.extend(data)
        if len(self._audio_buf) > WS_MAX_TURN_AUDIO_BYTES:
            # Keep trailing 30 s window so RAM never grows unbounded
            del self._audio_buf[: len(self._audio_buf) - WS_MAX_TURN_AUDIO_BYTES]
        self._maybe_schedule_speculative()

    async def _handle_session_config(self, msg: Dict[str, Any]) -> None:
        wake_changed = False
        if msg.get("sessionId") is not None:
            self.session_id = str(msg.get("sessionId") or "").strip()
        if msg.get("personaId") is not None:
            next_pid = resolve_persona_id(str(msg.get("personaId") or ""))
            if next_pid != self.persona_id:
                self.persona_id = next_pid
                wake_changed = True
        if msg.get("lang") is not None:
            self.lang = str(msg.get("lang") or "pt").strip().lower()[:2] or "pt"
        if msg.get("sttEngine") is not None:
            self.stt_engine = str(msg.get("sttEngine") or "auto").strip().lower() or "auto"
        if msg.get("smartTurnEnabled") is not None:
            self.smart_turn_enabled = bool(msg.get("smartTurnEnabled"))
        if msg.get("canonicalVoice") is not None:
            self.canonical_voice = bool(msg.get("canonicalVoice"))
        if msg.get("mediaPlaying") is not None:
            self.media_playing_hint = bool(msg.get("mediaPlaying"))
        if msg.get("wakeWordEnabled") is not None:
            next_ww = bool(msg.get("wakeWordEnabled"))
            if next_ww != self.wake_word_enabled:
                self.wake_word_enabled = next_ww
                wake_changed = True
        if msg.get("wakeWordPhrases") is not None:
            next_phrases = str(msg.get("wakeWordPhrases") or "").strip()[:WS_MAX_WAKE_PHRASES_CHARS]
            if next_phrases != self.wake_word_phrases:
                self.wake_word_phrases = next_phrases
                wake_changed = True
        if msg.get("wakeWordWindowSec") is not None:
            try:
                self.wake_word_window_sec = max(5, min(60, int(msg.get("wakeWordWindowSec"))))
            except (TypeError, ValueError):
                pass

        if wake_changed or (self.wake_word_enabled and self._wake_stream is None):
            wake_info = await asyncio.to_thread(self._configure_wake_stream)
        else:
            avail = wake_word_service.is_available()
            wake_info = {
                "available": avail,
                "active": bool(self.wake_word_enabled and self._wake_stream is not None),
                "standby": self._audio_mode == "wake_standby",
                "backend": (
                    wake_word_service.backend.backend_name
                    if (avail and self._wake_stream is not None)
                    else ("fallback_text" if not avail else wake_word_service.backend.backend_name)
                ),
                "activePhrases": list(self._wake_active_phrases),
            }
        await self.send_json({"type": "session.configured", "ok": True, "wakeWord": wake_info})

    async def _handle_wake_standby(self, msg: Dict[str, Any]) -> None:
        active = bool(msg.get("active", True))
        if active:
            if self._wake_stream is None and self.wake_word_enabled:
                await asyncio.to_thread(self._configure_wake_stream)
            if self._wake_stream is not None:
                self._cancel_speculative()
                self._cancel_turn_check()
                self._audio_buf.clear()
                self._audio_mode = "wake_standby"
                # Release any lingering speech lease so Canal A/B remains completely free during standby
                self._release_voice_busy()
            else:
                self._audio_mode = "idle"
        else:
            if self._audio_mode == "wake_standby":
                self._audio_mode = "idle"
        await self.send_json(
            {
                "type": "wake.standby.ack",
                "active": self._audio_mode == "wake_standby",
                "backend": wake_word_service.backend.backend_name if self._wake_stream is not None else "fallback_text",
            }
        )

    async def _handle_vad_speech(self, msg: Dict[str, Any]) -> None:
        self._cancel_speculative()
        self._cancel_turn_check()
        self._audio_mode = "utterance"
        seq = msg.get("turnSeq")
        self._turn_seq = int(seq) if isinstance(seq, int) and seq > 0 else (self._turn_seq + 1)
        self._audio_buf.clear()
        self._last_spec_at = 0.0
        self._last_spec_query = ""
        self._prefetched_bundle = None
        self._acquire_voice_busy(reason="ws_speech", ttl_sec=15.0)

    async def _handle_vad_silence(self, msg: Dict[str, Any]) -> None:
        # Immediately abort speculative partial decode so it never competes with Smart Turn or final decode
        self._cancel_speculative()
        self._cancel_turn_check()
        seq = msg.get("turnSeq")
        turn_seq = int(seq) if isinstance(seq, int) and seq > 0 else self._turn_seq
        if not self.smart_turn_enabled or len(self._audio_buf) < 2:
            await self.send_json(
                {
                    "type": "turn.decision",
                    "turnSeq": turn_seq,
                    "complete": True,
                    "probability": 1.0,
                    "backend": "disabled",
                    "threshold": 0.5,
                    "mediaCalibrated": False,
                    "recommendedHoldMs": 600,
                }
            )
            await self.send_json(
                {
                    "type": "avatar.backchannel",
                    "turnSeq": turn_seq,
                    "action": "anticipate",
                    "intensity": 0.75,
                    "durationMs": BACKCHANNEL_ANTICIPATE_DURATION_MS,
                }
            )
            return

        tail_pcm = bytes(self._audio_buf[-SMART_TURN_MAX_PCM_BYTES:])
        media_playing = bool(self.media_playing_hint) or is_media_playing_cached()
        audio = pcm16le_bytes_to_float32(tail_pcm)
        prediction = await asyncio.to_thread(
            smart_turn_detector.predict,
            audio,
            None,
            media_playing=media_playing,
        )
        await self.send_json(
            {
                "type": "turn.decision",
                "turnSeq": turn_seq,
                "complete": prediction.complete,
                "probability": prediction.probability,
                "backend": prediction.backend,
                "latencyMs": prediction.latency_ms,
                "threshold": prediction.threshold,
                "mediaCalibrated": prediction.media_calibrated,
                "recommendedHoldMs": prediction.recommended_hold_ms,
            }
        )
        if not prediction.complete:
            await self.send_json(
                {
                    "type": "avatar.backchannel",
                    "turnSeq": turn_seq,
                    "action": "nod",
                    "intensity": 0.75,
                    "durationMs": BACKCHANNEL_NOD_DURATION_MS,
                }
            )
        else:
            await self.send_json(
                {
                    "type": "avatar.backchannel",
                    "turnSeq": turn_seq,
                    "action": "anticipate",
                    "intensity": 0.75,
                    "durationMs": BACKCHANNEL_ANTICIPATE_DURATION_MS,
                }
            )

    def _start_generation(
        self,
        turn_seq: int,
        req: ChatRequest,
        prefetched: Optional[PrefetchedRagBundle],
    ) -> None:
        self._gen_turn_seq = turn_seq
        self._active_turn_id = None
        self._active_turn_session_id = req.sessionId or self.session_id or None

        async def _runner() -> None:
            # Audio-clock contract: `audioClockMs` and `emotionEvents[].offsetMs` are always
            # offsets in ms relative to the acoustic start of that sentence on AudioContext.
            gen = orchestrator.stream_chat(req, prefetched_rag=prefetched)
            try:
                async for ev in gen:
                    ev_name = ev.get("event")
                    if ev_name == "turn":
                        self._active_turn_id = str(ev.get("turnId") or "") or None
                        self._active_turn_session_id = str(ev.get("sessionId") or "") or self._active_turn_session_id
                    frame: Dict[str, Any] = {"type": "chat.event", "turnSeq": turn_seq, "event": ev}
                    if ev_name in ("meta", "sentence"):
                        ev_turn_id = str(ev.get("turnId") or self._active_turn_id or f"turn_ws_{turn_seq}")
                        ev_sentence_idx = ev.get("sentenceIdx")
                        if not isinstance(ev_sentence_idx, int):
                            ev_sentence_idx = -1 if ev_name == "meta" else int(ev.get("index", 0) or 0)
                        raw_clock = ev.get("audioClockMs", 0)
                        ev_audio_clock_ms = int(raw_clock) if isinstance(raw_clock, (int, float)) and raw_clock >= 0 else 0
                        ev_emotions = ev.get("emotionEvents")
                        if not isinstance(ev_emotions, list):
                            ev_emotions = [
                                {
                                    "emotion": str(ev.get("emotion") or "neutral"),
                                    "pose": str(ev.get("pose") or "default"),
                                    "camera": str(ev.get("camera") or "closeup"),
                                    "offsetMs": 0,
                                }
                            ]
                        if (
                            "turnId" not in ev
                            or "sentenceIdx" not in ev
                            or "audioClockMs" not in ev
                            or "emotionEvents" not in ev
                        ):
                            ev = {
                                **ev,
                                "turnId": ev_turn_id,
                                "sentenceIdx": ev_sentence_idx,
                                "audioClockMs": ev_audio_clock_ms,
                                "emotionEvents": ev_emotions,
                            }
                            frame["event"] = ev
                        frame["turnId"] = ev_turn_id
                        frame["sentenceIdx"] = ev_sentence_idx
                        frame["audioClockMs"] = ev_audio_clock_ms
                        frame["emotionEvents"] = ev_emotions
                    await self.send_json(frame)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[VoiceWS] stream_chat error (turnSeq=%d): %s", turn_seq, exc)
                try:
                    await self.send_json(
                        {
                            "type": "error",
                            "turnSeq": turn_seq,
                            "code": "chat_stream_error",
                            "message": str(exc),
                        }
                    )
                except Exception:
                    pass
            finally:
                try:
                    await gen.aclose()
                except Exception:
                    pass
                if self._gen_turn_seq == turn_seq:
                    self._release_voice_busy()

        self._gen_task = asyncio.create_task(_runner(), name=f"ws-gen-{turn_seq}")

    async def _handle_turn_commit(self, msg: Dict[str, Any]) -> None:
        self._cancel_speculative()
        self._cancel_turn_check()
        await self._cancel_generation()
        self._audio_mode = "idle"

        seq = msg.get("turnSeq")
        turn_seq = int(seq) if isinstance(seq, int) and seq > 0 else self._turn_seq
        pcm_bytes = bytes(self._audio_buf)
        self._audio_buf.clear()
        bundle = self._prefetched_bundle

        stt_only = bool(msg.get("sttOnly", False))
        chat_payload = msg.get("chatRequest")
        lang = str(msg.get("lang") or self.lang or "pt").strip().lower()[:2]
        engine = str(msg.get("sttEngine") or self.stt_engine or "auto").strip().lower()

        if not pcm_bytes:
            self._release_voice_busy()
            await self.send_json(
                {"type": "stt.final", "turnSeq": turn_seq, "text": "", "discardedReason": "empty"}
            )
            return

        try:
            stt_res = await LocalSTTService.transcribe_pcm16(
                pcm_bytes,
                lang=lang,
                engine=engine,
                is_partial=False,
            )
        except Exception as exc:
            self._release_voice_busy()
            await self.send_json(
                {
                    "type": "error",
                    "turnSeq": turn_seq,
                    "code": "stt_failed",
                    "message": str(exc),
                }
            )
            return

        raw_final_text = str(stt_res.get("text") or "").strip()
        final_text = normalize_transcript_lore(raw_final_text, lang=lang)
        discarded_reason = stt_res.get("discarded_reason")
        if raw_final_text and not final_text and not discarded_reason:
            discarded_reason = "hallucination"
        await self.send_json(
            {
                "type": "stt.final",
                "turnSeq": turn_seq,
                "text": final_text,
                "latencyMs": stt_res.get("latency_ms"),
                "engine": stt_res.get("engine"),
                "backend": stt_res.get("backend"),
                "discardedReason": discarded_reason,
            }
        )

        if stt_only or not final_text or not isinstance(chat_payload, dict):
            # Explicitly release voice_busy when not entering LLM generation (keep bundle briefly for turn.chat)
            self._release_voice_busy()
            return

        self._prefetched_bundle = None
        try:
            merged = dict(chat_payload)
            merged["message"] = final_text
            if not merged.get("sessionId") and self.session_id:
                merged["sessionId"] = self.session_id
            if not merged.get("personaId") and self.persona_id:
                merged["personaId"] = self.persona_id
            if not merged.get("lang"):
                merged["lang"] = lang
            req = ChatRequest(**merged)
        except Exception as exc:
            self._release_voice_busy()
            await self.send_json(
                {
                    "type": "error",
                    "turnSeq": turn_seq,
                    "code": "invalid_chat_request",
                    "message": str(exc),
                }
            )
            return

        self._acquire_voice_busy(reason="ws_chat_stream", ttl_sec=20.0)
        self._start_generation(turn_seq, req, bundle)

    async def _handle_turn_chat(self, msg: Dict[str, Any]) -> None:
        self._cancel_speculative()
        self._cancel_turn_check()
        await self._cancel_generation()

        seq = msg.get("turnSeq")
        turn_seq = int(seq) if isinstance(seq, int) and seq > 0 else (self._turn_seq + 1)
        chat_payload = msg.get("chatRequest")
        if not isinstance(chat_payload, dict) or not str(chat_payload.get("message") or "").strip():
            self._release_voice_busy()
            await self.send_json(
                {
                    "type": "error",
                    "turnSeq": turn_seq,
                    "code": "invalid_chat_request",
                    "message": "turn.chat requires chatRequest with non-empty message.",
                }
            )
            return

        bundle = self._prefetched_bundle
        self._prefetched_bundle = None
        try:
            req = ChatRequest(**chat_payload)
        except Exception as exc:
            self._release_voice_busy()
            await self.send_json(
                {
                    "type": "error",
                    "turnSeq": turn_seq,
                    "code": "invalid_chat_request",
                    "message": str(exc),
                }
            )
            return

        self._acquire_voice_busy(reason="ws_chat_stream", ttl_sec=20.0)
        self._start_generation(turn_seq, req, bundle)

    async def _handle_barge_in_or_cancel(self, msg: Dict[str, Any]) -> None:
        # Cancel in-flight generation & speculative tasks immediately, even if turnId is still None
        self._cancel_speculative()
        self._cancel_turn_check()
        await self._cancel_generation()
        self._audio_mode = "idle"
        self._release_voice_busy()

        seq = msg.get("turnSeq")
        turn_seq = int(seq) if isinstance(seq, int) and seq > 0 else self._gen_turn_seq
        turn_id = str(msg.get("turnId") or self._active_turn_id or "").strip()
        session_id = str(msg.get("sessionId") or self._active_turn_session_id or self.session_id or "").strip()
        played_text = str(msg.get("playedText") or "")
        emotion = msg.get("emotion")
        persona_id = str(msg.get("personaId") or self.persona_id or "amadeus_kurisu").strip()

        self._active_turn_id = None
        if turn_id and session_id:
            res = await orchestrator.truncate_turn(
                ChatTruncateRequest(
                    sessionId=session_id,
                    turnId=turn_id,
                    playedText=played_text,
                    emotion=str(emotion) if emotion else None,
                    personaId=persona_id,
                )
            )
            await self.send_json(
                {
                    "type": "turn.truncated",
                    "turnSeq": turn_seq,
                    "ok": res.ok,
                    "status": res.status,
                    "turnId": res.turnId,
                    "sessionId": res.sessionId,
                    "playedText": res.playedText,
                }
            )
        else:
            await self.send_json({"type": "turn.cancelled", "turnSeq": turn_seq, "ok": True})

    async def _handle_text(self, raw_text: str) -> None:
        if len(raw_text.encode("utf-8", errors="ignore")) > WS_MAX_TEXT_FRAME_BYTES:
            await self.send_json(
                {
                    "type": "error",
                    "code": "text_frame_too_large",
                    "message": f"Control frame exceeds {WS_MAX_TEXT_FRAME_BYTES} bytes.",
                }
            )
            await self.ws.close(code=1009)
            raise WebSocketDisconnect(code=1009)

        try:
            msg = json.loads(raw_text)
        except Exception:
            await self.send_json({"type": "error", "code": "invalid_json", "message": "Malformed JSON frame."})
            return
        if not isinstance(msg, dict):
            await self.send_json({"type": "error", "code": "invalid_frame", "message": "Expected JSON object."})
            return

        mtype = str(msg.get("type") or "").strip().lower()
        if mtype == "ping":
            await self.send_json({"type": "pong", "ts": time.time()})
        elif mtype == "session.config":
            await self._handle_session_config(msg)
        elif mtype == "wake.standby":
            await self._handle_wake_standby(msg)
        elif mtype == "vad.speech":
            await self._handle_vad_speech(msg)
        elif mtype == "vad.silence":
            await self._handle_vad_silence(msg)
        elif mtype == "turn.commit":
            await self._handle_turn_commit(msg)
        elif mtype == "turn.chat":
            await self._handle_turn_chat(msg)
        elif mtype in ("barge_in", "turn.cancel", "turn.truncate"):
            await self._handle_barge_in_or_cancel(msg)
        else:
            await self.send_json(
                {"type": "error", "code": "unknown_type", "message": f"Unknown message type: {mtype}"}
            )

    async def run(self) -> None:
        try:
            while True:
                packet = await self.ws.receive()
                ptype = packet.get("type")
                if ptype == "websocket.disconnect":
                    break
                if packet.get("bytes") is not None:
                    await self._handle_binary(packet["bytes"])
                elif packet.get("text") is not None:
                    await self._handle_text(packet["text"])
        except WebSocketDisconnect:
            pass
        finally:
            await self.cleanup()

    async def cleanup(self) -> None:
        self._cancel_speculative()
        self._cancel_turn_check()
        await self._cancel_generation()
        self._release_voice_busy()
        self._audio_mode = "idle"
        self._reset_wake_stream()
        self._audio_buf.clear()
        self._prefetched_bundle = None


async def handle_voice_duplex_ws(websocket: WebSocket) -> None:
    """Loopback-only fail-closed FastAPI WebSocket entrypoint for /api/voice/ws."""
    global _active_sessions_count

    client_host = websocket.client.host if websocket.client else None
    if not _is_loopback_host(client_host):
        logger.warning("[VoiceWS] Rejected non-loopback client host=%r", client_host)
        await websocket.close(code=1008)
        return

    origin = websocket.headers.get("origin")
    if not _is_origin_allowed(origin):
        logger.warning("[VoiceWS] Rejected untrusted Origin=%r", origin)
        await websocket.close(code=1008)
        return

    with _active_sessions_lock:
        if _active_sessions_count >= WS_MAX_CONCURRENT_SESSIONS:
            logger.warning("[VoiceWS] Rejected connection: max concurrent sessions (%d) reached", WS_MAX_CONCURRENT_SESSIONS)
            await websocket.close(code=1013)
            return
        _active_sessions_count += 1

    try:
        await websocket.accept()
        session = VoiceDuplexSession(websocket)
        await session.run()
    finally:
        with _active_sessions_lock:
            _active_sessions_count = max(0, _active_sessions_count - 1)
