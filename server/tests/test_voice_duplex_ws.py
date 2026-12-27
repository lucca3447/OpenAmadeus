import asyncio
import io
import sys
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.api.v1.endpoints.voice import router as voice_router
from app.db.hybrid_search import PrefetchedRagBundle
from app.schemas.chat import ChatTruncateResponse
from app.services import voice_duplex
from app.services.turn_detector import TurnPrediction
from app.services.vision.world_state import world_state_buffer


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(voice_router, prefix="/api")
    return app


class TestVoiceDuplexWebSocket(unittest.TestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()
        self.app = _build_test_app()
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        world_state_buffer.clear()

    def test_rejects_non_loopback_and_untrusted_origin(self) -> None:
        # Starlette TestClient uses client host "testclient" by default -> rejected by loopback guard
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with self.client.websocket_connect("/api/voice/ws"):
                pass
        self.assertEqual(ctx.exception.code, 1008)

        # Untrusted Origin rejected even when host is loopback
        with patch.object(voice_duplex, "_is_loopback_host", return_value=True):
            with self.assertRaises(WebSocketDisconnect) as ctx2:
                with self.client.websocket_connect(
                    "/api/voice/ws",
                    headers={"Origin": "https://evil.example"},
                ):
                    pass
            self.assertEqual(ctx2.exception.code, 1008)

        # Explicit CORS_ORIGINS must not silently re-allow default ports (5173/8000)
        import os
        with patch.dict(os.environ, {"CORS_ORIGINS": "http://127.0.0.1:5174"}, clear=False):
            self.assertTrue(voice_duplex._is_origin_allowed("http://127.0.0.1:5174"))
            self.assertFalse(voice_duplex._is_origin_allowed("http://localhost:5173"))
            self.assertFalse(voice_duplex._is_origin_allowed("http://127.0.0.1:8000"))

        # Wake word phrases parser enforces bounded count and phrase length
        from app.services.wake_word_service import MAX_WAKE_PHRASE_CHARS, MAX_WAKE_PHRASES, parse_wake_phrases

        huge_phrases = ", ".join(f"phrase{i}_" + ("x" * 100) for i in range(30))
        parsed = parse_wake_phrases(huge_phrases)
        self.assertLessEqual(len(parsed), MAX_WAKE_PHRASES)
        self.assertTrue(all(len(p) <= MAX_WAKE_PHRASE_CHARS for p in parsed))

    def test_rejects_oversized_binary_and_text_frames(self) -> None:
        with patch.object(voice_duplex, "_is_loopback_host", return_value=True):
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_bytes(b"\x00" * (voice_duplex.WS_MAX_BINARY_FRAME_BYTES + 2))
                err = ws.receive_json()
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["code"], "binary_frame_too_large")

            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_text("x" * (voice_duplex.WS_MAX_TEXT_FRAME_BYTES + 16))
                err = ws.receive_json()
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["code"], "text_frame_too_large")

    def test_vad_silence_emits_turn_decision_and_backchannels(self) -> None:
        pcm = (np.sin(np.linspace(0, 60, 8000)) * 8000).astype("<i2").tobytes()
        pred_incomplete = TurnPrediction(
            complete=False,
            probability=0.42,
            backend="smart_turn_onnx",
            latency_ms=11.2,
            threshold=0.64,
            media_calibrated=True,
            recommended_hold_ms=950,
        )
        pred_complete = TurnPrediction(
            complete=True,
            probability=0.89,
            backend="smart_turn_onnx",
            latency_ms=9.8,
            threshold=0.5,
            media_calibrated=False,
            recommended_hold_ms=600,
        )

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(voice_duplex.smart_turn_detector, "predict", side_effect=[pred_incomplete, pred_complete]):
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "lang": "pt", "mediaPlaying": True})
                self.assertEqual(ws.receive_json()["type"], "session.configured")

                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm)
                self.assertTrue(world_state_buffer.is_voice_busy())

                ws.send_json({"type": "vad.silence", "turnSeq": 1})
                dec1 = ws.receive_json()
                bc1 = ws.receive_json()
                self.assertEqual(dec1["type"], "turn.decision")
                self.assertFalse(dec1["complete"])
                self.assertTrue(dec1["mediaCalibrated"])
                self.assertEqual(dec1["recommendedHoldMs"], 950)
                self.assertEqual(bc1["type"], "avatar.backchannel")
                self.assertEqual(bc1["action"], "nod")

                ws.send_json({"type": "vad.silence", "turnSeq": 1})
                dec2 = ws.receive_json()
                bc2 = ws.receive_json()
                self.assertTrue(dec2["complete"])
                self.assertEqual(bc2["type"], "avatar.backchannel")
                self.assertEqual(bc2["action"], "anticipate")
                self.assertGreaterEqual(bc2["durationMs"], 120)
                self.assertLessEqual(bc2["durationMs"], 180)

        # Disconnect guarantees voice_busy release
        self.assertFalse(world_state_buffer.is_voice_busy())

    def test_speculative_rag_only_moonshine_en_and_floor_enforced(self) -> None:
        self.assertFalse(voice_duplex._passes_speculative_rag_floor("hi"))
        self.assertFalse(voice_duplex._passes_speculative_rag_floor("Obrigado por assistir."))
        self.assertTrue(voice_duplex._passes_speculative_rag_floor("explain attractor fields"))

        pcm_chunk = (np.sin(np.linspace(0, 120, 16000)) * 9000).astype("<i2").tobytes()  # 1.0s (32,000 bytes)
        fake_bundle = PrefetchedRagBundle(
            query="explain attractor fields",
            persona_id="amadeus_kurisu",
            lang="en",
            memories=[],
            exemplars=[],
            created_at=time.monotonic(),
            model_id="e5-small",
        )

        # 1) Parakeet PT must NOT trigger speculative partial or prepare_rag_bundle
        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(voice_duplex.LocalSTTService, "transcribe_pcm16", new_callable=AsyncMock) as mock_stt, \
             patch.object(voice_duplex.memory_store, "prepare_rag_bundle") as mock_rag:
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "lang": "pt"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm_chunk)
                ws.send_json({"type": "ping"})
                self.assertEqual(ws.receive_json()["type"], "pong")
            mock_stt.assert_not_called()
            mock_rag.assert_not_called()

        # 2) Moonshine EN triggers partial + prepare_rag_bundle once >= 1s and >= floor
        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="moonshine"), \
             patch.object(
                 voice_duplex.LocalSTTService,
                 "transcribe_pcm16",
                 new_callable=AsyncMock,
                 return_value={"text": "explain attractor fields", "engine": "moonshine"},
             ), \
             patch.object(voice_duplex.memory_store, "prepare_rag_bundle", return_value=fake_bundle) as mock_rag:
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "lang": "en"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 2})
                ws.send_bytes(pcm_chunk)
                partial = ws.receive_json()
                self.assertEqual(partial["type"], "stt.partial")
                self.assertEqual(partial["text"], "explain attractor fields")
                # Give threadpool a tiny tick to store bundle
                ws.send_json({"type": "ping"})
                ws.receive_json()
            mock_rag.assert_called_once()

    def test_turn_commit_streams_chat_and_releases_voice_busy(self) -> None:
        pcm = (np.sin(np.linspace(0, 60, 8000)) * 9000).astype("<i2").tobytes()

        async def _fake_stream_chat(req, *, prefetched_rag=None):
            yield {"event": "turn", "turnId": "turn_ws_1", "sessionId": req.sessionId or "s_ws"}
            yield {"event": "meta", "emotion": "neutral", "pose": "default", "camera": "closeup"}
            yield {"event": "sentence", "text": "Hello from WS.", "index": 0}
            yield {"event": "done", "response": {"response": "Hello from WS."}}

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(
                 voice_duplex.LocalSTTService,
                 "transcribe_pcm16",
                 new_callable=AsyncMock,
                 return_value={"text": "Oi Kurisu", "latency_ms": 42.0, "engine": "parakeet", "backend": "sherpa_parakeet_cpu"},
             ), \
             patch.object(voice_duplex.orchestrator, "stream_chat", side_effect=_fake_stream_chat):
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "sessionId": "s_ws", "lang": "pt"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 3})
                ws.send_bytes(pcm)
                self.assertTrue(world_state_buffer.is_voice_busy())

                ws.send_json({"type": "turn.commit", "turnSeq": 3, "chatRequest": {"sessionId": "s_ws", "lang": "pt"}})
                ev_stt = ws.receive_json()
                self.assertEqual(ev_stt["type"], "stt.final")
                self.assertEqual(ev_stt["text"], "Oi Kurisu")

                events = [ws.receive_json() for _ in range(4)]
                self.assertEqual([e["event"]["event"] for e in events], ["turn", "meta", "sentence", "done"])
                # Explicit release after done while socket is still open
                ws.send_json({"type": "ping"})
                ws.receive_json()
                self.assertFalse(world_state_buffer.is_voice_busy())

                # sttOnly=True also explicitly releases voice_busy
                ws.send_json({"type": "vad.speech", "turnSeq": 4})
                ws.send_bytes(pcm)
                self.assertTrue(world_state_buffer.is_voice_busy())
                ws.send_json({"type": "turn.commit", "turnSeq": 4, "sttOnly": True})
                self.assertEqual(ws.receive_json()["type"], "stt.final")
                self.assertFalse(world_state_buffer.is_voice_busy())

    def test_barge_in_cancels_inflight_generation_and_truncates_even_without_turn_id(self) -> None:
        pcm = (np.sin(np.linspace(0, 60, 8000)) * 9000).astype("<i2").tobytes()
        cancelled_flag = {"cancelled": False}

        async def _slow_stream_chat(req, *, prefetched_rag=None):
            try:
                yield {"event": "turn", "turnId": "turn_barge_1", "sessionId": "s_barge"}
                yield {"event": "sentence", "text": "First sentence.", "index": 0}
                await asyncio.sleep(10.0)
                yield {"event": "done", "response": {}}
            except asyncio.CancelledError:
                cancelled_flag["cancelled"] = True
                raise

        trunc_resp = ChatTruncateResponse(
            ok=True,
            status="updated",
            sessionId="s_barge",
            turnId="turn_barge_1",
            playedText="First",
        )

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(
                 voice_duplex.LocalSTTService,
                 "transcribe_pcm16",
                 new_callable=AsyncMock,
                 return_value={"text": "Tell me a long story", "engine": "parakeet"},
             ), \
             patch.object(voice_duplex.orchestrator, "stream_chat", side_effect=_slow_stream_chat), \
             patch.object(voice_duplex.orchestrator, "truncate_turn", new_callable=AsyncMock, return_value=trunc_resp) as mock_trunc:
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "sessionId": "s_barge", "lang": "en"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 5})
                ws.send_bytes(pcm)
                ws.send_json({"type": "turn.commit", "turnSeq": 5, "chatRequest": {"sessionId": "s_barge", "lang": "en"}})
                self.assertEqual(ws.receive_json()["type"], "stt.final")
                self.assertEqual(ws.receive_json()["event"]["event"], "turn")
                self.assertEqual(ws.receive_json()["event"]["event"], "sentence")

                ws.send_json(
                    {
                        "type": "barge_in",
                        "turnSeq": 5,
                        "turnId": "turn_barge_1",
                        "sessionId": "s_barge",
                        "playedText": "First",
                    }
                )
                trunc_msg = ws.receive_json()
                self.assertEqual(trunc_msg["type"], "turn.truncated")
                self.assertEqual(trunc_msg["playedText"], "First")
                self.assertFalse(world_state_buffer.is_voice_busy())
                self.assertTrue(cancelled_flag["cancelled"])
                mock_trunc.assert_awaited_once()

                # Cancel without turnId still cancels cleanly and releases voice_busy
                ws.send_json({"type": "vad.speech", "turnSeq": 6})
                ws.send_bytes(pcm)
                self.assertTrue(world_state_buffer.is_voice_busy())
                ws.send_json({"type": "turn.cancel", "turnSeq": 6})
                cancel_msg = ws.receive_json()
                self.assertEqual(cancel_msg["type"], "turn.cancelled")
                self.assertFalse(world_state_buffer.is_voice_busy())

    def test_http_and_ws_deliver_bit_exact_float32_audio_to_local_stt(self) -> None:
        # Synthesize 16 kHz mono PCM16LE utterance:
        # 600ms pre-roll + 96ms onset + 640ms speech + 128ms micro-pause + 320ms speech + 768ms tail
        t_pre = np.sin(np.linspace(0, 20, 9600)) * 0.02
        t_onset = np.sin(np.linspace(0, 60, 1536)) * 0.45
        t_sp1 = np.sin(np.linspace(0, 240, 10240)) * 0.65
        t_pause = np.sin(np.linspace(0, 8, 2048)) * 0.005
        t_sp2 = np.sin(np.linspace(0, 140, 5120)) * 0.55
        t_tail = np.zeros(12288, dtype=np.float64)
        full_f32 = np.concatenate([t_pre, t_onset, t_sp1, t_pause, t_sp2, t_tail]).astype(np.float32)
        pcm_int16 = np.round(np.clip(full_f32, -1.0, 1.0) * 32767.0).astype("<i2")
        pcm_bytes = pcm_int16.tobytes()

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_bytes)
        wav_bytes = wav_buf.getvalue()

        captured: list[tuple[int, np.ndarray]] = []

        class _FakeStream:
            def __init__(self) -> None:
                self.result = MagicMock(text="Oi Kurisu, tudo bem?")

            def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
                captured.append((sr, np.asarray(samples, dtype=np.float32).copy()))

        fake_recognizer = MagicMock()
        fake_recognizer.create_stream.side_effect = lambda: _FakeStream()
        fake_recognizer.decode_stream.return_value = None

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "is_available", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(voice_duplex.LocalSTTService, "_load_sherpa_locked", return_value=fake_recognizer):
            # 1) Legacy HTTP path: POST /api/voice/transcribe with WAV
            http_res = self.client.post(
                "/api/voice/transcribe?lang=pt&engine=auto",
                content=wav_bytes,
                headers={"Content-Type": "audio/wav"},
            )
            self.assertEqual(http_res.status_code, 200)
            self.assertEqual(http_res.json()["text"], "Oi Kurisu, tudo bem?")

            # 2) WebSocket path: vad.speech + seeded pre-roll/onset chunk + live 512-sample chunks + turn.commit
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "lang": "pt", "sttEngine": "auto"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                # Seeded pre-roll + onset sent right after vad.speech
                seed_end = (9600 + 1536) * 2
                ws.send_bytes(pcm_bytes[:seed_end])
                # Live 512-sample (1024-byte) frames through speech, micro-pause, and silence tail
                for offset in range(seed_end, len(pcm_bytes), 1024):
                    ws.send_bytes(pcm_bytes[offset : offset + 1024])
                ws.send_json({"type": "turn.commit", "turnSeq": 1, "sttOnly": True, "lang": "pt", "sttEngine": "auto"})
                ws_stt = ws.receive_json()
                self.assertEqual(ws_stt["type"], "stt.final")
                self.assertEqual(ws_stt["text"], "Oi Kurisu, tudo bem?")

        self.assertEqual(len(captured), 2)
        (http_sr, http_samples), (ws_sr, ws_samples) = captured
        self.assertEqual(http_sr, 16000)
        self.assertEqual(ws_sr, 16000)
        self.assertEqual(http_samples.shape, ws_samples.shape)
        self.assertTrue(np.array_equal(http_samples, ws_samples))

    def test_ws_normalizes_lore_names_in_partial_final_and_chat_message(self) -> None:
        pcm_chunk = (np.sin(np.linspace(0, 120, 16000)) * 9000).astype("<i2").tobytes()
        captured_messages: list[str] = []
        fake_bundle = PrefetchedRagBundle(
            query="Oi, Amadeus fala com Kurisu sobre Steins;Gate",
            persona_id="amadeus_kurisu",
            lang="pt",
            memories=[],
            exemplars=[],
            created_at=time.monotonic(),
            model_id="e5-small",
        )

        async def _fake_stream_chat(req, *, prefetched_rag=None):
            captured_messages.append(req.message)
            yield {"event": "turn", "turnId": "turn_lore_1", "sessionId": req.sessionId or "s_lore"}
            yield {"event": "done", "response": {"response": "Entendido."}}

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="moonshine"), \
             patch.object(
                 voice_duplex.LocalSTTService,
                 "transcribe_pcm16",
                 new_callable=AsyncMock,
                 side_effect=[
                     {"text": "Oi amados fala com Curisso sobre estains gate", "engine": "moonshine"},
                     {"text": "Ei Amadeu, pergunta pra Makise Curisso e Ocabe sobre croma db", "latency_ms": 30.0, "engine": "moonshine"},
                 ],
             ), \
             patch.object(voice_duplex.memory_store, "prepare_rag_bundle", return_value=fake_bundle) as mock_rag, \
             patch.object(voice_duplex.orchestrator, "stream_chat", side_effect=_fake_stream_chat):
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "sessionId": "s_lore", "lang": "pt"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm_chunk)
                partial = ws.receive_json()
                self.assertEqual(partial["type"], "stt.partial")
                self.assertEqual(partial["text"], "Oi, Amadeus fala com Kurisu sobre Steins;Gate")

                ws.send_json({"type": "turn.commit", "turnSeq": 1, "chatRequest": {"sessionId": "s_lore", "lang": "pt"}})
                ev_stt = ws.receive_json()
                self.assertEqual(ev_stt["type"], "stt.final")
                self.assertEqual(
                    ev_stt["text"],
                    "Ei Amadeus, pergunta pra Kurisu e Okabe sobre ChromaDB",
                )
                ws.receive_json()  # turn
                ws.receive_json()  # done

        mock_rag.assert_called_once()
        self.assertEqual(mock_rag.call_args.args[0], "Oi, Amadeus fala com Kurisu sobre Steins;Gate")
        self.assertEqual(
            captured_messages,
            ["Ei Amadeus, pergunta pra Kurisu e Okabe sobre ChromaDB"],
        )

    def test_wake_standby_never_holds_voice_busy_and_triggers_cleanly(self):
        from app.services.wake_word_service import WakeDetection, WakeStreamSession

        fake_session = WakeStreamSession(
            phrases=("amadeus", "kurisu"),
            active_phrases=("amadeus", "kurisu"),
            media_calibrated=False,
            generation=1,
            stream=object(),
        )
        busy_during_feed = []

        def _fake_feed(sess, data, *, media_playing=False):
            busy_during_feed.append(world_state_buffer.is_voice_busy())
            if len(busy_during_feed) == 2:
                return WakeDetection(
                    keyword="AMADEUS",
                    raw_phrase="amadeus",
                    backend="sherpa_kws",
                    media_calibrated=bool(media_playing),
                    timestamp=1234.5,
                )
            return None

        pcm_frame = b"\x10\x00" * 512
        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.wake_word_service, "is_available", return_value=True), \
             patch.object(voice_duplex.wake_word_service, "create_stream_session", return_value=fake_session), \
             patch.object(voice_duplex.wake_word_service, "feed_pcm16", side_effect=_fake_feed), \
             patch.object(voice_duplex.wake_word_service, "close_stream_session") as mock_close:
            with self.client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({
                    "type": "session.config",
                    "sessionId": "s_wake",
                    "personaId": "amadeus_kurisu",
                    "wakeWordEnabled": True,
                    "wakeWordPhrases": "amadeus, kurisu",
                    "wakeWordWindowSec": 15,
                })
                cfg_ack = ws.receive_json()
                self.assertEqual(cfg_ack["type"], "session.configured")
                self.assertTrue(cfg_ack["wakeWord"]["active"])
                self.assertFalse(cfg_ack["wakeWord"]["standby"])
                self.assertEqual(cfg_ack["wakeWord"]["backend"], "sherpa_kws")

                ws.send_json({"type": "wake.standby", "active": True})
                sb_ack = ws.receive_json()
                self.assertEqual(sb_ack["type"], "wake.standby.ack")
                self.assertTrue(sb_ack["active"])
                self.assertFalse(world_state_buffer.is_voice_busy())

                # Frame 1: no match, voice_busy MUST remain False
                ws.send_bytes(pcm_frame)
                # Frame 2: match triggers wake.triggered while voice_busy remained False during standby
                ws.send_bytes(pcm_frame)
                trig = ws.receive_json()
                self.assertEqual(trig["type"], "wake.triggered")
                self.assertEqual(trig["keyword"], "AMADEUS")
                self.assertEqual(trig["rawPhrase"], "amadeus")
                self.assertEqual(trig["backend"], "sherpa_kws")
                self.assertEqual(trig["windowSec"], 15)
                self.assertFalse(world_state_buffer.is_voice_busy())

                # Stray in-flight binary frame arriving in "idle" right after wake.triggered must NOT acquire voice_busy
                ws.send_bytes(pcm_frame)
                ws.send_json({"type": "ping"})
                self.assertEqual(ws.receive_json()["type"], "pong")
                self.assertFalse(world_state_buffer.is_voice_busy())

                # Subsequent vad.speech transitions cleanly to utterance mode and acquires voice_busy
                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm_frame)
                ws.send_json({"type": "turn.cancel", "turnSeq": 1})
                cancel_ack = ws.receive_json()
                self.assertEqual(cancel_ack["type"], "turn.cancelled")

            self.assertEqual(busy_during_feed, [False, False])
            self.assertFalse(world_state_buffer.is_voice_busy())
            mock_close.assert_called()


if __name__ == "__main__":
    unittest.main()
