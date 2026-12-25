import asyncio
import sys
import time
import unittest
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


if __name__ == "__main__":
    unittest.main()
