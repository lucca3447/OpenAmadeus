import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi import FastAPI
from starlette.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.api.v1.endpoints.voice import router as voice_router
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import voice_duplex
from app.services.llm.orchestrator import orchestrator
from app.services.llm.stream_orchestrator import _build_emotion_events
from app.services.llm.targets import ProviderTarget


def _build_ws_app() -> FastAPI:
    app = FastAPI()
    app.include_router(voice_router, prefix="/api")
    return app


class TestAudioClockSync(unittest.TestCase):
    def test_build_emotion_events_contract_relative_offsets(self) -> None:
        base = {"emotion": "happy", "pose": "default", "camera": "closeup"}
        single = _build_emotion_events(base)
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["emotion"], "happy")
        self.assertEqual(single[0]["pose"], "default")
        self.assertEqual(single[0]["camera"], "closeup")
        self.assertEqual(single[0]["offsetMs"], 0)

        multi = _build_emotion_events(
            {"emotion": "smug", "pose": "crossed_arms", "camera": "closeup"},
            [
                {"emotion": "thinking", "pose": "default", "camera": "closeup"},
                {"emotion": "smug", "pose": "crossed_arms", "camera": "medium", "offsetMs": 420},
            ],
        )
        self.assertEqual(len(multi), 2)
        self.assertEqual(multi[0]["offsetMs"], 0)
        self.assertEqual(multi[0]["emotion"], "thinking")
        self.assertEqual(multi[1]["offsetMs"], 420)
        self.assertEqual(multi[1]["emotion"], "smug")
        self.assertEqual(multi[1]["camera"], "medium")

    def test_sse_single_shot_fallback_emits_audio_clock_fields(self) -> None:
        fake_res = ChatResponse(
            response="Teste de fallback offline.",
            emotion="thinking",
            pose="hand_on_chin",
            camera="closeup",
            recalledMemories=[],
            sessionId="sess_clock_fallback",
        )
        req = ChatRequest(message="Oi", sessionId="sess_clock_fallback", lang="pt")

        async def _collect():
            events = []
            with patch("app.services.llm.stream_orchestrator._resolve_provider_targets", new_callable=AsyncMock, return_value=[]), \
                 patch.object(orchestrator, "handle_chat", new_callable=AsyncMock, return_value=fake_res):
                async for chunk in orchestrator.stream_chat_sse(req):
                    data_line = [ln for ln in chunk.splitlines() if ln.startswith("data: ")][0]
                    events.append(json.loads(data_line[6:]))
            return events

        events = asyncio.run(_collect())
        meta_ev = next(e for e in events if e["event"] == "meta")
        sent_ev = next(e for e in events if e["event"] == "sentence")

        self.assertTrue(meta_ev["turnId"].startswith("turn_"))
        self.assertEqual(meta_ev["turnId"], sent_ev["turnId"])
        self.assertEqual(meta_ev["sentenceIdx"], -1)
        self.assertEqual(meta_ev["audioClockMs"], 0)
        self.assertEqual(meta_ev["emotionEvents"][0]["emotion"], "thinking")
        self.assertEqual(meta_ev["emotionEvents"][0]["offsetMs"], 0)

        self.assertEqual(sent_ev["index"], 0)
        self.assertEqual(sent_ev["sentenceIdx"], 0)
        self.assertEqual(sent_ev["audioClockMs"], 0)
        self.assertEqual(sent_ev["emotion"], "thinking")
        self.assertEqual(sent_ev["emotionEvents"][0]["offsetMs"], 0)

    def test_stream_chat_multi_sentence_audio_clock_sync(self) -> None:
        target = ProviderTarget(
            connection_id="conn_test",
            label="Test Cloud",
            provider="openai_compat",
            codec="openai",
            base_url="http://127.0.0.1:9999/v1",
            api_key="test-key",
            default_model="test-model",
            is_local=False,
            suffix="(Test)",
            cache_fp="fp_test",
            cooldown_key="cd_test",
        )
        fake_ctx = (
            {"id": "amadeus_kurisu"},
            "sess_clock_multi",
            [],
            "",
            "sys",
            False,
            "query",
            [],
            [],
            0.0,
            None,
            "Explain divergence",
            {"screen_frames": 0, "camera_frames": 0, "file_attachments": 0, "secrets_redacted": 0, "safe_window": None},
        )
        fake_final = ChatResponse(
            response="First sentence. Second sentence!",
            emotion="happy",
            pose="relaxed",
            camera="closeup",
            recalledMemories=[],
            sessionId="sess_clock_multi",
        )

        async def _fake_stream_target(*args, **kwargs):
            yield ("model", "test-model")
            yield ("delta", "<!--emotion:thinking,pose:hand_on_chin,camera:closeup--> First sentence. ")
            yield ("delta", "<!--emotion:happy,pose:relaxed,camera:medium--> Second sentence!")

        req = ChatRequest(message="Explain divergence", sessionId="sess_clock_multi", lang="en")

        async def _collect():
            out = []
            with patch("app.services.llm.stream_orchestrator._resolve_provider_targets", new_callable=AsyncMock, return_value=[target]), \
                 patch.object(orchestrator, "_evaluate_perception", return_value={"kept_images": [], "suppressed_count": 0, "explicit_visual_turn": False}), \
                 patch.object(
                     orchestrator,
                     "_resolve_vision_route",
                     return_value={
                         "effective_targets": [target],
                         "is_local_vision": False,
                         "is_dedicated_cloud": False,
                         "images": [],
                         "require_vision": False,
                         "char_budget": 1000,
                         "redact_secrets": False,
                         "mode": "none",
                         "vcfg": None,
                     },
                 ), \
                 patch.object(orchestrator, "_prepare_turn_context", return_value=(fake_ctx, "system prompt")), \
                 patch("app.services.llm.stream_orchestrator.discover_candidates", new_callable=AsyncMock, return_value=(["test-model"], 1.0)), \
                 patch("app.services.llm.stream_orchestrator.stream_target_candidates", side_effect=_fake_stream_target), \
                 patch.object(orchestrator, "_finalize_chat", new_callable=AsyncMock, return_value=fake_final):
                async for ev in orchestrator.stream_chat(req):
                    out.append(ev)
            return out

        events = asyncio.run(_collect())
        turn_ev = next(e for e in events if e["event"] == "turn")
        meta_ev = next(e for e in events if e["event"] == "meta")
        sentences = [e for e in events if e["event"] == "sentence"]

        self.assertEqual(len(sentences), 2)
        turn_id = turn_ev["turnId"]
        self.assertEqual(meta_ev["turnId"], turn_id)
        self.assertEqual(meta_ev["sentenceIdx"], -1)
        self.assertEqual(meta_ev["audioClockMs"], 0)
        self.assertEqual(meta_ev["emotionEvents"][0]["emotion"], "thinking")
        self.assertEqual(meta_ev["emotionEvents"][0]["offsetMs"], 0)

        for idx, sent in enumerate(sentences):
            self.assertEqual(sent["turnId"], turn_id)
            self.assertEqual(sent["index"], idx)
            self.assertEqual(sent["sentenceIdx"], idx)
            self.assertEqual(sent["audioClockMs"], 0)
            self.assertIsInstance(sent["emotionEvents"], list)
            self.assertGreaterEqual(len(sent["emotionEvents"]), 1)
            self.assertEqual(sent["emotionEvents"][0]["offsetMs"], 0)

        self.assertEqual(sentences[0]["emotionEvents"][0]["emotion"], "thinking")
        self.assertEqual(sentences[1]["emotionEvents"][0]["emotion"], "happy")
        self.assertEqual(sentences[1]["emotionEvents"][0]["camera"], "medium")

    def test_ws_voice_duplex_preserves_and_backfills_audio_clock_envelope(self) -> None:
        app = _build_ws_app()
        client = TestClient(app)
        pcm = (np.sin(np.linspace(0, 60, 8000)) * 9000).astype("<i2").tobytes()

        async def _fake_stream_chat(req, *, prefetched_rag=None):
            yield {"event": "turn", "turnId": "turn_ws_clock", "sessionId": "s_clock"}
            # Intentionally emit a minimal meta without new fields to verify WS backfill
            yield {"event": "meta", "emotion": "smug", "pose": "arms_crossed", "camera": "closeup"}
            yield {
                "event": "sentence",
                "text": "Synchronized sentence.",
                "index": 0,
                "emotion": "smug",
                "pose": "arms_crossed",
                "camera": "closeup",
                "turnId": "turn_ws_clock",
                "sentenceIdx": 0,
                "audioClockMs": 0,
                "emotionEvents": [
                    {"emotion": "smug", "pose": "arms_crossed", "camera": "closeup", "offsetMs": 0},
                    {"emotion": "happy", "pose": "relaxed", "camera": "medium", "offsetMs": 480},
                ],
            }
            yield {"event": "done", "response": {"response": "Synchronized sentence.", "emotion": "happy"}}

        with patch.object(voice_duplex, "_is_loopback_host", return_value=True), \
             patch.object(voice_duplex.LocalSTTService, "resolve_engine", return_value="parakeet"), \
             patch.object(
                 voice_duplex.LocalSTTService,
                 "transcribe_pcm16",
                 new_callable=AsyncMock,
                 return_value={"text": "Test clock", "latency_ms": 20.0, "engine": "parakeet"},
             ), \
             patch.object(voice_duplex.orchestrator, "stream_chat", side_effect=_fake_stream_chat):
            with client.websocket_connect("/api/voice/ws") as ws:
                ws.send_json({"type": "session.config", "sessionId": "s_clock", "lang": "en"})
                ws.receive_json()
                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm)
                ws.send_json({"type": "turn.commit", "turnSeq": 1, "chatRequest": {"sessionId": "s_clock", "lang": "en"}})
                self.assertEqual(ws.receive_json()["type"], "stt.final")

                ev_turn = ws.receive_json()
                ev_meta = ws.receive_json()
                ev_sent = ws.receive_json()
                ev_done = ws.receive_json()

                self.assertEqual(ev_turn["event"]["event"], "turn")
                self.assertEqual(ev_meta["turnId"], "turn_ws_clock")
                self.assertEqual(ev_meta["sentenceIdx"], -1)
                self.assertEqual(ev_meta["audioClockMs"], 0)
                self.assertEqual(ev_meta["event"]["turnId"], "turn_ws_clock")
                self.assertEqual(ev_meta["event"]["emotionEvents"][0]["emotion"], "smug")

                self.assertEqual(ev_sent["turnId"], "turn_ws_clock")
                self.assertEqual(ev_sent["sentenceIdx"], 0)
                self.assertEqual(ev_sent["audioClockMs"], 0)
                self.assertEqual(len(ev_sent["emotionEvents"]), 2)
                self.assertEqual(ev_sent["emotionEvents"][1]["offsetMs"], 480)
                self.assertEqual(ev_sent["event"]["emotionEvents"][1]["emotion"], "happy")
                self.assertEqual(ev_done["event"]["event"], "done")


if __name__ == "__main__":
    unittest.main()
