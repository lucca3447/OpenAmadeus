import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("AMADEUS_DATA_DIR", tempfile.mkdtemp(prefix="amadeus_vis_route_"))

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from main import app
from app.db.memory_store import memory_store
from app.schemas.chat import ChatRequest, VisionImageAttachment
from app.services.llm import orchestrator as orch_module
from app.services.llm.gemini import clear_gemini_model_cache
from app.services.llm.groq import clear_groq_model_cache
from app.services.llm.providers import filter_vision_candidates, is_vision_capable_model
from app.services.metrics import metrics_registry

REAL_ASYNC_CLIENT = httpx.AsyncClient
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
GROQ_KEY = "gsk_visiontest000001"
GEMINI_KEY = "AIzaSyVisionTestKey0000000000000001"


def _sse(*deltas: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}\n\n" for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _mock_transport(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return REAL_ASYNC_CLIENT(*args, **kwargs)

    return patch.object(orch_module.httpx, "AsyncClient", factory)


def _read_sse(client: TestClient, payload: dict):
    events = []
    with client.stream("POST", "/api/chat/stream", json=payload) as res:
        assert res.status_code == 200
        for chunk in res.iter_text():
            for block in chunk.split("\n\n"):
                for line in block.splitlines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:]))
    return events


class TestVisionRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls._initial_sessions = set(r["id"] for r in memory_store.list_sessions())

    @classmethod
    def tearDownClass(cls):
        created = set(r["id"] for r in memory_store.list_sessions()) - cls._initial_sessions
        if created:
            with memory_store._conn() as conn:
                for sid in created:
                    conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                    conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
                conn.commit()

    def setUp(self):
        metrics_registry.reset()
        clear_groq_model_cache()
        clear_gemini_model_cache()
        orch_module.orchestrator.model_cache.clear()

    def test_01_schema_validation_limits_and_mimes(self):
        att = VisionImageAttachment(data=f"data:image/png;base64,{TINY_PNG_B64}", source="screen")
        self.assertEqual(att.mimeType, "image/png")
        self.assertEqual(att.data, TINY_PNG_B64)

        with self.assertRaises(ValidationError):
            VisionImageAttachment(data="data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=", source="file")

        with self.assertRaises(ValidationError):
            VisionImageAttachment(data="!!!not-base64!!!", mimeType="image/jpeg")

        oversized = base64.b64encode(b"0" * (2 * 1024 * 1024 + 64)).decode()
        with self.assertRaises(ValidationError):
            VisionImageAttachment(data=oversized, mimeType="image/jpeg")

        with self.assertRaises(ValidationError):
            ChatRequest(
                message="too many",
                images=[{"data": TINY_PNG_B64, "mimeType": "image/png"} for _ in range(5)],
            )

    def test_02_vision_candidate_filtering_for_gemma4_and_groq_fallback(self):
        self.assertTrue(is_vision_capable_model("openrouter", "google/gemma-4-31b-it:free"))
        self.assertTrue(is_vision_capable_model("groq", "meta-llama/llama-4-scout-17b-16e-instruct"))
        self.assertFalse(is_vision_capable_model("groq", "llama-3.3-70b-versatile"))

        or_filtered = filter_vision_candidates(
            "openrouter",
            ["nvidia/nemotron-3.5-lightning:free", "google/gemma-4-31b-it:free"],
            require_vision=True,
            strict_vision=True,
        )
        self.assertEqual(or_filtered, ["google/gemma-4-31b-it:free"])

        groq_fallback = filter_vision_candidates(
            "groq",
            ["llama-3.3-70b-versatile", "qwen/qwen3.8-27b"],
            require_vision=True,
            strict_vision=True,
        )
        self.assertIn("meta-llama/llama-4-scout-17b-16e-instruct", groq_fallback)

    def test_03_auto_promotes_groq_text_model_and_never_persists_base64(self):
        seen_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "llama-3.3-70b-versatile"},
                            {"id": "meta-llama/llama-4-scout-17b-16e-instruct"},
                        ]
                    },
                )
            body = json.loads(request.content.decode())
            seen_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "<!--emotion:analytical,pose:default,camera:closeup--> Esse erro de import é bem simples."
                            }
                        }
                    ]
                },
            )

        with _mock_transport(handler):
            res = self.client.post(
                "/api/chat",
                json={
                    "message": "Olha esse erro",
                    "apiKey": GROQ_KEY,
                    "selectedModel": "llama-3.3-70b-versatile",
                    "allowModelFallback": False,
                    "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "screen"}],
                    "textAttachments": [
                        {"name": "app.py", "kind": "code", "content": "KEY='sk-proj-supersecret1234567890'"}
                    ],
                },
            )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIsNone(data.get("error"))
        self.assertIn("llama-4-scout", data.get("visionModelUsed") or "")
        self.assertIsNone(data.get("fallbackModel"))
        self.assertEqual(data.get("secretsRedactedCount"), 1)

        self.assertEqual(len(seen_bodies), 1)
        self.assertEqual(seen_bodies[0]["model"], "meta-llama/llama-4-scout-17b-16e-instruct")
        user_msg = seen_bodies[0]["messages"][-1]
        self.assertIsInstance(user_msg["content"], list)
        self.assertIn("[REDACTED:API_KEY]", user_msg["content"][0]["text"])
        self.assertNotIn("sk-proj-supersecret1234567890", user_msg["content"][0]["text"])

        # Verify SQLite persisted ONLY compact visual synthesis marker, never base64 nor attachment body
        saved = memory_store.get_session_messages(data["sessionId"])
        user_saved = [m for m in saved if m["sender"] == "user"][-1]["content"]
        self.assertIn("[Visual(screen)]", user_saved)
        self.assertIn("[Anexo: app.py]", user_saved)
        self.assertNotIn(TINY_PNG_B64, user_saved)
        self.assertNotIn("REDACTED", user_saved)

    def test_04_local_vlm_route_streaming_and_ssrf_block(self):
        seen_urls = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse("<!--emotion:happy,pose:default,camera:closeup--> ", "Estou te vendo perfeitamente!"),
            )

        with _mock_transport(handler):
            events = _read_sse(
                self.client,
                {
                    "message": "Tá me vendo?",
                    "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "camera"}],
                    "visionConfig": {
                        "mode": "local",
                        "localBaseUrl": "http://127.0.0.1:11434/v1",
                        "localModel": "qwen2.5vl:7b",
                    },
                },
            )

        done_ev = [e for e in events if e.get("event") == "done"][-1]["response"]
        self.assertIn("qwen2.5vl:7b (Local VLM)", done_ev.get("visionModelUsed") or "")
        self.assertEqual(seen_urls, ["http://127.0.0.1:11434/v1/chat/completions"])
        snap = metrics_registry.snapshot()
        self.assertEqual(snap["vision"]["local_vlm_turns"], 1)
        self.assertEqual(snap["vision"]["camera_frames"], 1)

        # SSRF block on metadata URL
        res_ssrf = self.client.post(
            "/api/chat",
            json={
                "message": "test ssrf",
                "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "screen"}],
                "visionConfig": {
                    "mode": "local",
                    "localBaseUrl": "http://169.254.169.254/latest/meta-data",
                    "localModel": "qwen2.5vl:7b",
                },
            },
        )
        self.assertIn("SSRF", res_ssrf.json().get("error") or "")

    def test_05_dedicated_cloud_vision_key(self):
        seen_hosts = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_hosts.append(request.url.host)
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-2.5-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "<!--emotion:smile,pose:default,camera:closeup--> Vi pela chave Gemini dedicada."}
                                ]
                            }
                        }
                    ]
                },
            )

        with _mock_transport(handler):
            res = self.client.post(
                "/api/chat",
                json={
                    "message": "Olha isso",
                    "apiKey": GROQ_KEY,
                    "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "screen"}],
                    "visionConfig": {
                        "mode": "dedicated_cloud",
                        "dedicatedApiKey": GEMINI_KEY,
                    },
                },
            )

        self.assertEqual(res.status_code, 200)
        self.assertTrue(any("generativelanguage.googleapis.com" in h for h in seen_hosts))
        self.assertEqual(res.json().get("visionModelUsed"), "gemini-2.5-flash")

    def test_06_proactive_no_comment_token_diet_and_zero_history_pollution(self):
        seen_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "meta-llama/llama-4-scout-17b-16e-instruct"}]})
            body = json.loads(request.content.decode())
            seen_bodies.append(body)
            return httpx.Response(200, json={"choices": [{"message": {"content": "[NO_COMMENT]"}}]})

        sid = memory_store.create_session()
        for i in range(6):
            memory_store.save_message(sid, "user", f"u{i}")
            memory_store.save_message(sid, "amadeus", f"a{i}")
        before_count = len(memory_store.get_session_messages(sid))

        with _mock_transport(handler):
            events = _read_sse(
                self.client,
                {
                    "message": "[PROACTIVE]",
                    "sessionId": sid,
                    "apiKey": GROQ_KEY,
                    "systemEvent": "vision_proactive",
                    "silentNoComment": True,
                    "activeWindowTitle": "Bitwarden - Vault",
                    "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "screen"}],
                },
            )

        self.assertFalse(any(e.get("event") == "sentence" for e in events))
        done_resp = [e for e in events if e.get("event") == "done"][-1]["response"]
        self.assertTrue(done_resp["noComment"])

        # Token diet assertions: max_tokens=256, trimmed history (<= 4 turns + system + user = 6), no sensitive window leaked
        self.assertEqual(seen_bodies[0]["max_tokens"], 256)
        self.assertLessEqual(len(seen_bodies[0]["messages"]), 6)
        self.assertNotIn("Bitwarden", json.dumps(seen_bodies[0]))

        # Zero DB pollution
        self.assertEqual(len(memory_store.get_session_messages(sid)), before_count)
        snap = metrics_registry.snapshot()
        self.assertEqual(snap["vision"]["proactive_checks"], 1)
        self.assertEqual(snap["vision"]["proactive_no_comment"], 1)

    def test_07_zero_vision_prompt_overhead_on_text_only_turns(self):
        req = ChatRequest(message="Oi Kurisu", lang="pt")
        prompt = orch_module.orchestrator._build_system_prompt(
            req, {"systemPrompt": "Base", "languageProfiles": {}}, [], "Oi", [], "", None, ""
        )
        self.assertNotIn("[PERCEPÇÃO MULTIMODAL]", prompt)

    def test_08_proactive_companion_style_injects_recent_comments_and_gemini_latest_headroom(self):
        seen_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-flash-latest",
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    },
                )
            body = json.loads(request.content.decode())
            seen_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "<!--emotion:wink,pose:default,camera:closeup--> Espera, esse post no r/programming é sério mesmo?"
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        sid = memory_store.create_session()
        # Simulate consecutive assistant-only turns (greeting + prior proactive comment), which Gemini's model-pop would otherwise drop
        memory_store.save_message(sid, "amadeus", "Oi! Pronto pra navegar?")
        memory_store.save_message(sid, "amadeus", "Aquele meme do gato no teclado foi ótimo.")

        with _mock_transport(handler):
            res = self.client.post(
                "/api/chat",
                json={
                    "message": "[PROACTIVE_VISION]",
                    "sessionId": sid,
                    "apiKey": GEMINI_KEY,
                    "lang": "pt",
                    "systemEvent": "vision_proactive",
                    "silentNoComment": True,
                    "proactiveStyle": "companion",
                    "activeWindowTitle": "r/programming - Google Chrome",
                    "images": [{"data": TINY_PNG_B64, "mimeType": "image/png", "source": "screen"}],
                },
            )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data.get("noComment"))
        self.assertIn("r/programming", data.get("response") or "")
        self.assertEqual(len(seen_bodies), 1)
        body = seen_bodies[0]
        # Gemini -latest alias gets >= 1024 output tokens so hidden thinking cannot starve proactive text
        self.assertGreaterEqual(body["generationConfig"]["maxOutputTokens"], 1024)
        user_text = body["contents"][-1]["parts"][0]["text"]
        self.assertIn("COMPANHIA PROATIVA NA TELA", user_text)
        self.assertIn("Aquele meme do gato no teclado foi ótimo.", user_text)
        sys_text = body["systemInstruction"]["parts"][0]["text"]
        self.assertIn("[MODO COMPANHIA (CO-PILOT)]", sys_text)


if __name__ == "__main__":
    unittest.main()
