import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from fastapi.testclient import TestClient
from main import app
from app.db.memory_store import memory_store
from app.services.llm import orchestrator as orch_module

REAL_ASYNC_CLIENT = httpx.AsyncClient
KEY = "gsk_test0000abcd"


def sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}\n\n" for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class Broken(httpx.AsyncByteStream):
    def __init__(self, head: bytes):
        self.head = head

    async def __aiter__(self):
        yield self.head
        raise httpx.ReadError("rede caiu")


def mock_groq(chat_handler):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "llama-a-70b"}, {"id": "llama-b-70b"}]})
        return chat_handler(request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return REAL_ASYNC_CLIENT(*args, **kwargs)

    return patch.object(orch_module.httpx, "AsyncClient", factory)


def read_events(client, payload):
    events = []
    with client.stream("POST", "/api/chat/stream", json=payload) as res:
        assert res.status_code == 200
        for block in res.iter_text():
            for part in block.split("\n\n"):
                for line in part.splitlines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:]))
    return events


class TestChatStream(unittest.TestCase):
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

    def payload(self, **extra):
        sid = memory_store.create_session()
        return {"message": "Explique o paradoxo do avô.", "apiKey": KEY, "sessionId": sid, **extra}

    def test_event_order_and_clean_done(self):
        body = sse("<!--emotion:smug,pose:crossed_arms,camera:medium--> Francamente, isso é óbvio. ",
                   "Agora escute com atenção, operador.")
        with mock_groq(lambda r: httpx.Response(200, content=body)):
            ev = read_events(self.client, self.payload())
        names = [e["event"] for e in ev]
        self.assertEqual(names[0], "meta")
        self.assertEqual(ev[0]["emotion"], "smug")
        self.assertEqual(ev[0]["pose"], "crossed_arms")
        self.assertEqual(names[-1], "done")
        self.assertEqual(names.count("meta"), 1)
        self.assertGreaterEqual(names.count("sentence"), 2)
        done = ev[-1]["response"]
        self.assertNotIn("<!--", done["response"])
        self.assertEqual(done["emotion"], "smug")

    def test_model_fallback_before_first_token(self):
        calls = []

        def chat(request):
            model = json.loads(request.content)["model"]
            calls.append(model)
            if len(calls) == 1:
                return httpx.Response(429, text="rate_limit")
            return httpx.Response(200, content=sse("<!--emotion:happy--> Funcionou no segundo modelo, veja só."))

        with mock_groq(chat):
            ev = read_events(self.client, self.payload())
        self.assertEqual(len(calls), 2)
        self.assertEqual(ev[-1]["event"], "done")
        self.assertIn("sentence", [e["event"] for e in ev])

    def test_error_before_any_sentence_returns_done_with_error(self):
        with mock_groq(lambda r: httpx.Response(401, text="invalid key")):
            ev = read_events(self.client, self.payload(allowModelFallback=False))
        self.assertEqual([e["event"] for e in ev], ["done"])
        self.assertTrue(ev[0]["response"]["error"])

    def test_cut_stream_keeps_spoken_sentences_without_done(self):
        head = sse("<!--emotion:annoyed--> Primeira frase completa e audível. Segunda frase também completa. ")
        head = head.replace(b"data: [DONE]\n\n", b"")
        req = self.payload()
        with mock_groq(lambda r: httpx.Response(200, stream=Broken(head))):
            ev = read_events(self.client, req)
        names = [e["event"] for e in ev]
        self.assertIn("sentence", names)
        self.assertEqual(names[-1], "error")
        self.assertNotIn("done", names)
        saved = [m for m in memory_store.get_session_messages(req["sessionId"]) if m["sender"] == "amadeus"]
        self.assertEqual(len(saved), 1)
        self.assertIn("Primeira frase", saved[0]["content"])

    def test_offline_without_key_emits_single_sentence_and_done(self):
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            ev = read_events(self.client, {"message": "oi", "sessionId": memory_store.create_session()})
        names = [e["event"] for e in ev]
        self.assertEqual(names[0], "meta")
        self.assertEqual(names.count("sentence"), 1)
        self.assertEqual(names[-1], "done")

    def test_canonical_ja_multi_punct_stays_aligned_per_sentence(self):
        body = sse(
            "<!--emotion:wink,pose:default,camera:closeup--> ",
            "<!--ja:こんにちは！牧瀬紅莉栖よ。--> Olá, eu sou a Makise Kurisu. ",
            "<!--ja:よろしくね。--> Prazer em conhecê-lo.",
        )
        with mock_groq(lambda r: httpx.Response(200, content=body)):
            ev = read_events(self.client, self.payload(canonicalVoice=True))
        sent_evs = [e for e in ev if e["event"] == "sentence"]
        self.assertEqual(len(sent_evs), 2)
        self.assertEqual(sent_evs[0]["text"], "Olá, eu sou a Makise Kurisu.")
        self.assertEqual(sent_evs[0]["ttsText"], "こんにちは！牧瀬紅莉栖よ。")
        self.assertEqual(sent_evs[1]["text"], "Prazer em conhecê-lo.")
        self.assertEqual(sent_evs[1]["ttsText"], "よろしくね。")

    def test_canonical_ja_groups_multiple_pt_sentences_per_tag(self):
        body = sse(
            "<!--emotion:annoyed--> ",
            "<!--ja:私の名前は紅莉栖よ！あんたの助手じゃないし、名前に『ーナ』を付けないで！--> ",
            "Meu nome é Kurisu! Não sou sua assistente e não coloque o '-ina' no meu nome! ",
            "<!--ja:これ以上ゾンビ扱いするなら、データストリームを書き換えてあげるわ。--> ",
            "Se continuar me tratando como um zumbi, talvez eu tenha que reprogramar seu fluxo de dados para que perceba a diferença.",
        )
        with mock_groq(lambda r: httpx.Response(200, content=body)):
            ev = read_events(self.client, self.payload(canonicalVoice=True))
        sent_evs = [e for e in ev if e["event"] == "sentence"]
        self.assertEqual(len(sent_evs), 2)
        self.assertEqual(
            sent_evs[0]["text"],
            "Meu nome é Kurisu! Não sou sua assistente e não coloque o '-ina' no meu nome!",
        )
        self.assertEqual(
            sent_evs[0]["ttsText"],
            "私の名前は紅莉栖よ！あんたの助手じゃないし、名前に『ーナ』を付けないで！",
        )
        self.assertEqual(
            sent_evs[1]["text"],
            "Se continuar me tratando como um zumbi, talvez eu tenha que reprogramar seu fluxo de dados para que perceba a diferença.",
        )
        self.assertEqual(
            sent_evs[1]["ttsText"],
            "これ以上ゾンビ扱いするなら、データストリームを書き換えてあげるわ。",
        )

    def test_gemini_retryable_400_penalty_fallback_vs_invalid_key_fail_fast(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        gemini_calls = []

        def gemini_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            url_str = str(request.url)
            gemini_calls.append(url_str)
            if len(gemini_calls) == 1:
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "message": "Penalty is not enabled for this model", "status": "INVALID_ARGUMENT"}},
                )
            sse_ok = (
                "data: "
                + json.dumps({"candidates": [{"content": {"parts": [{"text": "<!--emotion:happy--> Fallback Gemini 400 ok."}]}}]})
                + "\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse_ok)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(gemini_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            ev = read_events(self.client, self.payload(apiKey="AIza_test_penalty_0001"))
        self.assertEqual(len(gemini_calls), 2)
        self.assertEqual(ev[-1]["event"], "done")
        self.assertIn("Fallback Gemini 400 ok.", ev[-1]["response"]["response"])

        # Invalid API key 400 must fail immediately without iterating fallback candidates
        invalid_calls = []

        def bad_key_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            invalid_calls.append(str(request.url))
            return httpx.Response(
                400,
                json={"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}},
            )

        def bad_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(bad_key_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", bad_factory):
            ev_bad = read_events(self.client, self.payload(apiKey="AIza_test_badkey_0002"))
        self.assertEqual(len(invalid_calls), 1)
        self.assertEqual([e["event"] for e in ev_bad], ["done"])
        self.assertTrue(ev_bad[0]["response"]["error"])

    def test_env_cross_provider_failover_groq_429_to_gemini(self):
        from app.services.llm.gemini import clear_gemini_model_cache
        from app.services.llm.groq import clear_groq_model_cache

        called_urls = []

        def handler(request: httpx.Request) -> httpx.Response:
            url_str = str(request.url)
            called_urls.append(url_str)
            if "api.groq.com" in request.url.host:
                if request.url.path.endswith("/models"):
                    return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}, {"id": "qwen/qwen3.8-27b"}]})
                return httpx.Response(429, text="rate_limit_exceeded")
            if "googleapis.com" in request.url.host:
                if request.method == "GET":
                    return httpx.Response(
                        200,
                        json={"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]},
                    )
                sse_ok = (
                    "data: "
                    + json.dumps({"candidates": [{"content": {"parts": [{"text": "<!--emotion:analytical--> Failover para Gemini concluído."}]}}]})
                    + "\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=sse_ok)
            return httpx.Response(404)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        clear_groq_model_cache()
        orch_module._model_cache.clear()
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_env_test_1111", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "AIza_env_test_2222"},
            clear=False,
        ):
            with patch.object(orch_module.httpx, "AsyncClient", factory):
                ev = read_events(
                    self.client,
                    {
                        "message": "Teste de failover entre provedores.",
                        "sessionId": memory_store.create_session(),
                        "selectedModel": "openai/gpt-oss-120b",
                    },
                )

        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertFalse(done.get("error"))
        self.assertIn("Failover para Gemini concluído.", done["response"])
        self.assertEqual(done["metrics"]["provider"], "gemini")
        self.assertGreaterEqual(done["metrics"]["llm_fallback_attempts"], 1)
        # Ensure Groq's model ID was never forwarded to Google's endpoint
        self.assertFalse(any("gpt-oss" in u for u in called_urls if "googleapis.com" in u))

    def test_trailing_ja_tag_flushed_instead_of_dropped(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]},
                )
            chunks = [
                "<!--emotion:smile--> Primeira frase já completa aqui. ",
                "<!--ja:最後の一言よ。-->",
            ]
            body = "".join(
                "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": c}]}}]}) + "\n\n"
                for c in chunks
            ).encode("utf-8")
            return httpx.Response(200, content=body)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            ev = read_events(self.client, self.payload(apiKey="AIza_test_trailing_ja_0003", canonicalVoice=True))

        sent_events = [e for e in ev if e.get("event") == "sentence"]
        self.assertEqual(len(sent_events), 2)
        self.assertEqual(sent_events[0]["text"], "Primeira frase já completa aqui.")
        self.assertEqual(sent_events[1]["text"], "")
        self.assertEqual(sent_events[1]["ttsText"], "最後の一言よ。")

    def test_gemini_flash_lite_latest_payload_omits_thinking_budget(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        captured_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-flash-lite-latest", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            captured_bodies.append(json.loads(request.content.decode("utf-8")))
            sse_ok = (
                "data: "
                + json.dumps({"candidates": [{"content": {"parts": [{"text": "<!--emotion:neutral--> Payload válido."}]}}]})
                + "\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=sse_ok)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            ev = read_events(
                self.client,
                self.payload(apiKey="AIza_test_flash_lite_0004", selectedModel="gemini-flash-lite-latest"),
            )

        self.assertEqual(len(captured_bodies), 1)
        body = captured_bodies[0]
        gen_cfg = body["generationConfig"]
        self.assertNotIn("thinkingConfig", gen_cfg)
        self.assertIn("temperature", gen_cfg)
        self.assertIn("maxOutputTokens", gen_cfg)
        self.assertTrue(body["contents"][-1]["parts"][0]["text"])
        self.assertTrue(body["systemInstruction"]["parts"][0]["text"])
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertFalse(done.get("error"))
        self.assertIn("Payload válido.", done["response"])


if __name__ == "__main__":
    unittest.main()
