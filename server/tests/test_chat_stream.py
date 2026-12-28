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
        self.assertEqual(names[0], "turn")
        self.assertEqual(names[1], "meta")
        self.assertEqual(ev[1]["emotion"], "smug")
        self.assertEqual(ev[1]["pose"], "crossed_arms")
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
        self.assertEqual([e["event"] for e in ev], ["turn", "done"])
        self.assertTrue(ev[-1]["response"]["error"])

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
        self.assertEqual([e["event"] for e in ev_bad], ["turn", "done"])
        self.assertTrue(ev_bad[-1]["response"]["error"])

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
        tc = gen_cfg.get("thinkingConfig") or {}
        self.assertNotIn("thinkingBudget", tc)
        self.assertNotIn("thinkingLevel", tc)
        if tc:
            inc = tc.get("includeThoughts") if "includeThoughts" in tc else tc.get("include_thoughts")
            self.assertIs(inc, False)
        self.assertIn("temperature", gen_cfg)
        self.assertIn("maxOutputTokens", gen_cfg)
        self.assertTrue(body["contents"][-1]["parts"][0]["text"])
        self.assertTrue(body["systemInstruction"]["parts"][0]["text"])
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertFalse(done.get("error"))
        self.assertIn("Payload válido.", done["response"])

    def test_openai_reasoning_deltas_emit_thinking_sse_isolated_from_tts_and_db(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "Analisando o paradoxo..."}}]},
            {"choices": [{"delta": {"reasoning": " Passo 2 da dedução."}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "content": "<!--emotion:analytical--> <!--ja:表の音声よ。--> Resposta final visível aqui."
                        }
                    }
                ]
            },
        ]
        body = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode("utf-8")
        req = self.payload(canonicalVoice=True)
        with mock_groq(lambda r: httpx.Response(200, content=body)):
            ev = read_events(self.client, req)

        thinking_evs = [e for e in ev if e.get("event") == "thinking"]
        sent_evs = [e for e in ev if e.get("event") == "sentence"]
        done = next(e for e in ev if e.get("event") == "done")["response"]

        self.assertEqual("".join(e["text"] for e in thinking_evs), "Analisando o paradoxo... Passo 2 da dedução.")
        self.assertEqual(done["thinking"], "Analisando o paradoxo... Passo 2 da dedução.")
        self.assertEqual(done["response"], "Resposta final visível aqui.")
        self.assertEqual(done["ttsResponse"], "表の音声よ。")
        for s in sent_evs:
            self.assertNotIn("Analisando", s.get("text", ""))
            self.assertNotIn("Analisando", s.get("ttsText", ""))
        saved = [m for m in memory_store.get_session_messages(req["sessionId"]) if m["sender"] == "amadeus"]
        self.assertEqual(len(saved), 1)
        self.assertNotIn("Analisando", saved[0]["content"])
        self.assertIn("Resposta final visível aqui.", saved[0]["content"])

    def test_gemini_part_thought_and_include_thoughts_config_isolated(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        captured_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            captured_bodies.append(json.loads(request.content.decode("utf-8")))
            chunks = [
                {"candidates": [{"content": {"parts": [{"text": "Raciocínio secreto do Gemini.", "thought": True}]}}]},
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "<!--emotion:smile--> <!--ja:こんにちは。--> Olá, operador! Tudo pronto."
                                    }
                                ]
                            }
                        }
                    ]
                },
            ]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode("utf-8")
            return httpx.Response(200, content=body)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        req = self.payload(
            apiKey="AIza_test_gemini_thought_0005",
            selectedModel="gemini-2.5-flash",
            enableReasoning=True,
            canonicalVoice=True,
        )
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            ev = read_events(self.client, req)

        self.assertEqual(len(captured_bodies), 1)
        tc = captured_bodies[0]["generationConfig"]["thinkingConfig"]
        self.assertTrue(tc.get("includeThoughts") or tc.get("include_thoughts"))
        thinking_evs = [e for e in ev if e.get("event") == "thinking"]
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertEqual("".join(e["text"] for e in thinking_evs), "Raciocínio secreto do Gemini.")
        self.assertEqual(done["thinking"], "Raciocínio secreto do Gemini.")
        self.assertEqual(done["ttsResponse"], "こんにちは。")
        self.assertNotIn("secreto", done["response"])
        saved = [m for m in memory_store.get_session_messages(req["sessionId"]) if m["sender"] == "amadeus"]
        self.assertEqual(len(saved), 1)
        self.assertNotIn("secreto", saved[0]["content"])

    def test_gemini_reasoning_off_sends_include_thoughts_false_and_downgrades_on_400(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        captured_bodies = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            body_obj = json.loads(request.content.decode("utf-8"))
            captured_bodies.append(body_obj)
            if len(captured_bodies) == 1:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unknown name \"includeThoughts\": Cannot find field."}},
                )
            chunks = [
                {"candidates": [{"content": {"parts": [{"text": "Pensamento ignorado.", "thought": True}]}}]},
                {"candidates": [{"content": {"parts": [{"text": "<!--emotion:neutral--> Resposta sem vazamento."}]}}]},
            ]
            raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode("utf-8")
            return httpx.Response(200, content=raw)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        req = self.payload(
            apiKey="AIza_test_gemini_off_0006",
            selectedModel="gemini-flash-latest",
            enableReasoning=False,
            reasoningLevel="off",
        )
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            ev = read_events(self.client, req)

        self.assertEqual(len(captured_bodies), 2)
        tc0 = captured_bodies[0]["generationConfig"]["thinkingConfig"]
        inc0 = tc0.get("includeThoughts") if "includeThoughts" in tc0 else tc0.get("include_thoughts")
        self.assertIs(inc0, False)
        self.assertNotIn("thinkingConfig", captured_bodies[1]["generationConfig"])
        self.assertFalse(any(e.get("event") == "thinking" for e in ev))
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertEqual(done["response"], "Resposta sem vazamento.")
        self.assertIsNone(done.get("thinking"))

    def test_inline_think_tag_stream_isolated_from_tts_and_db(self):
        body = sse(
            "<think>planejamento secreto <!--ja:内部音声。--></think>",
            "<!--emotion:smile--> <!--ja:こんにちは。--> Olá, operador!",
        )
        req = self.payload(canonicalVoice=True)
        with mock_groq(lambda r: httpx.Response(200, content=body)):
            ev = read_events(self.client, req)

        thinking_evs = [e for e in ev if e.get("event") == "thinking"]
        sent_evs = [e for e in ev if e.get("event") == "sentence"]
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertIn("planejamento secreto", "".join(e["text"] for e in thinking_evs))
        self.assertIn("planejamento secreto", done["thinking"])
        self.assertEqual(done["ttsResponse"], "こんにちは。")
        self.assertEqual(done["response"], "Olá, operador!")
        self.assertTrue(all("内部音声" not in (s.get("ttsText") or "") for s in sent_evs))
        saved = [m for m in memory_store.get_session_messages(req["sessionId"]) if m["sender"] == "amadeus"]
        self.assertEqual(len(saved), 1)
        self.assertNotIn("planejamento secreto", saved[0]["content"])

    def test_thinking_only_stream_preserves_fallback_and_resets_thinking(self):
        from app.services.llm.gemini import clear_gemini_model_cache
        from app.services.llm.groq import clear_groq_model_cache

        calls = []

        def chat(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            calls.append(model)
            if len(calls) == 1:
                only_thought = (
                    f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': 'Pensamento abandonado.'}}]})}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=only_thought)
            return httpx.Response(200, content=sse("<!--emotion:happy--> Resposta limpa do segundo candidato."))

        clear_groq_model_cache()
        orch_module._model_cache.clear()
        req = self.payload()
        with mock_groq(chat):
            ev = read_events(self.client, req)

        self.assertEqual(len(calls), 2)
        names = [e["event"] for e in ev]
        self.assertIn("thinking", names)
        self.assertIn("thinking_reset", names)
        done = next(e for e in ev if e.get("event") == "done")["response"]
        self.assertIsNone(done.get("thinking"))
        self.assertEqual(done["response"], "Resposta limpa do segundo candidato.")
        saved = [m for m in memory_store.get_session_messages(req["sessionId"]) if m["sender"] == "amadeus"]
        self.assertEqual(len(saved), 1)
        self.assertNotIn("Pensamento abandonado", saved[0]["content"])

        # Gemini part.thought-only candidate 1 must also fall back to candidate 2
        gem_calls = []

        def gem_handler(request: httpx.Request) -> httpx.Response:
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
            gem_calls.append(str(request.url))
            if len(gem_calls) == 1:
                body = (
                    "data: "
                    + json.dumps({"candidates": [{"content": {"parts": [{"text": "Só pensei.", "thought": True}]}}]})
                    + "\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=body)
            body = (
                "data: "
                + json.dumps({"candidates": [{"content": {"parts": [{"text": "<!--emotion:happy--> Fallback Gemini ok."}]}}]})
                + "\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=body)

        def gem_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(gem_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", gem_factory):
            ev_gem = read_events(self.client, self.payload(apiKey="AIza_test_thought_fb_0006"))

        self.assertEqual(len(gem_calls), 2)
        self.assertIn("thinking_reset", [e["event"] for e in ev_gem])
        done_gem = next(e for e in ev_gem if e.get("event") == "done")["response"]
        self.assertIsNone(done_gem.get("thinking"))
        self.assertIn("Fallback Gemini ok.", done_gem["response"])

    def test_gemini_37_flash_minimal_400_auto_downgrade_cache_and_fallback(self):
        """HTTP 400 on thinkingLevel=MINIMAL in gemini-3.7-flash silently downgrades to LOW, caches on turn 2, and falls back when persistent."""
        from app.services.llm.gemini import clear_gemini_model_cache

        seen_levels_chat = []

        def chat_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            body = json.loads(request.content.decode("utf-8"))
            tc = (body.get("generationConfig") or {}).get("thinkingConfig") or {}
            lvl = tc.get("thinking_level") or tc.get("thinkingLevel")
            seen_levels_chat.append((str(request.url), lvl))
            if lvl == "MINIMAL":
                return httpx.Response(
                    400,
                    json={"error": {"message": "Thinking level MINIMAL is not supported for this model."}},
                )
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "<!--emotion:happy--> Downgrade ok."}]}}]},
            )

        def chat_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(chat_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", chat_factory):
            # Turn 1 (/api/chat): reasoningLevel="off" sends MINIMAL -> 400 -> silent downgrade to LOW -> 200
            r1 = self.client.post(
                "/api/chat",
                json=self.payload(
                    apiKey="AIza_test_g37_downgrade_0001",
                    selectedModel="gemini-3.7-flash",
                    reasoningLevel="off",
                ),
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertIsNone(d1.get("error"))
            self.assertIn("Downgrade ok.", d1["response"])
            self.assertEqual([lvl for _, lvl in seen_levels_chat], ["MINIMAL", "LOW"])

            # Turn 2 (/api/chat): RAM cache remembers ("gemini", "gemini-3.7-flash") -> sends LOW directly (0 HTTP 400)
            seen_levels_chat.clear()
            r2 = self.client.post(
                "/api/chat",
                json=self.payload(
                    apiKey="AIza_test_g37_downgrade_0001",
                    selectedModel="gemini-3.7-flash",
                    reasoningLevel="off",
                ),
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIsNone(r2.json().get("error"))
            self.assertEqual([lvl for _, lvl in seen_levels_chat], ["LOW"])

        # Stream path (/api/chat/stream): 400 on MINIMAL -> silent downgrade to LOW -> 200, cached on 2nd stream turn
        seen_levels_stream = []

        def stream_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            body = json.loads(request.content.decode("utf-8"))
            tc = (body.get("generationConfig") or {}).get("thinkingConfig") or {}
            lvl = tc.get("thinking_level") or tc.get("thinkingLevel")
            seen_levels_stream.append((str(request.url), lvl))
            if lvl == "MINIMAL":
                return httpx.Response(
                    400,
                    json={"error": {"message": "Thinking level MINIMAL is not supported for this model."}},
                )
            chunk = (
                "data: "
                + json.dumps({"candidates": [{"content": {"parts": [{"text": "<!--emotion:happy--> Stream downgrade ok."}]}}]})
                + "\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=chunk)

        def stream_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(stream_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", stream_factory):
            ev1 = read_events(
                self.client,
                self.payload(
                    apiKey="AIza_test_g37_stream_0002",
                    selectedModel="gemini-3.7-flash",
                    reasoningLevel="off",
                ),
            )
            done1 = next(e for e in ev1 if e.get("event") == "done")["response"]
            self.assertIsNone(done1.get("error"))
            self.assertIn("Stream downgrade ok.", done1["response"])
            self.assertEqual([lvl for _, lvl in seen_levels_stream], ["MINIMAL", "LOW"])

            seen_levels_stream.clear()
            ev2 = read_events(
                self.client,
                self.payload(
                    apiKey="AIza_test_g37_stream_0002",
                    selectedModel="gemini-3.7-flash",
                    reasoningLevel="off",
                ),
            )
            done2 = next(e for e in ev2 if e.get("event") == "done")["response"]
            self.assertIsNone(done2.get("error"))
            self.assertEqual([lvl for _, lvl in seen_levels_stream], ["LOW"])

        # Persistent 400 even after full downgrade -> advances silently to next fallback candidate
        fb_models = []

        def persistent_400_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )
            url = str(request.url)
            fb_models.append(url)
            if "gemini-3.7-flash" in url:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Thinking level is not supported for this model."}},
                )
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "<!--emotion:neutral--> Fallback 2.5 ok."}]}}]},
            )

        def persistent_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(persistent_400_handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with patch.object(orch_module.httpx, "AsyncClient", persistent_factory):
            r_fb = self.client.post(
                "/api/chat",
                json=self.payload(
                    apiKey="AIza_test_g37_fb_0003",
                    selectedModel="gemini-3.7-flash",
                    reasoningLevel="off",
                    allowModelFallback=True,
                ),
            )
            self.assertEqual(r_fb.status_code, 200)
            d_fb = r_fb.json()
            self.assertIsNone(d_fb.get("error"))
            self.assertIn("Fallback 2.5 ok.", d_fb["response"])
            self.assertTrue(any("gemini-2.5-flash" in u for u in fb_models))

        # When entire chain fails, error is set and response is empty (never rendered as persona speech bubble)
        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        with mock_groq(lambda r: httpx.Response(400, text="bad parameter")):
            ev_err = read_events(self.client, self.payload(allowModelFallback=False))
            done_err = next(e for e in ev_err if e.get("event") == "done")["response"]
            self.assertTrue(done_err.get("error"))
            self.assertEqual(done_err.get("response"), "")


if __name__ == "__main__":
    unittest.main()
