import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx
from fastapi.testclient import TestClient
from main import app
from app.db.memory_store import MemoryStore, memory_store
from app.schemas.chat import ChatRequest
from app.services.metrics import MetricsRegistry, metrics_registry, percentile
from app.services.llm import orchestrator as orch_module
from app.services.qwen_tts.qwen_manager import QwenTTSManager

REAL_ASYNC_CLIENT = httpx.AsyncClient
KEY = "gsk_metrics0001"


def _sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}\n\n" for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _mock_groq(chat_handler):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "llama-a-70b"}, {"id": "llama-b-70b"}]})
        return chat_handler(request)

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return REAL_ASYNC_CLIENT(*args, **kwargs)

    return patch.object(orch_module.httpx, "AsyncClient", factory)


def _read_sse_events(client, payload):
    events = []
    with client.stream("POST", "/api/chat/stream", json=payload) as res:
        assert res.status_code == 200
        for block in res.iter_text():
            for part in block.split("\n\n"):
                for line in part.splitlines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:]))
    return events


class TestMetrics(unittest.TestCase):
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

    def test_01_registry_percentiles_and_cold_vs_warm(self):
        reg = MetricsRegistry(maxlen=10)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95), 48.0)

        self.assertTrue(reg.mark_llm_cold_start("groq:abcd"))
        self.assertFalse(reg.mark_llm_cold_start("groq:abcd"))

        reg.record_chat({"status": "ok", "cold_start": True, "model_discovery_ms": 420.0, "total_ms": 1500.0, "rag_ms": 20.0})
        reg.record_chat({"status": "ok", "cold_start": False, "model_discovery_ms": 110.0, "total_ms": 500.0, "rag_ms": 15.0})
        reg.record_chat({"status": "error", "cold_start": False, "llm_fallback_attempts": 2, "total_ms": 300.0})

        snap = reg.snapshot()
        self.assertEqual(snap["counters"]["chat_total"], 3)
        self.assertEqual(snap["counters"]["chat_errors"], 1)
        self.assertEqual(snap["counters"]["llm_fallbacks"], 2)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["cold_count"], 1)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["cold_avg_total_ms"], 1500.0)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["warm_count"], 1)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["warm_avg_total_ms"], 500.0)

    def test_02_metrics_endpoints_and_reset(self):
        res = self.client.get("/api/metrics")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("counters", data)
        self.assertIn("chat", data)
        self.assertIn("tts", data)
        self.assertEqual(data["counters"]["chat_total"], 0)

        sid = memory_store.create_session()
        chat_res = self.client.post("/api/chat", json={"message": "Olá Kurisu", "sessionId": sid, "selectedModel": "offline"})
        self.assertEqual(chat_res.status_code, 200)
        body = chat_res.json()
        self.assertIsInstance(body.get("metrics"), dict)
        self.assertGreaterEqual(body["metrics"]["rag_ms"], 0.0)
        self.assertGreaterEqual(body["metrics"]["total_ms"], 0.0)

        snap = self.client.get("/api/metrics").json()
        self.assertEqual(snap["counters"]["chat_total"], 1)

        reset_res = self.client.post("/api/metrics/reset")
        self.assertEqual(reset_res.status_code, 200)
        self.assertEqual(self.client.get("/api/metrics").json()["counters"]["chat_total"], 0)

    def test_03_chat_stream_metrics_cold_warm_and_fallback_attempts(self):
        calls = []

        def chat_handler(request):
            model = json.loads(request.content)["model"]
            calls.append(model)
            if len(calls) == 1:
                return httpx.Response(429, text="rate_limit")
            return httpx.Response(
                200,
                content=_sse(
                    "<!--emotion:smug--> ",
                    "<!--ja:問題ないわ。--> Sem problemas, operador. ",
                    "Tudo funcionando.",
                ),
            )

        sid = memory_store.create_session()
        with _mock_groq(chat_handler):
            ev1 = _read_sse_events(self.client, {"message": "Teste 1", "apiKey": KEY, "sessionId": sid, "canonicalVoice": True})
            ev2 = _read_sse_events(self.client, {"message": "Teste 2", "apiKey": KEY, "sessionId": sid})

        m1 = ev1[-1]["response"]["metrics"]
        m2 = ev2[-1]["response"]["metrics"]
        self.assertTrue(m1["cold_start"])
        self.assertFalse(m2["cold_start"])
        self.assertEqual(m1["llm_fallback_attempts"], 1)
        self.assertEqual(m2["llm_fallback_attempts"], 0)
        self.assertGreaterEqual(m1["model_discovery_ms"], 0.0)
        self.assertIsNotNone(m1["llm_ttft_ms"])
        self.assertIsNotNone(m1["llm_first_sentence_ms"])
        self.assertEqual(m1["canonical_ja_tags"], 1)

        snap = self.client.get("/api/metrics").json()
        self.assertEqual(snap["counters"]["chat_total"], 2)
        self.assertEqual(snap["counters"]["llm_fallbacks"], 1)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["cold_count"], 1)
        self.assertEqual(snap["chat"]["cold_vs_warm"]["warm_count"], 1)

    def test_04_tts_headers_and_stream_metrics(self):
        pcm_chunk = b"\x00\x01" * 24000  # 1.0s of 24kHz PCM16 mono

        async def fake_stream(**kwargs):
            async def _gen():
                yield pcm_chunk[:24000]
                yield pcm_chunk[24000:]
            return "audio/L16;rate=24000", _gen()

        with patch.object(QwenTTSManager, "synthesize_stream", side_effect=fake_stream):
            res = self.client.post(
                "/api/tts",
                json={"text": "Teste de métricas de voz.", "engine": "qwen3", "qwenMode": "remote", "stream": True},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("x-tts-engine"), "qwen3")
            self.assertEqual(res.headers.get("x-tts-fallback"), "false")
            self.assertEqual(res.headers.get("x-tts-mode"), "remote")
            self.assertIsNotNone(res.headers.get("x-tts-handshake-ms"))
            self.assertEqual(len(res.content), len(pcm_chunk))

        snap = self.client.get("/api/metrics").json()
        self.assertEqual(snap["counters"]["tts_total"], 1)
        self.assertEqual(snap["counters"]["tts_fallbacks"], 0)
        last_tts = snap["tts"]["last"]
        self.assertEqual(last_tts["engine_used"], "qwen3")
        self.assertEqual(last_tts["audio_duration_s"], 1.0)
        self.assertIsNotNone(last_tts["ttfb_ms"])
        self.assertIsNotNone(last_tts["realtime_speed_x"])

    def test_05_model_discovery_cache_and_single_embedding_reuse(self):
        from app.services.llm.groq import clear_groq_model_cache

        clear_groq_model_cache()
        models_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal models_calls
            if request.url.path.endswith("/models"):
                models_calls += 1
                return httpx.Response(200, json={"data": [{"id": "llama-a-70b"}]})
            return httpx.Response(200, content=_sse("<!--emotion:neutral--> Resposta rápida."))

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        sid = memory_store.create_session()
        with patch.object(orch_module.httpx, "AsyncClient", factory):
            _read_sse_events(self.client, {"message": "Turno 1 cache", "apiKey": "gsk_cache0001", "sessionId": sid})
            _read_sse_events(self.client, {"message": "Turno 2 cache", "apiKey": "gsk_cache0001", "sessionId": sid})
        self.assertEqual(models_calls, 1)

        # Verify embedding is computed only once across search_memories + get_learned_context + search_exemplars
        # Uses an isolated temporary store so CI environments with empty server/data/ still exercise real queries.
        with tempfile.TemporaryDirectory(prefix="amadeus_test_metrics_", ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            store = MemoryStore(sqlite_path=tmp_path / "metrics.db", chroma_dir=tmp_path / "memory_db")
            store.add_memory("research", "Curvas Temporais", "Equações de Kerr e paradoxo.", source="canonical")
            store.add_memory("user", "Estudo", "Pesquisa física teórica.", source="learned")
            store.exemplars_collection.upsert(
                ids=["ex_1"],
                documents=["Curvas temporais"],
                metadatas=[{"user": "Curvas temporais", "assistant": "Kerr.", "lang": "pt"}],
            )

            orig_ef = store.embedding_fn
            embed_calls = 0

            def counting_ef(texts):
                nonlocal embed_calls
                embed_calls += 1
                return orig_ef(texts)

            store._embed_cache.clear()
            with patch.object(store, "embedding_fn", side_effect=counting_ef):
                q = "Pesquisa sobre curvas temporais fechadas"
                mems = store.search_memories(q, max_kurisu=2, max_learned=2)
                store.get_learned_context(q, precomputed_learned=[m for m in mems if m.get("source") == "learned"])
                store.search_exemplars(q, n_results=1, lang="pt")
            self.assertEqual(embed_calls, 1)

    def test_06_kv_prefix_cache_prompt_ordering(self):
        persona = {
            "systemPrompt": "BASE_SYSTEM_PROMPT",
            "languageProfiles": {
                "pt": "PT_LANG_PROFILE",
                "en": "EN_LANG_PROFILE",
            },
            "canonicalVoicePrompt": "CANONICAL_VOICE_PROMPT",
        }
        semantic_matches = [
            {
                "id": "mem_01",
                "title": "Digitalização",
                "content": "Mapeamento sináptico em Viktor Chondria.",
                "emotionalWeight": "Factual",
                "source": "canonical",
            }
        ]
        history = [
            {"role": "user", "content": "Olá"},
            {"role": "assistant", "content": "Olá."},
        ]

        with patch.object(memory_store, "get_learned_context", return_value=[]), \
             patch.object(memory_store, "search_exemplars", return_value=[]):
            pt_prompt = orch_module.orchestrator._build_system_prompt(
                ChatRequest(message="Explique o Amadeus", lang="pt", canonicalVoice=True),
                persona,
                semantic_matches,
                "Explique o Amadeus",
                history,
                "Resumo prévio da sessão.",
                120.0,
                "Assunto da ligação anterior",
            )
            en_prompt = orch_module.orchestrator._build_system_prompt(
                ChatRequest(message="Explain Amadeus", lang="en", canonicalVoice=False),
                persona,
                semantic_matches,
                "Explain Amadeus",
                history,
                "Previous summary.",
                120.0,
                "Previous topic",
            )

        self.assertLess(pt_prompt.index("BASE_SYSTEM_PROMPT"), pt_prompt.index("PT_LANG_PROFILE"))
        self.assertLess(pt_prompt.index("PT_LANG_PROFILE"), pt_prompt.index("CANONICAL_VOICE_PROMPT"))
        self.assertLess(pt_prompt.index("CANONICAL_VOICE_PROMPT"), pt_prompt.index("MEMÓRIAS DIGITALIZADAS"))
        self.assertLess(pt_prompt.index("MEMÓRIAS DIGITALIZADAS"), pt_prompt.index("RESUMO DO CONTEXTO ANTERIOR"))
        self.assertLess(pt_prompt.index("RESUMO DO CONTEXTO ANTERIOR"), pt_prompt.index("[TELEMETRIA DA CHAMADA AMADEUS]"))

        self.assertLess(en_prompt.index("BASE_SYSTEM_PROMPT"), en_prompt.index("EN_LANG_PROFILE"))
        self.assertLess(en_prompt.index("EN_LANG_PROFILE"), en_prompt.index("[LANGUAGE ANCHOR]"))
        self.assertLess(en_prompt.index("[LANGUAGE ANCHOR]"), en_prompt.index("MEMÓRIAS DIGITALIZADAS"))
        self.assertLess(en_prompt.index("MEMÓRIAS DIGITALIZADAS"), en_prompt.index("[AMADEUS CALL TELEMETRY]"))
        self.assertIn("below", en_prompt.split("[LANGUAGE ANCHOR]")[1].split("\n\n")[0])

    def test_04_metrics_registry_thread_safety_and_sqlite_indexes(self):
        import threading

        reg = MetricsRegistry(maxlen=30)
        errors = []

        def writer():
            try:
                for i in range(60):
                    reg.record_chat({"status": "ok", "total_ms": float(i)})
                    reg.record_tts({"status": "ok", "total_ms": float(i)})
                    reg.record_turn_check({"complete": True, "probability": 0.9, "backend": "smart_turn_onnx"})
            except Exception as exc:
                errors.append(exc)

        def reader():
            try:
                for _ in range(40):
                    snap = reg.snapshot()
                    self.assertIn("counters", snap)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer), threading.Thread(target=writer), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])

        with tempfile.TemporaryDirectory(prefix="amadeus_idx_", ignore_cleanup_errors=True) as tmp_dir:
            s = MemoryStore(sqlite_path=Path(tmp_dir) / "idx.db", chroma_dir=Path(tmp_dir) / "chroma")
            with s._conn() as conn:
                idx_names = {
                    row[1]
                    for row in conn.execute("SELECT type, name FROM sqlite_master WHERE type='index'").fetchall()
                }
            self.assertIn("idx_messages_session_ts", idx_names)
            self.assertIn("idx_memories_superseded", idx_names)


if __name__ == "__main__":
    unittest.main()
