import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx
from fastapi.testclient import TestClient

from main import app
from app.db.memory_store import MemoryStore, memory_store
from app.schemas.chat import ChatRequest, LlmConnectionInput
from app.schemas.cognitive import CoreMemoryPatch, ExtractedFact, SleepTimeConsolidation
from app.services.cognitive_worker import CognitiveWorker, cognitive_worker
from app.services.llm import background as bg_module
from app.services.llm import orchestrator as orch_module
from app.services.llm.registry import runtime_connections
from app.services.metrics import MetricsRegistry, metrics_registry

REAL_ASYNC_CLIENT = httpx.AsyncClient


class TestCognitiveCoreAndWorker(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="amadeus_test_cog_", ignore_cleanup_errors=True)
        tmp_path = Path(self._tmp.name)
        self.sqlite_path = tmp_path / "cog.db"
        self.chroma_dir = tmp_path / "chroma"
        self.store = MemoryStore(sqlite_path=self.sqlite_path, chroma_dir=self.chroma_dir)
        self.metrics = MetricsRegistry(maxlen=20)
        runtime_connections.clear()

    def tearDown(self):
        runtime_connections.clear()
        self._tmp.cleanup()

    def test_01_core_memory_ram_cache_persistence_sanitization_and_preservation(self):
        self.assertEqual(self.store.get_core_memory_snapshot(), {})
        self.assertEqual(self.store.format_core_memory_block("pt"), "")

        dirty_profile = "Operador:\nLucca\x07\t" + ("X" * 450)
        snap1 = self.store.apply_core_memory_patch({
            "operator_profile": dirty_profile,
            "current_projects": "OpenAmadeus v0.4.0",
            "unknown_key": "ignored",
        })
        self.assertEqual(set(snap1.keys()), {"operator_profile", "current_projects"})
        self.assertEqual(len(snap1["operator_profile"]["content"]), 400)
        self.assertNotIn("\n", snap1["operator_profile"]["content"])
        self.assertNotIn("\x07", snap1["operator_profile"]["content"])
        self.assertEqual(snap1["operator_profile"]["version"], 1)

        # Empty/None values never overwrite valid Core Memory blocks
        snap2 = self.store.apply_core_memory_patch({
            "operator_profile": "",
            "current_projects": "OpenAmadeus Cognitive Core",
            "preferences": None,
        })
        self.assertEqual(snap2["operator_profile"]["version"], 1)
        self.assertEqual(snap2["current_projects"]["version"], 2)
        self.assertEqual(snap2["current_projects"]["content"], "OpenAmadeus Cognitive Core")

        # Hot-path read must be strictly RAM-only (zero SQLite I/O)
        with patch.object(self.store, "_conn", side_effect=AssertionError("SQLite accessed on hot path")):
            ram_snap = self.store.get_core_memory_snapshot()
            formatted = self.store.format_core_memory_block("pt")
        self.assertEqual(ram_snap["current_projects"]["content"], "OpenAmadeus Cognitive Core")
        self.assertTrue(formatted.startswith("[CORE MEMORY"))

        # Re-hydrates from SQLite on new MemoryStore instance
        reloaded = MemoryStore(sqlite_path=self.sqlite_path, chroma_dir=self.chroma_dir)
        self.assertEqual(reloaded.get_core_memory_snapshot()["current_projects"]["version"], 2)

    async def test_02_worker_sleep_time_runs_sqlite_off_event_loop_with_connection_scope(self):
        sid = self.store.create_session(persona_id="amadeus_real")
        self.store.save_message(sid, "user", "Estou preparando minhas entrevistas de Engenharia de IA.")
        self.store.save_message(sid, "amadeus", "Então revise arquitetura de agentes e memória com calma.")

        loop_thread_id = threading.get_ident()
        observed_threads = []
        observed_scoped = []

        orig_get_state = self.store.get_session_consolidation_state
        orig_apply_patch = self.store.apply_core_memory_patch
        orig_add_memory = self.store.add_memory
        orig_mark = self.store.mark_session_consolidated

        def wrap(fn):
            def inner(*args, **kwargs):
                observed_threads.append(threading.get_ident())
                observed_scoped.append(getattr(self.store._local, "conn", None) is not None)
                return fn(*args, **kwargs)
            return inner

        async def fake_complete(prompt, response_model, **kwargs):
            return bg_module.BackgroundResult(
                data=SleepTimeConsolidation(
                    session_summary="Operador focando em entrevistas de IA e memória.",
                    core_memory_updates=CoreMemoryPatch(
                        operator_profile="Candidato a estágio em Engenharia de IA.",
                        open_loops="Treinar casos de design de agentes.",
                    ),
                    facts=[
                        ExtractedFact(
                            title="Entrevista Blip",
                            content="Fase 2 focada em design de agentes em dezembro.",
                            category="user",
                            confidence=0.9,
                        ),
                        ExtractedFact(
                            title="Fato Incerto",
                            content="Talvez goste de chá verde.",
                            category="user",
                            confidence=0.4,
                        ),
                    ],
                ),
                provider="gemini",
                model="gemini-2.5-flash-lite",
                latency_ms=42.0,
                schema_retries=0,
                failovers=0,
            )

        worker = CognitiveWorker(
            store=self.store,
            metrics=self.metrics,
            complete_fn=fake_complete,
        )

        with patch.object(self.store, "get_session_consolidation_state", side_effect=wrap(orig_get_state)), \
             patch.object(self.store, "apply_core_memory_patch", side_effect=wrap(orig_apply_patch)), \
             patch.object(self.store, "add_memory", side_effect=wrap(orig_add_memory)), \
             patch.object(self.store, "mark_session_consolidated", side_effect=wrap(orig_mark)):
            ev = await worker.process_session(sid, reason="hangup")

        self.assertEqual(ev["status"], "ok")
        self.assertEqual(ev["facts_saved"], 1)
        self.assertEqual(ev["core_blocks_updated"], 2)
        self.assertGreaterEqual(len(observed_threads), 4)
        self.assertTrue(all(tid != loop_thread_id for tid in observed_threads))
        self.assertTrue(all(observed_scoped))

        learned = [m for m in self.store.get_all_memories() if m["source"] == "learned"]
        self.assertEqual(len(learned), 1)
        self.assertEqual(learned[0]["title"], "Entrevista Blip")

        core = self.store.get_core_memory_snapshot()
        self.assertIn("operator_profile", core)
        self.assertIn("open_loops", core)
        state = self.store.get_session_consolidation_state(sid)
        self.assertIsNotNone(state["consolidatedAt"])
        self.assertEqual(state["lastConsolidatedMsgId"], state["latestMsgId"])

    async def test_03_worker_coalescing_idempotency_idle_sweep_and_clean_stop(self):
        s_idle = self.store.create_session()
        self.store.save_message(s_idle, "user", "Mensagem antiga 1")
        self.store.save_message(s_idle, "amadeus", "Resposta antiga 1")

        s_active = self.store.create_session()
        self.store.save_message(s_active, "user", "Mensagem recente 1")
        self.store.save_message(s_active, "amadeus", "Resposta recente 1")

        # Backdate s_idle messages beyond idle_seconds threshold
        old_ts = time.time() - 600.0
        with self.store._conn() as conn:
            conn.execute("UPDATE messages SET timestamp = ? WHERE session_id = ?", (old_ts, s_idle))
            conn.commit()

        llm_calls = 0
        processed_evt = asyncio.Event()

        async def slow_complete(prompt, response_model, **kwargs):
            nonlocal llm_calls
            llm_calls += 1
            await asyncio.sleep(0.05)
            processed_evt.set()
            return bg_module.BackgroundResult(
                data=SleepTimeConsolidation(
                    session_summary="Sessão antiga consolidada.",
                    core_memory_updates=CoreMemoryPatch(preferences="Prefere Python e FastAPI."),
                    facts=[],
                ),
                provider="groq",
                model="llama-3.1-8b-instant",
                latency_ms=50.0,
                schema_retries=0,
                failovers=0,
            )

        worker = CognitiveWorker(
            store=self.store,
            metrics=self.metrics,
            complete_fn=slow_complete,
            idle_seconds=300.0,
            sweep_interval_sec=60.0,
        )
        worker.start()
        try:
            idle_queued = await worker.run_idle_sweep_once()
            self.assertEqual(idle_queued, 1)
            # Duplicate hangup for same queued session must coalesce into 1 LLM call
            self.assertFalse(worker.enqueue_session(s_idle, reason="hangup"))

            await asyncio.wait_for(processed_evt.wait(), timeout=2.0)
            await asyncio.wait_for(worker._queue.join(), timeout=2.0)
            self.assertEqual(llm_calls, 1)

            # Re-processing with no new messages must be idempotent noop
            noop_ev = await worker.process_session(s_idle, reason="hangup")
            self.assertEqual(noop_ev["status"], "noop")
            self.assertEqual(llm_calls, 1)

            # Idle sweep now finds nothing
            self.assertEqual(await worker.run_idle_sweep_once(), 0)

            snap = self.metrics.snapshot()
            self.assertEqual(snap["cognitive"]["jobs_enqueued"], 1)
            self.assertEqual(snap["cognitive"]["jobs_coalesced"], 1)
            self.assertEqual(snap["cognitive"]["jobs_completed"], 1)
            self.assertEqual(snap["cognitive"]["jobs_skipped_noop"], 1)
            self.assertTrue(snap["cognitive"]["worker_running"])
        finally:
            await worker.stop()

        self.assertFalse(worker._running)
        self.assertIsNone(worker._worker_task)
        self.assertIsNone(worker._idle_task)

    async def test_04_worker_session_backoff_and_circuit_breaker(self):
        s_bad = self.store.create_session()
        self.store.save_message(s_bad, "user", "Teste erro 1")
        self.store.save_message(s_bad, "amadeus", "Resposta erro 1")

        s_fresh = self.store.create_session()
        self.store.save_message(s_fresh, "user", "Outra sessão idle")
        self.store.save_message(s_fresh, "amadeus", "Resposta idle")

        s_probe = self.store.create_session()
        self.store.save_message(s_probe, "user", "Hangup probe")
        self.store.save_message(s_probe, "amadeus", "Resposta probe")

        old_ts = time.time() - 600.0
        with self.store._conn() as conn:
            conn.execute("UPDATE messages SET timestamp = ? WHERE session_id IN (?, ?)", (old_ts, s_bad, s_fresh))
            conn.commit()

        should_fail = True

        async def flaky_complete(prompt, response_model, **kwargs):
            if should_fail:
                return bg_module.BackgroundResult(
                    data=None,
                    provider="groq",
                    model="openai/gpt-oss-20b",
                    latency_ms=10.0,
                    schema_retries=0,
                    failovers=0,
                    error="simulated error",
                )
            return bg_module.BackgroundResult(
                data=SleepTimeConsolidation(
                    session_summary="Recuperado no probe half-open.",
                    core_memory_updates=CoreMemoryPatch(),
                    facts=[],
                ),
                provider="gemini",
                model="gemini-flash-lite-latest",
                latency_ms=15.0,
                schema_retries=0,
                failovers=0,
            )

        worker = CognitiveWorker(
            store=self.store,
            metrics=self.metrics,
            complete_fn=flaky_complete,
            idle_seconds=300.0,
            circuit_failure_threshold=3,
            circuit_cooldown_sec=300.0,
            session_backoff_base_sec=60.0,
        )

        # 1st failure puts s_bad into per-session backoff (s_fresh still eligible)
        ev1 = await worker.process_session(s_bad, reason="idle")
        self.assertEqual(ev1["status"], "error")
        self.assertFalse(self.metrics.snapshot()["cognitive"]["circuit_open"])
        worker.start()
        try:
            queued = await worker.run_idle_sweep_once()
            self.assertEqual(queued, 1)
            self.assertEqual(worker._queued_sessions, {s_fresh})
        finally:
            await worker.stop()

        # 2 more failures open the global circuit breaker -> idle sweep stops completely
        await worker.process_session(s_fresh, reason="idle")
        await worker.process_session(s_bad, reason="idle")
        self.assertTrue(self.metrics.snapshot()["cognitive"]["circuit_open"])
        self.assertEqual(await worker.run_idle_sweep_once(), 0)

        # Hangup probe succeeds -> closes circuit breaker and clears consecutive failure counter
        should_fail = False
        ev_ok = await worker.process_session(s_probe, reason="hangup")
        self.assertEqual(ev_ok["status"], "ok")
        self.assertFalse(self.metrics.snapshot()["cognitive"]["circuit_open"])

    async def test_05_worker_loop_records_backoff_on_unexpected_exception(self):
        worker = CognitiveWorker(
            store=self.store,
            metrics=self.metrics,
            session_backoff_base_sec=5.0,
            circuit_failure_threshold=2,
        )
        worker.start()
        try:
            with patch.object(worker, "process_session", side_effect=RuntimeError("db boom")):
                worker.enqueue_session("s_boom_1", reason="idle")
                worker.enqueue_session("s_boom_2", reason="idle")
                await asyncio.wait_for(worker._queue.join(), timeout=2.0)
        finally:
            await worker.stop()

        self.assertIn("s_boom_1", worker._session_backoff)
        self.assertTrue(worker._is_circuit_open())
        idle_ev = await worker.process_session("s_boom_1", reason="idle")
        self.assertEqual(idle_ev["provider"], "circuit_open")
        health = worker.health_snapshot()
        self.assertTrue(health["circuitOpen"])
        self.assertEqual(health["lastStatus"], "noop")
        self.assertEqual(health["lastErrorCode"], "circuit_open")
        self.assertIsNotNone(health["circuitCooldownRemainingSec"])

    async def test_06_e2e_chat_turn_ui_registry_think_json_to_learned_memory_and_health(self):
        secret_key = "sk-ui-e2e-secret-987654"
        bg_json = json.dumps({
            "session_summary": "Operador compartilhou preferencia por espresso duplo sem acucar.",
            "core_memory_updates": {"preferences": "Prefere espresso duplo sem acucar durante o trabalho."},
            "persona_memory_updates": {"last_reflection": "Ele realmente depende de cafeina forte."},
            "facts": [
                {
                    "title": "Cafe Espresso Duplo",
                    "content": "O operador prefere espresso duplo sem acucar enquanto programa.",
                    "category": "user",
                    "confidence": 0.93,
                    "emotional_weight": "Factual",
                }
            ],
        })
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            body = json.loads(request.content)
            msgs = body.get("messages") or []
            is_bg = any("cognitive memory consolidator" in str(m.get("content", "")).lower() for m in msgs)
            if is_bg:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": f"<think>Analyzing operator transcript carefully...</think>\n```json\n{bg_json}\n```",
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<!--emotion:smile--> Espresso duplo sem acucar? Pelo menos voce tem bom gosto para cafeina.",
                            }
                        }
                    ]
                },
            )

        def client_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        empty_env = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "",
            "GEMINI_API_KEYS": "",
            "GROQ_API_KEY": "",
            "GROQ_API_KEYS": "",
            "OPENROUTER_API_KEY": "",
            "OPENROUTER_API_KEYS": "",
            "DEEPSEEK_API_KEY": "",
            "MISTRAL_API_KEY": "",
            "AMADEUS_LOCAL_LLM_URL": "",
            "AMADEUS_LOCAL_LLM_MODEL": "",
        }
        orch = orch_module.LLMOrchestrator()
        worker = CognitiveWorker(
            store=self.store,
            metrics=self.metrics,
            complete_fn=bg_module.complete_background,
        )

        with patch.dict(os.environ, empty_env, clear=False), \
             patch.object(orch_module, "memory_store", self.store), \
             patch.object(orch_module.httpx, "AsyncClient", client_factory), \
             patch.object(bg_module.httpx, "AsyncClient", client_factory):
            chat_req = ChatRequest(
                message="Meu cafe favorito e espresso duplo sem acucar enquanto programo.",
                personaId="amadeus_kurisu",
                lang="pt",
                llmConnections=[
                    LlmConnectionInput(
                        id="ui-deepseek-e2e",
                        label="DeepSeek UI",
                        presetId="deepseek",
                        codec="openai",
                        baseUrl="https://api.deepseek.com/v1",
                        apiKey=secret_key,
                        model="deepseek-chat",
                        enabled=True,
                    )
                ],
            )
            chat_res = await orch.handle_chat(chat_req)
            self.assertIsNone(chat_res.error)
            self.assertTrue(chat_res.sessionId)

            ev = await worker.process_session(chat_res.sessionId, reason="hangup")

        self.assertGreaterEqual(call_count, 2)
        self.assertEqual(ev["status"], "ok")
        self.assertEqual(ev["provider"], "deepseek")
        self.assertEqual(ev["facts_saved"], 1)

        # Visible in hybrid retrieval (sqlite-vec + FTS5)
        recalled = self.store.search_memories(
            "qual e o cafe espresso favorito do operador",
            max_kurisu=0,
            max_learned=3,
            persona_id="amadeus_kurisu",
        )
        self.assertTrue(any(m["source"] == "learned" and m["title"] == "Cafe Espresso Duplo" for m in recalled))

        # Visible in MemoryInspectorModal backing query (/api/memories) & health endpoints without key leaks
        from app.api.v1.endpoints import health as health_ep, llm as llm_ep, memory as memory_ep

        with patch.object(memory_ep, "memory_store", self.store), \
             patch.object(health_ep, "cognitive_worker", worker), \
             patch.object(llm_ep, "cognitive_worker", worker):
            with TestClient(app) as client:
                mem_res = client.get("/api/memories", params={"persona_id": "amadeus_kurisu"})
                self.assertEqual(mem_res.status_code, 200)
                learned_items = [m for m in mem_res.json() if m["source"] == "learned"]
                self.assertEqual(len(learned_items), 1)
                self.assertEqual(learned_items[0]["title"], "Cafe Espresso Duplo")

                h_res = client.get("/api/health")
                self.assertEqual(h_res.status_code, 200)
                h_body = h_res.json()
                self.assertNotIn(secret_key, h_res.text)
                self.assertEqual(h_body["cognitiveWorker"]["lastStatus"], "ok")
                self.assertEqual(h_body["cognitiveWorker"]["lastFactsSaved"], 1)
                self.assertFalse(h_body["cognitiveWorker"]["circuitOpen"])
                self.assertGreaterEqual(h_body["cognitiveWorker"]["activeBgTargetsCount"], 1)

                s_res = client.get("/api/llm/status")
                self.assertEqual(s_res.status_code, 200)
                s_body = s_res.json()
                self.assertNotIn(secret_key, s_res.text)
                self.assertEqual(s_body["backgroundWorker"]["lastStatus"], "ok")
                self.assertEqual(len(s_body["runtimeConnections"]), 1)
                self.assertEqual(s_body["runtimeConnections"][0]["id"], "ui-deepseek-e2e")
                self.assertTrue(s_body["runtimeConnections"][0]["hasKey"])

    async def test_07_e1_a_single_slot_local_llm_defers_non_hangup_consolidation_and_drift(self):
        from app.services.llm.background import BackgroundResult
        from app.services.vram_profile import vram_coordinator

        sid = self.store.create_session()
        self.store.save_message(sid, "user", "Explique o sistema Amadeus.")
        self.store.save_message(sid, "amadeus", "O sistema Amadeus digitaliza memórias.")

        calls = 0

        async def _fake_complete(prompt, response_model, system_prompt=""):
            nonlocal calls
            calls += 1
            return BackgroundResult(
                data=SleepTimeConsolidation(session_summary="Resumo ok.", facts=[]),
                provider="llamacpp",
                model="qwen3-4b",
                latency_ms=10.0,
                schema_retries=0,
                failovers=0,
            )

        worker = CognitiveWorker(store=self.store, metrics=self.metrics, complete_fn=_fake_complete, idle_seconds=0.0)
        gpu_6gb = {"available": True, "name": "RTX 3050 6GB", "vram_total_mb": 6144, "vram_free_mb": 2000}

        try:
            vram_coordinator.reset_for_tests()
            vram_coordinator.set_profile("e1_a")
            vram_coordinator.mark_local_llm_active(model="qwen3-4b", vram_mb=3200)

            with patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_6gb), \
                 patch("app.services.cognitive_worker.has_cloud_bg_target", return_value=False):
                # 1. turn_checkpoint is deferred (zero LLM calls, zero circuit breaker failures)
                ev = await worker.process_session(sid, reason="turn_checkpoint")
                self.assertEqual(ev["status"], "deferred")
                self.assertEqual(ev["provider"], "local_e1a_deferred")
                self.assertEqual(calls, 0)
                self.assertEqual(worker._consecutive_failures, 0)

                # 2. idle sweep also defers while single-slot local LLM is active
                self.assertEqual(await worker.run_idle_sweep_once(), 0)

                # 3. anti-drift falls back to zero-LLM deterministic auditor without hitting local slot
                drift = await worker.audit_session_drift(sid)
                self.assertEqual(drift["provider"], "deterministic_local")
                self.assertEqual(calls, 0)

                # 4. explicit hangup still consolidates immediately
                ev_hangup = await worker.process_session(sid, reason="hangup")
                self.assertEqual(ev_hangup["status"], "ok")
                self.assertEqual(calls, 1)

            # 5. If a cloud BG provider IS configured, turn_checkpoint does not defer
            sid2 = self.store.create_session()
            self.store.save_message(sid2, "user", "Mais uma pergunta.")
            self.store.save_message(sid2, "amadeus", "Resposta curta.")
            with patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_6gb), \
                 patch("app.services.cognitive_worker.has_cloud_bg_target", return_value=True):
                ev_cloud = await worker.process_session(sid2, reason="turn_checkpoint")
                self.assertEqual(ev_cloud["status"], "ok")
                self.assertEqual(calls, 2)
        finally:
            vram_coordinator.reset_for_tests()


class TestPromptOrderingAndEndpoints(unittest.TestCase):
    def test_01_kv_prefix_cache_core_memory_order_and_fallback(self):
        persona = {
            "systemPrompt": "BASE_SYSTEM_PROMPT",
            "languageProfiles": {"pt": "PT_LANG_PROFILE", "en": "EN_LANG_PROFILE"},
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

        from app.services.llm.prompts import build_zone3_tail

        # 1. Core Memory populated -> sits at end of static Zone-1 KV prefix; dynamic blocks live in Zone-3 <turn_context>
        with patch.object(memory_store, "get_core_memory_snapshot", return_value={"operator_profile": {"content": "Lucca"}, "current_projects": {"content": "Amadeus"}}), \
             patch.object(memory_store, "format_core_memory_block", side_effect=lambda lc: f"[CORE MEMORY {lc}]:\n- operator_profile: Lucca"), \
             patch.object(memory_store, "get_learned_context", side_effect=AssertionError("should bypass get_learned_context when Core Memory is populated")), \
             patch.object(memory_store, "search_exemplars", return_value=[]):
            pt_req = ChatRequest(message="Explique", lang="pt", canonicalVoice=True)
            en_req = ChatRequest(message="Explain", lang="en", canonicalVoice=False)
            pt_prompt = orch_module.orchestrator._build_system_prompt(
                pt_req, persona, semantic_matches, "Explique", history, "Resumo prévio.", 120.0, "Tópico anterior",
            )
            pt_z3 = build_zone3_tail(
                pt_req, persona, semantic_matches, "Explique", history, "Resumo prévio.", 120.0, "Tópico anterior",
                mem_store=memory_store,
            )
            en_prompt = orch_module.orchestrator._build_system_prompt(
                en_req, persona, semantic_matches, "Explain", history, "Prior summary.", 120.0, "Prev topic",
            )
            en_z3 = build_zone3_tail(
                en_req, persona, semantic_matches, "Explain", history, "Prior summary.", 120.0, "Prev topic",
                mem_store=memory_store,
            )

        self.assertLess(pt_prompt.index("BASE_SYSTEM_PROMPT"), pt_prompt.index("PT_LANG_PROFILE"))
        self.assertLess(pt_prompt.index("PT_LANG_PROFILE"), pt_prompt.index("CANONICAL_VOICE_PROMPT"))
        self.assertLess(pt_prompt.index("CANONICAL_VOICE_PROMPT"), pt_prompt.index("[CORE MEMORY pt]"))
        self.assertNotIn("[TELEMETRIA DA CHAMADA]", pt_prompt)

        self.assertIn("<turn_context>", pt_z3)
        self.assertLess(pt_z3.index("MEMÓRIAS E REFERÊNCIAS RESGATADAS"), pt_z3.index("RESUMO DO CONTEXTO ANTERIOR"))
        self.assertLess(pt_z3.index("RESUMO DO CONTEXTO ANTERIOR"), pt_z3.index("[TELEMETRIA DA CHAMADA]"))
        self.assertIn("Tier ", pt_z3)
        self.assertIn("[ESTADO AFETIVO — TRAJETÓRIA]", pt_z3)

        self.assertLess(en_prompt.index("BASE_SYSTEM_PROMPT"), en_prompt.index("EN_LANG_PROFILE"))
        self.assertLess(en_prompt.index("EN_LANG_PROFILE"), en_prompt.index("[LANGUAGE ANCHOR]"))
        self.assertLess(en_prompt.index("[LANGUAGE ANCHOR]"), en_prompt.index("[CORE MEMORY en]"))
        self.assertLess(en_z3.index("RECALLED PERSONA MEMORIES"), en_z3.index("[CALL TELEMETRY]"))

        # 2. Core Memory empty -> Zone 3 falls back seamlessly to get_learned_context()
        fallback_facts = [{"id": "mem_f1", "title": "Café", "content": "Toma café preto sem açúcar."}]
        with patch.object(memory_store, "get_core_memory_snapshot", return_value={}), \
             patch.object(memory_store, "format_core_memory_block", return_value=""), \
             patch.object(memory_store, "get_learned_context", return_value=fallback_facts) as mock_learned, \
             patch.object(memory_store, "search_exemplars", return_value=[]):
            fb_req = ChatRequest(message="Oi", lang="pt")
            fb_prompt = orch_module.orchestrator._build_system_prompt(
                fb_req, persona, semantic_matches, "Oi", history, "", None, "",
            )
            fb_z3 = build_zone3_tail(
                fb_req, persona, semantic_matches, "Oi", history, "", None, "",
                mem_store=memory_store,
            )
        mock_learned.assert_called_once()
        self.assertNotIn("[CORE MEMORY", fb_prompt)
        self.assertIn("Toma café preto sem açúcar.", fb_z3)

    def test_02_endpoints_and_lifespan_lifecycle(self):
        metrics_registry.reset()
        sid = memory_store.create_session()
        try:
            with patch.dict(os.environ, {"AMADEUS_BG_PROVIDER": "off"}, clear=False):
                with TestClient(app) as client:
                    cm_res = client.get("/api/core-memory")
                    self.assertEqual(cm_res.status_code, 200)
                    self.assertIn("blocks", cm_res.json())

                    m_res = client.get("/api/metrics")
                    self.assertEqual(m_res.status_code, 200)
                    cog = m_res.json().get("cognitive")
                    self.assertIsInstance(cog, dict)
                    self.assertTrue(cog["worker_running"])

                    close_res = client.post(f"/api/sessions/{sid}/close")
                    self.assertEqual(close_res.status_code, 200)
                    body = close_res.json()
                    self.assertTrue(body["ok"])
                    self.assertTrue(body["consolidationQueued"])

                self.assertFalse(cognitive_worker._running)
        finally:
            memory_store.delete_session(sid)

    def test_consolidation_prompt_enforces_strict_speaker_attribution(self):
        from app.services.cognitive_worker import (
            _CONSOLIDATION_SYSTEM_PROMPT,
            _build_consolidation_prompt,
        )

        self.assertIn("STRICT SPEAKER ATTRIBUTION", _CONSOLIDATION_SYSTEM_PROMPT)
        self.assertIn("NEVER attribute the Assistant/Persona's own replies", _CONSOLIDATION_SYSTEM_PROMPT)
        prompt = _build_consolidation_prompt(
            [
                {"sender": "user", "content": "Eu prefiro café preto."},
                {"sender": "amadeus", "content": "Eu adoro Dr Pepper!"},
            ],
            {},
            "",
            persona_id="amadeus_kurisu",
        )
        self.assertIn("Operator: Eu prefiro café preto.", prompt)
        self.assertIn("Assistant (", prompt)
        self.assertIn("Eu adoro Dr Pepper!", prompt)

    def test_mcp_tool_schemas_deterministic_ordering(self):
        from app.services.mcp.mcp_client import MCPRegistry

        reg_a = MCPRegistry()
        reg_b = MCPRegistry()
        raw_z = {"name": "zeta", "description": "Z", "inputSchema": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}}
        raw_a = {"name": "alpha", "description": "A", "inputSchema": {"type": "object", "properties": {"y": {"type": "number"}, "x": {"type": "number"}}}}
        reg_a.register_external_connection("srv", object(), [raw_z, raw_a], read_only_tools=["zeta", "alpha"])
        reg_b.register_external_connection("srv", object(), [raw_a, raw_z], read_only_tools=["alpha", "zeta"])

        self.assertEqual(json.dumps(reg_a.to_openai_tools()), json.dumps(reg_b.to_openai_tools()))
        self.assertEqual(json.dumps(reg_a.to_gemini_declarations()), json.dumps(reg_b.to_gemini_declarations()))
        self.assertEqual([t["function"]["name"] for t in reg_a.to_openai_tools()], ["srv__alpha", "srv__zeta"])

    def test_shutdown_drain_flushes_short_unconsolidated_session(self):
        from app.schemas.cognitive import SleepTimeConsolidation
        from app.services.llm.background import BackgroundResult
        import app.services.cognitive_worker as cw_mod

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=Path(td) / "chroma")
                sid = store.create_session()
                store.save_message(sid, "user", "Meu aniversário é 12 de maio.")
                store.save_message(sid, "amadeus", "Anotado!")
                processed = []

                async def _fake_complete(_prompt, _model, **_kwargs):
                    processed.append(sid)
                    return BackgroundResult(
                        data=SleepTimeConsolidation(session_summary="Aniversário em 12 de maio."),
                        provider="mock",
                        model="mock-bg",
                        latency_ms=10.0,
                        schema_retries=0,
                        failovers=0,
                    )

                worker = CognitiveWorker(store=store, complete_fn=_fake_complete, sweep_interval_sec=60.0)
                worker.start()
                with patch.object(cw_mod, "get_active_bg_target_count", return_value=1):
                    await worker.stop(flush_timeout_sec=3.0)
                self.assertEqual(processed, [sid])
                self.assertIsNotNone(store.get_session_consolidation_state(sid)["lastConsolidatedMsgId"])

        asyncio.run(_run())

    def test_async_cognitive_appraisal_mood_only_staleness_and_reset_guard(self):
        from app.schemas.cognitive import AffectAppraisal, CheckpointConsolidation
        from app.services.llm.background import BackgroundResult

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                store = MemoryStore(sqlite_path=Path(td) / "appraisal.db", chroma_dir=None)
                sid = store.create_session(persona_id="amadeus_kurisu")
                store.save_message(sid, "user", "Gostei muito dessa conversa técnica.", persona_id="amadeus_kurisu")
                store.save_message(sid, "amadeus", "Que bom que ajudou.", persona_id="amadeus_kurisu")

                # 1. Fresh appraisal (staleness_turns == 0): shifts moodPad, keeps acutePad/lastEmotion untouched
                before = store.get_affect_state("amadeus_kurisu")

                async def _fresh_complete(_prompt, _model, **_kwargs):
                    return BackgroundResult(
                        data=CheckpointConsolidation(
                            session_summary="Warm technical chat",
                            affect_appraisal=AffectAppraisal(
                                user_tone="warm", valence_delta=0.35, friction_delta=-0.05, sincerity_check="sincere"
                            ),
                        ),
                        provider="mock",
                        model="mock-bg",
                        latency_ms=5.0,
                        schema_retries=0,
                        failovers=0,
                    )

                worker = CognitiveWorker(store=store, complete_fn=_fresh_complete)
                res = await worker.process_session(sid, reason="turn_checkpoint")
                self.assertEqual(res["status"], "ok")
                after_fresh = store.get_affect_state("amadeus_kurisu")
                self.assertGreater(after_fresh["moodPad"]["pleasure"], before["moodPad"]["pleasure"])
                self.assertAlmostEqual(after_fresh["acutePad"]["pleasure"], before["acutePad"]["pleasure"], places=3)
                self.assertEqual(after_fresh["lastEmotion"], before["lastEmotion"])

                # 2. Stale appraisal (2 new user turns arrive mid-flight -> staleness_turns >= 2 -> noop)
                store.save_message(sid, "user", "Novo turno para liberar consolidação.", persona_id="amadeus_kurisu")
                store.save_message(sid, "amadeus", "Certo.", persona_id="amadeus_kurisu")
                before_stale = store.get_affect_state("amadeus_kurisu")

                async def _stale_complete(_prompt, _model, **_kwargs):
                    store.save_message(sid, "user", "Turno extra 1 durante LLM.", persona_id="amadeus_kurisu")
                    store.save_message(sid, "user", "Turno extra 2 durante LLM.", persona_id="amadeus_kurisu")
                    return BackgroundResult(
                        data=CheckpointConsolidation(
                            session_summary="Stale appraisal",
                            affect_appraisal=AffectAppraisal(
                                user_tone="hostile", valence_delta=-0.4, friction_delta=0.3, sincerity_check="sincere"
                            ),
                        ),
                        provider="mock",
                        model="mock-bg",
                        latency_ms=5.0,
                        schema_retries=0,
                        failovers=0,
                    )

                worker_stale = CognitiveWorker(store=store, complete_fn=_stale_complete)
                await worker_stale.process_session(sid, reason="turn_checkpoint")
                after_stale = store.get_affect_state("amadeus_kurisu")
                self.assertAlmostEqual(after_stale["friction"], before_stale["friction"], places=4)
                self.assertAlmostEqual(after_stale["moodPad"]["pleasure"], before_stale["moodPad"]["pleasure"], places=3)

                # 3. Reset mid-flight (resetAt > appraisal_started_at -> noop)
                store.save_message(sid, "user", "Mais um turno antes do reset.", persona_id="amadeus_kurisu")
                store.save_message(sid, "amadeus", "Ok.", persona_id="amadeus_kurisu")

                async def _reset_complete(_prompt, _model, **_kwargs):
                    store.reset_affect_state("amadeus_kurisu", reset_rapport=True)
                    return BackgroundResult(
                        data=CheckpointConsolidation(
                            session_summary="Post-reset appraisal",
                            affect_appraisal=AffectAppraisal(
                                user_tone="hostile", valence_delta=-0.4, friction_delta=0.3, sincerity_check="sincere"
                            ),
                        ),
                        provider="mock",
                        model="mock-bg",
                        latency_ms=5.0,
                        schema_retries=0,
                        failovers=0,
                    )

                worker_reset = CognitiveWorker(store=store, complete_fn=_reset_complete)
                await worker_reset.process_session(sid, reason="turn_checkpoint")
                after_reset = store.get_affect_state("amadeus_kurisu")
                self.assertAlmostEqual(after_reset["friction"], 0.0, places=4)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
