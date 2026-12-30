import asyncio
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from app.db.memory_store import MemoryStore
from app.schemas.cognitive import CoreMemoryPatch, ExtractedFact, SleepTimeConsolidation
from app.services.affect_engine import (
    ACUTE_HALF_LIFE_HOURS,
    ACUTE_SURFACE_WEIGHT,
    BASELINE_AROUSAL,
    BASELINE_DOMINANCE,
    BASELINE_PLEASURE,
    EMOTION_PAD_VECTORS,
    MOOD_CONGRUENCE_MAX_BOOST,
    MOOD_HALF_LIFE_HOURS,
    MOOD_INERTIA_ALPHA,
    MOOD_SURFACE_WEIGHT,
    compute_mood_congruence_boost,
    decay_affect,
    default_affect_state,
    format_affect_prompt,
    rapport_stage,
    update_affect,
)
from app.services.cognitive_worker import CognitiveWorker
from app.services.emotion_service import VALID_EMOTIONS
from app.services.llm.background import BackgroundResult
from app.services.metrics import MetricsRegistry


class TestAffectAndSlice5(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="amadeus_affect_", ignore_cleanup_errors=True)
        root = Path(self._tmp.name)
        self.store = MemoryStore(sqlite_path=root / "affect_test.db", chroma_dir=root / "chroma")

    def tearDown(self):
        self.store = None
        self._tmp.cleanup()

    def test_01_all_22_emotions_mapped_bounds_and_decay(self):
        self.assertEqual(set(EMOTION_PAD_VECTORS.keys()), set(VALID_EMOTIONS))
        for emo, (p, a, d) in EMOTION_PAD_VECTORS.items():
            self.assertGreaterEqual(p, -1.0, emo)
            self.assertLessEqual(p, 1.0, emo)
            self.assertGreaterEqual(a, -1.0, emo)
            self.assertLessEqual(a, 1.0, emo)
            self.assertGreaterEqual(d, -1.0, emo)
            self.assertLessEqual(d, 1.0, emo)

        t0 = 1_700_000_000.0
        # Kurisu OCEAN baseline ~ (-0.16, +0.22, +0.33)
        self.assertAlmostEqual(BASELINE_PLEASURE, -0.16, delta=0.01)
        self.assertAlmostEqual(BASELINE_AROUSAL, 0.22, delta=0.01)
        self.assertAlmostEqual(BASELINE_DOMINANCE, 0.33, delta=0.01)
        self.assertAlmostEqual(ACUTE_HALF_LIFE_HOURS, 0.25, places=4)
        self.assertAlmostEqual(MOOD_HALF_LIFE_HOURS, 6.0, places=4)
        self.assertAlmostEqual(MOOD_INERTIA_ALPHA, 0.28, places=4)

        state = {
            "personaId": "kurisu",
            "pleasure": 0.90,
            "arousal": 0.75,
            "dominance": -0.50,
            "acutePad": {"pleasure": 0.90, "arousal": 0.75, "dominance": -0.50},
            "moodPad": {"pleasure": 0.90, "arousal": 0.75, "dominance": -0.50},
            "rapport": 0.60,
            "trust": 0.65,
            "intimacy": 0.55,
            "friction": 0.0,
            "lastEmotion": "flustered",
            "tsundereActive": True,
            "updatedAt": t0,
        }
        # Mood half-life is 6 h: halfway back to OCEAN baseline after 6 h, rapport preserved
        half = decay_affect(state, now=t0 + 21600.0)
        self.assertAlmostEqual(half["moodPad"]["pleasure"], (0.90 + BASELINE_PLEASURE) / 2.0, places=3)
        self.assertAlmostEqual(half["moodPad"]["arousal"], (0.75 + BASELINE_AROUSAL) / 2.0, places=3)
        self.assertAlmostEqual(half["moodPad"]["dominance"], (-0.50 + BASELINE_DOMINANCE) / 2.0, places=3)
        self.assertAlmostEqual(half["pleasure"], (0.90 + BASELINE_PLEASURE) / 2.0, places=3)
        self.assertAlmostEqual(half["rapport"], 0.60, places=4)

        # After 12 days hiatus, rapport gently dips above floor 0.10
        long_gap = decay_affect(state, now=t0 + 12 * 86400.0)
        self.assertLess(long_gap["rapport"], 0.60)
        self.assertGreaterEqual(long_gap["rapport"], 0.10)

        # Chaining decay_affect -> update_affect at the same timestamp must NOT decay twice
        self.assertEqual(half["updatedAt"], t0 + 21600.0)
        chained = update_affect(half, "", "neutral", is_system_event=True, now=t0 + 21600.0)
        direct = update_affect(state, "", "neutral", is_system_event=True, now=t0 + 21600.0)
        self.assertAlmostEqual(chained["pleasure"], direct["pleasure"], places=4)
        exp_acute_p = half["acutePad"]["pleasure"] * 0.55 + EMOTION_PAD_VECTORS["neutral"][0] * 0.45
        exp_mood_p = half["moodPad"]["pleasure"] * (1.0 - MOOD_INERTIA_ALPHA) + exp_acute_p * MOOD_INERTIA_ALPHA
        exp_eff_p = ACUTE_SURFACE_WEIGHT * exp_acute_p + MOOD_SURFACE_WEIGHT * exp_mood_p
        self.assertAlmostEqual(chained["pleasure"], exp_eff_p, places=3)

    def test_02_inertia_and_tsundere_paradox_activation(self):
        t0 = time.time()
        state = default_affect_state(learned_count=8, now=t0)  # rapport starts at 0.45
        self.assertGreaterEqual(state["rapport"], 0.45)

        # Warm compliments + blushing push P high, A high, D low -> affective ambivalence active
        s1 = update_affect(state, "Você é muito linda e incrível, Kurisu! Obrigado!", "blushing", now=t0 + 10.0)
        s2 = update_affect(s1, "Sério, você é fofa demais e gosto de você!", "flustered", now=t0 + 25.0)
        self.assertTrue(s2["tsundereActive"])
        self.assertIn(s2["dominantEmotion"], ("tsundere", "blushing", "flustered"))
        self.assertGreater(s2["rapport"], state["rapport"])

        raw_pad_re = re.compile(r"[PAD]\s*=\s*[+-]?\d+\.\d+")
        for lang, marker in (
            ("pt", "Contenção afetiva sutil"),
            ("en", "Subtle self-consciousness"),
            ("ja", "控えめな照れ"),
        ):
            line = format_affect_prompt(s2, lang=lang)
            self.assertIn(marker, line)
            self.assertNotIn("Tsundere Paradox", line)
            self.assertIsNone(raw_pad_re.search(line), f"Raw PAD float leaked into Talker prompt: {line}")
            self.assertNotIn("Rapport=", line)

        # Verify real-world affective terminology (no roleplay jargon)
        stages = [
            rapport_stage(0.10, "pt")[1],
            rapport_stage(0.30, "pt")[1],
            rapport_stage(0.60, "pt")[1],
            rapport_stage(0.85, "pt")[1],
        ]
        self.assertEqual(stages, ["Contato Inicial", "Engajamento Ativo", "Confiança Estabelecida", "Alta Sintonia"])
        for lbl in stages:
            self.assertNotIn("Tsundere", lbl)
            self.assertNotIn("LabMem", lbl)

    def test_03_reconsolidation_and_mood_congruent_tie_breaker(self):
        m_pos = self.store.add_memory(
            category="anecdote",
            title="Café do Lab 304",
            content="Vitória na publicação do artigo sobre redes neurais e brinde com Dr Pepper.",
            emotional_weight="Entusiasmo e alegria genuína",
            source="learned",
        )
        m_neg = self.store.add_memory(
            category="anecdote",
            title="Osciloscópio Queimado",
            content="Curto-circuito no laboratório destruiu a placa de sensores durante a tempestade.",
            emotional_weight="Tristeza e angústia contida",
            source="learned",
        )
        self.assertEqual(m_pos["accessCount"], 0)

        touched = self.store.touch_recalled_memories([m_pos["id"], "lore_ibn5100"])
        self.assertEqual(touched, 1)
        all_mems = {m["id"]: m for m in self.store.get_all_memories()}
        self.assertEqual(all_mems[m_pos["id"]]["accessCount"], 1)
        self.assertIsNotNone(all_mems[m_pos["id"]]["lastAccessedAt"])
        self.assertEqual(all_mems[m_neg["id"]]["accessCount"], 0)

        # Mood-congruence noise is decoupled from RRF retrieval (affective salience lives in Reconsider v2)
        res_neutral = self.store.search_memories("artigo redes neurais Dr Pepper", affect_state={"pleasure": 0.0})
        res_happy = self.store.search_memories("artigo redes neurais Dr Pepper", affect_state={"pleasure": 0.9})
        self.assertTrue(res_neutral and res_happy)
        self.assertEqual(res_neutral[0]["rrfScore"], res_happy[0]["rrfScore"])

        from app.services.llm.reconsider_gate import evaluate_reconsider_gate

        ood_raw = self.store.search_memories("oi tudo bem?", affect_state={"pleasure": 0.9})
        ood = evaluate_reconsider_gate(ood_raw, query="oi tudo bem?", persona_id="amadeus_kurisu")
        self.assertEqual(ood, [])

    def test_04_cognitive_worker_consolidation_boosts_rapport(self):
        sid = self.store.create_session()
        self.store.save_message(sid, "user", "Meu projeto principal é o OpenAmadeus em Python.")
        self.store.save_message(sid, "amadeus", "Interessante, vou anotar isso.")

        before = self.store.get_affect_state("kurisu")
        fake_data = SleepTimeConsolidation(
            session_summary="Conversa sobre o projeto OpenAmadeus.",
            core_memory_updates=CoreMemoryPatch(current_projects="OpenAmadeus em Python"),
            facts=[
                ExtractedFact(
                    title="Projeto OpenAmadeus",
                    content="O operador desenvolve o OpenAmadeus em Python.",
                    category="user",
                    confidence=0.92,
                )
            ],
        )

        async def _fake_complete(*_args, **_kwargs):
            return BackgroundResult(
                data=fake_data,
                provider="groq",
                model="fake-bg",
                latency_ms=12.0,
                schema_retries=0,
                failovers=0,
            )

        worker = CognitiveWorker(store=self.store, metrics=MetricsRegistry(), complete_fn=_fake_complete)
        res = asyncio.run(worker.process_session(sid, reason="hangup"))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["facts_saved"], 1)

        after = self.store.get_affect_state("kurisu")
        self.assertGreater(after["rapport"], before["rapport"])

    def test_05_rest_endpoints_core_memory_affect_and_chat_propagation(self):
        from main import app
        import app.api.v1.endpoints.memory as mem_ep
        import app.services.llm.orchestrator as orch_mod

        with patch.object(mem_ep, "memory_store", self.store), patch.object(orch_mod, "memory_store", self.store):
            client = TestClient(app)

            # 1. Core Memory PUT & DELETE + invalid key 400
            put_res = client.put(
                "/api/core-memory",
                json={"operator_profile": "Lucca, engenheiro de software.", "open_loops": "Finalizar Fatia 5"},
            )
            self.assertEqual(put_res.status_code, 200)
            blocks = put_res.json()["blocks"]
            self.assertIn("operator_profile", blocks)
            self.assertIn("open_loops", blocks)

            del_res = client.delete("/api/core-memory/open_loops")
            self.assertEqual(del_res.status_code, 200)
            self.assertNotIn("open_loops", del_res.json()["blocks"])
            self.assertIn("operator_profile", del_res.json()["blocks"])

            bad_del = client.delete("/api/core-memory/invalid_key")
            self.assertEqual(bad_del.status_code, 400)

            # 2. Affect GET + /api/chat offline + /api/chat/stream propagate affectState
            g0 = client.get("/api/affect?lang=pt")
            self.assertEqual(g0.status_code, 200)
            self.assertIn("pleasure", g0.json())
            self.assertIn("rapport", g0.json())

            chat_res = client.post(
                "/api/chat",
                json={"message": "Kurisu, vamos debater física e neurociência do Amadeus!", "selectedModel": "offline"},
            )
            self.assertEqual(chat_res.status_code, 200)
            body = chat_res.json()
            self.assertIsInstance(body.get("affectState"), dict)
            self.assertGreater(body["affectState"]["rapport"], g0.json()["rapport"])

            # 3. Reset PAD preserving rapport vs resetting rapport
            from app.services.affect_engine import get_persona_affect_profile
            keep_r = client.post("/api/affect/reset", json={"resetRapport": False})
            self.assertEqual(keep_r.status_code, 200)
            expected_p = get_persona_affect_profile("amadeus_kurisu")["baseline"][0]
            self.assertAlmostEqual(keep_r.json()["affect"]["pleasure"], expected_p, places=3)
            self.assertAlmostEqual(keep_r.json()["affect"]["rapport"], body["affectState"]["rapport"], places=3)

            wipe_r = client.post("/api/affect/reset", json={"resetRapport": True})
            self.assertEqual(wipe_r.status_code, 200)
            self.assertAlmostEqual(wipe_r.json()["affect"]["rapport"], 0.15, places=3)

            with client.stream(
                "POST",
                "/api/chat/stream",
                json={"message": "Explique a teoria de Kerr!", "selectedModel": "offline", "lang": "pt"},
            ) as sres:
                self.assertEqual(sres.status_code, 200)
                stream_body = sres.read().decode("utf-8")
            self.assertIn('"event": "done"', stream_body)
            self.assertIn('"affectState":', stream_body)

            # Static Core Memory prefix stays strictly ahead of dynamic PAD/rapport block
            orch = orch_mod.LLMOrchestrator()
            self.store.apply_core_memory_patch({"operator_profile": "Engenheiro de Software"})
            from app.services.llm.prompts import build_zone3_tail

            req_stub = type("Req", (), {"lang": "pt", "canonicalVoice": False, "personaId": "kurisu"})()
            persona = {"systemPrompt": "BASE", "languageProfiles": {"pt": "LANG_PT"}}
            prompt = orch._build_system_prompt(
                req_stub,
                persona,
                [],
                "teoria",
                [],
                "RESUMO",
                120.0,
                "",
            )
            zone3 = build_zone3_tail(
                req_stub,
                persona,
                [],
                "teoria",
                [],
                "RESUMO",
                120.0,
                "",
                mem_store=self.store,
            )
            self.assertIn("[CORE MEMORY", prompt)
            self.assertNotIn("[ESTADO AFETIVO — TRAJETÓRIA]", prompt)
            self.assertIn("[ESTADO AFETIVO — TRAJETÓRIA]", zone3)
            self.assertIsNone(re.search(r"[PAD]\s*=\s*[+-]?\d+\.\d+", zone3))


if __name__ == "__main__":
    unittest.main()
