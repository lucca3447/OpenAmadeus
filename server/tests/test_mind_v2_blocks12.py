import asyncio
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.config import MEMORY_GRAPH_SCHEMA_VERSION, PERSONA_MEMORY_BLOCK_KEYS
from app.db.embeddings import ONNXMultilingualE5Small, resolve_multilingual_e5_dir
from app.db.memory_store import MemoryStore
from app.db.schema import get_schema_meta
from app.schemas.cognitive import (
    AffectAppraisal,
    CheckpointConsolidation,
    CoreMemoryPatch,
    ExtractedFact,
    FactLink,
    PersonaMemoryPatch,
    SleepTimeConsolidation,
)
from app.schemas.chat import ChatRequest
from app.services.cognitive_worker import CognitiveWorker
from app.services.llm.background import BackgroundResult
from app.services.llm import orchestrator as orch_module
from app.services.metrics import MetricsRegistry


class _FakeEmbedder:
    """Deterministic lightweight embedder for non-E5 unit tests."""

    model_id = "all-minilm-l6-v2"

    def _vec(self, text: str) -> list[float]:
        low = (text or "").lower()
        v = [0.0] * 384
        for idx, tok in enumerate(low.split()):
            h = hash(tok) % 384
            v[h] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def __call__(self, texts):
        return [self._vec(t) for t in texts]


class TestMindV2Blocks12(unittest.TestCase):
    def test_01_schema_v3_migration_and_hybrid_contract_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v2_legacy.db"
            # Seed a legacy v2 memories table lacking v3 columns
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    category TEXT,
                    title TEXT,
                    content TEXT,
                    emotional_weight TEXT,
                    source TEXT,
                    created_at REAL,
                    confidence REAL DEFAULT 0.85,
                    valid_from REAL,
                    valid_to REAL,
                    superseded_by TEXT,
                    access_count INTEGER DEFAULT 0,
                    last_accessed_at REAL,
                    keywords TEXT DEFAULT '',
                    persona_id TEXT NOT NULL DEFAULT 'amadeus_kurisu',
                    memory_type TEXT NOT NULL DEFAULT 'semantic',
                    closure_state TEXT NOT NULL DEFAULT 'open',
                    emotional_intensity REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            conn.execute(
                "INSERT INTO memories (id, category, title, content, emotional_weight, source, created_at, valid_from) "
                "VALUES ('mem_legacy_1', 'user', 'Rust CLI', 'Builds Rust tools', 'Factual', 'learned', 1000.0, 1000.0)"
            )
            conn.commit()
            conn.close()

            store = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=_FakeEmbedder())
            with store._conn() as c:
                self.assertEqual(get_schema_meta(c, "memory_graph_schema_version"), MEMORY_GRAPH_SCHEMA_VERSION)
                cols = {row[1] for row in c.execute("PRAGMA table_info(memories)").fetchall()}
                for col in ("life_domain", "entity_tags", "evidence_count", "corrective_context"):
                    self.assertIn(col, cols)
                idxs = {row[1] for row in c.execute("PRAGMA index_list(memories)").fetchall()}
                self.assertIn("idx_memories_domain", idxs)

            rec = store.add_memory(
                category="user",
                title="Rust compiler",
                content="Uses Rust for embedded audio DSP.",
                source="learned",
                persona_id="amadeus_real",
                life_domain="work_code",
                entity_tags=["Rust", "DSP", "東京", "user", "operator"],
                corrective_context="Prefers Rust only for DSP, not web UI",
            )
            self.assertEqual(rec["lifeDomain"], "work_code")
            self.assertEqual(rec["entityTags"], ["rust", "dsp", "東京"])
            self.assertEqual(rec["evidenceCount"], 1)
            self.assertEqual(rec["correctiveContext"], "Prefers Rust only for DSP, not web UI")

            hits = store.search_memories("Rust DSP 東京", max_kurisu=0, max_learned=3, persona_id="amadeus_real")
            self.assertTrue(hits)
            top = hits[0]
            self.assertGreaterEqual(top["titleKwHits"], 1)
            self.assertGreaterEqual(top["entityTagHits"], 2)
            self.assertIn("embedderMaxDistance", top)
            self.assertIn("actrBoost", top)
            self.assertEqual(top["lifeDomain"], "work_code")
            self.assertEqual(top["correctiveContext"], "Prefers Rust only for DSP, not web UI")

    def test_02_observations_elaboration_vs_conflicting_slot_and_corrective_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "obs.db", chroma_dir=None, embedding_fn=_FakeEmbedder())
            # 1) Elaboration: adding a number/detail absent in old MUST merge (Observation), not supersede
            m1 = store.add_memory(
                category="user",
                title="Projeto OpenAmadeus",
                content="Trabalha no projeto OpenAmadeus usando Python e TypeScript.",
                source="learned",
                persona_id="amadeus_real",
                life_domain="work_code",
                entity_tags=["openamadeus", "python"],
                emotional_intensity=0.3,
                corrective_context="Não mencionar em desabafos",
            )
            m2 = store.add_memory(
                category="user",
                title="Projeto OpenAmadeus",
                content="Trabalha no projeto OpenAmadeus usando Python, TypeScript e SQLite na versão 10.",
                source="learned",
                persona_id="amadeus_real",
                life_domain="work_code",
                entity_tags=["sqlite", "typescript"],
                emotional_intensity=0.6,
                corrective_context="",  # Empty must NEVER erase old corrective_context
            )
            self.assertEqual(m2["id"], m1["id"])
            self.assertTrue(m2.get("reinforced"))
            self.assertEqual(m2["evidenceCount"], 2)
            self.assertEqual(m2["emotionalIntensity"], 0.6)
            self.assertEqual(m2["correctiveContext"], "Não mencionar em desabafos")
            self.assertIn("sqlite", m2["entityTags"])
            self.assertIn("python", m2["entityTags"])

            # Complementing corrective_context with a second non-empty caveat appends cleanly
            m3 = store.add_memory(
                category="user",
                title="Projeto OpenAmadeus",
                content="Trabalha no projeto OpenAmadeus usando Python, TypeScript e SQLite na versão 10.",
                source="learned",
                persona_id="amadeus_real",
                corrective_context="Sem PyTorch no sidecar",
            )
            self.assertEqual(m3["id"], m1["id"])
            self.assertEqual(m3["evidenceCount"], 3)
            self.assertIn("Não mencionar em desabafos", m3["correctiveContext"])
            self.assertIn("Sem PyTorch no sidecar", m3["correctiveContext"])

            # 2) Conflicting value when BOTH old and new have conflicting numbers under same title MUST supersede
            #    and old corrective_context MUST NOT leak into the new superseded memory.
            v1 = store.add_memory(
                category="user",
                title="Meta de corrida",
                content="Corre 5 km por dia.",
                source="learned",
                persona_id="amadeus_real",
                corrective_context="Antiga ressalva de lesão no joelho",
            )
            v2 = store.add_memory(
                category="user",
                title="Meta de corrida",
                content="Corre 10 km por dia.",
                source="learned",
                persona_id="amadeus_real",
            )
            self.assertNotEqual(v2["id"], v1["id"])
            self.assertEqual(v2.get("supersedes"), v1["id"])
            self.assertEqual(v2["evidenceCount"], 1)
            self.assertEqual(v2["correctiveContext"], "")

            # 3) Complementary technical entity elaboration under same title ("usa Python" + "usa FastAPI")
            #    MUST merge as Observation, NEVER trigger a false contradicts supersession.
            t1 = store.add_memory(
                category="user",
                title="Stack Backend",
                content="O operador usa Python no backend.",
                source="learned",
                persona_id="amadeus_real",
                entity_tags=["python"],
            )
            t2 = store.add_memory(
                category="user",
                title="Stack Backend",
                content="O operador usa FastAPI no backend.",
                source="learned",
                persona_id="amadeus_real",
                entity_tags=["fastapi"],
            )
            self.assertEqual(t2["id"], t1["id"])
            self.assertEqual(t2["evidenceCount"], 2)
            self.assertIsNone(t2.get("supersedes"))
            self.assertFalse(any(e["relType"] == "contradicts" for e in store.get_memory_edges(t2["id"])))

    def test_03_real_e5_small_paraphrases_vs_contradictions_4_languages(self):
        e5_dir = resolve_multilingual_e5_dir()
        if e5_dir is None:
            self.skipTest("multilingual-e5-small weights not installed locally")

        embedder = ONNXMultilingualE5Small(model_dir=e5_dir)
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "e5_obs.db", chroma_dir=None, embedding_fn=embedder)

            paraphrase_cases = [
                ("pt", "Cidade atual", "O operador mora em São Paulo.", "Cidade do operador", "O usuário vive em São Paulo atualmente."),
                ("en", "Coffee preference", "Operator drinks black coffee every morning.", "Morning routine", "User loves having black coffee in the morning."),
                ("ja", "出身地", "オペレーターは東京に住んでいる。", "居住地", "ユーザーは現在東京で暮らしている。"),
                ("zh", "编程语言", "操作者主要使用Python进行开发。", "技术栈", "用户平时主要用Python写代码。"),
            ]
            for lang, t1, c1, t2, c2 in paraphrase_cases:
                r1 = store.add_memory("user", t1, c1, source="learned", persona_id=f"p_{lang}")
                r2 = store.add_memory("user", t2, c2, source="learned", persona_id=f"p_{lang}")
                self.assertEqual(r2["id"], r1["id"], f"Paraphrase ({lang}) should merge as Observation, not supersede")
                self.assertEqual(r2["evidenceCount"], 2, f"Paraphrase ({lang}) should increment evidenceCount")
                self.assertIsNone(r2["validTo"])

            contradiction_cases = [
                ("pt", "Cidade atual", "O operador mora em São Paulo.", "O operador não mora mais em São Paulo, mudou-se para Curitiba."),
                ("en", "Main language", "Operator uses Python as primary language.", "Operator switched from Python to Rust and no longer uses Python."),
                ("ja", "居住地", "オペレーターは東京に住んでいる。", "オペレーターはもう東京に住んでいない、大阪に引っ越した。"),
                ("zh", "饮品偏好", "操作者每天都喝咖啡。", "操作者不再喝咖啡了，改喝茶了。"),
            ]
            for lang, title, c1, c2 in contradiction_cases:
                r1 = store.add_memory("user", title, c1, source="learned", persona_id=f"c_{lang}")
                r2 = store.add_memory("user", title, c2, source="learned", persona_id=f"c_{lang}")
                self.assertNotEqual(r2["id"], r1["id"], f"Contradiction ({lang}) must supersede, not reinforce")
                self.assertEqual(r2.get("supersedes"), r1["id"], f"Contradiction ({lang}) must link supersedes")
                self.assertEqual(r2["evidenceCount"], 1)

    def test_04_graph_rel_type_weights_and_contradiction_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "graph.db", chroma_dir=None, embedding_fn=_FakeEmbedder())
            seed = store.add_memory("user", "Seed", "Alpha kernel bug", source="learned", persona_id="amadeus_real")
            n_caused = store.add_memory("user", "Caused", "Beta memory leak", source="learned", persona_id="amadeus_real")
            n_temp = store.add_memory("user", "Temp", "Gamma log trace", source="learned", persona_id="amadeus_real")
            n_contra = store.add_memory("user", "Contra", "Delta contradicted fact", source="learned", persona_id="amadeus_real")

            store.add_memory_edge(seed["id"], n_caused["id"], "caused_by", weight=1.0)
            store.add_memory_edge(seed["id"], n_temp["id"], "temporal_next", weight=1.0)
            store.add_memory_edge(seed["id"], n_contra["id"], "contradicts", weight=1.0)

            ppr = store._memory_graph.personalized_pagerank(
                store._conn, {seed["id"]: 1.0}, persona_id="amadeus_real", top_k=10
            )
            self.assertGreater(ppr.get(n_caused["id"], 0.0), ppr.get(n_temp["id"], 0.0))
            self.assertEqual(ppr.get(n_contra["id"], 0.0), 0.0)

            cands = store.search_active_learned_for_contradiction(
                "Alpha kernel bug", persona_id="amadeus_real", semantic_k=12, recent_k=3
            )
            cand_ids = [c["id"] for c in cands]
            self.assertEqual(len(cand_ids), len(set(cand_ids)))
            self.assertIn(seed["id"], cand_ids)
            self.assertIn(n_contra["id"], cand_ids)

    def test_05_worker_two_modes_user_mental_model_isolation_and_degree_cap(self):
        self.assertIn("user_mental_model", PERSONA_MEMORY_BLOCK_KEYS)
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "worker.db", chroma_dir=None, embedding_fn=_FakeEmbedder())
            metrics = MetricsRegistry()
            seen_calls = []

            async def _fake_complete(prompt, schema_cls, *, system_prompt="", max_tokens=2048):
                seen_calls.append((schema_cls.__name__, max_tokens))
                if schema_cls is CheckpointConsolidation:
                    return BackgroundResult(
                        data=CheckpointConsolidation(
                            session_summary="Checkpoint summary",
                            facts=[
                                ExtractedFact(
                                    title="Docker setup",
                                    content="Operator prefers native Python over Docker.",
                                    category="user",
                                    confidence=0.9,
                                    life_domain="work_code",
                                    entity_tags=["python", "docker"],
                                )
                            ],
                            affect_appraisal=AffectAppraisal(user_tone="warm", valence_delta=0.1),
                        ),
                        provider="fake",
                        model="fake-4b",
                        latency_ms=5.0,
                        schema_retries=0,
                        failovers=0,
                    )
                return BackgroundResult(
                    data=SleepTimeConsolidation(
                        session_summary="Full sleep summary",
                        core_memory_updates=CoreMemoryPatch(operator_profile="Engineer"),
                        persona_memory_updates=PersonaMemoryPatch(
                            user_mental_model="Direct analytical thinker; prefers concise answers without fluff."
                        ),
                        facts=[
                            ExtractedFact(
                                title="Python backend",
                                content="Operator writes FastAPI sidecars in Python.",
                                category="user",
                                confidence=0.92,
                                life_domain="work_code",
                                entity_tags=["python"],
                            ),
                            ExtractedFact(
                                title="FastAPI latency",
                                content="Operator optimizes voice path under 1s.",
                                category="research",
                                confidence=0.9,
                                life_domain="work_code",
                                entity_tags=["python", "fastapi"],
                            ),
                        ],
                        causal_links=[FactLink(src_idx=0, dst_idx=1, rel_type="supports")],
                    ),
                    provider="fake",
                    model="fake-4b",
                    latency_ms=8.0,
                    schema_retries=0,
                    failovers=0,
                )

            worker = CognitiveWorker(store=store, metrics=metrics, complete_fn=_fake_complete)
            # Pre-seed 12 prior beliefs sharing tag 'python' across different categories to test degree cap
            for i in range(12):
                store.add_memory(
                    category="research" if i % 2 else "anecdote",
                    title=f"Prior Python Note {i}",
                    content=f"Distinct python detail number {i} with unique token_{i}.",
                    source="learned",
                    persona_id="amadeus_real",
                    entity_tags=["python"],
                )

            sid = store.create_session(persona_id="amadeus_real")
            store.save_message(sid, "user", "Prefiro Python nativo em vez de Docker.", persona_id="amadeus_real")
            store.save_message(sid, "amadeus", "Entendido, muito mais leve no Windows.", persona_id="amadeus_real")

            # Mode A: turn_checkpoint -> CheckpointConsolidation (1536 tok), ZERO core/persona memory mutation
            asyncio.run(worker.process_session(sid, reason="turn_checkpoint"))
            self.assertEqual(seen_calls[-1], ("CheckpointConsolidation", 1536))
            self.assertEqual(store.get_core_memory_snapshot(), {})
            self.assertEqual(store.get_persona_memory_snapshot("amadeus_real"), {})

            # Add one more turn so hangup isn't deduped by lastConsolidatedMsgId
            store.save_message(sid, "user", "Também otimizo o backend FastAPI para < 1s.", persona_id="amadeus_real")
            store.save_message(sid, "amadeus", "Ótima meta.", persona_id="amadeus_real")

            # Mode B: hangup -> SleepTimeConsolidation (3072 tok), persists user_mental_model isolated per persona
            asyncio.run(worker.process_session(sid, reason="hangup"))
            self.assertEqual(seen_calls[-1], ("SleepTimeConsolidation", 3072))
            real_pm = store.get_persona_memory_snapshot("amadeus_real")
            kurisu_pm = store.get_persona_memory_snapshot("amadeus_kurisu")
            self.assertIn("user_mental_model", real_pm)
            self.assertNotIn("user_mental_model", kurisu_pm)
            self.assertNotIn("user_mental_model", store.format_core_memory_block("pt", persona_id="amadeus_kurisu"))
            self.assertIn("user_mental_model", store.format_core_memory_block("pt", persona_id="amadeus_real"))

            # Custom/CCv3 persona also renders user_mental_model in format_core_memory_block with full isolation
            store.apply_persona_memory_patch(
                "custom_ccv3_alice",
                {"user_mental_model": "Prefers playful analogies over dry definitions."},
            )
            alice_block = store.format_core_memory_block("en", persona_id="custom_ccv3_alice")
            self.assertIn("user_mental_model: Prefers playful analogies over dry definitions.", alice_block)
            self.assertNotIn("playful analogies", store.format_core_memory_block("en", persona_id="amadeus_real"))

            # Verify supports edge + cross-category same_entity edges capped (<= 8 outgoing per new fact)
            with store._conn() as c:
                supports_cnt = c.execute(
                    "SELECT COUNT(*) FROM memory_edges WHERE rel_type = 'supports'"
                ).fetchone()[0]
                self.assertGreaterEqual(supports_cnt, 1)
                max_deg = c.execute(
                    "SELECT MAX(cnt) FROM (SELECT src_id, COUNT(*) AS cnt FROM memory_edges "
                    "WHERE rel_type = 'same_entity' GROUP BY src_id)"
                ).fetchone()[0]
                self.assertIsNotNone(max_deg)
                self.assertLessEqual(int(max_deg), 8)

    def test_06_zone1_frozen_across_manual_core_and_persona_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "kv.db", chroma_dir=None, embedding_fn=_FakeEmbedder())
            store.apply_core_memory_patch({"operator_profile": "Lucca, dev desktop"})
            store.apply_persona_memory_patch(
                "amadeus_real",
                {"user_mental_model": "Prefers direct answers", "last_reflection": "Good first session."},
            )
            sid = store.create_session(persona_id="amadeus_real")
            orch = orch_module.LLMOrchestrator()

            with patch.object(orch_module, "memory_store", store):
                req1 = ChatRequest(message="Oi, tudo bem?", lang="pt", sessionId=sid, personaId="amadeus_real")
                ctx1, z1_turn1 = orch._prepare_turn_context(req1, build_prompt=True)

                # Simulate mid-session manual PUT /core-memory AND PUT/DELETE /persona-memory
                store.apply_core_memory_patch({"operator_profile": "Lucca, arquiteto OpenAmadeus"})
                store.apply_persona_memory_patch(
                    "amadeus_real",
                    {"user_mental_model": "Prefers ultra-concise technical replies"},
                )
                store.delete_persona_memory_block("amadeus_real", "last_reflection")

                req2 = ChatRequest(message="Vamos continuar?", lang="pt", sessionId=sid, personaId="amadeus_real")
                ctx2, z1_turn2 = orch._prepare_turn_context(req2, build_prompt=True)

            # Zone 1 MUST stay bit-for-bit identical (KV-cache safe)
            self.assertEqual(z1_turn1, z1_turn2)
            # Manual edits to BOTH core_memory and persona_memory MUST surface in Zone 3 delta
            eff_prompt_turn2 = ctx2[11]
            self.assertIn("MEMORY SESSION UPDATES", eff_prompt_turn2)
            self.assertIn("core.operator_profile: Lucca, arquiteto OpenAmadeus", eff_prompt_turn2)
            self.assertIn("persona.user_mental_model: Prefers ultra-concise technical replies", eff_prompt_turn2)
            self.assertIn("persona.last_reflection: (cleared)", eff_prompt_turn2)


if __name__ == "__main__":
    unittest.main()
