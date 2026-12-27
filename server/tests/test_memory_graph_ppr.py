import asyncio
import hashlib
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np

from app.core.config import EMBEDDING_DIM, MEMORY_GRAPH_SCHEMA_VERSION, PPR_DAMPING, PPR_ITERATIONS
from app.db.hybrid_search import _compute_actr_activation, _compute_actr_boost
from app.db.memory_graph import build_csr_snapshot_from_edges
from app.db.memory_store import MemoryStore
from app.db.schema import MEMORY_GRAPH_REVISION_KEY, get_schema_meta
from app.schemas.cognitive import ExtractedFact, SleepTimeConsolidation
from app.schemas.memory import AddMemoryRequest
from app.services.cognitive_worker import CognitiveWorker
from app.services.llm.background import BackgroundResult


class _HashEmbedder:
    """Fast deterministic unit-norm embedder where orthogonal strings stay far apart (L2^2 ~ 2.0)."""

    dim = EMBEDDING_DIM
    model_id = "all-minilm-l6-v2"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            digest = hashlib.sha256(str(t).encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
            out.append(v / (float(np.linalg.norm(v)) or 1.0))
        return np.stack(out, axis=0) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


def _read_revision(store: MemoryStore) -> int:
    with store._conn() as conn:
        raw = get_schema_meta(conn, MEMORY_GRAPH_REVISION_KEY)
        return int(raw) if raw is not None else 0


class TestMemoryGraphAndPPR(unittest.TestCase):
    def test_01_idempotent_schema_migration_and_backfill_from_pre_v090(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db_path = Path(td) / "amadeus.db"
            conn = sqlite3.connect(str(db_path))
            try:
                conn.executescript(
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
                        persona_id TEXT NOT NULL DEFAULT 'amadeus_kurisu'
                    );
                    INSERT INTO memories (id, category, title, content, emotional_weight, source, created_at, valid_from)
                    VALUES
                        ('leg_anec', 'anecdote', 'Chuva em Akiba', 'Esqueceu o guarda-chuva no lab.', 'Humor', 'learned', 1700000000.0, 1700000000.0),
                        ('leg_rel', 'relationship', 'Confiança', 'Operador discute hipóteses com rigor.', 'Afeto', 'learned', 1700000001.0, 1700000001.0),
                        ('leg_user', 'user', 'Stack Favorita', 'Usa Python e TypeScript.', 'Factual', 'learned', 1700000002.0, 1700000002.0);
                    """
                )
                conn.commit()
            finally:
                conn.close()

            store1 = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=_HashEmbedder())
            with store1._conn() as conn:
                self.assertEqual(
                    get_schema_meta(conn, "memory_graph_schema_version"),
                    MEMORY_GRAPH_SCHEMA_VERSION,
                )
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertIn("memory_edges", tables)

            by_id = {m["id"]: m for m in store1.get_all_memories()}
            self.assertEqual(by_id["leg_anec"]["memoryType"], "episodic")
            self.assertEqual(by_id["leg_rel"]["memoryType"], "opinion")
            self.assertEqual(by_id["leg_user"]["memoryType"], "semantic")
            self.assertEqual(by_id["leg_user"]["closureState"], "open")
            self.assertEqual(by_id["leg_user"]["emotionalIntensity"], 0.0)
            self.assertIsNone(by_id["leg_user"]["validUntil"])

            # Explicit memory_type on an anecdote must NOT be clobbered on subsequent boots (idempotency)
            explicit = store1.add_memory(
                category="anecdote",
                title="Checklist Deploy",
                content="Sempre rodar typecheck antes do release.",
                memory_type="procedural",
                closure_state="sensitive_ask_first",
                emotional_intensity=0.45,
            )
            store2 = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=_HashEmbedder())
            by_id_2 = {m["id"]: m for m in store2.get_all_memories()}
            self.assertEqual(by_id_2[explicit["id"]]["memoryType"], "procedural")
            self.assertEqual(by_id_2[explicit["id"]]["closureState"], "sensitive_ask_first")
            self.assertAlmostEqual(by_id_2[explicit["id"]]["emotionalIntensity"], 0.45, places=3)

    def test_02_memguard_prevents_cross_type_overwrite_and_records_contradicts_edge(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_HashEmbedder())

            sem1 = store.add_memory(
                category="user",
                title="Cidade Atual",
                content="O operador mora em São Paulo.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_kurisu",
            )
            # Episodic with identical title must NOT overwrite or supersede the semantic fact
            epi1 = store.add_memory(
                category="anecdote",
                title="Cidade Atual",
                content="Hoje o operador visitou uma livraria no centro.",
                source="learned",
                memory_type="episodic",
                persona_id="amadeus_kurisu",
            )
            self.assertNotEqual(sem1["id"], epi1["id"])
            self.assertNotIn("supersedes", epi1)

            active_ids = {m["id"] for m in store.get_all_memories(persona_id="amadeus_kurisu")}
            self.assertIn(sem1["id"], active_ids)
            self.assertIn(epi1["id"], active_ids)

            # Another semantic fact with the same title DOES supersede sem1 and records a contradicts edge
            sem2 = store.add_memory(
                category="user",
                title="Cidade Atual",
                content="O operador mudou-se para Curitiba.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_kurisu",
            )
            self.assertEqual(sem2.get("supersedes"), sem1["id"])

            active_ids_after = {m["id"] for m in store.get_all_memories(persona_id="amadeus_kurisu")}
            self.assertNotIn(sem1["id"], active_ids_after)
            self.assertIn(sem2["id"], active_ids_after)
            self.assertIn(epi1["id"], active_ids_after)

            edges = store.get_memory_edges(sem2["id"])
            self.assertTrue(
                any(
                    e["srcId"] == sem2["id"]
                    and e["dstId"] == sem1["id"]
                    and e["relType"] == "contradicts"
                    for e in edges
                )
            )

            # Strict validation checks
            with self.assertRaises(ValueError):
                store.add_memory("user", "Bad Type", "content", memory_type="unknown_type")
            with self.assertRaises(ValueError):
                store.add_memory("user", "Bad Closure", "content", closure_state="secret_invalid")
            with self.assertRaises(ValueError):
                store.add_memory_edge(sem2["id"], sem2["id"], "supports")
            with self.assertRaises(ValueError):
                store.add_memory_edge(sem2["id"], epi1["id"], "invalid_rel")
            with self.assertRaises(ValueError):
                store.add_memory_edge(sem2["id"], epi1["id"], "supports", weight=0.0)

    def test_03_csr_ppr_two_hop_discovery_and_ood_gate(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_HashEmbedder())

            a = store.add_memory(
                category="research",
                title="Cronometro Quantico",
                content="Calibracao do cronometro quantico usando laser de rubidio.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_kurisu",
            )
            b = store.add_memory(
                category="research",
                title="Oscilador Criogenico",
                content="Estabilidade termica mantida a quatro kelvin na camara.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_kurisu",
            )
            c = store.add_memory(
                category="research",
                title="Deriva Relativistica",
                content="Correcao gravitacional necessaria para sincronia orbital.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_kurisu",
            )
            other_persona = store.add_memory(
                category="research",
                title="Nota Paralela",
                content="Segredo de outra persona que nunca deve vazar.",
                source="learned",
                memory_type="semantic",
                persona_id="amadeus_real",
            )

            store.add_memory_edge(a["id"], b["id"], "supports", weight=1.0)
            store.add_memory_edge(b["id"], c["id"], "caused_by", weight=1.0)
            store.add_memory_edge(a["id"], other_persona["id"], "supports", weight=1.0)

            hits = store.search_memories(
                "cronometro quantico laser rubidio",
                max_kurisu=0,
                max_learned=4,
                persona_id="amadeus_kurisu",
            )
            hit_by_id = {m["id"]: m for m in hits}
            self.assertIn(a["id"], hit_by_id)
            self.assertIn(b["id"], hit_by_id)
            self.assertIn(c["id"], hit_by_id)
            self.assertNotIn(other_persona["id"], hit_by_id)

            # Verify PPR ranking monotonicity and contract + legacy keys
            self.assertGreater(hit_by_id[a["id"]]["ppr_score"], hit_by_id[b["id"]]["ppr_score"])
            self.assertGreater(hit_by_id[b["id"]]["ppr_score"], hit_by_id[c["id"]]["ppr_score"])
            self.assertGreater(hit_by_id[c["id"]]["ppr_score"], 0.0)
            self.assertEqual(hit_by_id[c["id"]]["retrievalSource"], "ppr_graph")
            for required_key in (
                "memory_type",
                "closure_state",
                "emotional_intensity",
                "valid_from",
                "valid_until",
                "ppr_score",
                "actr_activation",
                "memoryType",
                "closureState",
                "emotionalIntensity",
                "validFrom",
                "validTo",
                "validUntil",
                "rrfScore",
                "retrievalSource",
            ):
                self.assertIn(required_key, hit_by_id[c["id"]])

            # OOD gate preserved: greeting returns [] and never fires PPR
            self.assertEqual(
                store.search_memories("oi tudo bem?", persona_id="amadeus_kurisu"),
                [],
            )

    def test_04_cross_process_revision_bump_on_all_write_ops(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db_path = Path(td) / "amadeus.db"
            # Two independent MemoryStore instances emulate FastAPI + external MCP process on shared WAL DB
            store_api = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=_HashEmbedder())
            store_mcp = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=_HashEmbedder())

            rev0 = _read_revision(store_api)
            snap0 = store_api.memory_graph.get_snapshot(store_api._conn, persona_id="amadeus_kurisu")
            self.assertEqual(snap0.num_nodes, 0)

            # 1. add_memory in MCP process bumps revision -> API detects without local mark_dirty
            m1 = store_mcp.add_memory(
                category="research",
                title="Alvo Telemetria",
                content="Sinal primario da antena parabolica no telhado.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            m2 = store_mcp.add_memory(
                category="research",
                title="Decodificador SERN",
                content="Buffer secundario conectado via fibra optica.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            rev1 = _read_revision(store_api)
            self.assertGreaterEqual(rev1, rev0 + 2)
            snap1 = store_api.memory_graph.get_snapshot(store_api._conn, persona_id="amadeus_kurisu")
            self.assertEqual(snap1.num_nodes, 2)
            self.assertIsNot(snap1, snap0)

            # 2. add_memory_edge in MCP process bumps revision -> API search immediately discovers m2 via PPR
            store_mcp.add_memory_edge(m1["id"], m2["id"], "supports", weight=1.0)
            rev2 = _read_revision(store_api)
            self.assertEqual(rev2, rev1 + 1)
            hits = store_api.search_memories(
                "alvo telemetria antena parabolica",
                max_kurisu=0,
                max_learned=3,
                persona_id="amadeus_kurisu",
            )
            self.assertTrue(any(h["id"] == m2["id"] for h in hits))

            # 3. expire_learned_memories in MCP process bumps revision -> API excludes m2 immediately
            expired = store_mcp.expire_learned_memories("amadeus_kurisu", [m2["id"]])
            self.assertEqual(expired, [m2["id"]])
            rev3 = _read_revision(store_api)
            self.assertEqual(rev3, rev2 + 1)
            snap3 = store_api.memory_graph.get_snapshot(store_api._conn, persona_id="amadeus_kurisu")
            self.assertNotIn(m2["id"], snap3.id_to_idx)
            self.assertIn(m1["id"], snap3.id_to_idx)

            # 4. delete_memory in MCP process bumps revision and removes orphan edges
            m3 = store_mcp.add_memory(
                category="user",
                title="Nota Temporaria",
                content="Memoria para testar remocao limpa de arestas.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store_mcp.add_memory_edge(m1["id"], m3["id"], "temporal_next", weight=0.9)
            rev_pre_del = _read_revision(store_api)
            store_mcp.delete_memory(m3["id"])
            rev4 = _read_revision(store_api)
            self.assertEqual(rev4, rev_pre_del + 1)
            self.assertEqual(store_api.get_memory_edges(m3["id"]), [])
            snap4 = store_api.memory_graph.get_snapshot(store_api._conn, persona_id="amadeus_kurisu")
            self.assertNotIn(m3["id"], snap4.id_to_idx)

            # 5. clear_learned_memories in MCP process bumps revision and removes orphan edges
            rev_pre_clear = _read_revision(store_api)
            cleared = store_mcp.clear_learned_memories(persona_id="amadeus_kurisu")
            self.assertGreaterEqual(cleared, 1)
            rev5 = _read_revision(store_api)
            self.assertEqual(rev5, rev_pre_clear + 1)
            snap5 = store_api.memory_graph.get_snapshot(store_api._conn, persona_id="amadeus_kurisu")
            self.assertEqual(snap5.num_nodes, 0)
            self.assertEqual(store_api.get_memory_edges(m1["id"]), [])

    def test_05_actr_ebbinghaus_flashbulb_modulation(self):
        now = 1_750_000_000.0
        sixty_days_ago = now - (60.0 * 86400.0)

        act_low = _compute_actr_activation(0.85, sixty_days_ago, 1, now, emotional_intensity=0.2)
        act_boundary = _compute_actr_activation(0.85, sixty_days_ago, 1, now, emotional_intensity=0.8)
        act_flashbulb = _compute_actr_activation(0.85, sixty_days_ago, 1, now, emotional_intensity=0.95)

        self.assertAlmostEqual(act_low, act_boundary, places=6)
        # Flashbulb (> 0.8) applies 2x strength and 5x stability -> drastically higher retention at 60 days
        self.assertGreater(act_flashbulb, act_low * 2.5)
        self.assertGreater(
            _compute_actr_boost(0.85, sixty_days_ago, 1, now, emotional_intensity=0.95),
            _compute_actr_boost(0.85, sixty_days_ago, 1, now, emotional_intensity=0.2),
        )

        # Verify Flashbulb outranks an identical older non-Flashbulb memory in search_memories
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_HashEmbedder())
            normal = store.add_memory(
                category="user",
                title="Evento Eclipse Comum",
                content="Observacao astrononica do eclipse lunar no quintal.",
                source="learned",
                memory_type="semantic",
                emotional_intensity=0.1,
                persona_id="amadeus_kurisu",
            )
            flash = store.add_memory(
                category="anecdote",
                title="Evento Eclipse Marcante",
                content="Observacao astrononica inesquecivel do eclipse lunar no observatorio.",
                source="learned",
                memory_type="episodic",
                emotional_intensity=0.95,
                persona_id="amadeus_kurisu",
            )
            # Backdate both memories equally to 90 days ago
            old_ts = time.time() - (90.0 * 86400.0)
            with store._conn() as conn:
                conn.execute(
                    "UPDATE memories SET valid_from = ?, created_at = ? WHERE id IN (?, ?)",
                    (old_ts, old_ts, normal["id"], flash["id"]),
                )
                conn.commit()

            hits = store.search_memories("evento eclipse lunar", max_kurisu=0, max_learned=2, persona_id="amadeus_kurisu")
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0]["id"], flash["id"])
            self.assertGreater(hits[0]["actr_activation"], hits[1]["actr_activation"] * 2.0)

    def test_06_cognitive_worker_typed_facts_edges_and_request_aliases(self):
        # Verify AddMemoryRequest accepts both camelCase and snake_case
        req_camel = AddMemoryRequest(
            title="Regra Teste",
            content="Conteudo valido",
            memoryType="procedural",
            closureState="closed",
            emotionalIntensity=0.88,
        )
        req_snake = AddMemoryRequest(
            title="Regra Teste",
            content="Conteudo valido",
            memory_type="episodic",
            closure_state="sensitive_ask_first",
            emotional_intensity=0.72,
        )
        self.assertEqual(req_camel.memoryType, "procedural")
        self.assertEqual(req_camel.closureState, "closed")
        self.assertAlmostEqual(req_camel.emotionalIntensity or 0.0, 0.88)
        self.assertEqual(req_snake.memoryType, "episodic")
        self.assertEqual(req_snake.closureState, "sensitive_ask_first")
        self.assertAlmostEqual(req_snake.emotionalIntensity or 0.0, 0.72)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_HashEmbedder())
            old_mem = store.add_memory(
                category="user",
                title="Projeto Amadeus Fase Antiga",
                content="Usava apenas ChromaDB.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            sid = store.create_session(persona_id="amadeus_kurisu")
            store.save_message(sid, "user", "Migramos o Projeto Amadeus para SQLite com grafo CSR e PPR!")
            store.save_message(sid, "amadeus", "Excelente escolha arquitetural, muito mais deterministico.")

            async def _fake_complete(prompt, schema_cls, system_prompt=""):
                data = SleepTimeConsolidation(
                    session_summary="Operator migrated Projeto Amadeus to SQLite CSR PPR.",
                    facts=[
                        ExtractedFact(
                            title="Projeto Amadeus Motor",
                            content="Projeto Amadeus usa SQLite com indice CSR e PPR.",
                            category="user",
                            confidence=0.95,
                            memory_type="semantic",
                            closure_state="open",
                            emotional_intensity=0.85,
                        ),
                        ExtractedFact(
                            title="Projeto Amadeus Benchmarking",
                            content="Latencia PPR ficou abaixo de 25ms em CPU.",
                            category="user",
                            confidence=0.90,
                            memory_type="episodic",
                            closure_state="open",
                            emotional_intensity=0.40,
                        ),
                    ],
                    superseded_memory_ids=[old_mem["id"]],
                )
                return BackgroundResult(
                    data=data,
                    provider="test",
                    model="test-cog",
                    latency_ms=8.0,
                    schema_retries=0,
                    failovers=0,
                )

            worker = CognitiveWorker(store=store, complete_fn=_fake_complete)
            res = asyncio.run(worker.process_session(sid, reason="hangup"))
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["facts_saved"], 2)
            self.assertEqual(res["facts_expired"], 1)

            active = {m["title"]: m for m in store.get_all_memories(persona_id="amadeus_kurisu")}
            f1 = active["Projeto Amadeus Motor"]
            f2 = active["Projeto Amadeus Benchmarking"]
            self.assertEqual(f1["memoryType"], "semantic")
            self.assertAlmostEqual(f1["emotionalIntensity"], 0.85, places=3)
            self.assertEqual(f2["memoryType"], "episodic")

            edges_f1 = store.get_memory_edges(f1["id"])
            rel_pairs = {(e["srcId"], e["dstId"], e["relType"]) for e in edges_f1}
            self.assertIn((f1["id"], f2["id"], "temporal_next"), rel_pairs)
            self.assertIn((f1["id"], f2["id"], "same_entity"), rel_pairs)
            self.assertIn((f1["id"], old_mem["id"], "contradicts"), rel_pairs)

    def test_07_csr_ppr_cpu_latency_25k_nodes_under_25ms_p95(self):
        n_nodes = 25_000
        rng = np.random.default_rng(42)
        node_ids = [f"m_{i}" for i in range(n_nodes)]
        # ~3 edges per node (75,000 edges), leaving ~10% dangling nodes to test mass conservation
        active_src = rng.integers(0, int(n_nodes * 0.9), size=75_000)
        dst = rng.integers(0, n_nodes, size=75_000)
        edges = [(node_ids[int(s)], node_ids[int(d)], 1.0) for s, d in zip(active_src, dst) if s != d]

        snap = build_csr_snapshot_from_edges(node_ids, edges, persona_key="bench")
        self.assertEqual(snap.num_nodes, n_nodes)
        self.assertFalse(snap.indptr.flags.writeable)
        self.assertFalse(snap.indices.flags.writeable)
        self.assertFalse(snap.weights.flags.writeable)
        self.assertTrue(snap.has_dangling)

        # Verify total probability mass is conserved to 1.0 even with dangling nodes
        full_scores = snap.personalized_pagerank(
            {"m_0": 0.7, "m_1": 0.3},
            damping=PPR_DAMPING,
            iterations=PPR_ITERATIONS,
            top_k=n_nodes,
        )
        self.assertAlmostEqual(sum(full_scores.values()), 1.0, places=2)

        # Warmup + measure 20 runs P95 < 25 ms
        seeds = {"m_0": 0.6, "m_10": 0.4}
        snap.personalized_pagerank(seeds, damping=PPR_DAMPING, iterations=PPR_ITERATIONS, top_k=12)
        latencies_ms = []
        for i in range(20):
            s = {f"m_{i}": 0.6, f"m_{i + 100}": 0.4}
            t0 = time.perf_counter()
            res = snap.personalized_pagerank(s, damping=PPR_DAMPING, iterations=PPR_ITERATIONS, top_k=12)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertGreater(len(res), 0)

        p95_ms = float(np.percentile(latencies_ms, 95))
        self.assertLess(p95_ms, 25.0, f"CSR PPR P95 latency too high on 25k nodes: {p95_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
