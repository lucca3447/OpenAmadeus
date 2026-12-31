"""Unit tests for dynamic sqlite-vec dimension migration (384-d <-> 1024-d), rollback, warming_up guard & calibration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from app.core.config import (
    CONSERVATIVE_UNKN_UPSERT_MAX_DISTANCE,
    DEFAULT_EMBEDDING_MODEL_ID,
    QWEN3_EMBEDDING_06B_MODEL_ID,
)
from app.db.memory_store import MemoryStore
from app.db.schema import get_schema_meta, get_stored_embedding_dim, recreate_vec_tables
from scripts.calibrate_qwen3_embedding import calibrate_distance_thresholds


class _FakeEmbedder:
    """Deterministic unit-norm embedder with configurable model_id, dim, and failure mode."""

    def __init__(self, model_id: str, dim: int, *, fail_on_passages: bool = False, wrong_dim: int = 0) -> None:
        self.model_id = model_id
        self.dim = dim
        self.fail_on_passages = fail_on_passages
        self.wrong_dim = wrong_dim

    def _vec(self, text: str, eff_dim: int) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256((text or "").encode("utf-8")).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(eff_dim).astype(np.float32)
        norm = float(np.linalg.norm(v)) or 1.0
        return v / norm

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray([self._vec(text, self.dim)], dtype=np.float32)

    def embed_passages(self, texts):
        if self.fail_on_passages:
            raise RuntimeError("Simulated GPU embedder failure during migration")
        eff_dim = self.wrong_dim if self.wrong_dim > 0 else self.dim
        return np.asarray([self._vec(t, eff_dim) for t in texts], dtype=np.float32)


class TestSqliteVecDimMigration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "amadeus_dim_test.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_sample_data(self, store: MemoryStore) -> None:
        store.add_memory(
            category="biography",
            title="Projeto OpenAmadeus",
            content="O operador desenvolve o OpenAmadeus em FastAPI e SQLite com sqlite-vec.",
            source="learned",
            keywords="openamadeus fastapi sqlite",
            persona_id="amadeus_kurisu",
        )
        store.upsert_exemplars(
            [
                {
                    "id": "ex_test_1",
                    "persona_id": "amadeus_kurisu",
                    "source_tag": "curated",
                    "lang": "pt",
                    "intent": "general",
                    "has_ja": False,
                    "dataset_hash": "test",
                    "user": "Como está o projeto OpenAmadeus?",
                    "assistant": "Tudo compilando bem!",
                }
            ]
        )

    def test_migrate_384_to_1024_and_back_with_backup(self) -> None:
        e384 = _FakeEmbedder(DEFAULT_EMBEDDING_MODEL_ID, 384)
        store = MemoryStore(sqlite_path=self.db_path, chroma_dir=None, embedding_fn=e384)
        self._seed_sample_data(store)
        self.assertEqual(store.get_stored_embedding_dim(), 384)
        self.assertGreaterEqual(store.get_vector_count(), 1)
        self.assertGreaterEqual(store.get_exemplar_count(), 1)

        # Upgrade 384-d -> 1024-d
        e1024 = _FakeEmbedder(QWEN3_EMBEDDING_06B_MODEL_ID, 1024)
        res_up = store.switch_embedder(e1024, create_backup=True, allow_downgrade=False)
        self.assertTrue(res_up["migrated"])
        self.assertEqual(res_up["from_dim"], 384)
        self.assertEqual(res_up["to_dim"], 1024)
        self.assertIsNotNone(res_up["backup_path"])
        self.assertTrue(Path(res_up["backup_path"]).is_file())
        self.assertIn(".pre-all-minilm-l6-v2.bak", res_up["backup_path"])
        self.assertEqual(store.get_stored_embedding_dim(), 1024)
        self.assertGreaterEqual(store.get_vector_count(), 1)
        self.assertGreaterEqual(store.get_exemplar_count(), 1)

        # Uncalibrated Qwen3 uses conservative upsert threshold (never guessed)
        self.assertAlmostEqual(store.get_upsert_max_distance(), CONSERVATIVE_UNKN_UPSERT_MAX_DISTANCE)

        # KNN search works cleanly in 1024-d
        hits = store.search_memories("OpenAmadeus FastAPI", persona_id="amadeus_kurisu")
        self.assertTrue(any("OpenAmadeus" in h["title"] for h in hits))

        # Explicit downgrade 1024-d -> 384-d
        res_down = store.switch_embedder(e384, create_backup=True, allow_downgrade=True)
        self.assertTrue(res_down["migrated"])
        self.assertEqual(res_down["from_dim"], 1024)
        self.assertEqual(res_down["to_dim"], 384)
        self.assertEqual(store.get_stored_embedding_dim(), 384)

    def test_rollback_preserves_vectors_on_reembed_failure(self) -> None:
        e384 = _FakeEmbedder(DEFAULT_EMBEDDING_MODEL_ID, 384)
        store = MemoryStore(sqlite_path=self.db_path, chroma_dir=None, embedding_fn=e384)
        self._seed_sample_data(store)
        before_vecs = store.get_vector_count()

        failing_1024 = _FakeEmbedder(QWEN3_EMBEDDING_06B_MODEL_ID, 1024, fail_on_passages=True)
        with self.assertRaises(RuntimeError):
            store.switch_embedder(failing_1024, create_backup=True)

        # Previous embedder restored, 384-d schema and vectors untouched
        self.assertEqual(store.get_embedding_model_id(), DEFAULT_EMBEDDING_MODEL_ID)
        self.assertEqual(store.get_stored_embedding_dim(), 384)
        self.assertEqual(store.get_vector_count(), before_vecs)

        # Wrong-dimension output also aborts cleanly before DB mutation
        wrong_dim_1024 = _FakeEmbedder(QWEN3_EMBEDDING_06B_MODEL_ID, 1024, wrong_dim=512)
        with self.assertRaises(ValueError):
            store.switch_embedder(wrong_dim_1024, create_backup=True)
        self.assertEqual(store.get_stored_embedding_dim(), 384)
        self.assertEqual(store.get_vector_count(), before_vecs)

    def test_boot_warming_up_anti_downgrade_and_hybrid_search_no_crash(self) -> None:
        # Prepare DB already migrated to qwen3-embedding-0.6b (1024-d)
        e1024 = _FakeEmbedder(QWEN3_EMBEDDING_06B_MODEL_ID, 1024)
        store_gpu = MemoryStore(sqlite_path=self.db_path, chroma_dir=None, embedding_fn=e1024)
        store_gpu.sync_embedding_schema_if_needed(create_backup=False)
        self._seed_sample_data(store_gpu)
        self.assertEqual(store_gpu.get_stored_embedding_dim(), 1024)

        # Simulate next boot while local gpu_worker is warming_up -> CPU 384-d fallback embedder active
        e384 = _FakeEmbedder(DEFAULT_EMBEDDING_MODEL_ID, 384)
        store_boot = MemoryStore(sqlite_path=self.db_path, chroma_dir=None, embedding_fn=e384)
        mig = store_boot.sync_embedding_schema_if_needed(create_backup=True, allow_downgrade=False)
        self.assertFalse(mig["migrated"])
        self.assertEqual(mig.get("skipped_reason"), "gpu_worker_warming_up_no_downgrade")
        self.assertEqual(store_boot.get_stored_embedding_dim(), 1024)

        # Hybrid search must NOT raise sqlite3.OperationalError; must fall back to FTS5 gracefully
        hits = store_boot.search_memories("OpenAmadeus FastAPI", persona_id="amadeus_kurisu")
        self.assertTrue(any("OpenAmadeus" in h["title"] for h in hits))
        self.assertTrue(all(h.get("retrievalSource") in ("fts", "ppr_graph") for h in hits))

        # Exemplar search must also return [] without OperationalError
        ex_hits = store_boot.search_exemplars("OpenAmadeus", persona_id="amadeus_kurisu")
        self.assertEqual(ex_hits, [])

    def test_recreate_vec_tables_generic_dim(self) -> None:
        e384 = _FakeEmbedder(DEFAULT_EMBEDDING_MODEL_ID, 384)
        store = MemoryStore(sqlite_path=self.db_path, chroma_dir=None, embedding_fn=e384)
        with store._conn() as conn:
            recreate_vec_tables(conn, 256)
            conn.commit()
            self.assertEqual(get_stored_embedding_dim(conn), 256)
            self.assertEqual(get_schema_meta(conn, "embedding_dim"), "256")

    def test_empirical_calibration_utility_runs_on_mind_v2_benchmark(self) -> None:
        e1024 = _FakeEmbedder(QWEN3_EMBEDDING_06B_MODEL_ID, 1024)
        report = calibrate_distance_thresholds(
            lambda q: e1024.embed_query(q)[0],
            lambda docs: e1024.embed_passages(docs),
            model_id=QWEN3_EMBEDDING_06B_MODEL_ID,
            dim=1024,
        )
        self.assertEqual(report["dim"], 1024)
        self.assertGreater(report["positive_recall"]["count"], 0)
        self.assertGreater(report["negative_recall"]["count"], 0)
        self.assertGreater(report["upsert_duplicate"]["count"], 0)
        self.assertIsNotNone(report["recommended"]["MEMORY_MAX_DISTANCE"])
        self.assertIsNotNone(report["recommended"]["UPSERT_MAX_DISTANCE"])


if __name__ == "__main__":
    unittest.main()
