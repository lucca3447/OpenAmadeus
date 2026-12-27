import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence
from unittest.mock import patch

import numpy as np

from app.core.config import (
    DEFAULT_EMBEDDING_MODEL_ID,
    EMBEDDING_DIM,
    MULTILINGUAL_E5_MODEL_ID,
    UPSERT_MAX_DISTANCE,
    UPSERT_MAX_DISTANCE_BY_MODEL,
)
from app.db.embeddings import (
    ONNXMiniLM_L6_V2,
    ONNXMultilingualE5Small,
    build_default_embedder,
    format_e5_passage,
    format_e5_query,
)
from app.db.hybrid_search import PrefetchedRagBundle, _extract_cjk_terms
from app.db.memory_store import MemoryStore
from app.db.schema import get_schema_meta
from app.services import model_hub


class _DeterministicEmbedder:
    """Fast deterministic 384-dim embedder tracking query/passage calls and model_id."""

    dim = EMBEDDING_DIM

    def __init__(self, model_id: str, seed_salt: str, *, use_e5_prefixes: bool = False) -> None:
        self.model_id = model_id
        self.seed_salt = seed_salt
        self.use_e5_prefixes = use_e5_prefixes
        self.queries_seen: List[str] = []
        self.passages_seen: List[str] = []
        self.unloaded = False

    def _vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(f"{self.seed_salt}|{text}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        norm = float(np.linalg.norm(v)) or 1.0
        return v / norm

    def embed_query(self, text: str) -> np.ndarray:
        formatted = format_e5_query(text) if self.use_e5_prefixes else str(text or "")
        self.queries_seen.append(formatted)
        return np.stack([self._vec(formatted)], axis=0)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        formatted = [format_e5_passage(t) if self.use_e5_prefixes else str(t or "") for t in texts]
        self.passages_seen.extend(formatted)
        if not formatted:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return np.stack([self._vec(t) for t in formatted], axis=0)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_passages(texts)

    def unload(self) -> bool:
        self.unloaded = True
        return True


class TestMultilingualE5AndMigration(unittest.TestCase):
    def test_e5_prefix_formatting_is_idempotent(self):
        self.assertEqual(format_e5_query("tempo em Akihabara"), "query: tempo em Akihabara")
        self.assertEqual(format_e5_query("query: tempo em Akihabara"), "query: tempo em Akihabara")
        self.assertEqual(format_e5_passage("Fato de memoria"), "passage: Fato de memoria")
        self.assertEqual(format_e5_passage("passage: Fato de memoria"), "passage: Fato de memoria")

    def test_cjk_extraction_splits_trigram_and_two_kanji_short_tokens(self):
        tri, short = _extract_cjk_terms("紅莉栖の実験と記憶について")
        self.assertIn("紅莉栖", tri)
        self.assertIn("実験", short)
        self.assertIn("記憶", short)

        tri_zh, short_zh = _extract_cjk_terms("我的东京和计划")
        self.assertIn("东京", short_zh)
        self.assertIn("计划", short_zh)
        self.assertTrue(len(tri_zh) >= 1)

    def test_trigram_and_two_kanji_fallback_recall_in_sqlite(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "amadeus.db"
            emb = _DeterministicEmbedder(MULTILINGUAL_E5_MODEL_ID, "e5", use_e5_prefixes=True)
            store = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=emb)

            store.add_memory(
                category="project",
                title="秋葉原ラボ",
                content="牧瀬紅莉栖とタイムマシンの実験ログを記録している。",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store.add_memory(
                category="user",
                title="東京出張",
                content="来週は東京で学会に参加する予定。",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store.add_memory(
                category="user",
                title="北京咖啡",
                content="喜欢在周末喝手冲咖啡和研究神经网络。",
                source="learned",
                persona_id="amadeus_kurisu",
            )

            # >=3 char CJK via FTS5 trigram
            hits_tri = store.search_memories("秋葉原ラボ", persona_id="amadeus_kurisu")
            self.assertTrue(any(m["title"] == "秋葉原ラボ" for m in hits_tri))

            # <3 char (2-kanji) CJK via safe LIKE fallback (trigram alone returns 0 hits for 2 chars!)
            hits_2kanji = store.search_memories("東京", persona_id="amadeus_kurisu")
            self.assertTrue(any(m["title"] == "東京出張" for m in hits_2kanji))

            hits_2kanji_ja = store.search_memories("実験", persona_id="amadeus_kurisu")
            self.assertTrue(any(m["title"] == "秋葉原ラボ" for m in hits_2kanji_ja))

            hits_2hanzi_zh = store.search_memories("咖啡", persona_id="amadeus_kurisu")
            self.assertTrue(any(m["title"] == "北京咖啡" for m in hits_2hanzi_zh))

            # Verify E5 prefixes were strictly applied to queries vs passages
            self.assertTrue(any(q.startswith("query: ") for q in emb.queries_seen))
            self.assertTrue(any(p.startswith("passage: ") for p in emb.passages_seen))

            # Verify PrefetchedRagBundle helper works cleanly
            bundle = store.prepare_rag_bundle("東京", persona_id="amadeus_kurisu", lang="ja")
            self.assertIsInstance(bundle, PrefetchedRagBundle)
            self.assertEqual(bundle.model_id, MULTILINGUAL_E5_MODEL_ID)
            self.assertTrue(any(m["title"] == "東京出張" for m in bundle.memories))

    def test_atomic_schema_meta_migration_with_backup_and_calibration(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db_path = Path(td) / "amadeus.db"
            minilm = _DeterministicEmbedder(DEFAULT_EMBEDDING_MODEL_ID, "minilm", use_e5_prefixes=False)
            store = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=minilm)

            store.add_memory(
                category="user",
                title="Cidade natal",
                content="O operador mora em Curitiba e programa em Python.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store.upsert_exemplars([
                {
                    "id": "ex_1",
                    "persona_id": "amadeus_kurisu",
                    "source_tag": "curated",
                    "lang": "pt",
                    "intent": "general",
                    "has_ja": False,
                    "dataset_hash": "abc123",
                    "user": "Como está o experimento?",
                    "assistant": "Os dados finalmente convergiram.",
                }
            ])

            # Initial sync stamps minilm without migrating
            init_rep = store.sync_embedding_schema_if_needed(create_backup=True)
            self.assertFalse(init_rep["migrated"])
            self.assertEqual(store.get_upsert_max_distance(), UPSERT_MAX_DISTANCE)

            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(get_schema_meta(conn, "embedding_model_id"), DEFAULT_EMBEDDING_MODEL_ID)
            finally:
                conn.close()

            # Switch to multilingual-e5-small -> creates backup + re-embeds memories & exemplars atomically
            e5 = _DeterministicEmbedder(MULTILINGUAL_E5_MODEL_ID, "e5", use_e5_prefixes=True)
            mig_rep = store.switch_embedder(e5, create_backup=True)
            self.assertTrue(mig_rep["migrated"])
            self.assertEqual(mig_rep["from_model"], DEFAULT_EMBEDDING_MODEL_ID)
            self.assertEqual(mig_rep["to_model"], MULTILINGUAL_E5_MODEL_ID)
            self.assertEqual(mig_rep["memories_reindexed"], 1)
            self.assertEqual(mig_rep["exemplars_reindexed"], 1)
            self.assertTrue(minilm.unloaded)
            self.assertIsNotNone(mig_rep["backup_path"])
            self.assertTrue(Path(mig_rep["backup_path"]).is_file())
            self.assertEqual(
                store.get_upsert_max_distance(),
                UPSERT_MAX_DISTANCE_BY_MODEL[MULTILINGUAL_E5_MODEL_ID],
            )

            # Second sync is an idempotent no-op
            second_rep = store.sync_embedding_schema_if_needed(create_backup=True)
            self.assertFalse(second_rep["migrated"])

            # Verify DB has updated schema_meta & trigram parity
            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(get_schema_meta(conn, "embedding_model_id"), MULTILINGUAL_E5_MODEL_ID)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories_fts_trigram").fetchone()[0], 1)
            finally:
                conn.close()

    def test_offline_fallback_and_model_hub_catalog_pinning(self):
        # When E5 is not installed locally, build_default_embedder falls back cleanly to MiniLM
        with patch("app.db.embeddings.resolve_multilingual_e5_dir", return_value=None):
            emb = build_default_embedder()
            self.assertIsInstance(emb, ONNXMiniLM_L6_V2)

        # Model Hub entry must be SHA-256 pinned, non-GPU, MIT-compatible ONNX (zero pickle)
        item = model_hub.MODEL_HUB_CATALOG[model_hub.MULTILINGUAL_E5_ITEM_ID]
        self.assertEqual(item.tier, "memory")
        self.assertFalse(item.requires_gpu)
        self.assertEqual(len(item.files), 2)
        for f in item.files:
            self.assertIsNotNone(f.sha256)
            self.assertEqual(len(f.sha256 or ""), 64)
            self.assertFalse(f.rel_dest.endswith((".pkl", ".pickle", ".pt", ".bin")))

    def test_switch_embedder_rolls_back_on_migration_error_and_unload_calls_gc(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db_path = Path(td) / "amadeus.db"
            minilm = _DeterministicEmbedder(DEFAULT_EMBEDDING_MODEL_ID, "minilm", use_e5_prefixes=False)
            store = MemoryStore(sqlite_path=db_path, chroma_dir=None, embedding_fn=minilm)
            store.add_memory(
                category="user",
                title="Rollback test",
                content="O operador testa rollback seguro de embeddings.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store.sync_embedding_schema_if_needed(create_backup=False)
            self.assertIsNotNone(store._embed_query("rollback test"))
            self.assertGreater(len(store._embed_cache), 0)

            class _BrokenE5Embedder(_DeterministicEmbedder):
                def embed_passages(self, texts):
                    raise RuntimeError("simulated onnx failure")

            broken_e5 = _BrokenE5Embedder(MULTILINGUAL_E5_MODEL_ID, "e5", use_e5_prefixes=True)
            with self.assertRaisesRegex(RuntimeError, "simulated onnx failure"):
                store.switch_embedder(broken_e5, create_backup=False)

            self.assertIs(store.embedding_fn, minilm)
            self.assertEqual(store.get_embedding_model_id(), DEFAULT_EMBEDDING_MODEL_ID)
            self.assertTrue(broken_e5.unloaded)
            self.assertEqual(len(store._embed_cache), 0)

            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(get_schema_meta(conn, "embedding_model_id"), DEFAULT_EMBEDDING_MODEL_ID)
            finally:
                conn.close()

        # _BaseONNXEmbedder.unload() triggers gc.collect() when releasing a loaded session
        emb = ONNXMiniLM_L6_V2()
        emb._session = object()
        emb._ready = True
        with patch("app.db.embeddings.gc.collect") as mock_gc:
            self.assertTrue(emb.unload())
            mock_gc.assert_called_once()
            self.assertIsNone(emb._session)
            self.assertFalse(emb._ready)

    def test_minilm_archive_extract_is_fail_closed_for_sha256_tarslip_symlink_and_bomb(self):
        import io
        import tarfile
        from app.db.embeddings import _extract_minilm_archive_safe

        model_bytes = b"MINILM_ONNX_PAYLOAD"
        tok_bytes = b'{"version":"1.0"}'
        expected_files = {
            "model.onnx": hashlib.sha256(model_bytes).hexdigest(),
            "tokenizer.json": hashlib.sha256(tok_bytes).hexdigest(),
        }

        def _make_tgz(path: Path, extra_members=()):
            with tarfile.open(path, "w:gz") as tf:
                for name, data in (("onnx/model.onnx", model_bytes), ("onnx/tokenizer.json", tok_bytes)):
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                for ti, bio in extra_members:
                    tf.addfile(ti, bio)
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_tgz = root / "good.tar.gz"
            good_sha = _make_tgz(good_tgz)

            # 1. Wrong archive SHA-256 fails BEFORE opening tarfile
            with self.assertRaises(RuntimeError):
                _extract_minilm_archive_safe(
                    good_tgz,
                    root / "out_bad_sha",
                    expected_archive_sha256="0" * 64,
                    expected_file_hashes=expected_files,
                )

            # 2. Tar-slip (../) blocked
            slip_tgz = root / "slip.tar.gz"
            ti_slip = tarfile.TarInfo(name="../escape.txt")
            ti_slip.size = 4
            slip_sha = _make_tgz(slip_tgz, extra_members=[(ti_slip, io.BytesIO(b"evil"))])
            with self.assertRaises(ValueError):
                _extract_minilm_archive_safe(
                    slip_tgz,
                    root / "out_slip",
                    expected_archive_sha256=slip_sha,
                    expected_file_hashes=expected_files,
                )

            # 3. Symlink member blocked
            sym_tgz = root / "sym.tar.gz"
            ti_sym = tarfile.TarInfo(name="onnx/link.onnx")
            ti_sym.type = tarfile.SYMTYPE
            ti_sym.linkname = "/etc/passwd"
            sym_sha = _make_tgz(sym_tgz, extra_members=[(ti_sym, None)])
            with self.assertRaises(ValueError):
                _extract_minilm_archive_safe(
                    sym_tgz,
                    root / "out_sym",
                    expected_archive_sha256=sym_sha,
                    expected_file_hashes=expected_files,
                )

            # 4. Tar-bomb / oversized uncompressed payload blocked
            with self.assertRaises(ValueError):
                _extract_minilm_archive_safe(
                    good_tgz,
                    root / "out_bomb",
                    expected_archive_sha256=good_sha,
                    expected_file_hashes=expected_files,
                    max_extracted_bytes=10,
                )

            # 5. Valid archive extracts atomically
            out_ok = _extract_minilm_archive_safe(
                good_tgz,
                root / "out_ok",
                expected_archive_sha256=good_sha,
                expected_file_hashes=expected_files,
            )
            self.assertEqual((out_ok / "model.onnx").read_bytes(), model_bytes)
            self.assertEqual((out_ok / "tokenizer.json").read_bytes(), tok_bytes)


if __name__ == "__main__":
    unittest.main()
