import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.db.chroma_migration import MIGRATION_META_KEY, migrate_legacy_chroma_to_sqlite_vec
from app.db.embeddings import ONNXMiniLM_L6_V2, _validate_model_dir
from app.db.memory_store import MemoryStore
from app.db.schema import get_schema_meta


def _create_legacy_chroma_db(chroma_dir: Path, rows: list[dict]) -> Path:
    """Creates a minimal read-only ChromaDB chroma.sqlite3 matching real v0.5-1.x schema."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    db_path = chroma_dir / "chroma.sqlite3"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT NOT NULL);
            CREATE TABLE embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, segment_id TEXT NOT NULL, embedding_id TEXT NOT NULL);
            CREATE TABLE embedding_metadata (
                id INTEGER NOT NULL,
                key TEXT NOT NULL,
                string_value TEXT,
                int_value INTEGER,
                float_value REAL,
                bool_value INTEGER
            );
            """
        )
        conn.execute("INSERT INTO collections (id, name) VALUES ('col_1', 'amadeus_cortex')")
        conn.execute("INSERT INTO segments (id, collection) VALUES ('seg_1', 'col_1')")
        for row in rows:
            cur = conn.execute(
                "INSERT INTO embeddings (segment_id, embedding_id) VALUES ('seg_1', ?)",
                (row["id"],),
            )
            internal_id = cur.lastrowid
            for k, v in (
                ("title", row["title"]),
                ("raw_content", row["content"]),
                ("category", row.get("category", "user")),
                ("emotional_weight", row.get("emotional_weight", "Factual")),
                ("source", row.get("source", "learned")),
                ("persona_id", row.get("persona_id", "amadeus_kurisu")),
                ("chroma:document", f"{row['title']}: {row['content']}"),
            ):
                conn.execute(
                    "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, ?, ?)",
                    (internal_id, k, str(v)),
                )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _create_pre_v071_sqlite_db(db_path: Path) -> None:
    """Creates a legacy amadeus.db (without sqlite-vec tables or schema_meta)."""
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
            """
        )
        conn.execute(
            """
            INSERT INTO memories (
                id, category, title, content, emotional_weight, source,
                created_at, confidence, valid_from, valid_to, access_count, keywords, persona_id
            ) VALUES (
                'mem_legacy_sql_1', 'user', 'Projeto Amadeus',
                'O operador desenvolve o sistema cognitivo OpenAmadeus em Python e React.',
                'Curiosidade', 'learned', 1700000000.0, 0.9, 1700000000.0, NULL, 2, 'openamadeus python react', 'amadeus_kurisu'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


class TestSqliteVecParityAndMigration(unittest.TestCase):
    def test_01_vector_search_l2_squared_parity_with_numpy(self):
        with tempfile.TemporaryDirectory(prefix="amadeus_vec_parity_", ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            store = MemoryStore(sqlite_path=tmp_path / "parity.db", chroma_dir=None)
            m1 = store.add_memory(
                category="research",
                title="Curvas Temporais Fechadas",
                content="Buracos negros de Kerr permitem curvas temporais fechadas sob certas condições.",
                source="canonical",
            )
            m2 = store.add_memory(
                category="user",
                title="Café Expresso",
                content="O operador prefere café expresso sem açúcar pela manhã.",
                source="learned",
            )

            query = "buraco negro de Kerr e curvas temporais"
            q_vec = np.asarray(store._embed_query(query), dtype=np.float32)
            doc_vec = np.asarray(
                store._embed_query(f"{m1['title']}: {m1['content']}"),
                dtype=np.float32,
            )
            expected_l2_sq = float(np.sum((q_vec - doc_vec) ** 2))

            matches = store.search_memories(query, max_kurisu=2, max_learned=2, max_distance=2.0)
            hit = next(m for m in matches if m["id"] == m1["id"])
            self.assertAlmostEqual(hit["distance"], expected_l2_sq, places=4)
            self.assertEqual(store.get_vector_count(), 2)
            self.assertNotEqual(m1["id"], m2["id"])

    def test_02_legacy_chroma_migration_is_safe_and_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="amadeus_vec_mig_", ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "amadeus.db"
            chroma_dir = tmp_path / "memory_db"

            _create_pre_v071_sqlite_db(db_path)
            legacy_chroma_db = _create_legacy_chroma_db(
                chroma_dir,
                [
                    {
                        "id": "mem_legacy_sql_1",
                        "title": "Projeto Amadeus",
                        "content": "Versão antiga que não deve sobrescrever SQLite.",
                        "source": "learned",
                    },
                    {
                        "id": "mem_legacy_orphan_2",
                        "title": "Bebida Favorita",
                        "content": "Dr Pepper é a bebida intelectual dos escolhidos.",
                        "category": "biography",
                        "source": "canonical",
                        "persona_id": "amadeus_kurisu",
                    },
                ],
            )
            chroma_bytes_before = legacy_chroma_db.read_bytes()

            # First boot triggers automatic one-time migration
            store1 = MemoryStore(sqlite_path=db_path, chroma_dir=chroma_dir)
            self.assertEqual(store1._migration_report["status"], "migrated")
            self.assertEqual(store1._migration_report["imported_orphans"], 1)
            self.assertEqual(store1._migration_report["embedded"], 2)
            self.assertEqual(store1.get_vector_count(), 2)

            # Existing SQLite row must NOT be overwritten by legacy Chroma copy
            all_mems = {m["id"]: m for m in store1.get_all_memories()}
            self.assertIn("Python e React", all_mems["mem_legacy_sql_1"]["content"])
            self.assertIn("Dr Pepper", all_mems["mem_legacy_orphan_2"]["content"])

            # Semantic retrieval works immediately on both migrated rows
            hits = store1.search_memories("Dr Pepper bebida intelectual", max_distance=1.5)
            self.assertTrue(any(h["id"] == "mem_legacy_orphan_2" for h in hits))

            # Legacy memory_db/ must remain completely untouched as fallback
            self.assertTrue(legacy_chroma_db.is_file())
            self.assertEqual(legacy_chroma_db.read_bytes(), chroma_bytes_before)

            # Marker recorded in schema_meta
            with store1._conn() as conn:
                raw_marker = get_schema_meta(conn, MIGRATION_META_KEY)
                self.assertIsNotNone(raw_marker)
                parsed = json.loads(raw_marker)
                self.assertEqual(parsed["active_memories"], 2)

            # Second boot is strictly idempotent (zero re-embedding, zero duplicates)
            ef_calls = 0

            def _counting_ef(texts):
                nonlocal ef_calls
                ef_calls += 1
                return ONNXMiniLM_L6_V2()(texts)

            store2 = MemoryStore(sqlite_path=db_path, chroma_dir=chroma_dir, embedding_fn=_counting_ef)
            self.assertEqual(store2._migration_report["status"], "already_migrated")
            self.assertEqual(ef_calls, 0)
            self.assertEqual(store2.get_vector_count(), 2)

            # Explicit re-invocation also stays idempotent
            with store2._conn() as conn:
                again = migrate_legacy_chroma_to_sqlite_vec(conn, chroma_dir, store2._embed_texts)
                self.assertEqual(again["status"], "already_migrated")
            self.assertEqual(ef_calls, 0)

    def test_03_corrupted_legacy_onnx_cache_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="amadeus_onnx_bad_", ignore_cleanup_errors=True) as tmp:
            bad_dir = Path(tmp) / "onnx"
            bad_dir.mkdir(parents=True)
            (bad_dir / "model.onnx").write_bytes(b"corrupted-partial-bytes")
            (bad_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertFalse(_validate_model_dir(bad_dir, verify_sha256=True))

    def test_04_configure_tokenizer_supports_v0_and_v1_apis(self):
        import types
        from unittest.mock import patch
        from app.db.embeddings import MAX_SEQ_LEN, _configure_tokenizer

        class FakeV0Tokenizer:
            def __init__(self):
                self.trunc = None
                self.pad = "unset"

            def enable_truncation(self, *, max_length):
                self.trunc = max_length

            def enable_padding(self, **kwargs):
                self.pad = kwargs

            def no_padding(self):
                self.pad = None

            def encode(self, _text):
                return None

        v0_pad = FakeV0Tokenizer()
        self.assertIs(_configure_tokenizer(v0_pad, padded=True), v0_pad)
        self.assertEqual(v0_pad.trunc, MAX_SEQ_LEN)
        self.assertEqual(v0_pad.pad, {"pad_id": 0, "pad_token": "[PAD]", "length": None})

        v0_nopad = FakeV0Tokenizer()
        self.assertIs(_configure_tokenizer(v0_nopad, padded=False), v0_nopad)
        self.assertIsNone(v0_nopad.pad)

        class FakeTruncation:
            def __init__(self, *, max_length):
                self.max_length = max_length

        class FakePadding:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeV1Tokenizer:
            def __init__(self):
                self._truncation = None
                self._padding = "unset"
                self.compiled_token = object()

            @property
            def truncation(self):
                return self._truncation

            @truncation.setter
            def truncation(self, val):
                if val is not None and not isinstance(val, FakeTruncation):
                    raise TypeError("'dict' object is not an instance of 'Truncation'")
                self._truncation = val

            @property
            def padding(self):
                return self._padding

            @padding.setter
            def padding(self, val):
                if val is not None and not isinstance(val, FakePadding):
                    raise TypeError("expected Padding or None")
                self._padding = val

            def compile(self):
                return self.compiled_token

        fake_v1_mod = types.SimpleNamespace(Truncation=FakeTruncation, Padding=FakePadding)
        with patch.dict(sys.modules, {"tokenizers": fake_v1_mod}):
            v1_pad = FakeV1Tokenizer()
            res_pad = _configure_tokenizer(v1_pad, padded=True)
            self.assertIs(res_pad, v1_pad.compiled_token)
            self.assertIsInstance(v1_pad.truncation, FakeTruncation)
            self.assertEqual(v1_pad.truncation.max_length, MAX_SEQ_LEN)
            self.assertIsInstance(v1_pad.padding, FakePadding)
            self.assertEqual(v1_pad.padding.kwargs, {"pad_id": 0, "pad_token": "[PAD]", "length": None})

            v1_nopad = FakeV1Tokenizer()
            res_nopad = _configure_tokenizer(v1_nopad, padded=False)
            self.assertIs(res_nopad, v1_nopad.compiled_token)
            self.assertIsNone(v1_nopad.padding)


if __name__ == "__main__":
    unittest.main()
