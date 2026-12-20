"""Safe, idempotent, zero-chromadb one-time migration from legacy memory_db/chroma.sqlite3 to sqlite-vec."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.core.config import DEFAULT_PERSONA_ID
from app.db.embeddings import serialize_f32
from app.db.schema import (
    get_schema_meta,
    set_schema_meta,
    sync_fts_row,
    upsert_memory_vec,
)
from app.services.persona_service import resolve_persona_id

logger = logging.getLogger(__name__)

MIGRATION_META_KEY = "sqlite_vec_migration_v1"


def _read_legacy_chroma_cortex_rows(chroma_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """
    Reads amadeus_cortex metadata/documents from a legacy ChromaDB chroma.sqlite3 file
    using stdlib sqlite3 in read-only mode (zero chromadb dependency; never modifies chroma_dir).
    """
    if chroma_dir is None:
        return []
    legacy_db = Path(chroma_dir) / "chroma.sqlite3"
    if not legacy_db.is_file():
        return []

    rows_out: List[Dict[str, Any]] = []
    try:
        src = sqlite3.connect(f"file:{legacy_db}?mode=ro", uri=True)
        try:
            src.row_factory = sqlite3.Row
            tables = {
                r[0]
                for r in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if not {"collections", "segments", "embeddings", "embedding_metadata"}.issubset(tables):
                return []

            col_row = src.execute(
                "SELECT id FROM collections WHERE name = 'amadeus_cortex' LIMIT 1"
            ).fetchone()
            if not col_row:
                return []
            col_id = col_row["id"]

            emb_rows = src.execute(
                """
                SELECT e.id AS internal_id, e.embedding_id AS mem_id
                FROM embeddings e
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                """,
                (col_id,),
            ).fetchall()
            if not emb_rows:
                return []

            internal_to_mem: Dict[int, str] = {}
            for r in emb_rows:
                mid = str(r["mem_id"] or "").strip()
                if mid:
                    internal_to_mem[int(r["internal_id"])] = mid

            if not internal_to_mem:
                return []

            meta_by_mem: Dict[str, Dict[str, Any]] = {mid: {} for mid in internal_to_mem.values()}
            meta_rows = src.execute(
                """
                SELECT em.id AS internal_id, em.key, em.string_value, em.int_value, em.float_value, em.bool_value
                FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                """,
                (col_id,),
            ).fetchall()
            for r in meta_rows:
                mid = internal_to_mem.get(int(r["internal_id"]))
                if not mid:
                    continue
                val = r["string_value"]
                if val is None:
                    val = r["int_value"]
                if val is None:
                    val = r["float_value"]
                if val is None and "bool_value" in r.keys():
                    val = r["bool_value"]
                meta_by_mem[mid][str(r["key"])] = val

            for mid, meta in meta_by_mem.items():
                title = str(meta.get("title") or "").strip()
                content = str(meta.get("raw_content") or "").strip()
                if not content:
                    doc = str(meta.get("chroma:document") or "").strip()
                    if doc:
                        if title and doc.startswith(f"{title}:"):
                            content = doc[len(title) + 1 :].strip()
                        else:
                            content = doc
                if not title and content:
                    title = content[:60]
                if not title or not content:
                    continue
                rows_out.append({
                    "id": mid,
                    "title": title[:80],
                    "content": content[:280],
                    "category": str(meta.get("category") or "user")[:40],
                    "emotional_weight": str(meta.get("emotional_weight") or "Factual")[:80],
                    "source": str(meta.get("source") or "learned")[:40],
                    "persona_id": resolve_persona_id(meta.get("persona_id") or DEFAULT_PERSONA_ID),
                })
        finally:
            src.close()
    except Exception as exc:
        logger.warning("[Amadeus Core] Could not read legacy ChromaDB (%s): %s", legacy_db, exc)
        return []

    return rows_out


def migrate_legacy_chroma_to_sqlite_vec(
    conn: sqlite3.Connection,
    chroma_dir: Optional[Path],
    embed_texts_fn: Callable[[Sequence[str]], Any],
    canonical_keywords: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """
    Idempotently migrates active SQLite memories (plus any orphan rows from legacy memory_db/chroma.sqlite3)
    into memories_vec inside a single ACID transaction, leaving chroma_dir untouched on disk.
    """
    prev_factory = conn.row_factory
    try:
        conn.row_factory = sqlite3.Row
        active_count = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
        )
        vec_count = int(conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0])
        marker = get_schema_meta(conn, MIGRATION_META_KEY)

        if marker is not None and vec_count == active_count:
            return {
                "status": "already_migrated",
                "imported_orphans": 0,
                "embedded": 0,
                "active_memories": active_count,
            }

        has_legacy_chroma = bool(chroma_dir is not None and (Path(chroma_dir) / "chroma.sqlite3").is_file())

        # Fast path for brand-new empty DBs with no legacy ChromaDB data (avoids loading ONNX on cold test boot)
        if active_count == 0 and not has_legacy_chroma:
            report = {
                "status": "migrated",
                "imported_orphans": 0,
                "embedded": 0,
                "active_memories": 0,
                "legacy_preserved": False,
            }
            set_schema_meta(conn, MIGRATION_META_KEY, json.dumps(report))
            conn.commit()
            return report

        imported_orphans = 0
        if has_legacy_chroma:
            legacy_rows = _read_legacy_chroma_cortex_rows(chroma_dir)
            if legacy_rows:
                existing_ids = {
                    str(r[0]) for r in conn.execute("SELECT id FROM memories").fetchall()
                }
                now = time.time()
                for item in legacy_rows:
                    if item["id"] in existing_ids:
                        continue
                    conn.execute(
                        """
                        INSERT INTO memories (
                            id, category, title, content, emotional_weight, source,
                            created_at, confidence, valid_from, valid_to, superseded_by,
                            access_count, last_accessed_at, keywords, persona_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.85, ?, NULL, NULL, 0, ?, '', ?)
                        """,
                        (
                            item["id"],
                            item["category"],
                            item["title"],
                            item["content"],
                            item["emotional_weight"],
                            item["source"],
                            now,
                            now,
                            now,
                            item["persona_id"],
                        ),
                    )
                    sync_fts_row(
                        conn,
                        item["id"],
                        item["source"],
                        item["title"],
                        item["content"],
                        "",
                    )
                    existing_ids.add(item["id"])
                    imported_orphans += 1

        # Remove any stale vector rows whose memory was deleted or superseded
        conn.execute(
            """
            DELETE FROM memories_vec
            WHERE memory_id NOT IN (SELECT id FROM memories WHERE valid_to IS NULL)
            """
        )

        missing_rows = conn.execute(
            """
            SELECT m.id, m.title, m.content, m.source, COALESCE(m.keywords, '') AS keywords,
                   COALESCE(m.persona_id, 'amadeus_kurisu') AS persona_id
            FROM memories m
            LEFT JOIN memories_vec v ON v.memory_id = m.id
            WHERE m.valid_to IS NULL AND v.memory_id IS NULL
            """
        ).fetchall()

        embedded = 0
        if missing_rows:
            kw_map = canonical_keywords or {}
            docs: List[str] = []
            for row in missing_rows:
                mem_id = row["id"]
                doc_text = f"{row['title']}: {row['content']}"
                kw_list = kw_map.get(mem_id, [])
                keywords = " ".join(kw_list) if kw_list else (row["keywords"] or "").strip()
                docs.append(f"{doc_text} (keywords: {keywords})" if keywords else doc_text)

            vectors = embed_texts_fn(docs)
            for row, vec in zip(missing_rows, vectors):
                upsert_memory_vec(
                    conn,
                    row["id"],
                    resolve_persona_id(row["persona_id"]),
                    row["source"],
                    serialize_f32(vec),
                )
                embedded += 1

        final_active = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
        )
        final_vecs = int(conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0])
        if final_vecs != final_active:
            raise RuntimeError(
                f"sqlite-vec migration verification failed: active={final_active}, vecs={final_vecs}"
            )

        report = {
            "status": "migrated",
            "imported_orphans": imported_orphans,
            "embedded": embedded,
            "active_memories": final_active,
            "legacy_preserved": has_legacy_chroma,
        }
        set_schema_meta(conn, MIGRATION_META_KEY, json.dumps(report))
        conn.commit()
        if embedded or imported_orphans:
            logger.info(
                "[Amadeus Core] Migrated %d active memories (%d legacy Chroma orphans recovered) to sqlite-vec.",
                embedded,
                imported_orphans,
            )
        return report
    finally:
        conn.row_factory = prev_factory
