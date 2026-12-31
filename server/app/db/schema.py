"""SQLite schema initialization, sqlite-vec extension loading, incremental migrations, and FTS5/vec0 sync helpers."""

import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import sqlite_vec

from app.core.config import (
    DEFAULT_PERSONA_ID,
    EMBEDDING_DIM,
    MEMORY_GRAPH_SCHEMA_VERSION,
)

MEMORY_GRAPH_REVISION_KEY = "memory_graph_revision"
EMBEDDING_DIM_META_KEY = "embedding_dim"
_VEC_DIM_DDL_RE = re.compile(r"float\[\s*(\d+)\s*\]", re.IGNORECASE)


def _normalize_vec_dim(dim: int) -> int:
    val = int(dim)
    if val < 1 or val > 8192:
        raise ValueError(f"Unsupported sqlite-vec embedding dimension: {dim}")
    return val


def get_stored_embedding_dim(conn: sqlite3.Connection) -> int:
    """Returns persisted embedding_dim from schema_meta, falling back to vec0 DDL or default 384."""
    raw = get_schema_meta(conn, EMBEDDING_DIM_META_KEY)
    if raw is not None:
        try:
            return _normalize_vec_dim(int(raw))
        except (TypeError, ValueError):
            pass
    try:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memories_vec'"
        ).fetchone()
        if row and row[0]:
            m = _VEC_DIM_DDL_RE.search(str(row[0]))
            if m:
                return _normalize_vec_dim(int(m.group(1)))
    except sqlite3.Error:
        pass
    return EMBEDDING_DIM


def recreate_vec_tables(conn: sqlite3.Connection, dim: int) -> int:
    """Drops and recreates both memories_vec and exemplars_vec for the requested dimension."""
    safe_dim = _normalize_vec_dim(dim)
    conn.execute("DROP TABLE IF EXISTS memories_vec")
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE memories_vec USING vec0(
            memory_id TEXT PRIMARY KEY,
            persona_id TEXT,
            is_learned INTEGER,
            embedding float[{safe_dim}]
        )
        """
    )
    conn.execute("DROP TABLE IF EXISTS exemplars_vec")
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE exemplars_vec USING vec0(
            exemplar_id TEXT PRIMARY KEY,
            persona_id TEXT,
            lang TEXT,
            intent TEXT,
            has_ja INTEGER,
            embedding float[{safe_dim}]
        )
        """
    )
    set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(safe_dim))
    return safe_dim


def load_sqlite_vec(conn: sqlite3.Connection) -> None:
    """Loads the sqlite-vec extension into a SQLite connection and immediately disables extension loading."""
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)


def get_sqlite_vec_version(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT vec_version()").fetchone()
    return str(row[0]) if row and row[0] else "unknown"


def init_sqlite_schema(conn: sqlite3.Connection, *, initial_dim: Optional[int] = None) -> None:
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            started_at REAL,
            ended_at REAL,
            summary TEXT,
            context_summary TEXT
        )
    """)
    # Ensure incremental schema columns exist on pre-existing databases
    cursor.execute("PRAGMA table_info(sessions)")
    cols = {row[1] for row in cursor.fetchall()}
    if "context_summary" not in cols:
        cursor.execute("ALTER TABLE sessions ADD COLUMN context_summary TEXT")
    if "consolidated_at" not in cols:
        cursor.execute("ALTER TABLE sessions ADD COLUMN consolidated_at REAL")
    if "last_consolidated_msg_id" not in cols:
        cursor.execute("ALTER TABLE sessions ADD COLUMN last_consolidated_msg_id TEXT")
    if "persona_id" not in cols:
        cursor.execute("ALTER TABLE sessions ADD COLUMN persona_id TEXT NOT NULL DEFAULT 'amadeus_kurisu'")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS core_memory (
            block_key TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            updated_at REAL NOT NULL,
            version INTEGER NOT NULL DEFAULT 1
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS persona_memory (
            persona_id TEXT NOT NULL,
            block_key TEXT NOT NULL,
            content TEXT NOT NULL,
            updated_at REAL NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (persona_id, block_key)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            sender TEXT,
            content TEXT,
            emotion TEXT,
            recalled_memories TEXT,
            timestamp REAL,
            turn_id TEXT,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)
    cursor.execute("PRAGMA table_info(messages)")
    msg_cols = {row[1] for row in cursor.fetchall()}
    if "turn_id" not in msg_cols:
        cursor.execute("ALTER TABLE messages ADD COLUMN turn_id TEXT")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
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
            memory_type TEXT NOT NULL DEFAULT 'semantic',
            closure_state TEXT NOT NULL DEFAULT 'open',
            emotional_intensity REAL NOT NULL DEFAULT 0.0,
            life_domain TEXT NOT NULL DEFAULT 'general',
            entity_tags TEXT NOT NULL DEFAULT '',
            evidence_count INTEGER NOT NULL DEFAULT 1,
            corrective_context TEXT NOT NULL DEFAULT ''
        )
    """)
    cursor.execute("PRAGMA table_info(memories)")
    mem_cols = {row[1] for row in cursor.fetchall()}
    added_memory_type_col = "memory_type" not in mem_cols
    for col_name, col_ddl in (
        ("confidence", "REAL DEFAULT 0.85"),
        ("valid_from", "REAL"),
        ("valid_to", "REAL"),
        ("superseded_by", "TEXT"),
        ("access_count", "INTEGER DEFAULT 0"),
        ("last_accessed_at", "REAL"),
        ("keywords", "TEXT DEFAULT ''"),
        ("persona_id", "TEXT NOT NULL DEFAULT 'amadeus_kurisu'"),
        ("memory_type", "TEXT NOT NULL DEFAULT 'semantic'"),
        ("closure_state", "TEXT NOT NULL DEFAULT 'open'"),
        ("emotional_intensity", "REAL NOT NULL DEFAULT 0.0"),
        ("life_domain", "TEXT NOT NULL DEFAULT 'general'"),
        ("entity_tags", "TEXT NOT NULL DEFAULT ''"),
        ("evidence_count", "INTEGER NOT NULL DEFAULT 1"),
        ("corrective_context", "TEXT NOT NULL DEFAULT ''"),
    ):
        if col_name not in mem_cols:
            cursor.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_ddl}")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS schema_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
    """)
    prev_graph_ver = get_schema_meta(conn, "memory_graph_schema_version")
    if added_memory_type_col or prev_graph_ver is None:
        cursor.execute(
            """
            UPDATE memories
            SET memory_type = CASE
                    WHEN LOWER(TRIM(COALESCE(category, ''))) = 'anecdote' THEN 'episodic'
                    WHEN LOWER(TRIM(COALESCE(category, ''))) = 'relationship' THEN 'opinion'
                    ELSE 'semantic'
                END,
                closure_state = COALESCE(NULLIF(TRIM(closure_state), ''), 'open'),
                emotional_intensity = COALESCE(emotional_intensity, 0.0)
            WHERE memory_type IS NULL
               OR TRIM(memory_type) = ''
               OR memory_type = 'semantic'
            """
        )
    cursor.execute(
        """
        UPDATE memories
        SET valid_from = COALESCE(valid_from, created_at),
            confidence = COALESCE(confidence, 0.85),
            access_count = COALESCE(access_count, 0),
            keywords = COALESCE(keywords, ''),
            memory_type = CASE
                WHEN memory_type IS NULL OR TRIM(memory_type) = '' THEN 'semantic'
                ELSE memory_type
            END,
            closure_state = CASE
                WHEN closure_state IS NULL OR TRIM(closure_state) = '' THEN 'open'
                ELSE closure_state
            END,
            emotional_intensity = COALESCE(emotional_intensity, 0.0),
            life_domain = CASE
                WHEN life_domain IS NULL OR TRIM(life_domain) = '' THEN 'general'
                ELSE life_domain
            END,
            entity_tags = COALESCE(entity_tags, ''),
            evidence_count = CASE
                WHEN evidence_count IS NULL OR evidence_count < 1 THEN 1
                ELSE evidence_count
            END,
            corrective_context = COALESCE(corrective_context, ''),
            persona_id = CASE
                WHEN persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu' THEN 'amadeus_kurisu'
                ELSE persona_id
            END
        WHERE valid_from IS NULL OR confidence IS NULL OR access_count IS NULL OR keywords IS NULL
           OR memory_type IS NULL OR TRIM(memory_type) = ''
           OR closure_state IS NULL OR TRIM(closure_state) = ''
           OR emotional_intensity IS NULL
           OR life_domain IS NULL OR TRIM(life_domain) = ''
           OR entity_tags IS NULL
           OR evidence_count IS NULL OR evidence_count < 1
           OR corrective_context IS NULL
           OR persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu'
        """
    )
    cursor.execute(
        "UPDATE sessions SET persona_id = 'amadeus_kurisu' WHERE persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu'"
    )
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memory_edges (
            src_id TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            rel_type TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            created_at REAL NOT NULL,
            PRIMARY KEY (src_id, dst_id, rel_type)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memory_edges_src ON memory_edges(src_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memory_edges_dst ON memory_edges(dst_id)")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_type_closure ON memories(persona_id, memory_type, closure_state, valid_to)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories(persona_id, life_domain, valid_to)"
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(source, valid_to)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_persona_active ON memories(persona_id, source, valid_to)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_persona_started ON sessions(persona_id, started_at)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories(superseded_by)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_ts ON messages(session_id, timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_sender_ts ON messages(sender, timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_turn ON messages(session_id, turn_id)")
    cursor.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            memory_id UNINDEXED,
            source UNINDEXED,
            title,
            content,
            keywords,
            tokenize='unicode61 remove_diacritics 2'
        )
        """
    )
    cursor.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_trigram USING fts5(
            memory_id UNINDEXED,
            source UNINDEXED,
            title,
            content,
            keywords,
            tokenize='trigram'
        )
        """
    )
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tool_approvals (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            server_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            mcp_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            decided_at REAL,
            result_preview TEXT,
            error TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS affect_state (
            persona_id TEXT PRIMARY KEY,
            pleasure REAL NOT NULL,
            arousal REAL NOT NULL,
            dominance REAL NOT NULL,
            rapport REAL NOT NULL,
            last_emotion TEXT DEFAULT 'neutral',
            tsundere_active INTEGER DEFAULT 0,
            updated_at REAL NOT NULL,
            mood_pleasure REAL,
            mood_arousal REAL,
            mood_dominance REAL,
            trust REAL NOT NULL DEFAULT 0.25,
            intimacy REAL NOT NULL DEFAULT 0.15,
            friction REAL NOT NULL DEFAULT 0.0,
            trajectory_json TEXT NOT NULL DEFAULT '[]'
        )
    """)
    cursor.execute("PRAGMA table_info(affect_state)")
    affect_cols = {row[1] for row in cursor.fetchall()}
    for col_name, col_ddl in (
        ("mood_pleasure", "REAL"),
        ("mood_arousal", "REAL"),
        ("mood_dominance", "REAL"),
        ("trust", "REAL NOT NULL DEFAULT 0.25"),
        ("intimacy", "REAL NOT NULL DEFAULT 0.15"),
        ("friction", "REAL NOT NULL DEFAULT 0.0"),
        ("trajectory_json", "TEXT NOT NULL DEFAULT '[]'"),
    ):
        if col_name not in affect_cols:
            cursor.execute(f"ALTER TABLE affect_state ADD COLUMN {col_name} {col_ddl}")
    cursor.execute(
        """
        UPDATE affect_state
        SET mood_pleasure = pleasure,
            mood_arousal = arousal,
            mood_dominance = dominance,
            trust = MIN(1.0, MAX(0.0, rapport + 0.05)),
            intimacy = MIN(1.0, MAX(0.0, rapport - 0.05)),
            friction = COALESCE(friction, 0.0),
            trajectory_json = COALESCE(NULLIF(TRIM(trajectory_json), ''), '[]')
        WHERE mood_pleasure IS NULL OR mood_arousal IS NULL OR mood_dominance IS NULL
        """
    )
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS external_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            consumed_at REAL
        )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_external_events_unconsumed ON external_events(consumed_at, created_at)"
    )
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS anti_drift_directives (
            persona_id TEXT PRIMARY KEY,
            directive TEXT NOT NULL,
            drift_score REAL NOT NULL DEFAULT 0.0,
            audited_turn_count INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS exemplars (
            id TEXT PRIMARY KEY,
            persona_id TEXT NOT NULL,
            source_tag TEXT NOT NULL,
            lang TEXT NOT NULL,
            intent TEXT NOT NULL DEFAULT 'general',
            has_ja INTEGER NOT NULL DEFAULT 0,
            dataset_hash TEXT NOT NULL DEFAULT '',
            user_text TEXT NOT NULL,
            assistant_text TEXT NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_exemplars_persona_tag ON exemplars(persona_id, source_tag)")
    existing_dim_meta = get_schema_meta(conn, EMBEDDING_DIM_META_KEY)
    existing_vec_table = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memories_vec'"
    ).fetchone()
    if existing_dim_meta is None and existing_vec_table is None and initial_dim is not None:
        eff_dim = _normalize_vec_dim(initial_dim)
    else:
        eff_dim = get_stored_embedding_dim(conn)
    cursor.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            memory_id TEXT PRIMARY KEY,
            persona_id TEXT,
            is_learned INTEGER,
            embedding float[{eff_dim}]
        )
        """
    )
    cursor.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS exemplars_vec USING vec0(
            exemplar_id TEXT PRIMARY KEY,
            persona_id TEXT,
            lang TEXT,
            intent TEXT,
            has_ja INTEGER,
            embedding float[{eff_dim}]
        )
        """
    )
    if get_schema_meta(conn, EMBEDDING_DIM_META_KEY) is None:
        set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(eff_dim))
    active_count = int(
        cursor.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
    )
    fts_count = int(cursor.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0])
    trigram_count = int(cursor.execute("SELECT COUNT(*) FROM memories_fts_trigram").fetchone()[0])
    if fts_count != active_count or trigram_count != active_count:
        rebuild_fts(conn)
    set_schema_meta(conn, "memory_graph_schema_version", MEMORY_GRAPH_SCHEMA_VERSION)
    cursor.execute(
        "INSERT OR IGNORE INTO schema_meta (key, value, updated_at) VALUES (?, '0', ?)",
        (MEMORY_GRAPH_REVISION_KEY, time.time()),
    )
    conn.commit()


def get_schema_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row and row[0] is not None else None


def set_schema_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO schema_meta (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
        """,
        (str(key), str(value), time.time()),
    )


def bump_memory_graph_revision(conn: sqlite3.Connection) -> int:
    """Atomically increments schema_meta['memory_graph_revision'] inside the caller's transaction."""
    now = time.time()
    conn.execute(
        """
        INSERT INTO schema_meta (key, value, updated_at)
        VALUES (?, '1', ?)
        ON CONFLICT(key) DO UPDATE SET
            value = CAST(COALESCE(CAST(schema_meta.value AS INTEGER), 0) + 1 AS TEXT),
            updated_at = excluded.updated_at
        """,
        (MEMORY_GRAPH_REVISION_KEY, now),
    )
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = ?",
        (MEMORY_GRAPH_REVISION_KEY,),
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else 1


def delete_memory_edges(conn: sqlite3.Connection, ids: List[str]) -> None:
    """Deletes any memory_edges referencing any of the given memory IDs (chunked for SQLite param limits)."""
    if not ids:
        return
    chunk_size = 400
    for i in range(0, len(ids), chunk_size):
        chunk = ids[i : i + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        conn.execute(
            f"DELETE FROM memory_edges WHERE src_id IN ({placeholders}) OR dst_id IN ({placeholders})",
            (*chunk, *chunk),
        )


def upsert_memory_vec(
    conn: sqlite3.Connection,
    mem_id: str,
    persona_id: Optional[str],
    source: Optional[str],
    vec_bytes: bytes,
) -> None:
    """Atomically replaces a memory's vector row in memories_vec with non-null metadata."""
    safe_pid = (str(persona_id or "").strip() or DEFAULT_PERSONA_ID)
    is_learned = 1 if (str(source or "").strip().lower() == "learned") else 0
    conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (mem_id,))
    conn.execute(
        "INSERT INTO memories_vec (memory_id, persona_id, is_learned, embedding) VALUES (?, ?, ?, ?)",
        (mem_id, safe_pid, is_learned, vec_bytes),
    )


def delete_memory_vecs(conn: sqlite3.Connection, ids: List[str]) -> None:
    for mem_id in ids:
        conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (mem_id,))


def upsert_exemplar_row_and_vec(
    conn: sqlite3.Connection,
    row: Dict[str, Any],
    vec_bytes: bytes,
) -> None:
    """Atomically upserts an exemplar's relational metadata and vec0 embedding with non-null defaults."""
    ex_id = str(row["id"])
    safe_pid = str(row.get("persona_id") or "").strip() or DEFAULT_PERSONA_ID
    safe_tag = str(row.get("source_tag") or "").strip() or "default"
    safe_lang = (str(row.get("lang") or "pt").strip().lower()[:2]) or "pt"
    safe_intent = str(row.get("intent") or "general").strip().lower() or "general"
    safe_has_ja = 1 if row.get("has_ja") else 0
    safe_hash = str(row.get("dataset_hash") or "")
    user_text = str(row.get("user") or "")
    asst_text = str(row.get("assistant") or "")

    conn.execute(
        """
        INSERT INTO exemplars (
            id, persona_id, source_tag, lang, intent, has_ja, dataset_hash, user_text, assistant_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            persona_id = excluded.persona_id,
            source_tag = excluded.source_tag,
            lang = excluded.lang,
            intent = excluded.intent,
            has_ja = excluded.has_ja,
            dataset_hash = excluded.dataset_hash,
            user_text = excluded.user_text,
            assistant_text = excluded.assistant_text
        """,
        (ex_id, safe_pid, safe_tag, safe_lang, safe_intent, safe_has_ja, safe_hash, user_text, asst_text),
    )
    conn.execute("DELETE FROM exemplars_vec WHERE exemplar_id = ?", (ex_id,))
    conn.execute(
        """
        INSERT INTO exemplars_vec (exemplar_id, persona_id, lang, intent, has_ja, embedding)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (ex_id, safe_pid, safe_lang, safe_intent, safe_has_ja, vec_bytes),
    )


def delete_exemplar_ids(conn: sqlite3.Connection, ids: List[str]) -> None:
    for ex_id in ids:
        conn.execute("DELETE FROM exemplars WHERE id = ?", (ex_id,))
        conn.execute("DELETE FROM exemplars_vec WHERE exemplar_id = ?", (ex_id,))


def sync_fts_row(
    conn: sqlite3.Connection,
    mem_id: str,
    source: str,
    title: str,
    content: str,
    keywords: str = "",
) -> None:
    kw = keywords or ""
    conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (mem_id,))
    conn.execute(
        "INSERT INTO memories_fts (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
        (mem_id, source, title, content, kw),
    )
    conn.execute("DELETE FROM memories_fts_trigram WHERE memory_id = ?", (mem_id,))
    conn.execute(
        "INSERT INTO memories_fts_trigram (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
        (mem_id, source, title, content, kw),
    )


def delete_fts_ids(conn: sqlite3.Connection, ids: List[str]) -> None:
    for mem_id in ids:
        conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (mem_id,))
        conn.execute("DELETE FROM memories_fts_trigram WHERE memory_id = ?", (mem_id,))


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM memories_fts")
    conn.execute("DELETE FROM memories_fts_trigram")
    rows = conn.execute(
        "SELECT id, source, title, content, COALESCE(keywords, '') FROM memories WHERE valid_to IS NULL"
    ).fetchall()
    for row in rows:
        vals = (row[0], row[1] or "canonical", row[2] or "", row[3] or "", row[4] or "")
        conn.execute(
            "INSERT INTO memories_fts (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
            vals,
        )
        conn.execute(
            "INSERT INTO memories_fts_trigram (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
            vals,
        )


def backup_sqlite_database(src_path: Path, dst_path: Path) -> Path:
    """Creates a consistent snapshot of a SQLite DB via the Online Backup API and atomic rename."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{int(time.time() * 1000)}")
    src_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    try:
        src_conn = sqlite3.connect(src)
        dst_conn = sqlite3.connect(tmp)
        src_conn.backup(dst_conn)
        dst_conn.commit()
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()
    os.replace(tmp, dst)
    return dst
