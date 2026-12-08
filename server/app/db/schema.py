"""SQLite schema initialization, incremental migrations, and FTS5 sync helpers."""

import sqlite3
from typing import List


def init_sqlite_schema(conn: sqlite3.Connection) -> None:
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
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)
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
            keywords TEXT DEFAULT ''
        )
    """)
    cursor.execute("PRAGMA table_info(memories)")
    mem_cols = {row[1] for row in cursor.fetchall()}
    for col_name, col_ddl in (
        ("confidence", "REAL DEFAULT 0.85"),
        ("valid_from", "REAL"),
        ("valid_to", "REAL"),
        ("superseded_by", "TEXT"),
        ("access_count", "INTEGER DEFAULT 0"),
        ("last_accessed_at", "REAL"),
        ("keywords", "TEXT DEFAULT ''"),
        ("persona_id", "TEXT NOT NULL DEFAULT 'amadeus_kurisu'"),
    ):
        if col_name not in mem_cols:
            cursor.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_ddl}")
    cursor.execute(
        """
        UPDATE memories
        SET valid_from = COALESCE(valid_from, created_at),
            confidence = COALESCE(confidence, 0.85),
            access_count = COALESCE(access_count, 0),
            keywords = COALESCE(keywords, ''),
            persona_id = CASE
                WHEN persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu' THEN 'amadeus_kurisu'
                ELSE persona_id
            END
        WHERE valid_from IS NULL OR confidence IS NULL OR access_count IS NULL OR keywords IS NULL
           OR persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu'
        """
    )
    cursor.execute(
        "UPDATE sessions SET persona_id = 'amadeus_kurisu' WHERE persona_id IS NULL OR TRIM(persona_id) = '' OR persona_id = 'kurisu'"
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(source, valid_to)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_persona_active ON memories(persona_id, source, valid_to)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_persona_started ON sessions(persona_id, started_at)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_superseded ON memories(superseded_by)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_ts ON messages(session_id, timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_sender_ts ON messages(sender, timestamp)")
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
            updated_at REAL NOT NULL
        )
    """)
    active_count = int(
        cursor.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
    )
    fts_count = int(cursor.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0])
    if fts_count != active_count:
        rebuild_fts(conn)
    conn.commit()


def sync_fts_row(
    conn: sqlite3.Connection,
    mem_id: str,
    source: str,
    title: str,
    content: str,
    keywords: str = "",
) -> None:
    conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (mem_id,))
    conn.execute(
        "INSERT INTO memories_fts (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
        (mem_id, source, title, content, keywords or ""),
    )


def delete_fts_ids(conn: sqlite3.Connection, ids: List[str]) -> None:
    for mem_id in ids:
        conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (mem_id,))


def rebuild_fts(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM memories_fts")
    rows = conn.execute(
        "SELECT id, source, title, content, COALESCE(keywords, '') FROM memories WHERE valid_to IS NULL"
    ).fetchall()
    for row in rows:
        conn.execute(
            "INSERT INTO memories_fts (memory_id, source, title, content, keywords) VALUES (?, ?, ?, ?, ?)",
            (row[0], row[1] or "canonical", row[2] or "", row[3] or "", row[4] or ""),
        )
