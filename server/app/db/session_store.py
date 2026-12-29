"""Session CRUD, episodic summaries, and sleep-time consolidation queries."""

import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional

from app.core.config import DEFAULT_PERSONA_ID
from app.services.persona_service import resolve_persona_id


def _sanitize_text(value: Optional[str], max_len: int) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_len]


class SessionStoreMixin:
    """Mixin for MemoryStore handling SQLite sessions, messages, and consolidation state."""

    def create_session(self, persona_id: Optional[str] = None) -> str:
        session_id = f"sess_{int(time.time())}_{os.urandom(3).hex()}"
        pid = resolve_persona_id(persona_id)
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sessions (id, started_at, persona_id) VALUES (?, ?, ?)",
                (session_id, time.time(), pid),
            )
            conn.commit()
        return session_id

    def get_session_context_summary(self, session_id: str) -> str:
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT context_summary FROM sessions WHERE id = ?", (session_id,))
            row = cursor.fetchone()
            return (row[0] or "") if row else ""

    def update_session_context_summary(self, session_id: str, context_summary: str) -> None:
        clean = _sanitize_text(context_summary, 600)
        if not clean:
            return
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE sessions SET context_summary = ? WHERE id = ?", (clean, session_id))
            conn.commit()

    def close_session(self, session_id: str) -> str:
        """Single-pass episodic summary upon call hangup / session close (zero per-turn LLM overhead)."""
        if not session_id:
            return ""
        msgs = self.get_session_messages(session_id)
        user_turns = [
            _sanitize_text(m["content"], 140)
            for m in msgs
            if m.get("sender") == "user" and not m.get("content", "").startswith("[")
        ]
        amadeus_turns = [m for m in msgs if m.get("sender") != "user" and m.get("content")]
        summary = ""
        if user_turns:
            topics = " / ".join(dict.fromkeys([user_turns[0], *user_turns[-2:]]))
            last_ai = _sanitize_text(amadeus_turns[-1]["content"], 180) if amadeus_turns else ""
            last_emo = amadeus_turns[-1].get("emotion", "neutral") if amadeus_turns else "neutral"
            summary = _sanitize_text(
                f"{topics} — Kurisu ({last_emo}): {last_ai}",
                600,
            )
        now = time.time()
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ?, context_summary = COALESCE(NULLIF(?, ''), context_summary) WHERE id = ?",
                (now, summary, session_id),
            )
            conn.commit()
        return summary

    def save_message(
        self,
        session_id: str,
        sender: str,
        content: str,
        emotion: Optional[str] = None,
        recalled: Optional[List[str]] = None,
        persona_id: Optional[str] = None,
        turn_id: Optional[str] = None,
    ) -> str:
        msg_id = f"msg_{int(time.time() * 1000)}_{os.urandom(2).hex()}"
        pid = resolve_persona_id(persona_id)
        clean_turn_id = (turn_id or "").strip()[:80] or None
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM sessions WHERE id = ?", (session_id,))
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO sessions (id, started_at, persona_id) VALUES (?, ?, ?)",
                    (session_id, time.time(), pid),
                )

            if sender == "user":
                normalized = " ".join((content or "").split())
                if len(normalized) <= 72:
                    clean_summary = normalized
                else:
                    head = normalized[:72].rstrip()
                    last_space = head.rfind(" ")
                    cut = head[:last_space].rstrip() if last_space >= 40 else head
                    clean_summary = f"{cut}…"
                cursor.execute(
                    "UPDATE sessions SET summary = ? WHERE id = ? AND (summary IS NULL OR summary = '')",
                    (clean_summary, session_id),
                )

            cursor.execute(
                "INSERT INTO messages (id, session_id, sender, content, emotion, recalled_memories, timestamp, turn_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (msg_id, session_id, sender, content, emotion or "neutral", json.dumps(recalled or []), time.time(), clean_turn_id),
            )
            conn.commit()
        return msg_id

    def upsert_assistant_turn_truncation(
        self,
        session_id: str,
        turn_id: str,
        played_text: str,
        emotion: Optional[str] = None,
        persona_id: Optional[str] = None,
    ) -> str:
        """
        Idempotent UPSERT for barge-in truncation keyed by (session_id, turn_id):
        - If an assistant row already exists for turn_id: UPDATE content (or DELETE when played_text is empty).
        - If no row exists yet (pre-persistence or empty-abort finally): INSERT played_text when non-empty.
        """
        clean_turn_id = (turn_id or "").strip()[:80]
        if not session_id or not clean_turn_id:
            return "ignored"
        clean_text = (played_text or "").strip()
        pid = resolve_persona_id(persona_id)

        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM messages WHERE session_id = ? AND turn_id = ? AND sender = 'amadeus' ORDER BY rowid DESC LIMIT 1",
                (session_id, clean_turn_id),
            )
            row = cursor.fetchone()
            if row:
                if not clean_text:
                    cursor.execute("DELETE FROM messages WHERE session_id = ? AND turn_id = ? AND sender = 'amadeus'", (session_id, clean_turn_id))
                    conn.commit()
                    return "deleted"
                cursor.execute("UPDATE messages SET content = ? WHERE id = ?", (clean_text, row[0]))
                conn.commit()
                return "updated"

            if not clean_text:
                return "noop_empty"

            cursor.execute("SELECT id FROM sessions WHERE id = ?", (session_id,))
            if not cursor.fetchone():
                cursor.execute(
                    "INSERT INTO sessions (id, started_at, persona_id) VALUES (?, ?, ?)",
                    (session_id, time.time(), pid),
                )
            msg_id = f"msg_{int(time.time() * 1000)}_{os.urandom(2).hex()}"
            cursor.execute(
                "INSERT INTO messages (id, session_id, sender, content, emotion, recalled_memories, timestamp, turn_id) VALUES (?, ?, 'amadeus', ?, ?, '[]', ?, ?)",
                (msg_id, session_id, clean_text, emotion or "neutral", time.time(), clean_turn_id),
            )
            conn.commit()
            return "inserted"

    def delete_session(self, session_id: str) -> bool:
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()
        return True

    def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp ASC, rowid ASC", (session_id,))
            rows = cursor.fetchall()
            return [
                {
                    "id": row["id"],
                    "sender": row["sender"],
                    "content": row["content"],
                    "emotion": row["emotion"],
                    "recalledMemories": json.loads(row["recalled_memories"] or "[]"),
                    "timestamp": int(row["timestamp"] * 1000),
                }
                for row in rows
            ]

    def get_recent_lore_ages(
        self,
        session_id: Optional[str],
        *,
        max_age_sec: float = 86400.0,
        lookback_turns: int = 45,
        now: Optional[float] = None,
    ) -> Dict[str, int]:
        """Returns {recalled_id: turns_ago} (1=previous assistant turn) within current session and <= max_age_sec."""
        if not session_id or lookback_turns <= 0:
            return {}
        cutoff = float(now if now is not None else time.time()) - max(0.0, float(max_age_sec))
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT recalled_memories
                FROM messages
                WHERE session_id = ? AND sender != 'user' AND timestamp >= ?
                ORDER BY timestamp DESC, rowid DESC
                LIMIT ?
                """,
                (session_id, cutoff, int(lookback_turns)),
            ).fetchall()
        ages: Dict[str, int] = {}
        for turn_ago, (raw_rec,) in enumerate(rows, start=1):
            if not raw_rec:
                continue
            try:
                ids = json.loads(raw_rec)
            except Exception:
                continue
            if not isinstance(ids, list):
                continue
            for mid in ids:
                if isinstance(mid, str) and mid and mid not in ages:
                    ages[mid] = turn_ago
        return ages

    def list_sessions(self, persona_id: Optional[str] = None) -> List[Dict[str, Any]]:
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            if eff_pid:
                cursor.execute("""
                    SELECT s.id, s.started_at, s.ended_at, s.summary, s.context_summary, s.persona_id, COUNT(m.id) as message_count
                    FROM sessions s
                    LEFT JOIN messages m ON s.id = m.session_id
                    WHERE s.persona_id = ?
                    GROUP BY s.id
                    ORDER BY s.started_at DESC
                """, (eff_pid,))
            else:
                cursor.execute("""
                    SELECT s.id, s.started_at, s.ended_at, s.summary, s.context_summary, s.persona_id, COUNT(m.id) as message_count
                    FROM sessions s
                    LEFT JOIN messages m ON s.id = m.session_id
                    GROUP BY s.id
                    ORDER BY s.started_at DESC
                """)
            rows = cursor.fetchall()
            return [
                {
                    "id": row["id"],
                    "personaId": resolve_persona_id(row["persona_id"]),
                    "startedAt": int(row["started_at"] * 1000) if row["started_at"] else 0,
                    "endedAt": int(row["ended_at"] * 1000) if row["ended_at"] else None,
                    "summary": row["summary"],
                    "contextSummary": row["context_summary"],
                    "messageCount": row["message_count"],
                }
                for row in rows
            ]

    def get_temporal_and_episodic_context(
        self,
        current_session_id: str,
        is_system_event: bool = False,
        persona_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Returns elapsed seconds since the operator's previous message and the summary
        of the most recent prior session for cross-session continuity (scoped by persona when provided).
        """
        now = time.time()
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            if eff_pid:
                cursor.execute(
                    """
                    SELECT m.timestamp, m.session_id
                    FROM messages m
                    JOIN sessions s ON s.id = m.session_id
                    WHERE m.sender = 'user' AND s.persona_id = ?
                    ORDER BY m.timestamp DESC LIMIT 2
                    """,
                    (eff_pid,),
                )
            else:
                cursor.execute(
                    "SELECT timestamp, session_id FROM messages WHERE sender = 'user' ORDER BY timestamp DESC LIMIT 2"
                )
            user_rows = cursor.fetchall()
            if is_system_event:
                prev_row = user_rows[0] if len(user_rows) >= 1 else None
            else:
                prev_row = user_rows[1] if len(user_rows) >= 2 else None
            gap_seconds = max(0.0, now - float(prev_row["timestamp"])) if prev_row and prev_row["timestamp"] else None

            if eff_pid:
                cursor.execute(
                    """
                    SELECT id, context_summary, summary FROM sessions
                    WHERE id != ? AND persona_id = ? AND (context_summary IS NOT NULL OR summary IS NOT NULL)
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (current_session_id or "", eff_pid),
                )
            else:
                cursor.execute(
                    """
                    SELECT id, context_summary, summary FROM sessions
                    WHERE id != ? AND (context_summary IS NOT NULL OR summary IS NOT NULL)
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (current_session_id or "",),
                )
            sess_row = cursor.fetchone()

        if sess_row and not sess_row["context_summary"]:
            auto_summary = self.close_session(sess_row["id"])
            last_topic = (auto_summary or sess_row["summary"] or "").strip()
        else:
            last_topic = (sess_row["context_summary"] or sess_row["summary"] or "").strip() if sess_row else ""

        return {"gapSeconds": gap_seconds, "lastSessionTopic": last_topic}

    def session_exists(self, session_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT 1 FROM sessions WHERE id = ? LIMIT 1", (session_id,)).fetchone()
        return row is not None

    def get_session_consolidation_state(self, session_id: str) -> Dict[str, Any]:
        """Reads session messages and consolidation markers inside the caller's connection scope."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            sess = conn.execute(
                "SELECT id, consolidated_at, last_consolidated_msg_id, context_summary, persona_id "
                "FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not sess:
                return {
                    "exists": False,
                    "sessionId": session_id,
                    "personaId": DEFAULT_PERSONA_ID,
                    "consolidatedAt": None,
                    "lastConsolidatedMsgId": None,
                    "contextSummary": "",
                    "messages": [],
                    "latestMsgId": None,
                    "latestMsgTs": None,
                }
            rows = conn.execute(
                "SELECT id, sender, content, emotion, timestamp "
                "FROM messages WHERE session_id = ? ORDER BY timestamp ASC, rowid ASC",
                (session_id,),
            ).fetchall()

        messages = [
            {
                "id": r["id"],
                "sender": r["sender"],
                "content": r["content"],
                "emotion": r["emotion"],
                "timestamp": float(r["timestamp"] or 0.0),
            }
            for r in rows
        ]
        latest = messages[-1] if messages else None
        return {
            "exists": True,
            "sessionId": session_id,
            "personaId": resolve_persona_id(sess["persona_id"]),
            "consolidatedAt": sess["consolidated_at"],
            "lastConsolidatedMsgId": sess["last_consolidated_msg_id"],
            "contextSummary": sess["context_summary"] or "",
            "messages": messages,
            "latestMsgId": latest["id"] if latest else None,
            "latestMsgTs": latest["timestamp"] if latest else None,
        }

    def mark_session_consolidated(
        self,
        session_id: str,
        last_msg_id: str,
        summary: Optional[str] = None,
    ) -> None:
        now = time.time()
        clean_summary = _sanitize_text(summary, 600) if summary else ""
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET consolidated_at = ?,
                    last_consolidated_msg_id = ?,
                    context_summary = COALESCE(NULLIF(?, ''), context_summary)
                WHERE id = ?
                """,
                (now, last_msg_id, clean_summary, session_id),
            )
            conn.commit()

    def list_idle_unconsolidated_sessions(self, idle_seconds: float, limit: int = 8) -> List[str]:
        """Returns session IDs with >= 2 dialogue messages whose last activity exceeds idle_seconds."""
        cutoff = time.time() - max(0.0, float(idle_seconds))
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT s.id
                FROM sessions s
                JOIN messages m ON m.session_id = s.id
                WHERE m.sender IN ('user', 'amadeus')
                GROUP BY s.id
                HAVING COUNT(m.id) >= 2
                   AND MAX(m.timestamp) <= ?
                   AND (
                       s.last_consolidated_msg_id IS NULL
                       OR s.last_consolidated_msg_id != (
                           SELECT m2.id FROM messages m2
                           WHERE m2.session_id = s.id
                           ORDER BY m2.timestamp DESC, m2.rowid DESC
                           LIMIT 1
                       )
                   )
                ORDER BY MAX(m.timestamp) DESC
                LIMIT ?
                """,
                (cutoff, int(limit)),
            ).fetchall()
        return [r[0] for r in rows if r[0]]
