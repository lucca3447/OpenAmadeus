"""Atomic HITL tool approvals & audit log mixin for MemoryStore."""

import json
import re
import secrets
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import MCP_APPROVAL_TTL_SEC


def _sanitize_approval_field(value: Optional[str], max_len: int) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_len]


class ToolApprovalMixin:
    """Provides atomic single-use HITL tool approval persistence on top of MemoryStore._conn."""

    @staticmethod
    def _approval_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            args = json.loads(row["arguments_json"] or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "server_id": row["server_id"],
            "tool_name": row["tool_name"],
            "mcp_name": row["mcp_name"],
            "arguments": args,
            "risk_level": row["risk_level"],
            "status": row["status"],
            "created_at": float(row["created_at"]),
            "expires_at": float(row["expires_at"]),
            "decided_at": float(row["decided_at"]) if row["decided_at"] is not None else None,
            "result_preview": row["result_preview"],
            "error": row["error"],
        }

    def create_tool_approval(
        self,
        session_id: Optional[str],
        server_id: str,
        tool_name: str,
        mcp_name: str,
        arguments: Dict[str, Any],
        risk_level: str = "mutating",
        ttl_sec: float = MCP_APPROVAL_TTL_SEC,
    ) -> Dict[str, Any]:
        now = time.time()
        expires_at = now + max(1.0, float(ttl_sec))
        approval_id = f"appr_{secrets.token_urlsafe(16)}"
        args_json = json.dumps(arguments or {}, ensure_ascii=False)
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            conn.execute(
                """
                INSERT INTO tool_approvals (
                    id, session_id, server_id, tool_name, mcp_name,
                    arguments_json, risk_level, status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (approval_id, session_id, server_id, tool_name, mcp_name, args_json, risk_level, now, expires_at),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
        return self._approval_row_to_dict(row)

    def get_tool_approval(self, approval_id: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
            if row and row["status"] == "pending" and float(row["expires_at"]) <= now:
                conn.execute(
                    "UPDATE tool_approvals SET status = 'expired', decided_at = ? WHERE id = ? AND status = 'pending'",
                    (now, approval_id),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
        return self._approval_row_to_dict(row) if row else None

    def _transition_tool_approval(
        self,
        approval_id: str,
        *,
        next_status: str,
        ok_outcome: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        now = time.time()
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                """
                UPDATE tool_approvals
                SET status = ?, decided_at = ?
                WHERE id = ? AND status = 'pending' AND expires_at > ?
                """,
                (next_status, now, approval_id, now),
            )
            if cur.rowcount == 1:
                conn.commit()
                row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
                return ok_outcome, self._approval_row_to_dict(row)

            row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
            if not row:
                return "not_found", None
            if row["status"] == "pending" and float(row["expires_at"]) <= now:
                conn.execute(
                    "UPDATE tool_approvals SET status = 'expired', decided_at = ? WHERE id = ? AND status = 'pending'",
                    (now, approval_id),
                )
                conn.commit()
                row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
                return "expired", self._approval_row_to_dict(row)
            return "conflict", self._approval_row_to_dict(row)

    def claim_tool_approval(self, approval_id: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Atomically transitions pending -> executing (single-use) and enforces TTL."""
        return self._transition_tool_approval(approval_id, next_status="executing", ok_outcome="claimed")

    def reject_tool_approval(self, approval_id: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Atomically transitions pending -> rejected without executing."""
        return self._transition_tool_approval(approval_id, next_status="rejected", ok_outcome="rejected")

    def finalize_tool_approval(
        self,
        approval_id: str,
        status: str,
        result_preview: Optional[str] = None,
        error: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        clean_preview = _sanitize_approval_field(result_preview, 400) if result_preview else None
        clean_error = _sanitize_approval_field(error, 280) if error else None
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            conn.execute(
                """
                UPDATE tool_approvals
                SET status = ?, decided_at = ?, result_preview = ?, error = ?
                WHERE id = ? AND status = 'executing'
                """,
                (status, now, clean_preview, clean_error, approval_id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tool_approvals WHERE id = ?", (approval_id,)).fetchone()
        return self._approval_row_to_dict(row) if row else None

    def sweep_stale_executing_tool_approvals(self, max_age_sec: float = 0.0) -> int:
        now = time.time()
        cutoff = now - max(0.0, float(max_age_sec))
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE tool_approvals
                SET status = 'failed', decided_at = ?, error = COALESCE(error, 'Interrupted by server restart')
                WHERE status = 'executing' AND (decided_at IS NULL OR decided_at <= ?)
                """,
                (now, cutoff),
            )
            if cur.rowcount:
                conn.commit()
            return int(cur.rowcount or 0)

    def list_tool_approvals(
        self,
        status: Optional[str] = None,
        limit: int = 30,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        now = time.time()
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        params.append(int(limit))
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "UPDATE tool_approvals SET status = 'expired', decided_at = ? "
                "WHERE status = 'pending' AND expires_at <= ?",
                (now, now),
            )
            if cur.rowcount:
                conn.commit()
            rows = conn.execute(
                f"SELECT * FROM tool_approvals {where_sql}ORDER BY created_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [self._approval_row_to_dict(r) for r in rows]

    def count_pending_tool_approvals(self) -> int:
        now = time.time()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM tool_approvals WHERE status = 'pending' AND expires_at > ?",
                (now,),
            ).fetchone()
        return int(row[0]) if row else 0
