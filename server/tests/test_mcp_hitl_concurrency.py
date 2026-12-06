import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx


class TestHitlConcurrencyAndRejects(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="amadeus_hitl_race_", ignore_cleanup_errors=True)
        self.tmp_path = Path(self._tmp_dir.name)
        self.notes_dir = self.tmp_path / "lab_notes"
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.tmp_path / "mcp_servers.json"
        self.cfg_path.write_text(
            json.dumps({
                "mcpServers": {
                    "lab_notes": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": [str(Path(__file__).resolve().parent.parent / "scripts" / "mcp_lab_notes_server.py")],
                        "env": {"AMADEUS_DATA_DIR": str(self.tmp_path)},
                        "enabled": True,
                    }
                }
            }),
            encoding="utf-8",
        )
        import app.api.v1.endpoints.tools as tools_ep_module
        from app.db.memory_store import MemoryStore, memory_store as global_memory_store

        self._tools_ep_module = tools_ep_module
        self._orig_store = tools_ep_module.memory_store
        self.isolated_store = MemoryStore(
            sqlite_path=self.tmp_path / "amadeus.db",
            chroma_dir=self.tmp_path / "chroma",
            embedding_fn=global_memory_store.embedding_fn,
        )
        tools_ep_module.memory_store = self.isolated_store
        self.orig_mcp_store = __import__("app.services.mcp.mcp_client", fromlist=["mcp_registry"]).mcp_registry

    async def asyncTearDown(self):
        self._tools_ep_module.memory_store = self._orig_store
        self._tmp_dir.cleanup()

    async def test_01_hitl_reject_409_410_and_concurrent_double_approve_race(self):
        from fastapi import FastAPI
        from app.api.v1.endpoints.tools import router as tools_router

        mini_app = FastAPI()
        mini_app.include_router(tools_router, prefix="/api")

        sid = self.isolated_store.create_session()

        # 1. Reject transitions to 'rejected', duplicate reject returns 409, overdue reject (not yet swept) returns 410
        rej = self.isolated_store.create_tool_approval(
            session_id=sid,
            server_id="lab_notes",
            tool_name="lab_notes__write_lab_note",
            mcp_name="write_lab_note",
            arguments={"filename": "r1.md", "content": "x"},
        )
        exp = self.isolated_store.create_tool_approval(
            session_id=sid,
            server_id="lab_notes",
            tool_name="lab_notes__write_lab_note",
            mcp_name="write_lab_note",
            arguments={"filename": "r2.md", "content": "x"},
            ttl_sec=1.0,
        )
        with self.isolated_store._conn() as conn:
            conn.execute("UPDATE tool_approvals SET expires_at = ? WHERE id = ?", (time.time() - 5.0, exp["id"]))
            conn.commit()

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mini_app), base_url="http://testserver") as client:
            r1 = await client.post(f"/api/tools/approvals/{rej['id']}/reject")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["approval"]["status"], "rejected")

            r2 = await client.post(f"/api/tools/approvals/{rej['id']}/reject")
            self.assertEqual(r2.status_code, 409)

            r_exp = await client.post(f"/api/tools/approvals/{exp['id']}/reject")
            self.assertEqual(r_exp.status_code, 410)

            # 2. Concurrent double-approve race: only 1 wins (200), loser gets 409, call_tool executes once
            appr = self.isolated_store.create_tool_approval(
                session_id=sid,
                server_id="lab_notes",
                tool_name="lab_notes__write_lab_note",
                mcp_name="write_lab_note",
                arguments={"filename": "race.md", "content": "atomic"},
            )
            exec_calls = 0

            async def _slow_call_tool(tool_name, arguments, timeout_sec=None):
                nonlocal exec_calls
                exec_calls += 1
                await asyncio.sleep(0.05)
                return {
                    "ok": True,
                    "status": "executed",
                    "output": "ok",
                    "raw_preview": "ok",
                    "latency_ms": 50.0,
                    "error": None,
                }

            with patch.object(self.orig_mcp_store, "get_tool", return_value=None), patch.object(
                self.orig_mcp_store, "call_tool", side_effect=_slow_call_tool
            ):
                res_a, res_b = await asyncio.gather(
                    client.post(f"/api/tools/approvals/{appr['id']}/approve"),
                    client.post(f"/api/tools/approvals/{appr['id']}/approve"),
                )
            codes = sorted([res_a.status_code, res_b.status_code])
            self.assertEqual(codes, [200, 409])
            self.assertEqual(exec_calls, 1)

    async def test_02_hitl_crash_finalizes_failed_and_startup_sweep_recovers_executing(self):
        from fastapi import FastAPI
        from app.api.v1.endpoints.tools import router as tools_router
        from app.services.mcp.mcp_client import ToolSpec

        mini_app = FastAPI()
        mini_app.include_router(tools_router, prefix="/api")

        sid = self.isolated_store.create_session()
        appr = self.isolated_store.create_tool_approval(
            session_id=sid,
            server_id="lab_notes",
            tool_name="lab_notes__write_lab_note",
            mcp_name="write_lab_note",
            arguments={"filename": "crash.md", "content": "boom"},
        )
        spec = ToolSpec(
            full_name="lab_notes__write_lab_note",
            server_id="lab_notes",
            mcp_name="write_lab_note",
            description="Write lab note",
            input_schema={
                "type": "object",
                "properties": {"filename": {"type": "string"}, "content": {"type": "string"}},
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
            risk_level="mutating",
        )

        # 1. Invalid arguments when spec is registered fail validation before call_tool
        bad_appr = self.isolated_store.create_tool_approval(
            session_id=sid,
            server_id="lab_notes",
            tool_name="lab_notes__write_lab_note",
            mcp_name="write_lab_note",
            arguments={"unexpected": 123},
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mini_app), base_url="http://testserver") as client:
            with patch.object(self.orig_mcp_store, "get_tool", return_value=spec), patch.object(
                self.orig_mcp_store, "call_tool", side_effect=AssertionError("should not execute")
            ):
                bad_res = await client.post(f"/api/tools/approvals/{bad_appr['id']}/approve")
            self.assertEqual(bad_res.status_code, 200)
            self.assertFalse(bad_res.json()["ok"])
            self.assertEqual(bad_res.json()["approval"]["status"], "failed")

            # 2. Unhandled crash during call_tool finalizes approval as 'failed' instead of leaving 'executing'
            with self.assertRaises(RuntimeError):
                with patch.object(self.orig_mcp_store, "get_tool", return_value=spec), patch.object(
                    self.orig_mcp_store, "call_tool", side_effect=RuntimeError("worker crashed")
                ):
                    await client.post(f"/api/tools/approvals/{appr['id']}/approve")

        rec = self.isolated_store.get_tool_approval(appr["id"])
        self.assertIsNotNone(rec)
        self.assertEqual(rec["status"], "failed")
        self.assertIn("worker crashed", rec["error"] or "")

        # 3. Startup sweep recovers any row left in 'executing'
        stale = self.isolated_store.create_tool_approval(
            session_id=sid,
            server_id="lab_notes",
            tool_name="lab_notes__write_lab_note",
            mcp_name="write_lab_note",
            arguments={"filename": "stale.md", "content": "x"},
        )
        status_claim, _ = self.isolated_store.claim_tool_approval(stale["id"])
        self.assertEqual(status_claim, "claimed")
        swept = self.isolated_store.sweep_stale_executing_tool_approvals()
        self.assertEqual(swept, 1)
        stale_after = self.isolated_store.get_tool_approval(stale["id"])
        self.assertEqual(stale_after["status"], "failed")


if __name__ == "__main__":
    unittest.main()
