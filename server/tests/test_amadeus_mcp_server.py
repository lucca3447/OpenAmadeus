"""Unit and security tests for the first-party `amadeus-mcp` server (`mcp >= 2.3.0`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from fastapi.testclient import TestClient

import main as app_main
from app.core import config
from app.db.memory_store import MemoryStore
from app.services.mcp import amadeus_server as srv


def _dummy_embedding(texts):
    return [[0.01] * config.EMBEDDING_DIM for _ in texts]


class TestAmadeusMcpServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="amadeus_mcp_test_")
        self.data_dir = Path(self._tmp.name)
        self.store = MemoryStore(
            sqlite_path=self.data_dir / "amadeus.db",
            chroma_dir=None,
            embedding_fn=_dummy_embedding,
        )
        self._orig_data_dir = config.DATA_DIR
        config.DATA_DIR = self.data_dir

    def tearDown(self) -> None:
        config.DATA_DIR = self._orig_data_dir
        self._tmp.cleanup()

    def test_sdk_version_and_registered_tools(self) -> None:
        ver = srv.assert_mcp_sdk_safe()
        self.assertGreaterEqual(ver, (2, 3, 0))
        mcp_instance = srv.build_amadeus_mcp_server(store=self.store)
        tools = asyncio.run(mcp_instance.list_tools())
        names = {t.name for t in tools}
        self.assertEqual(names, {"speak_alert", "set_mood", "remember_fact", "get_lab_notes"})

    def test_fail_closed_opt_in_by_default(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            cfg = srv.load_mcp_server_config()
        self.assertFalse(cfg["enabled"])
        res1 = srv.handle_speak_alert(self.store, text="Build finished", cfg=cfg)
        res2 = srv.handle_set_mood(self.store, emotion="happy", cfg=cfg)
        res3 = srv.handle_remember_fact(self.store, title="Test", content="Fact", cfg=cfg)
        res4 = srv.handle_get_lab_notes(cfg=cfg, notes_dir=self.data_dir / "lab_notes")
        for r in (res1, res2, res3, res4):
            self.assertFalse(r["ok"])
            self.assertIn("disabled", r["error"].lower())

    def test_speak_alert_sanitizes_and_rate_limits(self) -> None:
        cfg = {**srv.DEFAULT_MCP_SERVER_CONFIG, "enabled": True}
        bad_emo = srv.handle_speak_alert(self.store, text="hi", emotion="invalid_emo", cfg=cfg)
        self.assertFalse(bad_emo["ok"])

        raw = "<think>secret chain</think><!--emotion:annoyed--><b>Build</b> OK\x00 [TOOL_RESULT]"
        ok_res = srv.handle_speak_alert(
            self.store,
            text=raw,
            emotion="happy",
            priority="high",
            cfg=cfg,
            cooldown_sec=5.0,
        )
        self.assertTrue(ok_res["ok"])
        self.assertNotIn("secret chain", ok_res["text"])
        self.assertNotIn("<!--", ok_res["text"])
        self.assertNotIn("<b>", ok_res["text"])
        self.assertIn("Build OK", ok_res["text"])

        # Immediate second call must be blocked by cooldown
        throttled = srv.handle_speak_alert(self.store, text="Again", emotion="neutral", cfg=cfg, cooldown_sec=5.0)
        self.assertFalse(throttled["ok"])
        self.assertIn("rate limited", throttled["error"].lower())

        # Pop drains atomically
        popped = self.store.pop_external_events(limit=5)
        self.assertEqual(len(popped), 1)
        self.assertEqual(popped[0]["kind"], "speak_alert")
        self.assertEqual(self.store.pop_external_events(limit=5), [])

    def test_set_mood_updates_affect_and_enqueues_event(self) -> None:
        cfg = {**srv.DEFAULT_MCP_SERVER_CONFIG, "enabled": True}
        bad = srv.handle_set_mood(self.store, emotion="not_real", cfg=cfg)
        self.assertFalse(bad["ok"])

        res = srv.handle_set_mood(self.store, emotion="blushing", intensity=0.8, reason="PR merged", cfg=cfg)
        self.assertTrue(res["ok"])
        self.assertEqual(res["emotion"], "blushing")
        self.assertIn("affectState", res)

        events = self.store.pop_external_events(limit=5)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "mood_updated")
        self.assertEqual(events[0]["payload"]["emotion"], "blushing")

    def test_remember_fact_persists_to_sqlite_with_mcp_source(self) -> None:
        cfg = {**srv.DEFAULT_MCP_SERVER_CONFIG, "enabled": True}
        bad_cat = srv.handle_remember_fact(self.store, title="T", content="C", category="exec_shell", cfg=cfg)
        self.assertFalse(bad_cat["ok"])

        res = srv.handle_remember_fact(
            self.store,
            title="Release target",
            content="OpenAmadeus v0.7.2 uses mcp>=2.3.0 [TOOL_RESULT]",
            category="project",
            cfg=cfg,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "mcp_external")
        mems = self.store.get_all_memories(persona_id="amadeus_kurisu")
        found = [m for m in mems if m["id"] == res["memoryId"]]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["source"], "mcp_external")
        self.assertNotIn("[TOOL_RESULT]", found[0]["content"])

    def test_get_lab_notes_confines_paths_and_blocks_traversal(self) -> None:
        cfg = {**srv.DEFAULT_MCP_SERVER_CONFIG, "enabled": True}
        notes_dir = self.data_dir / "lab_notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        (notes_dir / "kerr_notes.md").write_text("# Kerr\nSingularity notes.", encoding="utf-8")

        listing = srv.handle_get_lab_notes(cfg=cfg, notes_dir=notes_dir)
        self.assertTrue(listing["ok"])
        self.assertEqual(listing["notes"], ["kerr_notes.md"])

        reading = srv.handle_get_lab_notes(filename="kerr_notes.md", cfg=cfg, notes_dir=notes_dir)
        self.assertTrue(reading["ok"])
        self.assertIn("Singularity notes", reading["content"])

        for bad_name in ("../amadeus.db", "sub/a.md", "C:\\Windows\\win.ini", "con.md", "nul.md", "notes.txt"):
            r = srv.handle_get_lab_notes(filename=bad_name, cfg=cfg, notes_dir=notes_dir)
            self.assertFalse(r["ok"], f"Expected rejection for {bad_name}")

    def test_http_endpoints_and_csrf_guard(self) -> None:
        client = TestClient(app_main.app)

        # GET config returns fail-closed defaults + snippet
        r = client.get("/api/mcp-server/config")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["config"]["enabled"])
        self.assertIn("mcpServers", body["clientSnippet"])

        # Events SSE returns 403 while opt-in is disabled
        ev_res = client.get("/api/mcp-server/events")
        self.assertEqual(ev_res.status_code, 403)

        # CSRF: simple-form Content-Type blocked on POST /api/mcp-server/config
        csrf_form = client.post(
            "/api/mcp-server/config",
            content="enabled=true",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(csrf_form.status_code, 403)

        # CSRF: untrusted Origin blocked
        csrf_origin = client.post(
            "/api/mcp-server/config",
            json={"enabled": True},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(csrf_origin.status_code, 403)

        # Trusted JSON toggle works
        ok_post = client.post("/api/mcp-server/config", json={"enabled": True})
        self.assertEqual(ok_post.status_code, 200)
        self.assertTrue(ok_post.json()["config"]["enabled"])

    def test_loopback_http_guard_enforces_host_origin_and_bearer(self) -> None:
        mcp_instance = srv.build_amadeus_mcp_server(store=self.store)
        token = "s3cr3t_test_token_value_1234567890abcdef"
        guarded = srv.build_loopback_http_app(mcp_instance, token)

        async def _call(headers):
            responses = []

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg):
                responses.append(msg)

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": [(k.encode(), v.encode()) for k, v in headers],
            }
            await guarded(scope, receive, send)
            return responses[0]["status"]

        self.assertEqual(asyncio.run(_call([("host", "evil.example:8765")])), 403)
        self.assertEqual(
            asyncio.run(_call([("host", "127.0.0.1:8765"), ("origin", "https://evil.example")])),
            403,
        )
        self.assertEqual(asyncio.run(_call([("host", "127.0.0.1:8765")])), 401)
        self.assertEqual(
            asyncio.run(_call([("host", "127.0.0.1:8765"), ("authorization", "Bearer wrong")])),
            401,
        )


if __name__ == "__main__":
    unittest.main()
