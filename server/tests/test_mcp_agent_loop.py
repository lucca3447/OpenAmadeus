import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx
from fastapi.testclient import TestClient

from main import app
from app.db.memory_store import memory_store
from app.services.llm import orchestrator as orch_module
from app.services.mcp.mcp_client import MCPRegistry
from app.services.metrics import metrics_registry

REAL_ASYNC_CLIENT = httpx.AsyncClient
KEY_GROQ = "gsk_mcp_test_0001"
KEY_GEMINI = "AIza_mcp_test_0001"


def _openai_sse_chunks(chunks):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return ("".join(lines) + "data: [DONE]\n\n").encode("utf-8")


def _gemini_sse_chunks(chunks):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
    return "".join(lines).encode("utf-8")


def _read_sse_events(client, payload):
    events = []
    with client.stream("POST", "/api/chat/stream", json=payload) as res:
        assert res.status_code == 200
        for block in res.iter_text():
            for part in block.split("\n\n"):
                for line in part.splitlines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:]))
    return events


class TestAgentLoopAndHITLApprovals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="amadeus_mcp_e2e_", ignore_cleanup_errors=True)
        cls.tmp_path = Path(cls._tmp.name)
        cls.notes_dir = cls.tmp_path / "lab_notes"
        cls.notes_dir.mkdir(parents=True, exist_ok=True)
        (cls.notes_dir / "experiment_01.md").write_text("IBN 5100 baseline log.", encoding="utf-8")

        cls.cfg_path = cls.tmp_path / "mcp_servers.json"
        cls.cfg_path.write_text(
            json.dumps({
                "servers": {
                    "lab_notes": {
                        "transport": "stdio",
                        "command": sys.executable,
                        "args": ["scripts/mcp_lab_notes_server.py"],
                        "env": {"AMADEUS_DATA_DIR": str(cls.tmp_path)},
                        "enabled": True,
                        "read_only_tools": ["list_lab_notes", "read_lab_note"],
                        "blocked_tools": [],
                    }
                }
            }),
            encoding="utf-8",
        )
        cls._initial_sessions = {r["id"] for r in memory_store.list_sessions()}
        cls._initial_approvals = {r["id"] for r in memory_store.list_tool_approvals(limit=200)}

    @classmethod
    def tearDownClass(cls):
        created_sessions = {r["id"] for r in memory_store.list_sessions()} - cls._initial_sessions
        created_approvals = {r["id"] for r in memory_store.list_tool_approvals(limit=200)} - cls._initial_approvals
        with memory_store._conn() as conn:
            for sid in created_sessions:
                conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
            for aid in created_approvals:
                conn.execute("DELETE FROM tool_approvals WHERE id = ?", (aid,))
            conn.commit()
        cls._tmp.cleanup()

    def setUp(self):
        metrics_registry.reset()

    def _mock_orch_httpx(self, handler):
        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        return patch.object(orch_module.httpx, "AsyncClient", factory)

    def test_01_groq_streaming_read_only_loop_and_hitl_atomic_approval(self):
        stream_turn_calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})

            body = json.loads(request.content)
            stream_turn_calls.append(body)
            last_msg = body["messages"][-1]

            # Case A: prompt asks to list notes -> step 0 emits read_only tool_call, step 1 reads result and speaks
            if "liste as notas" in str(last_msg.get("content", "")).lower():
                return httpx.Response(
                    200,
                    content=_openai_sse_chunks([
                        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_list", "function": {"name": "lab_notes__list_lab_notes", "arguments": "{}"}}]}}]}
                    ]),
                )
            if last_msg.get("role") == "tool" and "experiment_01.md" in str(last_msg.get("content", "")):
                return httpx.Response(
                    200,
                    content=_openai_sse_chunks([
                        {"choices": [{"delta": {"content": "<!--emotion:analytical--> Encontrei experiment_01.md no laboratório."}}]}
                    ]),
                )

            # Case B: prompt asks to write note -> mutating tool pauses for HITL
            return httpx.Response(
                200,
                content=_openai_sse_chunks([
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_write", "function": {"name": "lab_notes__write_lab_note", "arguments": json.dumps({"filename": "blip_prep.md", "content": "MCP + HITL"})}}]}}]}
                ]),
            )

        with patch.dict(os.environ, {"AMADEUS_MCP_CONFIG": str(self.cfg_path), "AMADEUS_BG_PROVIDER": "off"}, clear=False):
            with self._mock_orch_httpx(handler), TestClient(app) as client:
                # 1. GET /api/tools discovers lab_notes server
                tools_res = client.get("/api/tools")
                self.assertEqual(tools_res.status_code, 200)
                tool_names = {t["full_name"] for t in tools_res.json()["tools"]}
                self.assertIn("lab_notes__list_lab_notes", tool_names)
                self.assertIn("lab_notes__write_lab_note", tool_names)

                sid = memory_store.create_session()

                # 2. Streaming read-only tool loop auto-executes and summarizes
                ev_read = _read_sse_events(client, {
                    "message": "Kurisu, liste as notas do lab.",
                    "sessionId": sid,
                    "apiKey": KEY_GROQ,
                })
                done_read = next(e for e in ev_read if e.get("event") == "done")["response"]
                self.assertIn("experiment_01.md", done_read["response"])
                self.assertEqual(done_read["toolEvents"][0]["status"], "executed")
                self.assertEqual(done_read["pendingApprovals"], [])
                self.assertTrue(any(e.get("event") == "tool_status" for e in ev_read))

                # 3. Streaming mutating tool pauses without writing file until operator approves
                target_file = self.notes_dir / "blip_prep.md"
                self.assertFalse(target_file.exists())

                ev_write = _read_sse_events(client, {
                    "message": "Salve a nota blip_prep.md agora.",
                    "sessionId": sid,
                    "apiKey": KEY_GROQ,
                })
                self.assertFalse(target_file.exists())
                self.assertTrue(any(e.get("event") == "tool_approval_required" for e in ev_write))
                done_write = next(e for e in ev_write if e.get("event") == "done")["response"]
                self.assertEqual(len(done_write["pendingApprovals"]), 1)
                self.assertIn("blip_prep.md", done_write["response"])
                self.assertNotIn("lab_notes__write_lab_note", done_write["response"])
                self.assertNotIn("appr_", done_write["response"])
                self.assertNotIn("/api/tools/", done_write["response"])
                approval_id = done_write["pendingApprovals"][0]["id"]

                # 4. List pending approvals (filtered by session_id) + direct GET lookup
                other_sid = memory_store.create_session()
                self.assertEqual(
                    client.get("/api/tools/approvals", params={"status": "pending", "session_id": other_sid}).json()["approvals"],
                    [],
                )
                list_res = client.get("/api/tools/approvals", params={"status": "pending", "session_id": sid})
                self.assertEqual(list_res.status_code, 200)
                self.assertTrue(any(a["id"] == approval_id for a in list_res.json()["approvals"]))

                get_before = client.get(f"/api/tools/approvals/{approval_id}")
                self.assertEqual(get_before.status_code, 200)
                self.assertEqual(get_before.json()["status"], "pending")
                self.assertEqual(client.get("/api/tools/approvals/appr_missing").status_code, 404)

                # 5. Approve once -> writes file & returns natural confirmation; second approve -> 409 Conflict
                appr_res = client.post(f"/api/tools/approvals/{approval_id}/approve", params={"lang": "pt"})
                self.assertEqual(appr_res.status_code, 200)
                appr_body = appr_res.json()
                self.assertTrue(appr_body["ok"])
                self.assertEqual(appr_body["approval"]["status"], "executed")
                self.assertIn("blip_prep.md", appr_body.get("confirmation_message") or "")
                self.assertTrue(bool(appr_body.get("confirmation_ja")))
                self.assertEqual(appr_body.get("confirmation_emotion"), "smile")
                self.assertTrue(target_file.exists())
                self.assertEqual(target_file.read_text(encoding="utf-8"), "MCP + HITL")

                get_after = client.get(f"/api/tools/approvals/{approval_id}")
                self.assertEqual(get_after.status_code, 200)
                self.assertEqual(get_after.json()["status"], "executed")

                sess_msgs = client.get(f"/api/sessions/{sid}/messages").json()
                self.assertTrue(any(m["sender"] == "amadeus" and "blip_prep.md" in m["content"] for m in sess_msgs))

                dup_res = client.post(f"/api/tools/approvals/{approval_id}/approve")
                self.assertEqual(dup_res.status_code, 409)

                # CSRF origin / Sec-Fetch-Site / simple-form guards reject cross-origin mutations
                csrf_origin = client.post(
                    f"/api/tools/approvals/{approval_id}/approve",
                    headers={"Origin": "https://evil.example"},
                )
                self.assertEqual(csrf_origin.status_code, 403)
                csrf_fetch = client.post(
                    f"/api/tools/approvals/{approval_id}/approve",
                    headers={"Sec-Fetch-Site": "cross-site"},
                )
                self.assertEqual(csrf_fetch.status_code, 403)
                csrf_form = client.post(
                    f"/api/tools/approvals/{approval_id}/approve",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(csrf_form.status_code, 403)

                # 6. Rejection returns natural cancellation, auto-expires overdue rows in list, missing returns 404
                rej_appr = memory_store.create_tool_approval(
                    session_id=sid,
                    server_id="lab_notes",
                    tool_name="lab_notes__write_lab_note",
                    mcp_name="write_lab_note",
                    arguments={"filename": "never_created.md", "content": "nope"},
                )
                rej_res = client.post(f"/api/tools/approvals/{rej_appr['id']}/reject", params={"lang": "pt"})
                self.assertEqual(rej_res.status_code, 200)
                self.assertEqual(rej_res.json()["approval"]["status"], "rejected")
                self.assertIn("cancelei", (rej_res.json().get("confirmation_message") or "").lower())
                self.assertEqual(rej_res.json().get("confirmation_emotion"), "neutral")
                self.assertFalse((self.notes_dir / "never_created.md").exists())

                exp_appr = memory_store.create_tool_approval(
                    session_id=sid,
                    server_id="lab_notes",
                    tool_name="lab_notes__write_lab_note",
                    mcp_name="write_lab_note",
                    arguments={"filename": "expired.md", "content": "nope"},
                    ttl_sec=1.0,
                )
                with memory_store._conn() as conn:
                    conn.execute("UPDATE tool_approvals SET expires_at = ? WHERE id = ?", (time.time() - 10.0, exp_appr["id"]))
                    conn.commit()
                # list_tool_approvals auto-expires overdue pending rows before returning
                live_pending = client.get("/api/tools/approvals", params={"status": "pending", "session_id": sid}).json()["approvals"]
                self.assertFalse(any(a["id"] == exp_appr["id"] for a in live_pending))
                exp_get = client.get(f"/api/tools/approvals/{exp_appr['id']}")
                self.assertEqual(exp_get.status_code, 200)
                self.assertEqual(exp_get.json()["status"], "expired")
                exp_res = client.post(f"/api/tools/approvals/{exp_appr['id']}/approve")
                self.assertEqual(exp_res.status_code, 409)  # already auto-expired above
                self.assertEqual(client.post("/api/tools/approvals/appr_missing/approve").status_code, 404)

                # 7. Metrics expose tools counters & latency
                snap = client.get("/api/metrics").json()
                self.assertGreaterEqual(snap["tools"]["calls_auto_executed"], 1)
                self.assertGreaterEqual(snap["tools"]["calls_approval_required"], 1)
                self.assertEqual(snap["tools"]["approvals_approved"], 1)
                self.assertEqual(snap["tools"]["approvals_rejected"], 1)
                self.assertIsNotNone(snap["tools"]["tool_latency_ms"]["p50"])

    def test_02_max_steps_bound_and_gemini_function_call_non_streaming(self):
        groq_steps = 0
        gemini_steps = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal groq_steps, gemini_steps
            if "googleapis.com" in request.url.host:
                if request.method == "GET":
                    return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]})
                gemini_steps += 1
                body = json.loads(request.content)
                if gemini_steps == 1:
                    self.assertIn("tools", body)
                    return httpx.Response(200, json={
                        "candidates": [{"content": {"parts": [{"functionCall": {"name": "lab_notes__list_lab_notes", "args": {}}}]}}]
                    })
                # Step 2 receives functionResponse and returns final answer
                last_parts = body["contents"][-1]["parts"]
                self.assertIn("functionResponse", last_parts[0])
                return httpx.Response(200, json={
                    "candidates": [{"content": {"parts": [{"text": "<!--emotion:happy--> Notas verificadas via Gemini."}]}}]
                })

            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}]})
            body = json.loads(request.content)
            groq_steps += 1
            if "tools" in body:
                return httpx.Response(200, json={
                    "choices": [{"message": {"content": None, "tool_calls": [{"id": f"tc_{groq_steps}", "type": "function", "function": {"name": "lab_notes__list_lab_notes", "arguments": "{}"}}]}}]
                })
            # 4th step omits tools to force final answer
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "<!--emotion:neutral--> Limite de passos respeitado."}}]
            })

        with patch.dict(os.environ, {"AMADEUS_MCP_CONFIG": str(self.cfg_path), "AMADEUS_BG_PROVIDER": "off"}, clear=False):
            with self._mock_orch_httpx(handler), TestClient(app) as client:
                sid = memory_store.create_session()
                res_groq = client.post("/api/chat", json={"message": "Loop test", "sessionId": sid, "apiKey": KEY_GROQ})
                self.assertEqual(res_groq.status_code, 200)
                self.assertEqual(groq_steps, 4)  # 3 tool steps + 1 final forced text step
                self.assertEqual(len(res_groq.json()["toolEvents"]), 3)
                self.assertEqual(client.get("/api/metrics").json()["tools"]["loop_max_steps_hit"], 1)

                res_gem = client.post("/api/chat", json={"message": "Gemini tool test", "sessionId": sid, "apiKey": KEY_GEMINI})
                self.assertEqual(res_gem.status_code, 200)
                self.assertIn("Notas verificadas via Gemini.", res_gem.json()["response"])
                self.assertEqual(gemini_steps, 2)

    def test_03_stdio_works_under_selector_event_loop(self):
        async def _run():
            reg = MCPRegistry()
            await reg.startup(self.cfg_path)
            transport = None
            try:
                self.assertTrue(reg.has_tools())
                res = await reg.call_tool("lab_notes__list_lab_notes", {})
                self.assertTrue(res["ok"])
                self.assertIn("experiment_01.md", res["output"])
                transport = reg._connections["lab_notes"].transport
            finally:
                await reg.shutdown()
            self.assertIsNotNone(transport)
            self.assertIsNotNone(transport.returncode)

        loop = asyncio.SelectorEventLoop()
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(_run())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def test_04_gemini3_omits_penalties_and_preserves_thought_signature(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        clear_gemini_model_cache()
        orch_module._model_cache.clear()
        seen_requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and "googleapis.com" in request.url.host:
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/gemini-3-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                        ]
                    },
                )

            url_str = str(request.url)
            body = json.loads(request.content)
            seen_requests.append((url_str, body))
            is_stream = ":streamGenerateContent" in url_str

            # Step 0 on gemini-2.5-flash: verify penalties ARE present, return 429 to force fallback to gemini-3
            if "gemini-2.5-flash:" in url_str:
                return httpx.Response(429, json={"error": {"code": 429, "message": "quota"}})

            # Gemini 3 calls: first call emits functionCall + thoughtSignature; second verifies thoughtSignature echoed back
            if len(body.get("contents") or []) == 1:
                fc_payload = {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "thoughtSignature": "sig_test_123",
                                        "functionCall": {"name": "lab_notes__list_lab_notes", "args": {}},
                                    }
                                ],
                            }
                        }
                    ]
                }
                if is_stream:
                    return httpx.Response(200, content=_gemini_sse_chunks([fc_payload]))
                return httpx.Response(200, json=fc_payload)

            final_payload = {
                "candidates": [
                    {"content": {"parts": [{"text": "<!--emotion:analytical--> Gemini 3 preservou thoughtSignature."}]}}
                ]
            }
            if is_stream:
                return httpx.Response(200, content=_gemini_sse_chunks([final_payload]))
            return httpx.Response(200, json=final_payload)

        with patch.dict(os.environ, {"AMADEUS_MCP_CONFIG": str(self.cfg_path), "AMADEUS_BG_PROVIDER": "off"}, clear=False):
            with self._mock_orch_httpx(handler), TestClient(app) as client:
                sid = memory_store.create_session()

                # 1. Non-streaming /api/chat
                res = client.post("/api/chat", json={"message": "Liste as notas.", "sessionId": sid, "apiKey": KEY_GEMINI})
                self.assertEqual(res.status_code, 200)
                self.assertIn("thoughtSignature", res.json()["response"])

                # 2. Streaming /api/chat/stream
                sid_stream = memory_store.create_session()
                orch_module._model_cache.clear()
                ev = _read_sse_events(client, {"message": "Liste via stream.", "sessionId": sid_stream, "apiKey": KEY_GEMINI})
                done = next(e for e in ev if e.get("event") == "done")["response"]
                self.assertIn("thoughtSignature", done["response"])

        g25_reqs = [b for u, b in seen_requests if "gemini-2.5-flash:" in u]
        g3_reqs = [b for u, b in seen_requests if "gemini-3-flash-preview:" in u]
        self.assertGreaterEqual(len(g25_reqs), 2)
        self.assertGreaterEqual(len(g3_reqs), 4)

        for body in g25_reqs:
            self.assertNotIn("presencePenalty", body["generationConfig"])
            self.assertNotIn("frequencyPenalty", body["generationConfig"])

        for body in g3_reqs:
            self.assertNotIn("presencePenalty", body["generationConfig"])
            self.assertNotIn("frequencyPenalty", body["generationConfig"])

        # Step 2 bodies (contents has >= 3 turns: initial user + model functionCall + user functionResponse)
        step2_g3 = [b for b in g3_reqs if len(b["contents"]) >= 3]
        self.assertEqual(len(step2_g3), 2)
        for body in step2_g3:
            model_turn = body["contents"][-2]
            func_resp_turn = body["contents"][-1]
            self.assertEqual(model_turn["role"], "model")
            self.assertEqual(model_turn["parts"][0].get("thoughtSignature"), "sig_test_123")
            self.assertIn("functionResponse", func_resp_turn["parts"][0])


if __name__ == "__main__":
    unittest.main()
