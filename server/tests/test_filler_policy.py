"""Unit tests for fail-closed vocal micro-filler policy (v0.9.0 Slice 2)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from main import app  # noqa: E402
from app.schemas.tools import ToolSpec  # noqa: E402
from app.services import filler_service  # noqa: E402
from app.services.mcp.mcp_client import MCPRegistry  # noqa: E402
from app.services.mcp.tool_runner import build_running_tool_status_events  # noqa: E402
from app.services.vision.inspect_tool import build_inspect_visual_tool_spec  # noqa: E402


class TestFillerPolicy(unittest.TestCase):
    def test_reason_allowlist_is_fail_closed(self):
        for ok in ("mcp_tool", "document_extract", "inspect_visual_high", " MCP_TOOL "):
            self.assertTrue(filler_service.is_filler_reason_allowed(ok), f"Expected allowed: {ok}")
        for bad in ("", None, "chat", "normal_turn", "inspect_visual_medium", "llm_thinking"):
            self.assertFalse(filler_service.is_filler_reason_allowed(bad), f"Expected blocked: {bad}")

    def test_filler_endpoint_blocks_disallowed_reasons_and_serves_allowlisted_ones(self):
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            with patch.object(filler_service, "FILLER_CACHE_DIR", cache_dir):
                async def fake_synth(**kwargs):
                    async def _gen():
                        yield b"RIFF_FILLER_OK"
                    if kwargs.get("metrics_out") is not None:
                        kwargs["metrics_out"].update({"engine_used": "kokoro", "fallback_used": False})
                    return "audio/wav", _gen()

                with patch("app.services.filler_service.synthesize_speech", side_effect=fake_synth):
                    res_warm = client.post("/api/voice/filler/warm", json={"engine": "kokoro", "lang": "pt"})
                    self.assertEqual(res_warm.status_code, 200)

                base = "/api/voice/filler?engine=kokoro&lang=pt"
                # Missing or non-allowlisted reason must return 204 even on cache hit
                self.assertEqual(client.get(base).status_code, 204)
                self.assertEqual(client.get(f"{base}&reason=chat").status_code, 204)
                self.assertEqual(client.get(f"{base}&reason=inspect_visual_medium").status_code, 204)

                # All 3 allowlisted reasons serve cached audio
                for reason in ("mcp_tool", "document_extract", "inspect_visual_high"):
                    res = client.get(f"{base}&reason={reason}")
                    self.assertEqual(res.status_code, 200, f"Failed for reason={reason}")
                    self.assertEqual(res.content, b"RIFF_FILLER_OK")

    def test_running_tool_events_mark_only_mcp_and_inspect_visual_high(self):
        reg = MCPRegistry()
        reg.register_builtin_tool(build_inspect_visual_tool_spec(), lambda _args: {"isError": False, "text": "ok"})
        reg._tools["ext_search"] = ToolSpec(
            full_name="ext_search",
            server_id="web_mcp",
            mcp_name="search",
            description="Read-only MCP search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            risk_level="read_only",
        )
        reg._tools["ext_write"] = ToolSpec(
            full_name="ext_write",
            server_id="fs_mcp",
            mcp_name="write_file",
            description="Write file requiring approval",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            risk_level="mutating",
        )

        events = build_running_tool_status_events(
            [
                {"id": "1", "name": "ext_search", "arguments": {"q": "amadeus"}},
                {"id": "2", "name": "ext_write", "arguments": {"path": "x.txt"}},
                {"id": "3", "name": "inspect_visual_now", "arguments": {"channel": "screen", "resolution": "high"}},
                {"id": "4", "name": "inspect_visual_now", "arguments": {"channel": "screen"}},
                {"id": "5", "name": "inspect_visual_now", "arguments": {"channel": "screen", "resolution": "medium"}},
            ],
            registry=reg,
        )

        # ext_write requires approval -> must not emit running event
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["tool_name"], "ext_search")
        self.assertEqual(events[0]["filler_reason"], "mcp_tool")

        self.assertEqual(events[1]["tool_name"], "inspect_visual_now")
        self.assertEqual(events[1]["resolution"], "high")
        self.assertEqual(events[1]["filler_reason"], "inspect_visual_high")

        # Default resolution of inspect_visual_now is "high"
        self.assertEqual(events[2]["tool_name"], "inspect_visual_now")
        self.assertEqual(events[2]["resolution"], "high")
        self.assertEqual(events[2]["filler_reason"], "inspect_visual_high")

        # Explicit "medium" must NOT trigger filler
        self.assertEqual(events[3]["tool_name"], "inspect_visual_now")
        self.assertEqual(events[3]["resolution"], "medium")
        self.assertIsNone(events[3]["filler_reason"])

    def test_filler_lang_normalization_supports_zh(self):
        self.assertEqual(filler_service.normalize_filler_lang("zh-CN"), "zh")
        self.assertEqual(filler_service.normalize_filler_lang("zh"), "zh")
        self.assertTrue(len(filler_service.FILLER_PHRASES["zh"]) >= 3)
        k_zh = filler_service.build_timbre_key(
            engine="kokoro", qwen_mode="remote", use_rvc=False, rvc_model="", voice="zf_xiaobei", lang="zh-CN"
        )
        k_pt = filler_service.build_timbre_key(
            engine="kokoro", qwen_mode="remote", use_rvc=False, rvc_model="", voice="zf_xiaobei", lang="pt-BR"
        )
        self.assertNotEqual(k_zh, k_pt)


if __name__ == "__main__":
    unittest.main()
