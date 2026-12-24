"""Tests for formal inspect_visual_now tool, media_resolution codecs, VRAM-safe routing, and persona contracts."""

from __future__ import annotations

import base64
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from app.schemas.chat import VisionImageAttachment
from app.services.llm.codecs import _dict_contents_to_genai
from app.services.llm.providers import build_gemini_contents, build_openai_messages
from app.services.llm.targets import build_cloud_target, build_local_target
from app.services.mcp.mcp_client import MCPRegistry
from app.services.llm.prompts import resolve_persona_system_prompt
from app.services.persona_service import load_persona
from app.services.vision.inspect_tool import (
    INSPECT_VISUAL_TOOL_NAME,
    TurnVisualContext,
    _resolve_inspect_vlm_target,
    handle_inspect_visual_now,
    register_vision_builtin_tools,
    reset_turn_visual_context,
    set_turn_visual_context,
)
from app.services.vision.native_capture import CapturedScreenFrame
from app.services.vision.ocr_service import OcrResult
from app.services.vision.world_state import world_state_buffer
from app.services.vram_profile import vram_coordinator


class TestInspectVisualTool(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()
        vram_coordinator.reset_for_tests()

    def tearDown(self) -> None:
        world_state_buffer.clear()
        vram_coordinator.reset_for_tests()

    def test_01_builtin_registration_deterministic_zone1_and_empty_default_registry(self) -> None:
        fresh = MCPRegistry()
        self.assertFalse(fresh.has_tools())

        register_vision_builtin_tools(fresh)
        self.assertTrue(fresh.has_tools())
        spec = fresh.get_tool(INSPECT_VISUAL_TOOL_NAME)
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.risk_level, "read_only")
        self.assertEqual(fresh.to_openai_tools()[0]["function"]["name"], INSPECT_VISUAL_TOOL_NAME)
        self.assertEqual(fresh.to_gemini_declarations()[0]["name"], INSPECT_VISUAL_TOOL_NAME)

    def test_02_media_resolution_propagates_to_openai_and_gemini_codecs(self) -> None:
        b64 = base64.b64encode(b"\xff\xd8\xff\xe0test").decode("ascii")
        img_low = VisionImageAttachment(data=b64, mimeType="image/jpeg", source="screen", mediaResolution="low")
        img_high = VisionImageAttachment(data=b64, mimeType="image/jpeg", source="screen", mediaResolution="high")

        oa_msgs = build_openai_messages("sys", [], "check", images=[img_low, img_high])
        user_parts = oa_msgs[-1]["content"]
        self.assertEqual(user_parts[1]["image_url"]["detail"], "low")
        self.assertEqual(user_parts[2]["image_url"]["detail"], "high")

        gem_contents = build_gemini_contents([], "check", images=[img_low, img_high])
        self.assertEqual(gem_contents[-1]["parts"][1]["mediaResolution"], "low")
        self.assertEqual(gem_contents[-1]["parts"][2]["mediaResolution"], "high")

        sdk_contents = _dict_contents_to_genai(gem_contents)
        self.assertEqual(str(sdk_contents[-1].parts[1].media_resolution.level), "PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW")
        self.assertEqual(str(sdk_contents[-1].parts[2].media_resolution.level), "PartMediaResolutionLevel.MEDIA_RESOLUTION_HIGH")

    async def test_03_fail_closed_on_sensitive_window_or_disabled_channel(self) -> None:
        reg = MCPRegistry()
        register_vision_builtin_tools(reg)

        with patch("app.services.vision.inspect_tool.get_active_window_title", return_value="Bitwarden - Passwords"):
            res = await reg.call_tool(INSPECT_VISUAL_TOOL_NAME, {"channel": "screen"})
            self.assertTrue(res["ok"])
            self.assertIn("Blocked by privacy filter", res["raw_preview"])

        with patch("app.services.vision.inspect_tool.get_active_window_title", return_value="VS Code"):
            res_off = await reg.call_tool(INSPECT_VISUAL_TOOL_NAME, {"channel": "screen"})
            self.assertTrue(res_off["ok"])
            self.assertIn("disabled", res_off["raw_preview"].lower())

    async def test_04_vram_guard_offloads_local_vlm_on_8gb_gpu(self) -> None:
        gpu_8gb = {"available": True, "name": "RTX 4060", "vram_total_mb": 8192, "vram_free_mb": 3000}
        vram_coordinator.mark_local_llm_active(model="qwen3.5:4b", vram_mb=4100)
        cloud_t = build_cloud_target("AIzaSyFakeKeyForTesting1234567890")
        local_t = build_local_target("http://127.0.0.1:11434/v1", default_model="qwen3-vl:4b")

        with patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_8gb):
            ctx_with_cloud = TurnVisualContext(
                session_id="s_vram",
                targets=(local_t, cloud_t),
                vision_mode="local",
                local_base_url="http://127.0.0.1:11434/v1",
                local_model="qwen3-vl:4b",
            )
            tgt, route = _resolve_inspect_vlm_target(ctx_with_cloud)
            self.assertIsNotNone(tgt)
            assert tgt is not None
            self.assertFalse(tgt.is_local)
            self.assertTrue(route.startswith("offloaded_cloud:"))

            ctx_no_cloud = TurnVisualContext(
                session_id="s_vram",
                targets=(local_t,),
                vision_mode="local",
                local_base_url="http://127.0.0.1:11434/v1",
                local_model="qwen3-vl:4b",
            )
            tgt2, route2 = _resolve_inspect_vlm_target(ctx_no_cloud)
            self.assertIsNone(tgt2)
            self.assertTrue(route2.startswith("vram_paused:"))

    async def test_05_inspect_screen_updates_world_state_and_returns_text_only(self) -> None:
        fake_frame = CapturedScreenFrame(
            rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            jpeg_bytes=b"\xff\xd8\xff\xe0fake",
            width=32,
            height=32,
            dhash=999,
            backend="dxcam",
            window_title="VS Code - bug.py",
            captured_at=time.time(),
        )
        tok = set_turn_visual_context(
            TurnVisualContext(
                session_id="s_insp",
                targets=(build_cloud_target("AIzaSyFakeKeyForTesting1234567890"),),
                vision_mode="auto",
                screen_enabled_override=True,
                lang="pt",
            )
        )
        try:
            with (
                patch("app.services.vision.inspect_tool.get_active_window_title", return_value="VS Code - bug.py"),
                patch("app.services.vision.inspect_tool.native_screen_capture.capture_async", new_callable=AsyncMock, return_value=fake_frame),
                patch("app.services.vision.inspect_tool.is_uia_available", return_value=False),
                patch("app.services.vision.inspect_tool.ocr_service.recognize_async", new_callable=AsyncMock, return_value=OcrResult(True, "TypeError line 42", "winrt_ocr", 0)),
                patch("app.services.vision.inspect_tool._synthesize_frame_with_vlm", new_callable=AsyncMock, return_value="Linha 42 tem TypeError: NoneType."),
            ):
                res = await handle_inspect_visual_now({"channel": "screen", "focus": "error line", "resolution": "high"})
                self.assertFalse(res["isError"])
                self.assertIn("Linha 42 tem TypeError", res["text"])
                snap = world_state_buffer.get_snapshot("s_insp")
                self.assertEqual(snap["screenDigest"]["source"], "vlm")
                self.assertIn("TypeError", snap["screenDigest"]["vlm_digest"])
        finally:
            reset_turn_visual_context(tok)

    def test_06_personas_reference_inspect_visual_now_within_budget(self) -> None:
        for pid in ("amadeus_kurisu", "amadeus_real", "makise_kurisu"):
            pdata = load_persona(pid)
            for lc in ("pt", "en", "ja"):
                sp = resolve_persona_system_prompt(pdata, lc)
                self.assertIn("inspect_visual_now", sp)
                self.assertIn("<visual_awareness_contract>", sp)
                self.assertNotIn("<!--remember:", sp)


if __name__ == "__main__":
    unittest.main()
