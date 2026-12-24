"""Tests for v0.8.5 WorldStateBuffer, Attention Gate zero-token silencing, and v0.8.1 facade compatibility."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from app.schemas.chat import ChatRequest
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.llm.prompts import format_live_perception
from app.services.vision.perception_state import SessionPerceptionStore, session_perception_store
from app.services.vision.world_state import WorldStateBuffer, world_state_buffer


class TestWorldStateV085(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()

    def tearDown(self) -> None:
        world_state_buffer.clear()

    def test_01_perception_state_facade_is_single_instance(self) -> None:
        self.assertIs(session_perception_store, world_state_buffer)
        self.assertIs(SessionPerceptionStore, WorldStateBuffer)

    def test_02_screen_digest_ax_diff_gating_and_monotonic_revision(self) -> None:
        buf = WorldStateBuffer()
        changed1, rev1 = buf.update_screen_digest(
            "s1",
            window_title="VS Code - app.py",
            ax_summary="def handle_chat(): return ok",
            source="uia",
        )
        self.assertTrue(changed1)
        self.assertEqual(rev1, 1)

        # Identical UIA tree should be causally gated (no revision bump)
        changed2, rev2 = buf.update_screen_digest(
            "s1",
            window_title="VS Code - app.py",
            ax_summary="def handle_chat(): return ok",
            source="uia",
        )
        self.assertFalse(changed2)
        self.assertEqual(rev2, 1)

        # Window change records CLOSED transition and bumps revision
        changed3, rev3 = buf.update_screen_digest(
            "s1",
            window_title="Terminal - pytest",
            ax_summary="FAILED test_world_state.py",
            source="uia",
        )
        self.assertTrue(changed3)
        self.assertGreater(rev3, rev2)
        snap = buf.get_snapshot("s1")
        self.assertEqual(snap["closedWindows"][0]["name"], "VS Code - app.py")
        self.assertEqual(snap["screenDigest"]["source"], "uia")

    def test_03_symbolic_camera_telemetry_and_xml_rendering(self) -> None:
        buf = WorldStateBuffer()
        buf.update_screen_digest("s2", window_title="Browser", ocr_text="API Docs", source="winrt_ocr")
        sem_changed, _ = buf.update_camera_telemetry(
            active=True,
            presence=True,
            gaze_x=0.25,
            gaze_y=-0.1,
            gaze_confidence=0.9,
            posture="upright",
            fatigue_proxy=0.62,
            affect_hint="focused",
        )
        self.assertTrue(sem_changed)
        turn = buf.evaluate_turn("s2", [], active_window="Browser")
        xml = format_live_perception(
            {
                "revision": turn["revision"],
                "active_window": turn["active_window"],
                "screen_status": turn["screen_status"],
                "screen_source": turn["screen_source"],
                "screen_summary": turn["screen_summary"],
                "camera_status": turn["camera_status"],
                "camera_telemetry": turn["camera_telemetry"],
            }
        )
        self.assertIn('source="winrt_ocr"', xml)
        self.assertIn('status="telemetry_local"', xml)
        self.assertIn('presence="true"', xml)
        self.assertIn('posture="upright"', xml)
        self.assertIn('affect_hint="focused"', xml)
        self.assertIn('fatigue="0.62"', xml)

    async def test_04_attention_gate_silences_proactive_at_zero_tokens(self) -> None:
        orch = LLMOrchestrator()
        world_state_buffer.update_attention_gate(pomodoro_running=True, pomodoro_phase="focus")
        suppressed, reason = world_state_buffer.should_suppress_proactive()
        self.assertTrue(suppressed)
        self.assertEqual(reason, "pomodoro_focus")

        with patch("app.services.llm.orchestrator._resolve_provider_targets", new_callable=AsyncMock) as mock_res:
            req = ChatRequest(
                message="[VISION_PROACTIVE]",
                sessionId="s_gate",
                systemEvent="vision_proactive",
            )
            resp = await orch.handle_chat(req)
            self.assertTrue(resp.noComment)
            self.assertEqual(resp.proactiveState, "SILENCE")
            self.assertEqual(resp.proactiveTopicKey, "pomodoro_focus")
            mock_res.assert_not_called()

        # Game mode also suppresses even when Pomodoro stops
        world_state_buffer.update_attention_gate(
            pomodoro_running=False,
            pomodoro_phase="idle",
            game_mode_active=True,
            game_state="d3d_fullscreen",
        )
        suppressed2, reason2 = world_state_buffer.should_suppress_proactive()
        self.assertTrue(suppressed2)
        self.assertEqual(reason2, "game_mode:d3d_fullscreen")


if __name__ == "__main__":
    unittest.main()
