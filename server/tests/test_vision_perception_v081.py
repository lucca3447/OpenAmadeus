import base64
import io
import unittest

import numpy as np
from PIL import Image

from app.services.llm.prompts import format_live_perception
from app.services.vision.perception_state import (
    CAMERA_DHASH_THRESHOLD,
    SCREEN_DHASH_THRESHOLD,
    SessionPerceptionStore,
    compute_dhash,
    detect_explicit_visual_request,
    hamming_distance,
)


def _make_pattern_png_b64(seed: int, *, noise: int = 0) -> str:
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 220, size=(32, 32, 3), dtype=np.uint8)
    if noise:
        delta = rng.integers(-noise, noise + 1, size=(32, 32, 3))
        base = np.clip(base.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(base, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestVisionPerceptionV081(unittest.TestCase):
    def test_01_dhash_identical_vs_distinct_images(self):
        img_a = base64.b64decode(_make_pattern_png_b64(1))
        img_b = base64.b64decode(_make_pattern_png_b64(2))
        ha = compute_dhash(img_a)
        hb = compute_dhash(img_b)
        self.assertIsNotNone(ha)
        self.assertIsNotNone(hb)
        self.assertEqual(hamming_distance(ha, ha), 0)
        self.assertGreater(hamming_distance(ha, hb), SCREEN_DHASH_THRESHOLD)

    def test_02_screen_suppression_preserves_last_seen_and_respects_window_change(self):
        store = SessionPerceptionStore()
        frame_a = {"data": _make_pattern_png_b64(10), "mimeType": "image/png", "source": "screen"}

        # Turn 1: fresh screen frame
        r1 = store.evaluate_turn("s1", [frame_a], active_window="VS Code - app.py")
        self.assertEqual(len(r1["kept_images"]), 1)
        self.assertEqual(r1["screen_status"], "fresh")

        # Record visual observation with visual cue
        store.record_visual_observation(
            "s1",
            had_fresh_screen=True,
            had_fresh_camera=False,
            active_window="VS Code - app.py",
            assistant_reply="Tem um erro de tipagem na linha 42 do arquivo.",
            explicit_visual_turn=True,
        )

        # Turn 2: identical screen frame + SAME window -> suppressed, last_seen preserved
        r2 = store.evaluate_turn("s1", [frame_a], active_window="VS Code - app.py")
        self.assertEqual(r2["kept_images"], [])
        self.assertEqual(r2["suppressed_count"], 1)
        self.assertEqual(r2["screen_status"], "static_cached")
        self.assertEqual(r2["screen_unchanged_turns"], 1)
        self.assertIn("VS Code - app.py", r2["screen_summary"])
        self.assertIn("linha 42", r2["screen_summary"])

        xml = format_live_perception(
            {
                "active_window": "VS Code - app.py",
                "screen_status": r2["screen_status"],
                "screen_summary": r2["screen_summary"],
                "screen_unchanged_turns": r2["screen_unchanged_turns"],
                "closed_windows": r2["closed_windows"],
            }
        )
        self.assertIn('<screen_channel status="static_cached" window="VS Code - app.py" unchanged_turns="1">', xml)
        self.assertIn("last_seen:", xml)

        # Turn 3: identical dark-mode pixels BUT active_window changed -> MUST NOT suppress!
        r3 = store.evaluate_turn("s1", [frame_a], active_window="Firefox - Docs")
        self.assertEqual(len(r3["kept_images"]), 1)
        self.assertEqual(r3["screen_status"], "fresh")
        self.assertEqual(len(r3["closed_windows"]), 1)
        self.assertEqual(r3["closed_windows"][0]["name"], "VS Code - app.py")
        self.assertEqual(r3["closed_windows"][0]["turns_ago"], 1)

    def test_03_closed_window_ttl_expires_after_two_turns(self):
        store = SessionPerceptionStore()
        store.evaluate_turn("s2", [], active_window="Discord")
        r1 = store.evaluate_turn("s2", [], active_window="VS Code")
        self.assertEqual([c["name"] for c in r1["closed_windows"]], ["Discord"])
        r2 = store.evaluate_turn("s2", [], active_window="VS Code")
        self.assertEqual([c["name"] for c in r2["closed_windows"]], ["Discord"])
        self.assertEqual(r2["closed_windows"][0]["turns_ago"], 2)
        r3 = store.evaluate_turn("s2", [], active_window="VS Code")
        self.assertEqual(r3["closed_windows"], [])

    def test_04_force_refresh_and_camera_tolerance_and_non_visual_summary_hygiene(self):
        store = SessionPerceptionStore()
        cam_a = {"data": _make_pattern_png_b64(42), "mimeType": "image/png", "source": "camera"}
        # Small brightness/auto-exposure shift on same image
        cam_noisy = {"data": _make_pattern_png_b64(42, noise=4), "mimeType": "image/png", "source": "camera"}

        r1 = store.evaluate_turn("s3", [cam_a])
        self.assertEqual(len(r1["kept_images"]), 1)
        self.assertGreater(CAMERA_DHASH_THRESHOLD, SCREEN_DHASH_THRESHOLD)

        # Noisy camera frame should be suppressed under camera tolerance
        r2 = store.evaluate_turn("s3", [cam_noisy])
        self.assertEqual(r2["kept_images"], [])
        self.assertEqual(r2["camera_status"], "static_cached")

        # force_refresh bypasses dHash even on identical frame
        r3 = store.evaluate_turn("s3", [cam_a], force_refresh=True)
        self.assertEqual(len(r3["kept_images"]), 1)
        self.assertEqual(r3["camera_status"], "fresh")

        # Generic non-visual reply should NOT pollute last_seen with chitchat
        store.record_visual_observation(
            "s3",
            had_fresh_screen=True,
            had_fresh_camera=True,
            active_window="Terminal",
            assistant_reply="Haha, tudo bem por aqui!",
            explicit_visual_turn=False,
        )
        r4 = store.evaluate_turn("s3", [], active_window="Terminal")
        self.assertEqual(r4["screen_summary"], "Terminal")
        self.assertEqual(r4["camera_summary"], "")

    def test_05_explicit_visual_request_trilingual(self):
        self.assertTrue(detect_explicit_visual_request("Olha a tela aqui por favor"))
        self.assertTrue(detect_explicit_visual_request("Can you look at my screen?"))
        self.assertTrue(detect_explicit_visual_request("画面を見てくれる？"))
        self.assertFalse(detect_explicit_visual_request("Qual a capital da França?"))

    def test_06_proactive_3state_parser_strips_thinking_and_enforces_topic_cooldown(self):
        from app.services.llm.providers import parse_proactive_decision

        d1 = parse_proactive_decision("<think>Checking screen...</think>\n[PROACTIVE:SILENCE]")
        self.assertEqual(d1.state, "SILENCE")
        self.assertEqual(d1.reply_text, "")

        d2 = parse_proactive_decision('<think>User is typing</think>[PROACTIVE:STANDBY topic="npm-build"]')
        self.assertEqual(d2.state, "STANDBY")
        self.assertEqual(d2.topic_key, "npm-build")

        d3 = parse_proactive_decision(
            '<think>New stacktrace!</think>[PROACTIVE:RESPONSE topic="ts-error"] <!--emotion:analytical--> Esse erro na linha 12 parece tipo nulo.'
        )
        self.assertEqual(d3.state, "RESPONSE")
        self.assertEqual(d3.topic_key, "ts-error")
        self.assertIn("linha 12", d3.reply_text)

        # Legacy [NO_COMMENT] still maps cleanly to SILENCE
        self.assertEqual(parse_proactive_decision("[NO_COMMENT]").state, "SILENCE")

        # Window + topic cooldown
        store = SessionPerceptionStore()
        self.assertFalse(store.is_topic_on_cooldown("s9", "VS Code", "ts-error"))
        store.mark_topic_cooldown("s9", "VS Code", "ts-error", 120.0)
        self.assertTrue(store.is_topic_on_cooldown("s9", "VS Code", "ts-error"))
        self.assertFalse(store.is_topic_on_cooldown("s9", "VS Code", "other-topic"))
        self.assertFalse(store.is_topic_on_cooldown("s9", "Firefox", "ts-error"))


if __name__ == "__main__":
    unittest.main()
