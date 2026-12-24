"""Tests for v0.8.5 Canal B symbolic camera telemetry, webcam handle release, and CORP/Sec-Fetch-Site preview guard."""

from __future__ import annotations

from collections import deque
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.services.vision.camera_worker import (
    CameraTelemetryWorker,
    camera_telemetry_worker,
    derive_symbolic_telemetry,
)
from app.services.vision.world_state import world_state_buffer
from main import app


class TestCameraTelemetryV085(unittest.TestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()
        camera_telemetry_worker.stop()
        camera_telemetry_worker.configure(preview_enabled=False, paused=False)

    def tearDown(self) -> None:
        camera_telemetry_worker.stop()
        camera_telemetry_worker.configure(preview_enabled=False, paused=False)
        world_state_buffer.clear()

    def test_01_derive_symbolic_telemetry_from_arkit52_blendshapes(self) -> None:
        # Smiling upright user looking slightly right
        tel_smile = derive_symbolic_telemetry(
            {"mouthSmileLeft": 0.65, "mouthSmileRight": 0.62, "eyeLookInLeft": 0.4, "eyeLookOutRight": 0.4},
            face_bbox_norm=(0.45, 0.45, 0.28, 0.35),
        )
        self.assertTrue(tel_smile["presence"])
        self.assertEqual(tel_smile["affect_hint"], "smiling")
        self.assertEqual(tel_smile["posture"], "upright")
        self.assertGreater(tel_smile["gaze_x"], 0.1)

        # Tired / yawning user leaning close
        hist: deque[float] = deque([0.75, 0.8, 0.78], maxlen=10)
        tel_tired = derive_symbolic_telemetry(
            {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.8, "jawOpen": 0.72},
            face_bbox_norm=(0.5, 0.5, 0.48, 0.48),
            blink_history=hist,
        )
        self.assertEqual(tel_tired["affect_hint"], "tired")
        self.assertEqual(tel_tired["posture"], "leaning_close")
        self.assertGreaterEqual(tel_tired["fatigue_proxy"], 0.58)

    def test_02_camera_worker_stop_clears_buffer_and_world_state(self) -> None:
        w = CameraTelemetryWorker()
        w._enabled = True
        w._preview_enabled = True
        w._latest_jpeg = b"\xff\xd8\xff\xe0thumb"
        self.assertEqual(w.get_preview_jpeg_bytes(), b"\xff\xd8\xff\xe0thumb")

        w.stop()
        self.assertFalse(w.enabled)
        self.assertIsNone(w.get_preview_jpeg_bytes())
        self.assertFalse(world_state_buffer.get_camera_telemetry()["active"])

    def test_03_camera_preview_blocks_cross_origin_img_and_sets_corp_same_origin(self) -> None:
        client = TestClient(app)

        # 1. Plain <img> request without custom header -> 403 Forbidden
        r_no_hdr = client.get("/api/vision/camera/preview.jpg")
        self.assertEqual(r_no_hdr.status_code, 403)

        # 2. Cross-site Sec-Fetch-Site even with header -> 403 Forbidden
        r_cross = client.get(
            "/api/vision/camera/preview.jpg",
            headers={"X-Amadeus-Preview": "1", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(r_cross.status_code, 403)

        # 3. External Origin even with header -> 403 Forbidden
        r_ext = client.get(
            "/api/vision/camera/preview.jpg",
            headers={"X-Amadeus-Preview": "1", "Origin": "https://evil.example"},
        )
        self.assertEqual(r_ext.status_code, 403)

        # 4. Same-origin + header when preview is disabled -> 404
        r_off = client.get(
            "/api/vision/camera/preview.jpg",
            headers={"X-Amadeus-Preview": "1", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(r_off.status_code, 404)

        # 5. Same-origin + header when opt-in preview has RAM frame -> 200 with CORP: same-origin
        with patch.object(camera_telemetry_worker, "get_preview_jpeg_bytes", return_value=b"\xff\xd8\xff\xe0ok"):
            r_ok = client.get(
                "/api/vision/camera/preview.jpg",
                headers={"X-Amadeus-Preview": "1", "Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.headers.get("cross-origin-resource-policy"), "same-origin")
            self.assertIn("no-store", r_ok.headers.get("cache-control", ""))
            self.assertEqual(r_ok.content, b"\xff\xd8\xff\xe0ok")

    def test_04_vision_status_and_attention_gate_endpoints(self) -> None:
        client = TestClient(app)
        st = client.get("/api/vision/status")
        self.assertEqual(st.status_code, 200)
        body = st.json()
        self.assertIn("nativeCapture", body)
        self.assertIn("owner", body["nativeCapture"])

        gate = client.post(
            "/api/vision/attention-gate",
            json={"pomodoroRunning": True, "pomodoroPhase": "focus"},
        )
        self.assertEqual(gate.status_code, 200)
        self.assertTrue(gate.json()["attentionGate"]["suppressed"])
        self.assertEqual(gate.json()["attentionGate"]["suppressReason"], "pomodoro_focus")


if __name__ == "__main__":
    unittest.main()
