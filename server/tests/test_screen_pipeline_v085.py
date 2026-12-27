"""Tests for v0.8.5 Windows Canal A zero-token pipeline (NativeCapture DXGI recovery, UIA circuit breaker, OCR, ScreenWorker)."""

from __future__ import annotations

import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np

from app.services.vision.native_capture import CapturedScreenFrame, NativeScreenCapture
from app.services.vision.ocr_service import OcrResult, _validate_ocr_weight_path
from app.services.vision.screen_worker import ScreenPerceptionWorker
from app.services.vision.uia_sensor import UIASensor, UIASnapshot
from app.services.vision.world_state import world_state_buffer


class TestScreenPipelineV085(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()

    def tearDown(self) -> None:
        world_state_buffer.clear()

    def test_01_native_capture_privacy_precheck_blocks_before_grab(self) -> None:
        cap = NativeScreenCapture()
        with (
            patch("app.services.vision.native_capture.get_active_window_title", return_value="1Password - Vault"),
            patch.object(cap, "_grab_dxcam_locked") as mock_dx,
            patch.object(cap, "_grab_windows_cap_locked") as mock_wcap,
        ):
            frame = cap.capture_sync()
            self.assertIsNone(frame)
            mock_dx.assert_not_called()
            mock_wcap.assert_not_called()
            self.assertTrue(world_state_buffer.get_attention_gate()["sensitive_window"])
        cap.shutdown()

    def test_02_dxgi_access_lost_recovers_and_falls_back_to_windows_cap(self) -> None:
        cap = NativeScreenCapture()
        fake_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        broken_cam = MagicMock()
        broken_cam.grab.side_effect = RuntimeError("DXGI_ERROR_ACCESS_LOST (0x887A0026)")

        with (
            patch("app.services.vision.native_capture.get_active_window_title", return_value="VS Code"),
            patch("app.services.vision.native_capture.is_dxcam_available", return_value=True),
            patch("app.services.vision.native_capture.is_windows_cap_available", return_value=True),
            patch.object(cap, "_ensure_dxcam_locked", return_value=broken_cam),
            patch.object(cap, "_grab_windows_cap_locked", return_value=fake_rgb) as mock_wcap,
        ):
            frame = cap.capture_sync()
            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertEqual(frame.backend, "windows_cap")
            self.assertEqual(frame.width, 64)
            mock_wcap.assert_called_once()
            # dxcam handle was released cleanly
            self.assertIsNone(cap._dxcam_camera)
        cap.shutdown()

    async def test_03_uia_timeout_trips_circuit_breaker_without_blocking_loop(self) -> None:
        sensor = UIASensor()

        def _slow_extract(hwnd: int, title: str) -> UIASnapshot:
            time.sleep(0.35)
            return UIASnapshot(True, title, hwnd, "late", "h", 1, 0)

        with (
            patch("app.services.vision.uia_sensor.get_active_window_title", return_value="HungApp"),
            patch("app.services.vision.uia_sensor._get_foreground_hwnd", return_value=4242),
            patch.object(sensor, "_extract_sync", side_effect=_slow_extract),
        ):
            s1 = await sensor.read_foreground(timeout_sec=0.1)
            self.assertTrue(s1.timed_out)
            s2 = await sensor.read_foreground(timeout_sec=0.1)
            self.assertTrue(s2.timed_out)
            # 3rd call must short-circuit immediately via per-HWND circuit breaker
            t0 = time.monotonic()
            s3 = await sensor.read_foreground(timeout_sec=0.1)
            self.assertEqual(s3.skipped_reason, "circuit_breaker")
            self.assertLess(time.monotonic() - t0, 0.05)
        sensor.shutdown()

    async def test_04_screen_worker_prefers_uia_ax_diff_and_falls_back_to_ocr(self) -> None:
        worker = ScreenPerceptionWorker()
        rich_uia = UIASnapshot(
            ok=True,
            window_title="VS Code - main.py",
            hwnd=100,
            ax_summary="def main(): return 'hello world from openamadeus'",
            ax_hash="abc12345",
            node_count=12,
            redacted_count=0,
        )
        with (
            patch("app.services.vision.screen_worker.get_active_window_title", return_value="VS Code - main.py"),
            patch("app.services.vision.screen_worker.is_uia_available", return_value=True),
            patch("app.services.vision.screen_worker.uia_sensor.read_foreground", new_callable=AsyncMock, return_value=rich_uia),
            patch("app.services.vision.screen_worker.native_screen_capture.capture_async", new_callable=AsyncMock) as mock_cap,
        ):
            r1 = await worker.run_once(session_id="s_ca")
            self.assertEqual(r1["status"], "updated_uia")
            mock_cap.assert_not_called()

            # Second tick with same AX hash skips capture & OCR completely
            r2 = await worker.run_once(session_id="s_ca")
            self.assertEqual(r2["status"], "unchanged_uia")
            mock_cap.assert_not_called()

        # When UIA is empty (e.g., canvas/video), falls back to capture + WinRT OCR
        empty_uia = UIASnapshot(False, "YouTube - Video", 200, "", "", 0, 0, skipped_reason="empty")
        fake_frame = CapturedScreenFrame(
            rgb=np.zeros((32, 32, 3), dtype=np.uint8),
            jpeg_bytes=b"fake",
            width=32,
            height=32,
            dhash=123456,
            backend="dxcam",
            window_title="YouTube - Video",
            captured_at=time.time(),
        )
        with (
            patch("app.services.vision.screen_worker.get_active_window_title", return_value="YouTube - Video"),
            patch("app.services.vision.screen_worker.is_uia_available", return_value=True),
            patch("app.services.vision.screen_worker.uia_sensor.read_foreground", new_callable=AsyncMock, return_value=empty_uia),
            patch("app.services.vision.screen_worker.native_screen_capture.capture_async", new_callable=AsyncMock, return_value=fake_frame),
            patch(
                "app.services.vision.screen_worker.ocr_service.recognize_async",
                new_callable=AsyncMock,
                return_value=OcrResult(True, "Neural Rendering Talk 2026", "winrt_ocr", 0),
            ),
        ):
            r3 = await worker.run_once(session_id="s_ca")
            self.assertEqual(r3["status"], "updated_ocr")
            self.assertEqual(r3["backend"], "winrt_ocr")
            snap = world_state_buffer.get_snapshot("s_ca")
            self.assertEqual(snap["screenDigest"]["ocr_text"], "Neural Rendering Talk 2026")

    def test_05_rapidocrlite_openrail_weights_blocked(self) -> None:
        from pathlib import Path
        from app.services.vision.ocr_service import OcrService

        with self.assertRaises(ValueError):
            _validate_ocr_weight_path(Path("weights/rapidocrlite_v5.onnx"))

        # RapidOCR must fail closed (never trigger ad-hoc external download) if local verified weights are absent
        svc = OcrService()
        try:
            with patch("app.services.vision.ocr_service._has_module", return_value=True), \
                 patch("app.services.model_hub.get_rapidocr_model_paths", return_value=None):
                res = svc._run_rapidocr_sync(np.zeros((16, 16, 3), dtype=np.uint8))
                self.assertFalse(res.ok)
                self.assertEqual(res.error, "rapidocr_unavailable")
        finally:
            svc.shutdown()


if __name__ == "__main__":
    unittest.main()
