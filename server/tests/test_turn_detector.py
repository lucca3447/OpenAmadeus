"""Unit tests for SmartTurnDetector local DuplexTurn Small GPU route (80 ms timeout -> Nano fallback)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from app.services.turn_detector import DUPLEX_TURN_SMALL_TIMEOUT_MS, SmartTurnDetector


class _FakeNanoSession:
    def get_inputs(self):
        inp = MagicMock()
        inp.name = "mel"
        inp.shape = [1, 80, 600]
        return [inp]

    def get_outputs(self):
        out = MagicMock()
        out.name = "logits"
        return [out]

    def run(self, _outputs, _inputs):
        # 3-class logits favoring complete (class 0)
        return [np.array([[3.2, -1.0, -2.0]], dtype=np.float32)]


class TestTurnDetectorDuplexSmall(unittest.TestCase):
    def _sample_audio(self) -> np.ndarray:
        return np.zeros(16000, dtype=np.float32)

    def test_local_16gb_duplex_turn_small_succeeds_with_bearer(self) -> None:
        det = SmartTurnDetector(allow_background_download=False)
        det.configure_gpu_turn_small(worker_url="http://127.0.0.1:8005", vram_tier="16gb", timeout_ms=80.0)

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"complete": True, "probability": 0.91, "backend": "duplex_turn_small_gpu"}

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = None
        mock_client.post.return_value = mock_resp

        with (
            patch("app.services.turn_detector.httpx.Client", return_value=mock_client),
            patch("app.services.qwen_tts.qwen_manager.QwenTTSManager.get_or_create_local_token", return_value="turn-secret"),
        ):
            pred = det.predict(self._sample_audio())

        self.assertEqual(pred.backend, "duplex_turn_small_gpu")
        self.assertTrue(pred.complete)
        self.assertAlmostEqual(pred.probability, 0.91, places=4)
        self.assertEqual(mock_client.post.call_args.kwargs["headers"].get("Authorization"), "Bearer turn-secret")

    def test_timeout_80ms_falls_back_instantly_to_nano_cpu(self) -> None:
        det = SmartTurnDetector(allow_background_download=False)
        det.configure_gpu_turn_small(
            worker_url="http://127.0.0.1:8005",
            vram_tier="24gb_plus",
            timeout_ms=DUPLEX_TURN_SMALL_TIMEOUT_MS,
        )
        fake_nano = _FakeNanoSession()

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = None
        mock_client.post.side_effect = httpx.ReadTimeout("exceeded 80 ms budget")

        with (
            patch("app.services.turn_detector.httpx.Client", return_value=mock_client),
            patch.object(det, "_ensure_session", return_value=fake_nano),
        ):
            pred = det.predict(self._sample_audio())

        self.assertEqual(pred.backend, "duplex_turn_nano_onnx")
        self.assertTrue(pred.complete)

    def test_remote_url_and_lower_vram_tiers_are_blocked(self) -> None:
        det = SmartTurnDetector(allow_background_download=False)
        # Remote URL must never be called even on 24gb_plus
        det.configure_gpu_turn_small(worker_url="https://remote.trycloudflare.com", vram_tier="24gb_plus")
        self.assertIsNone(det._resolve_local_duplex_turn_small_url())

        # Local URL on 12gb / 8gb / 6gb must not activate DuplexTurn Small
        for tier in ("cpu_only", "6gb", "8gb", "12gb"):
            det.configure_gpu_turn_small(worker_url="http://127.0.0.1:8005", vram_tier=tier)
            self.assertIsNone(det._resolve_local_duplex_turn_small_url(), f"tier {tier} should not enable Small")


if __name__ == "__main__":
    unittest.main()
