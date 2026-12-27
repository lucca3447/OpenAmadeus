"""Tests for Smart Turn v3 pure-NumPy log-mel, ONNX runner, fallback, and HTTP endpoint."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error

import numpy as np
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from main import app
from app.core import config as app_config
from app.services.metrics import metrics_registry
from app.services.turn_detector import (
    DUPLEX_TURN_MAX_FRAMES,
    DUPLEX_TURN_WINDOW_SECONDS,
    MAX_ONNX_BYTES,
    MAX_PCM_BYTES,
    MAX_SAMPLES,
    MEDIA_PLAYING_HOLD_MS,
    MEDIA_PLAYING_THRESHOLD_BOOST,
    SAMPLE_RATE,
    SmartTurnDetector,
    compute_whisper_log_mel,
    pcm16le_bytes_to_float32,
    smart_turn_detector,
)


class _DummyNode:
    def __init__(self, name: str, shape=None):
        self.name = name
        self.shape = shape


class _FakeSession:
    def __init__(self, output_name: str, raw_value: np.ndarray, input_name: str = "input_features", input_shape=None):
        self._input_name = input_name
        self._input_shape = input_shape
        self._output_name = output_name
        self._raw_value = raw_value
        self.calls = 0
        self.last_shape = None

    def get_inputs(self):
        return [_DummyNode(self._input_name, self._input_shape)]

    def get_outputs(self):
        return [_DummyNode(self._output_name)]

    def run(self, _outputs, feed):
        self.calls += 1
        arr = feed[self._input_name]
        self.last_shape = arr.shape
        return [self._raw_value]


class SmartTurnTests(unittest.TestCase):
    def setUp(self) -> None:
        metrics_registry.reset()
        self.client = TestClient(app)

    def test_compute_whisper_log_mel_shape_and_padding(self) -> None:
        short = np.sin(2.0 * np.pi * 440.0 * np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32) * 0.25
        feats_short = compute_whisper_log_mel(short)
        self.assertEqual(feats_short.shape, (1, 80, 800))
        self.assertEqual(feats_short.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feats_short)))

        long_audio = np.zeros(MAX_SAMPLES + SAMPLE_RATE, dtype=np.float32)
        long_audio[-SAMPLE_RATE:] = short
        feats_long = compute_whisper_log_mel(long_audio)
        self.assertEqual(feats_long.shape, (1, 80, 800))
        np.testing.assert_allclose(feats_long, feats_short, rtol=1e-5, atol=1e-5)

    def test_matches_transformers_whisper_extractor_if_available(self) -> None:
        try:
            from transformers import WhisperFeatureExtractor
        except Exception:
            self.skipTest("transformers not installed in CI runtime")

        rng = np.random.default_rng(42)
        wav = (rng.standard_normal(SAMPLE_RATE * 2) * 0.1).astype(np.float32)
        padded = np.pad(wav, (MAX_SAMPLES - wav.size, 0), mode="constant")

        extractor = WhisperFeatureExtractor(chunk_length=8)
        ref = extractor(padded, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_features"]
        ours = compute_whisper_log_mel(wav)

        self.assertEqual(ours.shape, ref.shape)
        max_diff = float(np.max(np.abs(ours - ref)))
        self.assertLess(max_diff, 1e-2)

    def test_pcm16le_conversion_and_heuristic_fallback(self) -> None:
        # 0.8s speech followed by 0.4s near-silence -> complete
        t = np.arange(int(0.8 * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
        speech = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        tail = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
        full = np.concatenate([speech, tail])
        pcm = (np.clip(full, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

        recovered = pcm16le_bytes_to_float32(pcm)
        self.assertEqual(recovered.size, full.size)

        with tempfile.TemporaryDirectory() as tmpdir:
            detector = SmartTurnDetector(
                model_path=Path(tmpdir) / "missing.onnx",
                allow_background_download=False,
            )
            self.assertFalse(detector.is_model_ready())
            pred = detector.predict(recovered)
            self.assertEqual(pred.backend, "heuristic_fallback")
            self.assertTrue(pred.complete)
            self.assertGreaterEqual(pred.probability, 0.5)

            # 4s leading silence + 1s speech + 0.5s AGC floor (0.012) must still predict complete (no 2s stall)
            rng = np.random.default_rng(7)
            lead_silence = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
            active_speech = (0.22 * np.sin(2.0 * np.pi * 240.0 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
            agc_tail = (rng.standard_normal(int(0.5 * SAMPLE_RATE)) * 0.012).astype(np.float32)
            padded_clip = np.concatenate([lead_silence, active_speech, agc_tail])
            pred_padded = detector.predict(padded_clip)
            self.assertEqual(pred_padded.backend, "heuristic_fallback")
            self.assertTrue(pred_padded.complete)

    def test_download_weights_sync_falls_back_across_candidates(self) -> None:
        import hashlib

        payload = b"O" * 1_100_000
        payload_sha = hashlib.sha256(payload).hexdigest()

        class _Resp:
            def __init__(self, data: bytes, url: str) -> None:
                self._data = data
                self._url = url

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def geturl(self) -> str:
                return self._url

            def read(self, _limit: int = -1) -> bytes:
                return self._data

        seen_urls: list[str] = []

        def fake_urlopen(req, timeout=25.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            seen_urls.append(url)
            if "v3.2-cpu" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return _Resp(payload, url)

        # Singleton must never auto-download unpinned legacy weights in background
        self.assertFalse(smart_turn_detector.allow_background_download)

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "smart_turn" / "smart-turn-v3.2-cpu.onnx"
            detector = SmartTurnDetector(model_path=target, allow_background_download=False)
            # Without pinned SHA-256 -> fail-closed
            self.assertFalse(detector.download_weights_sync(timeout=5.0))
            self.assertFalse(target.exists())

            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                ok = detector.download_weights_sync(timeout=5.0, expected_sha256=payload_sha)
            self.assertTrue(ok)
            self.assertTrue(target.exists())
            self.assertEqual(target.stat().st_size, 1_100_000)
            self.assertEqual(len(seen_urls), 2)

    def test_download_weights_sync_rejects_oversized_payload(self) -> None:
        class _BoundedResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, limit: int = -1) -> bytes:
                size = 2048 if limit < 0 else limit
                return b"X" * size

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "smart_turn" / "smart-turn-v3.2-cpu.onnx"
            detector = SmartTurnDetector(model_path=target, allow_background_download=False)
            self.assertGreater(MAX_ONNX_BYTES, 1024)
            with patch("app.services.turn_detector.MAX_ONNX_BYTES", 1024), patch(
                "app.services.turn_detector.MIN_ONNX_BYTES", 16
            ), patch("urllib.request.urlopen", return_value=_BoundedResp()):
                ok = detector.download_weights_sync(timeout=5.0, expected_sha256="a" * 64)
            self.assertFalse(ok)
            self.assertFalse(target.exists())

    def test_onnx_logits_and_probability_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_path = Path(tmpdir) / "smart-turn.onnx"
            dummy_path.write_bytes(b"placeholder")
            detector = SmartTurnDetector(model_path=dummy_path, allow_background_download=False)

            wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
            fake_logits = _FakeSession("logits", np.array([[2.2]], dtype=np.float32))
            with patch.object(detector, "_ensure_session", return_value=fake_logits):
                pred = detector.predict(wav)
            self.assertEqual(fake_logits.last_shape, (1, 80, 800))
            self.assertEqual(pred.backend, "smart_turn_onnx")
            self.assertTrue(pred.complete)
            self.assertAlmostEqual(pred.probability, 0.9002, places=3)

            fake_prob = _FakeSession("logits", np.array([[0.22]], dtype=np.float32))
            with patch.object(detector, "_ensure_session", return_value=fake_prob):
                pred2 = detector.predict(wav)
            self.assertEqual(pred2.backend, "smart_turn_onnx")
            self.assertFalse(pred2.complete)
            self.assertAlmostEqual(pred2.probability, 0.22, places=3)

    def test_turn_check_endpoint_status_and_metrics(self) -> None:
        pcm = (np.zeros(SAMPLE_RATE, dtype="<i2")).tobytes()

        res_empty = self.client.post("/api/voice/turn-check", content=b"")
        self.assertEqual(res_empty.status_code, 400)

        res_huge = self.client.post("/api/voice/turn-check", content=b"\x00" * (MAX_PCM_BYTES + 2))
        self.assertEqual(res_huge.status_code, 413)

        fake = _FakeSession("logits", np.array([[-1.5]], dtype=np.float32))
        with patch.object(smart_turn_detector, "_ensure_session", return_value=fake), patch.object(
            smart_turn_detector, "is_model_ready", return_value=True
        ):
            res = self.client.post("/api/voice/turn-check", content=pcm)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertFalse(body["complete"])
            self.assertEqual(body["backend"], "smart_turn_onnx")
            self.assertAlmostEqual(body["duration_ms"], 1000.0, places=1)

            with patch("app.services.qwen_tts.qwen_manager.QwenTTSManager.ping_worker") as mock_ping:
                mock_ping.return_value = {"status": "offline", "url": "http://127.0.0.1:8005"}
                status_res = self.client.get("/api/voice/status")
                self.assertEqual(status_res.status_code, 200)
                self.assertTrue(status_res.json()["smart_turn_available"])

        metrics_res = self.client.get("/api/metrics")
        self.assertEqual(metrics_res.status_code, 200)
        turn_metrics = metrics_res.json()["turn_taking"]
        self.assertEqual(turn_metrics["checks_total"], 1)
        self.assertEqual(turn_metrics["held_count"], 1)
        self.assertEqual(turn_metrics["onnx_count"], 1)

    def test_duplex_turn_nano_6s_mel_3class_priority_smtc_and_unload(self) -> None:
        short = np.sin(2.0 * np.pi * 440.0 * np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32) * 0.25
        feats_6s = compute_whisper_log_mel(
            short,
            max_seconds=DUPLEX_TURN_WINDOW_SECONDS,
            nb_max_frames=DUPLEX_TURN_MAX_FRAMES,
        )
        self.assertEqual(feats_6s.shape, (1, 80, 600))
        self.assertEqual(feats_6s.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(feats_6s)))

        long_audio = np.zeros(SAMPLE_RATE * 9, dtype=np.float32)
        long_audio[-SAMPLE_RATE:] = short
        feats_6s_long = compute_whisper_log_mel(
            long_audio,
            max_seconds=DUPLEX_TURN_WINDOW_SECONDS,
            nb_max_frames=DUPLEX_TURN_MAX_FRAMES,
        )
        np.testing.assert_allclose(feats_6s_long, feats_6s, rtol=1e-5, atol=1e-5)

        with tempfile.TemporaryDirectory() as tmpdir:
            wdir = Path(tmpdir)
            duplex_path = wdir / "duplex_turn" / "duplexturn_nano_eou_int8.onnx"
            legacy_path = wdir / "smart_turn" / "smart-turn-v3.2-cpu.onnx"
            legacy_path.parent.mkdir(parents=True, exist_ok=True)
            legacy_path.write_bytes(b"legacy-smart-turn")

            with patch.object(app_config, "get_weights_dir", return_value=wdir), patch.object(
                app_config, "get_weights_search_roots", return_value=[wdir]
            ):
                detector = SmartTurnDetector(allow_background_download=False)
                # Without DuplexTurn Nano, legacy Smart Turn v3 is selected
                self.assertTrue(detector.is_model_ready())
                self.assertEqual(detector.active_backend_name(), "smart_turn_onnx")

                # Once DuplexTurn Nano is installed, it takes priority over Smart Turn v3
                duplex_path.parent.mkdir(parents=True, exist_ok=True)
                duplex_path.write_bytes(b"duplex-turn-nano")
                self.assertEqual(detector.active_backend_name(), "duplex_turn_nano_onnx")

                # 3-class EoU logits: [complete=0.45, hold=0.0, filler=-1.0] -> softmax[0] ~= 0.54
                fake_duplex = _FakeSession(
                    "eou_logits",
                    np.array([[0.45, 0.0, -1.0]], dtype=np.float32),
                    input_name="mel",
                    input_shape=[1, 80, 600],
                )
                with patch("onnxruntime.InferenceSession", return_value=fake_duplex):
                    pred_quiet = detector.predict(short, threshold=0.5, media_playing=False)
                    pred_media = detector.predict(short, threshold=0.5, media_playing=True)

                self.assertEqual(fake_duplex.last_shape, (1, 80, 600))
                self.assertEqual(pred_quiet.backend, "duplex_turn_nano_onnx")
                self.assertTrue(pred_quiet.complete)
                self.assertGreater(pred_quiet.probability, 0.5)
                self.assertLess(pred_quiet.probability, 0.6)

                # Under SMTC media_playing=True, threshold rises to 0.64 -> same ~0.54 prob is held
                self.assertEqual(pred_media.backend, "duplex_turn_nano_onnx")
                self.assertTrue(pred_media.media_calibrated)
                self.assertAlmostEqual(pred_media.threshold, 0.5 + MEDIA_PLAYING_THRESHOLD_BOOST, places=3)
                self.assertEqual(pred_media.recommended_hold_ms, MEDIA_PLAYING_HOLD_MS)
                self.assertFalse(pred_media.complete)

                # unload() releases active session cleanly
                self.assertTrue(detector.unload())
                self.assertFalse(detector.unload())

                # Removing both models falls back cleanly to heuristic_fallback
                duplex_path.unlink()
                legacy_path.unlink()
                self.assertFalse(detector.is_model_ready())
                self.assertEqual(detector.active_backend_name(), "heuristic_fallback")
                pred_fb = detector.predict(short)
                self.assertEqual(pred_fb.backend, "heuristic_fallback")

        # Voice status & metrics recognize duplex_turn_nano_onnx
        pcm = (np.zeros(SAMPLE_RATE, dtype="<i2")).tobytes()
        fake_duplex_http = _FakeSession(
            "eou_logits",
            np.array([[2.5, -1.0, -2.0]], dtype=np.float32),
            input_name="mel",
            input_shape=[1, 80, 600],
        )
        with patch.object(smart_turn_detector, "_ensure_session", return_value=fake_duplex_http), patch.object(
            smart_turn_detector, "is_model_ready", return_value=True
        ), patch.object(
            smart_turn_detector, "active_backend_name", return_value="duplex_turn_nano_onnx"
        ), patch("app.services.qwen_tts.qwen_manager.QwenTTSManager.ping_worker") as mock_ping:
            mock_ping.return_value = {"status": "offline", "url": "http://127.0.0.1:8005"}
            res = self.client.post("/api/voice/turn-check", content=pcm)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["backend"], "duplex_turn_nano_onnx")
            self.assertTrue(res.json()["complete"])

            st = self.client.get("/api/voice/status")
            self.assertEqual(st.status_code, 200)
            self.assertTrue(st.json()["smart_turn_available"])
            self.assertEqual(st.json()["turn_detector_backend"], "duplex_turn_nano_onnx")

        metrics_res = self.client.get("/api/metrics")
        self.assertEqual(metrics_res.json()["turn_taking"]["onnx_count"], 1)


if __name__ == "__main__":
    unittest.main()
