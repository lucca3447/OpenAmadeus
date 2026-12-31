"""Unit tests for LAM_Audio2Expression face3d module, zero-pickle/tar safety,
channel-by-channel ARKit-52 permutation, fractional frame accumulator, and MotionBroker WS bridge.
"""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gpu_worker.modules.face3d import (  # noqa: E402
    APPLE_ARKIT_52_ORDER,
    FractionalFrameAccumulator,
    LAM_ARKIT_52_ORDER,
    LAM_TO_APPLE_INDEX,
    extract_lam_tar_safe,
    load_lam_state_dict_safe,
    permute_lam_to_apple,
)
from app.services.motion_broker import MotionBroker, http_to_ws_motion_url  # noqa: E402


class _FakeOpenAni:
    def status_snapshot(self):
        return {
            "installed": False,
            "running": False,
            "mode": "off",
            "recommended_device": "disabled",
            "locked_device": None,
        }

    async def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        return None


class _FakeWav2Arkit:
    def __init__(self, installed: bool = True) -> None:
        self.installed = installed
        self.unload_count = 0
        self.calls = 0

    def is_installed(self) -> bool:
        return self.installed

    def status_snapshot(self):
        return {
            "provider": "wav2arkit_cpu",
            "installed": self.installed,
            "loaded": False,
            "running": False,
            "face_only": True,
            "arkit_order": "alphabetical",
            "fps": 30,
        }

    def unload(self) -> None:
        self.unload_count += 1

    def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        return None

    def infer_pcm24k_b64(self, pcm24k_b64: str, *, turn_id: str | None = None):
        _ = (pcm24k_b64, turn_id)
        self.calls += 1
        return [[0.33 if i == 24 else 0.0 for i in range(52)] for _ in range(5)]


class _FakeUpstreamWs:
    def __init__(self, responses: list[dict] | None = None, *, fail_on_recv: Exception | None = None) -> None:
        self.closed = False
        self.sent: list[dict] = []
        self._responses = list(responses or [])
        self._fail_on_recv = fail_on_recv

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    async def receive_json(self, *, timeout: float = 1.5) -> dict:
        _ = timeout
        if self._fail_on_recv is not None:
            raise self._fail_on_recv
        if not self._responses:
            raise asyncio.TimeoutError("simulated upstream timeout")
        return self._responses.pop(0)

    async def close(self) -> None:
        self.closed = True


class TestFace3DAndWsBridge(unittest.TestCase):
    def test_01_lam_to_apple_arkit52_permutation_channel_by_channel(self) -> None:
        self.assertEqual(len(LAM_ARKIT_52_ORDER), 52)
        self.assertEqual(len(APPLE_ARKIT_52_ORDER), 52)
        self.assertEqual(set(LAM_ARKIT_52_ORDER), set(APPLE_ARKIT_52_ORDER))
        self.assertEqual(len(LAM_TO_APPLE_INDEX), 52)

        # Assign unique deterministic value per LAM channel
        lam_frame = np.arange(1, 53, dtype=np.float32) / 100.0
        apple_frame = permute_lam_to_apple(lam_frame)
        self.assertEqual(apple_frame.shape, (52,))

        # Validate key channels explicitly by name
        for ch in ("jawOpen", "browInnerUp", "mouthSmileLeft", "tongueOut", "eyeBlinkLeft", "cheekPuff"):
            lam_idx = LAM_ARKIT_52_ORDER.index(ch)
            apple_idx = APPLE_ARKIT_52_ORDER.index(ch)
            self.assertAlmostEqual(
                float(apple_frame[apple_idx]),
                float(lam_frame[lam_idx]),
                places=6,
                msg=f"Channel {ch} misaligned: LAM[{lam_idx}] != Apple[{apple_idx}]",
            )

        # Batch [T, 52] preserves time axis
        batch = np.stack([lam_frame, lam_frame * 2.0], axis=0)
        batch_out = permute_lam_to_apple(batch)
        self.assertEqual(batch_out.shape, (2, 52))
        self.assertAlmostEqual(
            float(batch_out[1, APPLE_ARKIT_52_ORDER.index("jawOpen")]),
            float(lam_frame[LAM_ARKIT_52_ORDER.index("jawOpen")] * 2.0),
            places=6,
        )

    def test_02_fractional_frame_accumulator_zero_drift_and_reset(self) -> None:
        acc = FractionalFrameAccumulator(fps=30, sample_rate=16000)
        # 25 chunks of 160 ms @ 16 kHz (2560 samples each) = 4.000 s exact = 120 frames exact
        emitted = [acc.next_frame_count(2560, turn_id="turn_a") for _ in range(25)]
        self.assertEqual(sum(emitted), 120, f"Expected 120 frames (0 ms drift), got {sum(emitted)}")
        # Every chunk produces either 4 or 5 frames (4.8 avg)
        self.assertTrue(all(f in (4, 5) for f in emitted))

        # Switching turn_id resets accumulator cleanly
        first_new = acc.next_frame_count(2560, turn_id="turn_b")
        self.assertEqual(first_new, 5)
        self.assertEqual(acc.total_samples_16k, 2560)
        self.assertEqual(acc.emitted_frames, 5)

        # Explicit barge-in reset clears state
        acc.reset()
        self.assertIsNone(acc.turn_id)
        self.assertEqual(acc.total_samples_16k, 0)
        self.assertEqual(acc.emitted_frames, 0)

    def test_03_tar_path_traversal_and_weights_only_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Path traversal archive (../escape.pth) must be rejected fail-closed
            bad_tar = root / "evil.tar"
            with tarfile.open(bad_tar, "w") as tf:
                info = tarfile.TarInfo(name="../escape.pth")
                payload = b"evil"
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                extract_lam_tar_safe(bad_tar, root / "out_bad")

            # 2. Symlink member must be rejected fail-closed
            sym_tar = root / "sym.tar"
            with tarfile.open(sym_tar, "w") as tf:
                info = tarfile.TarInfo(name="link.pth")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            with self.assertRaises(ValueError):
                extract_lam_tar_safe(sym_tar, root / "out_sym")

            # 3. Real Colab nested .tar layout (config json + pretrained_models/lam_audio2exp_streaming.tar)
            good_tar = root / "LAM_audio2exp_streaming.tar"
            with tarfile.open(good_tar, "w") as tf:
                cfg_info = tarfile.TarInfo(name="configs/wav2vec2_config.json")
                cfg_payload = b'{"model_type":"wav2vec2"}'
                cfg_info.size = len(cfg_payload)
                tf.addfile(cfg_info, io.BytesIO(cfg_payload))

                ckpt_info = tarfile.TarInfo(name="pretrained_models/lam_audio2exp_streaming.tar")
                ckpt_payload = b"dummy-nested-torch-state-dict-weights"
                ckpt_info.size = len(ckpt_payload)
                tf.addfile(ckpt_info, io.BytesIO(ckpt_payload))
            extracted = extract_lam_tar_safe(good_tar, root / "out_good")
            self.assertTrue(extracted.is_file())
            self.assertEqual(extracted.name, "lam_audio2exp_streaming.tar")
            self.assertTrue(extracted.resolve().is_relative_to((root / "out_good").resolve()))

            fake_torch = MagicMock()
            fake_torch.load.return_value = {"state_dict": {"module.backbone.output_proj.weight": [1.0], "module.feature_projection.weight": [2.0]}}
            sd = load_lam_state_dict_safe(extracted, torch_module=fake_torch)
            fake_torch.load.assert_called_once_with(str(extracted), map_location="cpu", weights_only=True)
            self.assertIn("output_proj.weight", sd)
            self.assertIn("feature_projection.weight", sd)

    def test_04_motion_broker_ws_bridge_bearer_and_fallback_to_wav2arkit(self) -> None:
        self.assertEqual(
            http_to_ws_motion_url("https://demo.trycloudflare.com/"),
            "wss://demo.trycloudflare.com/v1/motion/ws",
        )
        self.assertEqual(
            http_to_ws_motion_url("http://127.0.0.1:8005"),
            "ws://127.0.0.1:8005/v1/motion/ws",
        )

        captured_connect: list[tuple[str, dict]] = []
        upstream_ws = _FakeUpstreamWs(
            responses=[
                {"type": "status", "module": "face3d", "status": "ready"},
                {
                    "type": "pose_frames",
                    "provider": "face3d_lam",
                    "face_only": True,
                    "arkit_order": "apple",
                    "turn_id": "t1",
                    "start_clock_ms": 100.0,
                    "fps": 30,
                    "arkit_52": [[0.75 if i == 17 else 0.0 for i in range(52)] for _ in range(5)],
                },
            ]
        )

        async def _fake_connector(ws_url: str, headers: dict, timeout_sec: float):
            _ = timeout_sec
            captured_connect.append((ws_url, dict(headers)))
            return upstream_ws

        w2a = _FakeWav2Arkit(installed=True)
        broker = MotionBroker(
            openani=_FakeOpenAni(),
            wav2arkit=w2a,
            gpu_endpoint_resolver=lambda: ("https://demo.trycloudflare.com", "secret-bearer-xyz"),
            ws_connector=_fake_connector,
        )

        pcm_b64 = base64.b64encode(np.zeros(3840, dtype="<i2").tobytes()).decode("ascii")
        res = asyncio.run(
            broker.infer_audio_window(
                {"type": "audio_window", "turn_id": "t1", "audio_clock_ms": 100.0, "pcm24k_b64": pcm_b64}
            )
        )
        self.assertEqual(res["type"], "pose_frames")
        self.assertEqual(res["provider"], "face3d_lam")
        self.assertEqual(res["arkit_order"], "apple")
        self.assertEqual(len(captured_connect), 1)
        ws_url, headers = captured_connect[0]
        self.assertEqual(ws_url, "wss://demo.trycloudflare.com/v1/motion/ws")
        self.assertNotIn("token", ws_url)
        self.assertEqual(headers.get("Authorization"), "Bearer secret-bearer-xyz")
        self.assertEqual(w2a.calls, 0)
        self.assertGreaterEqual(w2a.unload_count, 1)

        # Cancel forwards over upstream WS
        asyncio.run(broker.cancel(turn_id="t1", barge_in_nonce=3))
        self.assertTrue(any(m.get("type") == "cancel" and m.get("barge_in_nonce") == 3 for m in upstream_ws.sent))

        # Now simulate upstream timeout/disconnect -> immediate transparent fallback to wav2arkit_cpu
        res_fb = asyncio.run(
            broker.infer_audio_window(
                {"type": "audio_window", "turn_id": "t2", "audio_clock_ms": 260.0, "pcm24k_b64": pcm_b64}
            )
        )
        self.assertEqual(res_fb["type"], "pose_frames")
        self.assertEqual(res_fb["provider"], "wav2arkit_cpu")
        self.assertEqual(res_fb["arkit_order"], "alphabetical")
        self.assertEqual(w2a.calls, 1)
        self.assertTrue(upstream_ws.closed)


if __name__ == "__main__":
    unittest.main()
