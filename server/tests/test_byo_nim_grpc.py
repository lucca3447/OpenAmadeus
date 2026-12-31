"""Unit tests for isolated BYO-NIM gRPC client and desktop requirements purity."""

from __future__ import annotations

import base64
from pathlib import Path
import re
import sys
import unittest

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gpu_worker.modules.byo_nim_grpc import ByoNimGrpcClient, DEFAULT_NIM_TARGET  # noqa: E402
from gpu_worker.modules.face3d import APPLE_ARKIT_52_ORDER  # noqa: E402


class TestByoNimGrpcClient(unittest.TestCase):
    def test_01_process_audio_stream_translates_named_and_vector_frames(self) -> None:
        captured_requests: list[dict] = []

        def _fake_stream(req_iter):
            for req in req_iter:
                captured_requests.append(req)
            yield {"blendshapes": {"jawOpen": 0.65, "mouthSmileLeft": 0.4, "tongueOut": 0.1}}
            yield [0.2 if i == 0 else 0.0 for i in range(52)]

        client = ByoNimGrpcClient(target=DEFAULT_NIM_TARGET, stream_callable=_fake_stream)
        pcm_24k = np.zeros(3840, dtype="<i2").tobytes()
        pcm_b64 = base64.b64encode(pcm_24k).decode("ascii")

        packet = client.process_audio_window(pcm_b64, turn_id="turn_nim", start_clock_ms=320.0)
        self.assertEqual(len(captured_requests), 1)
        self.assertEqual(captured_requests[0]["sample_rate"], 16000)
        # 3840 samples @ 24 kHz -> 2560 samples @ 16 kHz = 5120 bytes PCM16
        self.assertEqual(len(captured_requests[0]["audio_bytes"]), 5120)

        self.assertEqual(packet["type"], "pose_frames")
        self.assertEqual(packet["provider"], "byo_nim")
        self.assertTrue(packet["face_only"])
        self.assertEqual(packet["turn_id"], "turn_nim")
        self.assertEqual(packet["start_clock_ms"], 320.0)
        self.assertEqual(packet["fps"], 30)
        self.assertEqual(packet["arkit_order"], "apple")
        self.assertEqual(len(packet["arkit_52"]), 2)

        jaw_idx = APPLE_ARKIT_52_ORDER.index("jawOpen")
        smile_idx = APPLE_ARKIT_52_ORDER.index("mouthSmileLeft")
        tongue_idx = APPLE_ARKIT_52_ORDER.index("tongueOut")
        self.assertAlmostEqual(packet["arkit_52"][0][jaw_idx], 0.65, places=5)
        self.assertAlmostEqual(packet["arkit_52"][0][smile_idx], 0.4, places=5)
        self.assertAlmostEqual(packet["arkit_52"][0][tongue_idx], 0.1, places=5)
        self.assertAlmostEqual(packet["arkit_52"][1][0], 0.2, places=5)

    def test_02_desktop_requirements_has_no_grpcio_or_torch_and_byo_nim_is_pinned(self) -> None:
        desktop_reqs = (SERVER_DIR / "requirements-desktop.txt").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"^\s*grpcio\b", desktop_reqs, re.M | re.I),
            "grpcio must NEVER be added to server/requirements-desktop.txt",
        )
        self.assertIsNone(
            re.search(r"^\s*torch\b", desktop_reqs, re.M | re.I),
            "torch must NEVER be added to server/requirements-desktop.txt",
        )

        byo_nim_reqs = SERVER_DIR / "gpu_worker" / "requirements-byo-nim.txt"
        self.assertTrue(byo_nim_reqs.is_file(), "Missing server/gpu_worker/requirements-byo-nim.txt")
        lines = [
            ln.split("#", 1)[0].strip()
            for ln in byo_nim_reqs.read_text(encoding="utf-8").splitlines()
            if ln.split("#", 1)[0].strip()
        ]
        self.assertGreaterEqual(len(lines), 2)
        for ln in lines:
            self.assertIn("==", ln, f"Unpinned dependency in requirements-byo-nim.txt: {ln}")
        self.assertTrue(any(ln.startswith("grpcio==") for ln in lines))


if __name__ == "__main__":
    unittest.main()
