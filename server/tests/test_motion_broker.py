"""Unit tests for server/app/services/motion_broker.py."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import sys
import unittest

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.motion_broker import MotionBroker


class _FakeOpenAni:
    def __init__(self, active: bool = False) -> None:
        self.active = active
        self.cancelled: list[tuple[str, int]] = []

    def status_snapshot(self):
        return {
            "installed": self.active,
            "running": self.active,
            "mode": "cpu" if self.active else "off",
            "recommended_device": "cpu" if self.active else "disabled",
            "locked_device": "cpu" if self.active else None,
        }

    async def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        self.cancelled.append((turn_id, barge_in_nonce))

    async def infer_audio_window(self, msg):
        return {
            "type": "pose_frames",
            "turn_id": msg.get("turn_id", ""),
            "start_clock_ms": msg.get("audio_clock_ms", 0),
            "fps": 30,
            "joints_61": [[[0, 0, 0, 1]] * 61],
            "arkit_52": [[0.0] * 52],
        }


class _FakeWav2Arkit:
    def __init__(self, installed: bool = True) -> None:
        self.installed = installed
        self.loaded = False
        self.unload_count = 0
        self.cancelled: list[tuple[str, int]] = []

    def is_installed(self) -> bool:
        return self.installed

    def status_snapshot(self):
        return {
            "provider": "wav2arkit_cpu",
            "installed": self.installed,
            "loaded": self.loaded,
            "running": self.loaded,
            "face_only": True,
            "arkit_order": "alphabetical",
            "fps": 30,
        }

    def unload(self) -> None:
        self.loaded = False
        self.unload_count += 1

    def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        self.cancelled.append((turn_id, barge_in_nonce))

    def infer_pcm24k_b64(self, pcm24k_b64: str, *, turn_id: str | None = None):
        _ = turn_id
        self.loaded = True
        return [[0.5 if i == 24 else 0.0 for i in range(52)] for _ in range(5)]


class TestMotionBroker(unittest.TestCase):
    def test_routes_to_wav2arkit_face_only_when_openani_off(self) -> None:
        oa = _FakeOpenAni(active=False)
        w2a = _FakeWav2Arkit(installed=True)
        broker = MotionBroker(openani=oa, wav2arkit=w2a)

        st = broker.status_snapshot()
        self.assertEqual(st["active_provider"], "wav2arkit_cpu")
        self.assertTrue(st["installed"])
        self.assertTrue(st["face_only"])
        self.assertEqual(st["arkit_order"], "alphabetical")

        pcm_b64 = base64.b64encode(np.zeros(3840, dtype="<i2").tobytes()).decode("ascii")
        res = asyncio.run(
            broker.infer_audio_window(
                {"type": "audio_window", "turn_id": "t1", "audio_clock_ms": 120.0, "pcm24k_b64": pcm_b64}
            )
        )
        self.assertEqual(res["type"], "pose_frames")
        self.assertEqual(res["provider"], "wav2arkit_cpu")
        self.assertTrue(res["face_only"])
        self.assertEqual(res["arkit_order"], "alphabetical")
        self.assertNotIn("joints_61", res)
        self.assertEqual(len(res["arkit_52"]), 5)
        self.assertEqual(res["arkit_52"][0][24], 0.5)

    def test_openani_installed_but_off_does_not_steal_priority_from_wav2arkit(self) -> None:
        class _InstalledOffOpenAni(_FakeOpenAni):
            def status_snapshot(self):
                return {
                    "installed": True,
                    "running": False,
                    "mode": "off",
                    "recommended_device": "disabled",
                    "locked_device": None,
                }

        broker = MotionBroker(openani=_InstalledOffOpenAni(), wav2arkit=_FakeWav2Arkit(installed=True))
        st = broker.status_snapshot()
        self.assertEqual(st["active_provider"], "wav2arkit_cpu")
        self.assertTrue(st["face_only"])

    def test_routes_to_openani_when_enabled_and_wav2arkit_absent(self) -> None:
        oa = _FakeOpenAni(active=True)
        w2a = _FakeWav2Arkit(installed=False)
        broker = MotionBroker(openani=oa, wav2arkit=w2a, gpu_endpoint_resolver=lambda: ("", ""))

        st = broker.status_snapshot()
        self.assertEqual(st["active_provider"], "openani_1")
        self.assertFalse(st["face_only"])
        self.assertEqual(st["arkit_order"], "apple")

        res = asyncio.run(broker.infer_audio_window({"type": "audio_window", "turn_id": "t2", "audio_clock_ms": 0}))
        self.assertEqual(res["provider"], "openani_1")
        self.assertFalse(res["face_only"])
        self.assertIn("joints_61", res)

    def test_wav2arkit_beats_openani_experimental_by_priority(self) -> None:
        oa = _FakeOpenAni(active=True)
        w2a = _FakeWav2Arkit(installed=True)
        broker = MotionBroker(openani=oa, wav2arkit=w2a, gpu_endpoint_resolver=lambda: ("", ""))

        st = broker.status_snapshot()
        self.assertEqual(st["active_provider"], "wav2arkit_cpu")
        self.assertTrue(st["face_only"])

    def test_gpu_face3d_and_vrm_inactive_unload_wav2arkit(self) -> None:
        oa = _FakeOpenAni(active=False)
        w2a = _FakeWav2Arkit(installed=True)
        broker = MotionBroker(openani=oa, wav2arkit=w2a, gpu_endpoint_resolver=lambda: ("", ""))

        broker.set_gpu_face3d_active(True)
        self.assertEqual(w2a.unload_count, 1)
        self.assertEqual(broker.resolve_active_provider(), "face3d_lam")

        broker.set_gpu_face3d_active(False)
        self.assertEqual(broker.resolve_active_provider(), "wav2arkit_cpu")

        broker.on_vrm_inactive()
        self.assertEqual(w2a.unload_count, 2)

    def test_cancel_forwards_to_both_and_none_provider_errors_cleanly(self) -> None:
        oa = _FakeOpenAni(active=False)
        w2a = _FakeWav2Arkit(installed=False)
        broker = MotionBroker(openani=oa, wav2arkit=w2a)

        self.assertEqual(broker.status_snapshot()["active_provider"], "none")
        asyncio.run(broker.cancel(turn_id="t9", barge_in_nonce=7))
        self.assertEqual(oa.cancelled, [("t9", 7)])
        self.assertEqual(w2a.cancelled, [("t9", 7)])

        res = asyncio.run(broker.infer_audio_window({"type": "audio_window"}))
        self.assertEqual(res["type"], "error")
        self.assertEqual(res["active_provider"], "none")


if __name__ == "__main__":
    unittest.main()
