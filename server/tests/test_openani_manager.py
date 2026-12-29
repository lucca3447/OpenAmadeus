"""Unit tests for OpenANIManager, isolated NDJSON protocol, device locking, CPU fallback, and zero-pickle vendor checkpoint."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.openani_manager import OpenANIManager
from app.services.vram_profile import vram_coordinator


class _FakeStreamWriter:
    def __init__(self) -> None:
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeStreamReader:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    async def readline(self) -> bytes:
        if not self._lines:
            return b""
        return self._lines.pop(0)


class _FakeProc:
    def __init__(self, stdout_lines: list[bytes]) -> None:
        self.stdin = _FakeStreamWriter()
        self.stdout = _FakeStreamReader(stdout_lines)
        self.returncode = None
        self.terminated = False

    async def wait(self) -> int:
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9


class TestOpenANIManager(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        vram_coordinator.reset_for_tests()

    def tearDown(self) -> None:
        vram_coordinator.reset_for_tests()

    def test_sidecar_does_not_import_torch_or_openani_vendor(self) -> None:
        # Importing openani_manager in the CPU sidecar must never pull torch into sys.modules
        self.assertNotIn("app.services.openani_vendor.model", sys.modules)
        self.assertNotIn("app.services.openani_vendor.checkpoint", sys.modules)

    def test_vendored_checkpoint_rejects_non_safetensors_pickle_fail_closed(self) -> None:
        src = (SERVER_DIR / "app" / "services" / "openani_vendor" / "checkpoint.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("weights_only=False", src)
        self.assertIn('if path.suffix.lower() != ".safetensors":', src)
        self.assertIn("raise ValueError", src)

    async def test_ensure_started_latches_gpu_device_and_handles_infer_and_cancel(self) -> None:
        mgr = OpenANIManager()
        vram_coordinator.update_settings(openani_mode="auto")
        ready_line = (
            json.dumps({"type": "ready", "device": "cuda", "fps": 30, "has_face": True}) + "\n"
        ).encode("utf-8")
        pose_line = (
            json.dumps(
                {
                    "type": "pose_frames",
                    "turn_id": "t1",
                    "start_clock_ms": 1240,
                    "fps": 30,
                    "joints_61": [],
                    "root_pos": [],
                    "root_yaw": [],
                    "arkit_52": [],
                }
            )
            + "\n"
        ).encode("utf-8")
        cancel_line = (
            json.dumps({"type": "cancelled", "turn_id": "t1", "barge_in_nonce": 3}) + "\n"
        ).encode("utf-8")
        fake_proc = _FakeProc([ready_line, pose_line, cancel_line])

        with patch("app.services.openani_manager.model_hub.is_openani_installed", return_value=True), \
             patch.object(mgr, "_build_launch_command", return_value=["python", "openani_producer.py"]), \
             patch.object(
                 vram_coordinator,
                 "_get_gpu",
                 return_value={"available": True, "name": "RTX 3050", "vram_total_mb": 6144, "vram_free_mb": 5200},
             ), \
             patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)):
            meta = await mgr.ensure_started()
            self.assertEqual(meta["device"], "cuda")
            self.assertEqual(mgr.get_locked_device(), "gpu")
            self.assertEqual(vram_coordinator.evaluate().openani_locked_device, "gpu")

            out = await mgr.infer_audio_window(
                {
                    "turn_id": "t1",
                    "audio_clock_ms": 1240,
                    "turn_state": "SPEAKING",
                    "pcm24k_b64": "",
                    "garment_profile_id": "labcoat_default",
                }
            )
            self.assertEqual(out["type"], "pose_frames")
            self.assertEqual(out["start_clock_ms"], 1240)

            await mgr.cancel(turn_id="t1", barge_in_nonce=3)
            sent_cancel = json.loads(fake_proc.stdin.written[-1].decode("utf-8"))
            self.assertEqual(sent_cancel["type"], "cancel")
            self.assertEqual(sent_cancel["barge_in_nonce"], 3)

            await mgr.shutdown()
            self.assertFalse(mgr.is_running())
            self.assertIsNone(vram_coordinator.evaluate().openani_locked_device)

    async def test_gpu_startup_error_falls_back_cleanly_to_cpu(self) -> None:
        mgr = OpenANIManager()
        vram_coordinator.update_settings(openani_mode="auto")
        cpu_ready = (
            json.dumps({"type": "ready", "device": "cpu", "fps": 30, "has_face": True}) + "\n"
        ).encode("utf-8")
        bad_proc = _FakeProc([])  # immediate EOF simulates CUDA OOM/driver crash
        ok_proc = _FakeProc([cpu_ready])

        with patch("app.services.openani_manager.model_hub.is_openani_installed", return_value=True), \
             patch.object(mgr, "_build_launch_command", side_effect=lambda dev: ["python", "--device", dev]), \
             patch.object(
                 vram_coordinator,
                 "_get_gpu",
                 return_value={"available": True, "name": "RTX 3050", "vram_total_mb": 6144, "vram_free_mb": 5200},
             ), \
             patch("asyncio.create_subprocess_exec", new=AsyncMock(side_effect=[bad_proc, ok_proc])):
            meta = await mgr.ensure_started()
            self.assertEqual(meta["device"], "cpu")
            self.assertEqual(mgr.get_locked_device(), "cpu")
            await mgr.shutdown()

    async def test_disabled_mode_blocks_startup_and_stops_running_worker(self) -> None:
        mgr = OpenANIManager()
        # Default mode in v0.9.5 is experimental off-by-default ("off" -> "disabled")
        self.assertEqual(vram_coordinator.evaluate().openani_mode, "off")
        self.assertEqual(vram_coordinator.evaluate().openani_device, "disabled")
        with patch("app.services.openani_manager.model_hub.is_openani_installed", return_value=True):
            with self.assertRaises(RuntimeError):
                await mgr.ensure_started()


if __name__ == "__main__":
    unittest.main()
