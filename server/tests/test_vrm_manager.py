"""Unit tests for local .vrm/.vrma storage, GLB validation, and path-traversal protection."""

from __future__ import annotations

import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.core import config
from app.services import vrm_manager


def _make_fake_glb(payload_bytes: int = 32) -> bytes:
    total = 12 + payload_bytes
    return b"glTF" + struct.pack("<II", 2, total) + (b"\x00" * payload_bytes)


class TestVrmManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="amadeus_vrm_test_"))
        self._patcher = mock.patch.object(config, "VRM_AVATARS_DIR", self._tmp / "vrm")
        self._patcher.start()

    def tearDown(self) -> None:
        self._patcher.stop()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_validate_glb_header_accepts_v2_and_rejects_invalid(self) -> None:
        vrm_manager.validate_glb_header(_make_fake_glb())
        with self.assertRaises(ValueError):
            vrm_manager.validate_glb_header(b"short")
        with self.assertRaises(ValueError):
            vrm_manager.validate_glb_header(b"PNG!" + struct.pack("<II", 2, 24))
        with self.assertRaises(ValueError):
            vrm_manager.validate_glb_header(b"glTF" + struct.pack("<II", 1, 24))
        with self.assertRaises(ValueError):
            vrm_manager.validate_glb_header(b"glTF" + struct.pack("<II", 2, 4))

    def test_classify_upload_handles_unicode_and_rejects_bad_extensions(self) -> None:
        kind, ext, display, max_b = vrm_manager.classify_vrm_upload("%E7%89%A7%E7%80%AC.vrm")
        self.assertEqual(kind, "models")
        self.assertEqual(ext, ".vrm")
        self.assertEqual(display, "牧瀬.vrm")
        self.assertEqual(max_b, vrm_manager.MAX_VRM_BYTES)

        kind_a, ext_a, _, max_a = vrm_manager.classify_vrm_upload("../evil/idle_wave.VRMA")
        self.assertEqual(kind_a, "animations")
        self.assertEqual(ext_a, ".vrma")
        self.assertEqual(max_a, vrm_manager.MAX_VRMA_BYTES)

        for bad in ("avatar.glb", "script.js", "model.vrm.exe", ""):
            with self.assertRaises(ValueError):
                vrm_manager.classify_vrm_upload(bad)

    def test_import_activate_resolve_and_delete_roundtrip(self) -> None:
        raw_vrm = self._tmp / "in_model.vrm"
        raw_vrm.write_bytes(_make_fake_glb(64))
        res_m = vrm_manager.register_uploaded_asset("models", ".vrm", raw_vrm, "牧瀬紅莉栖.vrm", 76)
        model_id = res_m["imported_id"]
        model_file = res_m["filename"]
        self.assertEqual(res_m["status"]["active_model_id"], model_id)
        self.assertEqual(len(res_m["status"]["models"]), 1)

        resolved = vrm_manager.resolve_vrm_asset_file("models", model_file)
        self.assertIsNotNone(resolved)
        self.assertTrue(resolved.is_file())

        # Path traversal & wrong extension must be rejected
        self.assertIsNone(vrm_manager.resolve_vrm_asset_file("models", f"../{model_file}"))
        self.assertIsNone(vrm_manager.resolve_vrm_asset_file("animations", model_file))
        self.assertIsNone(vrm_manager.resolve_vrm_asset_file("unknown", model_file))

        # Import VRMA clip and clear active animation
        raw_vrma = self._tmp / "in_idle.vrma"
        raw_vrma.write_bytes(_make_fake_glb(48))
        res_a = vrm_manager.register_uploaded_asset("animations", ".vrma", raw_vrma, "idle.vrma", 60)
        anim_id = res_a["imported_id"]
        self.assertEqual(res_a["status"]["active_animation_id"], anim_id)

        cleared = vrm_manager.set_active_vrm_assets(animation_id=None, update_animation=True)
        self.assertIsNone(cleared["active_animation_id"])
        self.assertEqual(cleared["active_model_id"], model_id)

        # Delete model clears active_model_id and removes file
        after_del = vrm_manager.delete_vrm_asset("models", model_id)
        self.assertIsNone(after_del["active_model_id"])
        self.assertEqual(len(after_del["models"]), 0)
        self.assertIsNone(vrm_manager.resolve_vrm_asset_file("models", model_file))


if __name__ == "__main__":
    unittest.main()
