"""Unit tests for local .vrm/.vrma storage, GLB validation, and path-traversal protection."""

from __future__ import annotations

import json
import os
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


def _make_glb_with_json(payload: dict) -> bytes:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw)) % 4
    padded = raw + (b" " * pad)
    total = 12 + 8 + len(padded)
    return (
        b"glTF"
        + struct.pack("<II", 2, total)
        + struct.pack("<II", len(padded), vrm_manager.GLB_CHUNK_TYPE_JSON)
        + padded
    )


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

    def test_inspect_vrm_1_0_metadata_budget_and_arkit52(self) -> None:
        arkit_subset = list(vrm_manager.ARKIT_52_NAMES[:48])
        gltf_v1 = {
            "asset": {"version": "2.0"},
            "accessors": [{"count": 90_000}, {"count": 15_000}],
            "meshes": [
                {"primitives": [{"indices": 0, "mode": 4}, {"indices": 1, "mode": 4}]}
            ],
            "materials": [{"name": f"mat_{i}"} for i in range(6)],
            "extensions": {
                "VRMC_vrm": {
                    "specVersion": "1.0",
                    "meta": {
                        "name": "Synthetic Avatar V1",
                        "authors": ["Open Test Author"],
                        "version": "1.2",
                        "licenseUrl": "https://vrm.dev/licenses/1.0/",
                        "commercialUsage": "personalNonProfit",
                        "creditNotation": "required",
                        "allowRedistribution": False,
                        "modification": "allowModification",
                        "avatarPermission": "onlyAuthor",
                    },
                    "expressions": {
                        "preset": {"happy": {}, "blink": {}},
                        "custom": {k: {} for k in arkit_subset},
                    },
                },
                "VRMC_springBone": {
                    "springs": [
                        {"joints": [0, 1, 2, 3, 4]},
                        {"joints": [5, 6, 7]},
                    ]
                },
            },
        }
        vrm_path = self._tmp / "synth_v1.vrm"
        vrm_path.write_bytes(_make_glb_with_json(gltf_v1))

        info = vrm_manager.inspect_vrm_glb_metadata(vrm_path)
        self.assertEqual(info["spec_version"], "1.0")
        self.assertEqual(info["license"]["title"], "Synthetic Avatar V1")
        self.assertEqual(info["license"]["authors"], ["Open Test Author"])
        self.assertEqual(info["license"]["commercial_usage"], "personalNonProfit")
        self.assertEqual(info["license"]["credit_notation"], "required")
        self.assertEqual(info["license"]["redistribution"], "disallowed")

        self.assertEqual(info["arkit52"]["matched_count"], 48)
        self.assertEqual(info["arkit52"]["total"], 52)
        self.assertTrue(info["arkit52"]["has_arkit"])
        self.assertEqual(len(info["arkit52"]["missing_keys"]), 4)

        self.assertEqual(info["budget"]["triangles"], 35_000)
        self.assertEqual(info["budget"]["materials"], 6)
        self.assertEqual(info["budget"]["spring_bones"], 8)
        self.assertEqual(info["budget"]["triangles_status"], "ok")
        self.assertEqual(info["budget"]["materials_status"], "ok")
        self.assertEqual(info["budget"]["spring_bones_status"], "ok")
        self.assertEqual(info["budget"]["overall_status"], "ok")

    def test_inspect_vrm_0_0_typo_license_cycle_guard_and_warn_budget(self) -> None:
        # 180_000 indices => 60_000 tris (>55k warn), 10 mats (>8 warn), 125 spring bone nodes (>120 warn)
        nodes = [{"children": [i + 1]} if i < 124 else {"children": [0]} for i in range(125)]
        gltf_v0 = {
            "asset": {"version": "2.0"},
            "accessors": [{"count": 180_000}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "materials": [{"name": f"m{i}"} for i in range(10)],
            "nodes": nodes,
            "extensions": {
                "VRM": {
                    "meta": {
                        "title": "Synthetic V0",
                        "author": "Synth Creator",
                        "version": "0.1",
                        "licenseName": "Redistribution_Prohibited",
                        "commercialUssageName": "Disallow",
                        "allowedUserName": "OnlyAuthor",
                    },
                    "blendShapeMaster": {
                        "blendShapeGroups": [
                            {"name": "jawOpen", "presetName": "unknown"},
                            {"name": "EYEBLINKLEFT", "presetName": "unknown"},
                            {"name": "A", "presetName": "a"},
                        ]
                    },
                    "secondaryAnimation": {
                        "boneGroups": [{"bones": [0]}]
                    },
                }
            },
        }
        vrm_path = self._tmp / "synth_v0.vrm"
        vrm_path.write_bytes(_make_glb_with_json(gltf_v0))

        info = vrm_manager.inspect_vrm_glb_metadata(vrm_path)
        self.assertEqual(info["spec_version"], "0.0")
        self.assertEqual(info["license"]["title"], "Synthetic V0")
        self.assertEqual(info["license"]["authors"], ["Synth Creator"])
        self.assertEqual(info["license"]["commercial_usage"], "Disallow")
        self.assertEqual(info["license"]["redistribution"], "disallowed")

        self.assertEqual(info["arkit52"]["matched_count"], 2)
        self.assertFalse(info["arkit52"]["has_arkit"])
        self.assertEqual(len(info["arkit52"]["missing_keys"]), 50)

        self.assertEqual(info["budget"]["triangles"], 60_000)
        self.assertEqual(info["budget"]["materials"], 10)
        self.assertEqual(info["budget"]["spring_bones"], 125)
        self.assertEqual(info["budget"]["triangles_status"], "warn")
        self.assertEqual(info["budget"]["materials_status"], "warn")
        self.assertEqual(info["budget"]["spring_bones_status"], "warn")
        self.assertEqual(info["budget"]["overall_status"], "warn")

    def test_inspect_glb_rejects_json_chunk_over_16mb_limit(self) -> None:
        oversized = vrm_manager.MAX_GLB_JSON_BYTES + 4
        malicious_hdr = (
            b"glTF"
            + struct.pack("<II", 2, 20 + oversized)
            + struct.pack("<II", oversized, vrm_manager.GLB_CHUNK_TYPE_JSON)
            + b"{}"
        )
        bad_path = self._tmp / "dos_chunk.vrm"
        bad_path.write_bytes(malicious_hdr)
        with self.assertRaisesRegex(ValueError, "16 MB"):
            vrm_manager.inspect_vrm_glb_metadata(bad_path)

    def test_state_cache_invalidation_on_mtime_or_size_change(self) -> None:
        raw_vrm = self._tmp / "cached.vrm"
        raw_vrm.write_bytes(
            _make_glb_with_json(
                {
                    "asset": {"version": "2.0"},
                    "extensions": {"VRMC_vrm": {"meta": {"name": "V1 Initial"}, "expressions": {}}},
                }
            )
        )
        res = vrm_manager.register_uploaded_asset("models", ".vrm", raw_vrm, "cached.vrm", raw_vrm.stat().st_size)
        model = res["status"]["models"][0]
        self.assertEqual(model["inspection"]["license"]["title"], "V1 Initial")

        # Second call hits state.json cache without calling inspect_vrm_glb_metadata again
        with mock.patch.object(vrm_manager, "inspect_vrm_glb_metadata", side_effect=AssertionError("should use cache")):
            cached_status = vrm_manager.get_vrm_status()
            self.assertEqual(cached_status["models"][0]["inspection"]["license"]["title"], "V1 Initial")

        # Mutate file on disk (size + mtime) -> cache must invalidate and re-inspect
        stored_path = vrm_manager.resolve_vrm_asset_file("models", model["filename"])
        self.assertIsNotNone(stored_path)
        stored_path.write_bytes(
            _make_glb_with_json(
                {
                    "asset": {"version": "2.0"},
                    "extensions": {"VRMC_vrm": {"meta": {"name": "V1 Updated After Re-Export"}, "expressions": {}}},
                }
            )
        )
        st = stored_path.stat()
        os.utime(stored_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

        refreshed = vrm_manager.get_vrm_status()
        self.assertEqual(refreshed["models"][0]["inspection"]["license"]["title"], "V1 Updated After Re-Export")

    def test_vrma_slot_tag_persistence_and_validation(self) -> None:
        raw_vrma = self._tmp / "clip.vrma"
        raw_vrma.write_bytes(_make_fake_glb(48))
        res = vrm_manager.register_uploaded_asset("animations", ".vrma", raw_vrma, "custom_motion.vrma", 60)
        anim_id = res["imported_id"]
        self.assertIsNone(res["status"]["animations"][0]["slot_tag"])

        for valid_slot in ("idle", "listening", "thinking", "speaking", "happy", "tsundere", "crossed_arms"):
            updated = vrm_manager.set_vrma_clip_tag(anim_id, valid_slot)
            self.assertEqual(updated["animations"][0]["slot_tag"], valid_slot)

        # Reset back to auto -> stored as None
        reset = vrm_manager.set_vrma_clip_tag(anim_id, "auto")
        self.assertIsNone(reset["animations"][0]["slot_tag"])

        with self.assertRaises(ValueError):
            vrm_manager.set_vrma_clip_tag(anim_id, "flying_kick")

        with self.assertRaises(FileNotFoundError):
            vrm_manager.set_vrma_clip_tag("nonexistent_clip_1234", "idle")


if __name__ == "__main__":
    unittest.main()
