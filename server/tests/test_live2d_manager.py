"""Unit tests for Live2D local runtime SHA-256 verification and hardened ZIP extractor (Wave 4)."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.core import config
from app.services import live2d_manager
import main as server_main


FAKE_CORE_JS = (
    b"/* Live2D Cubism Core mock */\n"
    b"window.Live2DCubismCore = { Version: { csmGetVersion: function() { return 0x05000001; } } };\n"
)
FAKE_MOC3 = b"MOC3\x05\x00\x00\x00" + b"\x00" * 32
FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _build_zip_bytes(entries: dict[str, bytes], symlinks: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for link_name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(link_name)
            info.create_system = 3  # Unix
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, target.encode("utf-8"))
    return buf.getvalue()


def _valid_model3_json(moc: str = "Kurisu04.moc3", tex: str = "Kurisu04.2048/texture_00.png") -> bytes:
    return json.dumps(
        {
            "Version": 3,
            "FileReferences": {
                "Moc": moc,
                "Textures": [tex],
                "Physics": "Kurisu04.physics3.json",
                "Expressions": [{"Name": "Blush", "File": "expressions/blush.exp3.json"}],
                "Motions": {"Idle": [{"File": "motions/idle_01.motion3.json"}]},
            },
            "HitAreas": [
                {"Id": "HitAreaHead", "Name": "Head"},
                {"Id": "HitAreaBody", "Name": "Body"},
            ],
        }
    ).encode("utf-8")


class TestLive2DManagerSecurity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.live2d_dir = Path(self._tmp.name) / "avatars" / "live2d"
        self.live2d_dir.mkdir(parents=True, exist_ok=True)
        self._patch_dir = mock.patch.object(config, "LIVE2D_AVATARS_DIR", self.live2d_dir)
        self._patch_dir.start()

    def tearDown(self):
        self._patch_dir.stop()
        self._tmp.cleanup()

    def _write_temp_file(self, name: str, data: bytes) -> Path:
        p = Path(self._tmp.name) / name
        p.write_bytes(data)
        return p

    # --- Runtime SHA-256 verification tests ---

    def test_runtime_unlisted_hash_fails_closed_then_allows_explicit_trust(self):
        js_path = self._write_temp_file("live2dcubismcore.min.js", FAKE_CORE_JS)
        expected_sha = hashlib.sha256(FAKE_CORE_JS).hexdigest()

        with self.assertRaises(live2d_manager.UnverifiedRuntimeHashError) as ctx:
            live2d_manager.register_runtime_upload("js", js_path, "live2dcubismcore.min.js", allow_unverified=False)
        self.assertEqual(ctx.exception.sha256, expected_sha)

        res = live2d_manager.register_runtime_upload("js", js_path, "live2dcubismcore.min.js", allow_unverified=True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["runtime"]["verification_status"], "user_trusted")
        self.assertEqual(res["runtime"]["sha256"], expected_sha)

        raw, meta = live2d_manager.verify_and_read_runtime()
        self.assertEqual(raw, FAKE_CORE_JS)
        self.assertEqual(meta["sha256"], expected_sha)

    def test_runtime_allowlisted_js_and_sdk_zip_mark_verified(self):
        js_sha = hashlib.sha256(FAKE_CORE_JS).hexdigest()
        js_path = self._write_temp_file("live2dcubismcore.min.js", FAKE_CORE_JS)
        with mock.patch.dict(live2d_manager.KNOWN_CUBISM_CORE_JS_HASHES, {js_sha: "CubismSdkForWeb-5-r.5"}):
            res = live2d_manager.register_runtime_upload("js", js_path, "live2dcubismcore.min.js")
            self.assertEqual(res["runtime"]["verification_status"], "verified")
            self.assertEqual(res["runtime"]["sdk_label"], "CubismSdkForWeb-5-r.5")

        # Official SDK ZIP extraction & archive SHA-256 verification
        sdk_zip_bytes = _build_zip_bytes({"CubismSdkForWeb-5-r.5/Core/live2dcubismcore.min.js": FAKE_CORE_JS})
        zip_sha = hashlib.sha256(sdk_zip_bytes).hexdigest()
        zip_path = self._write_temp_file("CubismSdkForWeb-5-r.5.zip", sdk_zip_bytes)
        with mock.patch.dict(live2d_manager.KNOWN_CUBISM_SDK_ZIP_HASHES, {zip_sha: "CubismSdkForWeb-5-r.5"}):
            res_zip = live2d_manager.register_runtime_upload("sdk_zip", zip_path, "CubismSdkForWeb-5-r.5.zip")
            self.assertEqual(res_zip["runtime"]["verification_status"], "verified")
            self.assertEqual(res_zip["runtime"]["sdk_label"], "CubismSdkForWeb-5-r.5")
            raw, _ = live2d_manager.verify_and_read_runtime()
            self.assertEqual(raw, FAKE_CORE_JS)

    def test_runtime_tampering_on_disk_is_rejected_before_serving(self):
        js_path = self._write_temp_file("live2dcubismcore.min.js", FAKE_CORE_JS)
        live2d_manager.register_runtime_upload("js", js_path, "live2dcubismcore.min.js", allow_unverified=True)

        # Tamper with file on disk after registration
        (self.live2d_dir / "runtime" / "live2dcubismcore.min.js").write_bytes(FAKE_CORE_JS + b"\nalert(1);\n")
        with self.assertRaises(live2d_manager.RuntimeTamperedError):
            live2d_manager.verify_and_read_runtime()

    def test_runtime_rejects_html_or_missing_markers(self):
        html_path = self._write_temp_file("fake.js", b"<html><script>alert(1)</script></html>")
        with self.assertRaises(ValueError):
            live2d_manager.register_runtime_upload("js", html_path, "fake.js", allow_unverified=True)

    # --- Hardened ZIP model extractor tests ---

    def test_zip_blocks_traversal_symlinks_and_active_extensions(self):
        # 1. Path traversal (zip-slip)
        slip_zip = self._write_temp_file("slip.zip", _build_zip_bytes({"../escape.moc3": FAKE_MOC3}))
        with self.assertRaises(ValueError):
            live2d_manager.extract_and_register_model_zip(slip_zip, "slip.zip")

        # 2. Symlink inside ZIP
        sym_zip = self._write_temp_file(
            "sym.zip",
            _build_zip_bytes({"Kurisu04.moc3": FAKE_MOC3}, symlinks={"evil.png": "/etc/passwd"}),
        )
        with self.assertRaises(ValueError):
            live2d_manager.extract_and_register_model_zip(sym_zip, "sym.zip")

        # 3. Blocked .html, .svg, .js extensions
        for bad_name in ("demo.html", "icon.svg", "inject.js"):
            bad_zip = self._write_temp_file(
                f"bad_{bad_name}.zip",
                _build_zip_bytes({bad_name: b"payload", "Kurisu04.moc3": FAKE_MOC3}),
            )
            with self.assertRaises(ValueError):
                live2d_manager.extract_and_register_model_zip(bad_zip, f"bad_{bad_name}.zip")

    def test_zip_bomb_uncompressed_limit_and_file_count_enforced(self):
        big_zip = self._write_temp_file("big.zip", _build_zip_bytes({"Kurisu04.moc3": FAKE_MOC3 + b"\x00" * 4096}))
        with mock.patch.object(live2d_manager, "MAX_MODEL_UNCOMPRESSED_BYTES", 512):
            with self.assertRaises(ValueError):
                live2d_manager.extract_and_register_model_zip(big_zip, "big.zip")

        many_entries = {f"tex_{i}.png": FAKE_PNG for i in range(6)}
        many_zip = self._write_temp_file("many.zip", _build_zip_bytes(many_entries))
        with mock.patch.object(live2d_manager, "MAX_MODEL_FILES", 3):
            with self.assertRaises(ValueError):
                live2d_manager.extract_and_register_model_zip(many_zip, "many.zip")

    def test_editable_zip_returns_clear_message(self):
        editable_zip = self._write_temp_file(
            "Kurisu-08-Editable.zip",
            _build_zip_bytes({"Kurisu08.cmo3": b"cmo3data", "Kurisu08.psd": b"psddata"}),
        )
        with self.assertRaises(ValueError) as ctx:
            live2d_manager.extract_and_register_model_zip(editable_zip, "Kurisu-08-Editable.zip")
        self.assertIn("editable", str(ctx.exception).lower())

    def test_model3_json_internal_traversal_rejected(self):
        bad_model3 = _valid_model3_json(tex="../../outside.png")
        bad_zip = self._write_temp_file(
            "badref.zip",
            _build_zip_bytes(
                {
                    "sub/Kurisu04.model3.json": bad_model3,
                    "sub/Kurisu04.moc3": FAKE_MOC3,
                }
            ),
        )
        with self.assertRaises(ValueError):
            live2d_manager.extract_and_register_model_zip(bad_zip, "badref.zip")

    def test_valid_nested_multi_variant_kurisu_pack_and_http_headers(self):
        pack_bytes = _build_zip_bytes(
            {
                "Live2DModels/Kurisu08/Kurisu08.model3.json": _valid_model3_json(),
                "Live2DModels/Kurisu08/Kurisu08_Alt.model3.json": _valid_model3_json(),
                "Live2DModels/Kurisu08/Kurisu04.moc3": FAKE_MOC3,
                "Live2DModels/Kurisu08/Kurisu04.2048/texture_00.png": FAKE_PNG,
                "Live2DModels/Kurisu08/Kurisu04.physics3.json": b'{"Version":3,"PhysicsSettings":[]}',
                "Live2DModels/Kurisu08/expressions/blush.exp3.json": b'{"Type":"Live2D Expression","Parameters":[]}',
                "Live2DModels/Kurisu08/motions/idle_01.motion3.json": b'{"Version":3,"Curves":[]}',
                "SHA256SUMS.txt": b"checksums ignored safely",
                "__MACOSX/._Kurisu08.model3.json": b"macos metadata ignored",
            }
        )
        pack_path = self._write_temp_file("Kurisu-08-Undertone.zip", pack_bytes)
        res = live2d_manager.extract_and_register_model_zip(pack_path, "Kurisu-08-Undertone.zip")
        self.assertTrue(res["ok"])
        model = res["model"]
        self.assertEqual(model["moc_version"], 5)
        self.assertEqual(len(model["entries"]), 2)
        self.assertEqual(model["active_model_file"], "Live2DModels/Kurisu08/Kurisu08.model3.json")
        self.assertEqual(model["hit_areas"], ["Head", "Body"])

        # Switch to second deterministic variant
        switched = live2d_manager.set_active_live2d_model(
            model["id"],
            "Live2DModels/Kurisu08/Kurisu08_Alt.model3.json",
        )
        self.assertEqual(
            switched["active_model"]["active_model_file"],
            "Live2DModels/Kurisu08/Kurisu08_Alt.model3.json",
        )

        # Verify FastAPI endpoint security headers & CSRF guard
        client = TestClient(server_main.app)
        asset_res = client.get(f"/api/assets/live2d/{model['id']}/Live2DModels/Kurisu08/Kurisu04.moc3")
        self.assertEqual(asset_res.status_code, 200)
        self.assertEqual(asset_res.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(asset_res.headers.get("content-security-policy"), "default-src 'none'; sandbox")

        # Runtime endpoint: 409 for unlisted hash, then 200 with explicit header + security headers
        rt_409 = client.post(
            "/api/avatars/live2d/runtime/import",
            content=FAKE_CORE_JS,
            headers={"Content-Type": "application/octet-stream", "X-Live2D-Filename": "live2dcubismcore.min.js"},
        )
        self.assertEqual(rt_409.status_code, 409)
        self.assertEqual(rt_409.json().get("code"), "unverified_runtime_hash")

        rt_ok = client.post(
            "/api/avatars/live2d/runtime/import",
            content=FAKE_CORE_JS,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Live2D-Filename": "live2dcubismcore.min.js",
                "X-Allow-Unverified-Runtime": "true",
            },
        )
        self.assertEqual(rt_ok.status_code, 200)

        rt_get = client.get("/api/avatars/live2d/runtime")
        self.assertEqual(rt_get.status_code, 200)
        self.assertEqual(rt_get.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(rt_get.headers.get("content-security-policy"), "default-src 'none'; sandbox")

        # CSRF simple-form guard blocks form-urlencoded mutation on /api/avatars/live2d/active
        csrf_res = client.post(
            "/api/avatars/live2d/active",
            content="model_id=evil",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(csrf_res.status_code, 403)


if __name__ == "__main__":
    unittest.main()
