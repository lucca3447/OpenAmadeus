import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.api.v1.endpoints import sprites as sprites_endpoint
from app.core import config
from app.services.sprites import sprite_manager


class TestSpriteManager(unittest.TestCase):
    def test_template_zip_roundtrip_custom_pack_and_asset_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sprites_dir = tmp_path / "sprites"
            empty_public = tmp_path / "public_sprites"

            with patch.object(config, "SPRITES_DIR", sprites_dir), \
                 patch.object(config, "PUBLIC_SPRITES_DIR", empty_public):
                tpl_bytes = sprite_manager.build_custom_pack_template_zip()
                self.assertGreater(len(tpl_bytes), 200)

                tpl_zip = tmp_path / "template.zip"
                tpl_zip.write_bytes(tpl_bytes)

                res = sprite_manager.import_from_zip(tpl_zip)
                self.assertEqual(res["kind"], "custom")
                self.assertEqual(res["pack_id"], "my-custom-avatar")
                self.assertEqual(res["imported"], 2)

                status = sprite_manager.get_sprites_status(include_steam_probe=False)
                self.assertEqual(status["active_pack_id"], "my-custom-avatar")
                self.assertIsNotNone(status["active_manifest"])

                resolved = sprite_manager.resolve_sprite_file("my-custom-avatar", "neutral_closed.png")
                self.assertIsNotNone(resolved)
                self.assertTrue(resolved.is_file())

                self.assertIsNone(sprite_manager.resolve_sprite_file("my-custom-avatar", "../state.json"))
                self.assertIsNone(sprite_manager.resolve_sprite_file("../etc", "passwd.png"))

                holo = sprite_manager.set_active_pack("hologram")
                self.assertEqual(holo["active_pack_id"], "hologram")

    def test_zip_slip_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            evil_zip = tmp_path / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../outside.png", b"not-a-png")

            with patch.object(config, "SPRITES_DIR", tmp_path / "sprites"):
                with self.assertRaises(ValueError):
                    sprite_manager.import_from_zip(evil_zip)

    def test_sprites_api_status_template_and_pack_switch(self):
        app = FastAPI()
        app.include_router(sprites_endpoint.router, prefix="/api")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.object(config, "SPRITES_DIR", tmp_path / "sprites"), \
                 patch.object(config, "PUBLIC_SPRITES_DIR", tmp_path / "public_sprites"):
                client = TestClient(app)

                r_status = client.get("/api/sprites/status?probe_steam=false")
                self.assertEqual(r_status.status_code, 200)
                body = r_status.json()
                self.assertEqual(body["expected"], 174)
                self.assertGreaterEqual(len(body["packs"]), 2)

                r_tpl = client.get("/api/sprites/template")
                self.assertEqual(r_tpl.status_code, 200)
                self.assertEqual(r_tpl.headers["content-type"], "application/zip")

                r_pack = client.post("/api/sprites/packs/active", json={"pack_id": "hologram"})
                self.assertEqual(r_pack.status_code, 200)
                self.assertEqual(r_pack.json()["active_pack_id"], "hologram")

                r_bad = client.post("/api/sprites/packs/active", json={"pack_id": "nonexistent"})
                self.assertEqual(r_bad.status_code, 400)

    def test_depth_resolution_and_optional_mpk_depth_stage(self):
        from PIL import Image
        from app.services.sprites import depth_generator

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sprites_dir = tmp_path / "sprites"
            depth_dir = sprites_dir / "kurisu" / "depth"
            depth_dir.mkdir(parents=True)
            sample_depth = depth_dir / "CRS_JLD_40000100.depth.png"
            Image.new("L", (16, 16), 120).save(sample_depth)

            with patch.object(config, "SPRITES_DIR", sprites_dir), \
                 patch.object(config, "PUBLIC_SPRITES_DIR", tmp_path / "empty_public"):
                self.assertEqual(
                    sprite_manager.resolve_depth_file("kurisu", "CRS_JLD_40000100.depth.png"),
                    sample_depth.resolve(),
                )
                self.assertIsNone(sprite_manager.resolve_depth_file("kurisu", "../state.json"))
                self.assertIsNone(sprite_manager.resolve_depth_file("kurisu", "CRS_JLD_40000100.png"))
                self.assertIsNone(sprite_manager.resolve_depth_file("packs", "CRS_JLD_40000100.depth.png"))

                # import_from_mpk runs optional depth stage only when depth model is installed
                fake_mpk = tmp_path / "chara.mpk"
                fake_mpk.write_bytes(b"MPK")
                fake_pairs = {"crs_jld": {"lay": tmp_path / "a.lay", "texture": tmp_path / "a.png"}}

                def _fake_compose(stem, lay_path, texture_path, out_dir, allowed_state_ids=None, optimize=True, progress_cb=None):
                    Image.new("RGBA", (16, 16), (255, 255, 255, 255)).save(out_dir / "CRS_JLD_40000100.png")
                    if progress_cb:
                        progress_cb("CRS_JLD_40000100.png")

                with patch.object(sprite_manager, "extract_kurisu_assets", return_value=fake_pairs), \
                     patch.object(sprite_manager, "compose_lay_sprites", side_effect=_fake_compose), \
                     patch.object(depth_generator, "is_depth_model_available", return_value=True), \
                     patch.object(
                         depth_generator,
                         "generate_depth_maps_for_files",
                         return_value={"generated": 1, "skipped": 0, "failed": 0, "total": 1},
                     ) as mock_depth_batch:
                    res = sprite_manager.import_from_mpk(fake_mpk)
                    self.assertEqual(res["imported"], 1)
                    self.assertEqual(res["depth_generated"], 1)
                    mock_depth_batch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
