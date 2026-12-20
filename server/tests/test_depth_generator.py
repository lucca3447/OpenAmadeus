import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core import config
from app.services import model_hub
from app.services.sprites import depth_generator, sprite_manager
import main as server_main


class _FakeInput:
    def __init__(self, name="pixel_values", shape=(1, 3, "height", "width")):
        self.name = name
        self.shape = shape


class _FakeSession:
    def __init__(self):
        self.calls = 0

    def get_inputs(self):
        return [_FakeInput()]

    def run(self, _output_names, feeds):
        self.calls += 1
        tensor = feeds["pixel_values"]
        assert tensor.dtype == np.float32
        assert tensor.ndim == 4 and tensor.shape[0] == 1 and tensor.shape[1] == 3
        h, w = tensor.shape[2], tensor.shape[3]
        assert h % 14 == 0 and w % 14 == 0
        # Synthetic vertical gradient (higher near top/head, lower near bottom)
        grad = np.linspace(1.0, 0.1, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
        return [grad[None, :, :]]


class TestDepthGenerator(unittest.TestCase):
    def tearDown(self):
        depth_generator.unload_session()

    def test_depth_generation_masks_transparent_alpha_to_zero_and_uses_cpu_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_png = tmp_path / "CRS_JLD_40000100.png"
            dst_depth = tmp_path / "depth" / "CRS_JLD_40000100.depth.png"

            # 64x80 RGBA sprite: transparent border (alpha=0) with noisy RGB, opaque center (alpha=255)
            rgba = np.zeros((80, 64, 4), dtype=np.uint8)
            rgba[:, :, :3] = 200  # hidden RGB garbage under alpha=0
            rgba[16:64, 16:48, 3] = 255
            rgba[16:64, 16:48, 0] = 240
            rgba[16:64, 16:48, 1] = 120
            rgba[16:64, 16:48, 2] = 90
            Image.fromarray(rgba, mode="RGBA").save(src_png)

            fake_sess = _FakeSession()
            out_path = depth_generator.generate_depth_map(src_png, dst_depth, session=fake_sess)
            self.assertEqual(out_path, dst_depth)
            self.assertTrue(dst_depth.is_file())
            self.assertEqual(fake_sess.calls, 1)

            with Image.open(dst_depth) as depth_im:
                self.assertEqual(depth_im.mode, "L")
                self.assertEqual(depth_im.size, (64, 80))
                arr = np.asarray(depth_im, dtype=np.uint8)

            # Transparent pixels must be strictly 0
            self.assertTrue(np.all(arr[:16, :] == 0))
            self.assertTrue(np.all(arr[64:, :] == 0))
            self.assertTrue(np.all(arr[:, :16] == 0))
            self.assertTrue(np.all(arr[:, 48:] == 0))
            # Opaque foreground must span normalized relief >= 24 and upper region brighter than lower
            fg = arr[16:64, 16:48]
            self.assertGreaterEqual(int(fg.min()), 24)
            self.assertGreater(float(fg[:10, :].mean()), float(fg[-10:, :].mean()))

            # Fully transparent sprite produces all-zero grayscale without divide-by-zero
            empty_png = tmp_path / "empty.png"
            empty_depth = tmp_path / "depth" / "empty.depth.png"
            Image.new("RGBA", (32, 32), (0, 0, 0, 0)).save(empty_png)
            depth_generator.generate_depth_map(empty_png, empty_depth, session=fake_sess)
            with Image.open(empty_depth) as eim:
                self.assertTrue(np.all(np.asarray(eim) == 0))

    def test_cpu_provider_enforced_and_cache_skip_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_file = tmp_path / "weights" / "depth_anything_v2_small" / "model_quantized.onnx"
            model_file.parent.mkdir(parents=True)
            model_file.write_bytes(b"fake-onnx")

            sprite_a = tmp_path / "a.png"
            Image.new("RGBA", (32, 32), (180, 100, 60, 255)).save(sprite_a)
            depth_dir = tmp_path / "depth"

            captured_providers = []
            fake_sess = _FakeSession()

            def _fake_ort_session(_path, sess_options=None, providers=None):
                captured_providers.append(providers)
                return fake_sess

            with patch.object(model_hub, "get_depth_anything_model_path", return_value=model_file), \
                 patch("onnxruntime.InferenceSession", side_effect=_fake_ort_session):
                res1 = depth_generator.generate_depth_maps_for_files([sprite_a], depth_dir, overwrite=False)
                self.assertEqual(captured_providers, [["CPUExecutionProvider"]])
                self.assertEqual(res1["generated"], 1)
                self.assertEqual(res1["skipped"], 0)
                self.assertEqual(fake_sess.calls, 1)

                # Second run skips cached .depth.png
                res2 = depth_generator.generate_depth_maps_for_files([sprite_a], depth_dir, overwrite=False)
                self.assertEqual(res2["generated"], 0)
                self.assertEqual(res2["skipped"], 1)
                self.assertEqual(fake_sess.calls, 1)

                # Unload releases cached session
                self.assertTrue(depth_generator.unload_session())
                self.assertFalse(depth_generator.unload_session())

    def test_depth_http_endpoints_csrf_409_and_traversal_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sprites_dir = tmp_path / "sprites"
            kurisu_dir = sprites_dir / "kurisu"
            depth_dir = kurisu_dir / "depth"
            kurisu_dir.mkdir(parents=True)
            depth_dir.mkdir(parents=True)
            Image.new("RGBA", (32, 32), (200, 120, 80, 255)).save(kurisu_dir / "CRS_JLD_40000100.png")
            Image.new("L", (32, 32), 180).save(depth_dir / "CRS_JLD_40000100.depth.png")

            with patch.object(config, "SPRITES_DIR", sprites_dir), \
                 patch.object(config, "PUBLIC_SPRITES_DIR", tmp_path / "empty_public"):
                client = TestClient(server_main.app)

                # CSRF simple-form content-type blocked on /api/sprites/depth/generate
                r_csrf = client.post(
                    "/api/sprites/depth/generate",
                    content="pack_id=kurisu",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(r_csrf.status_code, 403)

                # 409 when depth model is not installed
                with patch.object(depth_generator, "is_depth_model_available", return_value=False):
                    r_missing = client.post(
                        "/api/sprites/depth/generate",
                        json={"pack_id": "kurisu"},
                        headers={"X-Amadeus-Request": "1"},
                    )
                    self.assertEqual(r_missing.status_code, 409)

                # Serving cached .depth.png succeeds with image/png
                r_ok = client.get("/api/assets/sprites/kurisu/depth/CRS_JLD_40000100.depth.png?v=2")
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.headers["content-type"], "image/png")

                # Non-.depth.png and traversal attempts return 404
                self.assertEqual(client.get("/api/assets/sprites/kurisu/depth/CRS_JLD_40000100.png").status_code, 404)
                self.assertEqual(client.get("/api/assets/sprites/kurisu/depth/..%2Fstate.json").status_code, 404)
                self.assertIsNone(sprite_manager.resolve_depth_file("packs", "a.depth.png"))


if __name__ == "__main__":
    unittest.main()
