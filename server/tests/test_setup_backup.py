import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.v1.endpoints import setup as setup_ep
from app.core import config
from app.services import system_probe
import main as server_main


class TestPortableStorageAndProbe(unittest.TestCase):
    def tearDown(self):
        system_probe.invalidate_probe_cache()

    def test_weights_dir_precedence_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "storage_config.json"
            custom_env = tmp_path / "env_weights"
            custom_cfg = tmp_path / "cfg_weights"

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path), \
                 patch.dict(os.environ, {"AMADEUS_DATA_DIR": str(tmp_path), "AMADEUS_DESKTOP": "1"}, clear=False):
                os.environ.pop("AMADEUS_WEIGHTS_DIR", None)
                # Desktop + AMADEUS_DATA_DIR -> DATA_DIR / weights
                self.assertEqual(config.get_weights_dir(), tmp_path / "weights")

                # Persisting storage_config.json overrides desktop default
                saved = config.set_weights_dir(custom_cfg)
                self.assertEqual(saved, custom_cfg.resolve())
                self.assertTrue(cfg_path.is_file())
                self.assertEqual(config.get_weights_dir(), custom_cfg.resolve())

                # Explicit AMADEUS_WEIGHTS_DIR env wins over storage_config.json
                with patch.dict(os.environ, {"AMADEUS_WEIGHTS_DIR": str(custom_env)}, clear=False):
                    self.assertEqual(config.get_weights_dir(), custom_env)

    def test_apply_pending_chroma_restore_swaps_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chroma_dir = tmp_path / "memory_db"
            pending_dir = tmp_path / "memory_db.pending_restore"
            chroma_dir.mkdir()
            (chroma_dir / "old.txt").write_text("old", encoding="utf-8")
            pending_dir.mkdir()
            (pending_dir / "new.txt").write_text("restored", encoding="utf-8")

            applied = config.apply_pending_chroma_restore(tmp_path, chroma_dir)
            self.assertTrue(applied)
            self.assertFalse(pending_dir.exists())
            self.assertFalse((chroma_dir / "old.txt").exists())
            self.assertEqual((chroma_dir / "new.txt").read_text(encoding="utf-8"), "restored")

    def test_validate_weights_dir_security_guards(self):
        with self.assertRaises(HTTPException):
            setup_ep._validate_weights_dir("")
        with self.assertRaises(HTTPException):
            setup_ep._validate_weights_dir("relative/path")
        with self.assertRaises(HTTPException):
            setup_ep._validate_weights_dir("C:\\Users\\..\\Windows")
        if os.name == "nt":
            with self.assertRaises(HTTPException):
                setup_ep._validate_weights_dir("C:\\Windows\\System32")
        else:
            with self.assertRaises(HTTPException):
                setup_ep._validate_weights_dir("/etc/amadeus")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom_weights"
            resolved = setup_ep._validate_weights_dir(str(target))
            self.assertEqual(resolved, target.resolve())
            self.assertTrue(resolved.is_dir())

    def test_hardware_probe_and_voice_tier_recommendations(self):
        self.assertEqual(
            system_probe.recommend_voice_tier({"available": True, "vram_total_mb": 8192}, 16384),
            "qwen3_local",
        )
        self.assertEqual(
            system_probe.recommend_voice_tier({"available": True, "vram_total_mb": 4096}, 16384),
            "rvc_local",
        )
        self.assertEqual(
            system_probe.recommend_voice_tier({"available": False, "vram_total_mb": 0}, 8192),
            "kokoro_onnx",
        )
        self.assertEqual(
            system_probe.recommend_voice_tier({"available": False, "vram_total_mb": 0}, 2048),
            "edge_cloud",
        )

        mock_proc = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4070, 12288, 10240, 560.94\n")
        with patch("shutil.which", return_value="nvidia-smi"), \
             patch("subprocess.run", return_value=mock_proc):
            gpu = system_probe.probe_nvidia_gpu()
            self.assertTrue(gpu["available"])
            self.assertEqual(gpu["name"], "NVIDIA GeForce RTX 4070")
            self.assertEqual(gpu["vram_total_mb"], 12288)
            self.assertEqual(gpu["vram_free_mb"], 10240)
            self.assertEqual(gpu["driver_version"], "560.94")

        with patch("shutil.which", return_value=None):
            no_gpu = system_probe.probe_nvidia_gpu()
            self.assertFalse(no_gpu["available"])
            self.assertEqual(no_gpu["vram_total_mb"], 0)

        checks = system_probe._build_doctor_checks(
            gpu={"available": False, "name": None, "vram_total_mb": 0},
            data_disk={"writable": True, "free_mb": 4096},
            weights_disk={"writable": True, "free_mb": 512},
            weights={"kokoro_onnx": False, "kurisu_qwen3": False, "kurisu_rvc": False},
            runtimes={},
        )
        by_id = {c["id"]: c for c in checks}
        self.assertEqual(by_id["data_storage"]["code"], "storage_writable")
        self.assertEqual(by_id["weights_storage"]["status"], "warn")
        self.assertEqual(by_id["weights_storage"]["code"], "storage_low_space")
        self.assertEqual(by_id["gpu"]["code"], "gpu_missing")
        self.assertEqual(by_id["offline_voice"]["code"], "offline_voice_missing")


class TestBackupRestoreAndEndpoints(unittest.TestCase):
    def tearDown(self):
        system_probe.invalidate_probe_cache()

    def _create_sample_env(self, root: Path):
        db_path = root / "amadeus.db"
        chroma_dir = root / "memory_db"
        cfg_path = root / "storage_config.json"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        (chroma_dir / "marker.txt").write_text("chroma-ok", encoding="utf-8")
        cfg_path.write_text(json.dumps({"weights_dir": str(root / "weights")}), encoding="utf-8")

        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE notes (k TEXT, v TEXT)")
        conn.execute("INSERT INTO notes VALUES ('worldline', '1.048596')")
        conn.commit()
        conn.close()
        return db_path, chroma_dir, cfg_path

    def test_backup_and_restore_roundtrip_and_security(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path, chroma_dir, cfg_path = self._create_sample_env(tmp_path)

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
                 patch.object(config, "CHROMA_DIR", chroma_dir), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path):
                backup_bytes = setup_ep._create_backup_zip_bytes()
                self.assertGreater(len(backup_bytes), 100)

                # Mutate DB + add stale WAL file + wipe Chroma marker, then restore
                conn = sqlite3.connect(str(db_path))
                conn.execute("UPDATE notes SET v = '0.000000'")
                conn.commit()
                conn.close()
                wal_path = Path(f"{db_path}-wal")
                wal_path.write_bytes(b"stale-wal")
                (chroma_dir / "marker.txt").unlink()
                cfg_path.unlink()

                outcome = setup_ep._restore_backup_zip_bytes(backup_bytes, store=None)
                self.assertFalse(outcome["restart_required"])
                self.assertIn("amadeus.db", outcome["restored"])
                self.assertIn("memory_db/", outcome["restored"])
                self.assertIn("storage_config.json", outcome["restored"])
                self.assertTrue((tmp_path / "amadeus.db.bak").is_file())
                self.assertFalse(wal_path.exists())

                conn2 = sqlite3.connect(str(db_path))
                row = conn2.execute("SELECT v FROM notes WHERE k='worldline'").fetchone()
                conn2.close()
                self.assertEqual(row[0], "1.048596")
                self.assertEqual((chroma_dir / "marker.txt").read_text(encoding="utf-8"), "chroma-ok")
                self.assertTrue(cfg_path.is_file())

                # Simulated Windows lock on ChromaDB -> staged pending restore + restart_required=True
                real_rmtree = shutil.rmtree

                def _rmtree_locked(path, *args, **kwargs):
                    if Path(path).resolve() == chroma_dir.resolve():
                        raise PermissionError("locked")
                    return real_rmtree(path, *args, **kwargs)

                with patch.object(setup_ep.shutil, "rmtree", side_effect=_rmtree_locked):
                    locked_out = setup_ep._restore_backup_zip_bytes(backup_bytes, store=None)
                    self.assertTrue(locked_out["restart_required"])
                    self.assertTrue((tmp_path / "memory_db.pending_restore" / "marker.txt").is_file())

                # Zip-slip must be blocked
                bad_slip = io.BytesIO()
                with zipfile.ZipFile(bad_slip, "w") as zf:
                    zf.writestr("../escape.db", b"SQLite format 3\x00")
                with self.assertRaises(HTTPException) as ctx:
                    setup_ep._restore_backup_zip_bytes(bad_slip.getvalue(), store=None)
                self.assertEqual(ctx.exception.status_code, 400)

                # Corrupted SQLite magic must be blocked
                bad_magic = io.BytesIO()
                with zipfile.ZipFile(bad_magic, "w") as zf:
                    zf.writestr("amadeus.db", b"not-a-sqlite-file")
                with self.assertRaises(HTTPException) as ctx:
                    setup_ep._restore_backup_zip_bytes(bad_magic.getvalue(), store=None)
                self.assertEqual(ctx.exception.status_code, 400)

                # Invalid zip archive must be blocked
                with self.assertRaises(HTTPException) as ctx:
                    setup_ep._restore_backup_zip_bytes(b"not-a-zip", store=None)
                self.assertEqual(ctx.exception.status_code, 400)

    def test_setup_http_endpoints_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path, chroma_dir, cfg_path = self._create_sample_env(tmp_path)
            target_weights = tmp_path / "my_weights"

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
                 patch.object(config, "CHROMA_DIR", chroma_dir), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path), \
                 patch.dict(os.environ, {"AMADEUS_DATA_DIR": str(tmp_path)}, clear=False):
                os.environ.pop("AMADEUS_WEIGHTS_DIR", None)
                client = TestClient(server_main.app)

                status_res = client.get("/api/setup/status?force=true")
                self.assertEqual(status_res.status_code, 200)
                status_data = status_res.json()
                self.assertIn("gpu", status_data)
                self.assertIn("doctor", status_data)
                self.assertEqual(status_data["storage"]["data_dir"]["path"], str(tmp_path))

                put_res = client.put("/api/setup/storage", json={"weights_dir": str(target_weights)})
                self.assertEqual(put_res.status_code, 200)
                self.assertEqual(put_res.json()["weights_dir"], str(target_weights.resolve()))

                bak_res = client.get("/api/setup/backup")
                self.assertEqual(bak_res.status_code, 200)
                self.assertEqual(bak_res.headers["content-type"], "application/zip")
                self.assertGreater(len(bak_res.content), 100)

                restore_res = client.post(
                    "/api/setup/restore",
                    content=bak_res.content,
                    headers={"Content-Type": "application/octet-stream"},
                )
                self.assertEqual(restore_res.status_code, 200)
                self.assertEqual(restore_res.json()["status"], "ok")
                self.assertIn("amadeus.db", restore_res.json()["restored"])


if __name__ == "__main__":
    unittest.main()
