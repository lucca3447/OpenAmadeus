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

    def test_apply_pending_chroma_restore_removed(self):
        self.assertFalse(hasattr(config, "apply_pending_chroma_restore"))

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
        from app.db.memory_store import MemoryStore

        db_path = root / "amadeus.db"
        cfg_path = root / "storage_config.json"
        cfg_path.write_text(json.dumps({"weights_dir": str(root / "weights")}), encoding="utf-8")

        store = MemoryStore(sqlite_path=db_path, chroma_dir=None)
        store.add_memory(
            category="user",
            title="Worldline",
            content="Divergence meter reads 1.048596 on the Steins Gate worldline.",
            source="learned",
        )
        return db_path, cfg_path, store

    def test_backup_and_restore_roundtrip_and_security(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            db_path, cfg_path, store = self._create_sample_env(tmp_path)

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path):
                backup_bytes = setup_ep._create_backup_zip_bytes()
                self.assertGreater(len(backup_bytes), 100)

                # Single-file backup: contains amadeus.db + config + meta, zero memory_db/ entries
                with zipfile.ZipFile(io.BytesIO(backup_bytes), "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("amadeus.db", names)
                    self.assertIn("storage_config.json", names)
                    self.assertIn("backup_meta.json", names)
                    self.assertFalse(any(n.startswith("memory_db/") for n in names))

                # Mutate DB + add stale WAL file + delete config, then restore live
                store.clear_learned_memories()
                self.assertEqual(store.get_vector_count(), 0)
                wal_path = Path(f"{db_path}-wal")
                wal_path.write_bytes(b"stale-wal")
                cfg_path.unlink()

                outcome = setup_ep._restore_backup_zip_bytes(backup_bytes, store=store)
                self.assertFalse(outcome["restart_required"])
                self.assertIn("amadeus.db", outcome["restored"])
                self.assertIn("storage_config.json", outcome["restored"])
                self.assertNotIn("memory_db/", outcome["restored"])
                self.assertTrue((tmp_path / "amadeus.db.bak").is_file())
                self.assertFalse(wal_path.exists())
                self.assertTrue(cfg_path.is_file())

                # Verify vector search + learned memory restored cleanly
                self.assertEqual(store.get_vector_count(), 1)
                hits = store.search_memories("Steins Gate worldline 1.048596", max_distance=1.5)
                self.assertEqual(len(hits), 1)
                self.assertIn("1.048596", hits[0]["content"])

                # Legacy pre-v0.7.1 backup zip (SQLite without vec0 tables) restores & migrates cleanly
                legacy_db_path = tmp_path / "legacy_amadeus.db"
                lconn = sqlite3.connect(str(legacy_db_path))
                lconn.execute(
                    """
                    CREATE TABLE memories (
                        id TEXT PRIMARY KEY, category TEXT, title TEXT, content TEXT,
                        emotional_weight TEXT, source TEXT, created_at REAL,
                        confidence REAL DEFAULT 0.85, valid_from REAL, valid_to REAL,
                        superseded_by TEXT, access_count INTEGER DEFAULT 0,
                        last_accessed_at REAL, keywords TEXT DEFAULT '',
                        persona_id TEXT NOT NULL DEFAULT 'amadeus_kurisu'
                    )
                    """
                )
                lconn.execute(
                    """
                    INSERT INTO memories (
                        id, category, title, content, emotional_weight, source,
                        created_at, valid_from, valid_to, persona_id
                    ) VALUES (
                        'mem_old_bak', 'user', 'Legacy Fact',
                        'Restored from pre-v0.7.1 backup archive.', 'Factual', 'learned',
                        1700000000.0, 1700000000.0, NULL, 'amadeus_kurisu'
                    )
                    """
                )
                lconn.commit()
                lconn.close()

                legacy_zip_buf = io.BytesIO()
                with zipfile.ZipFile(legacy_zip_buf, "w") as zf:
                    zf.write(legacy_db_path, arcname="amadeus.db")

                legacy_out = setup_ep._restore_backup_zip_bytes(legacy_zip_buf.getvalue(), store=store)
                self.assertFalse(legacy_out["restart_required"])
                self.assertEqual(store.get_vector_count(), 1)
                self.assertTrue(any(m["id"] == "mem_old_bak" for m in store.get_all_memories()))

                # Zip-slip must be blocked
                bad_slip = io.BytesIO()
                with zipfile.ZipFile(bad_slip, "w") as zf:
                    zf.writestr("../escape.db", b"SQLite format 3\x00")
                with self.assertRaises(HTTPException) as ctx:
                    setup_ep._restore_backup_zip_bytes(bad_slip.getvalue(), store=None)
                self.assertEqual(ctx.exception.status_code, 400)

                # Symlink inside ZIP must be blocked
                bad_sym = io.BytesIO()
                with zipfile.ZipFile(bad_sym, "w") as zf:
                    zi = zipfile.ZipInfo("link.txt")
                    zi.external_attr = (0o120777 << 16)
                    zf.writestr(zi, b"/etc/passwd")
                with self.assertRaises(HTTPException) as sym_ctx:
                    setup_ep._restore_backup_zip_bytes(bad_sym.getvalue(), store=None)
                self.assertEqual(sym_ctx.exception.status_code, 400)

                # Unsafe weights_dir inside storage_config.json is skipped without overwriting config
                unsafe_cfg_zip = io.BytesIO()
                with zipfile.ZipFile(unsafe_cfg_zip, "w") as zf:
                    zf.write(legacy_db_path, arcname="amadeus.db")
                    zf.writestr("storage_config.json", json.dumps({"weights_dir": "../evil"}))
                unsafe_out = setup_ep._restore_backup_zip_bytes(unsafe_cfg_zip.getvalue(), store=store)
                self.assertNotIn("storage_config.json", unsafe_out["restored"])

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
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            db_path, cfg_path, _store = self._create_sample_env(tmp_path)
            target_weights = tmp_path / "my_weights"

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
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

    def test_restore_strips_unsafe_hf_endpoint_and_keeps_valid_weights_dir(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            db_path, cfg_path, _store = self._create_sample_env(tmp_path)
            safe_weights = tmp_path / "safe_weights"
            safe_weights.mkdir(parents=True, exist_ok=True)

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path):
                # Backup with valid weights_dir + unsafe http hf_endpoint -> strips hf_endpoint, keeps weights_dir
                buf_bad = io.BytesIO()
                with zipfile.ZipFile(buf_bad, "w") as zf:
                    zf.write(db_path, arcname="amadeus.db")
                    zf.writestr(
                        "storage_config.json",
                        json.dumps({"weights_dir": str(safe_weights), "hf_endpoint": "http://127.0.0.1:8080"}),
                    )
                out_bad = setup_ep._restore_backup_zip_bytes(buf_bad.getvalue(), store=None)
                self.assertIn("storage_config.json", out_bad["restored"])
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["weights_dir"], str(safe_weights.resolve()))
                self.assertNotIn("hf_endpoint", saved)

                # Backup with valid https hf_endpoint -> normalized and preserved
                buf_ok = io.BytesIO()
                with zipfile.ZipFile(buf_ok, "w") as zf:
                    zf.write(db_path, arcname="amadeus.db")
                    zf.writestr(
                        "storage_config.json",
                        json.dumps({"weights_dir": str(safe_weights), "hf_endpoint": "https://hf-mirror.com/"}),
                    )
                setup_ep._restore_backup_zip_bytes(buf_ok.getvalue(), store=None)
                saved_ok = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved_ok["hf_endpoint"], "https://hf-mirror.com")


if __name__ == "__main__":
    unittest.main()
