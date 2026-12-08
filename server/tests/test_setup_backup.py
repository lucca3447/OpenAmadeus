import io
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core import config
from app.api.v1.endpoints import setup as setup_ep
from app.services import system_probe
from app.services.qwen_tts.qwen_manager import QwenTTSManager
from app.services.rvc.rvc_manager import RVCManager


class TestSetupBackupAndSlice1Fixes(unittest.TestCase):
    def test_recommend_voice_tier_by_hardware(self):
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

    def test_rvc_list_available_models_returns_empty_when_no_pth(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_weights = Path(tmp) / "weights"
            empty_weights.mkdir()
            with patch("app.services.rvc.rvc_manager._weight_search_roots", return_value=[str(empty_weights)]), \
                 patch.object(RVCManager, "is_running", return_value=False):
                self.assertEqual(RVCManager.list_available_models(), [])
                self.assertFalse(RVCManager.is_ready_to_spawn())

    def test_qwen_remote_circuit_breaker(self):
        url = "https://example-tunnel.trycloudflare.com"
        QwenTTSManager.clear_remote_breaker()
        self.assertFalse(QwenTTSManager.is_remote_stale(url))
        QwenTTSManager.mark_remote_failed(url)
        self.assertTrue(QwenTTSManager.is_remote_stale(url))
        QwenTTSManager.clear_remote_breaker(url)
        self.assertFalse(QwenTTSManager.is_remote_stale(url))

    def test_validate_weights_dir_rejects_relative_and_system_dirs(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException):
            setup_ep._validate_weights_dir("relative/path")
        with self.assertRaises(HTTPException):
            setup_ep._validate_weights_dir("C:\\Windows\\System32")

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "custom_weights"
            resolved = setup_ep._validate_weights_dir(str(target))
            self.assertEqual(resolved, target.resolve())

    def test_backup_and_restore_sqlite_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "amadeus.db"
            chroma_dir = tmp_path / "memory_db"
            chroma_dir.mkdir()
            (chroma_dir / "marker.txt").write_text("chroma-ok", encoding="utf-8")

            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE notes (k TEXT, v TEXT)")
            conn.execute("INSERT INTO notes VALUES ('worldline', '1.048596')")
            conn.commit()
            conn.close()

            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "SQLITE_PATH", db_path), \
                 patch.object(config, "CHROMA_DIR", chroma_dir), \
                 patch.object(config, "STORAGE_CONFIG_PATH", tmp_path / "storage_config.json"):
                backup_bytes = setup_ep._create_backup_zip_bytes()
                self.assertGreater(len(backup_bytes), 100)

                # Wipe DB and Chroma, then restore
                db_path.unlink()
                (chroma_dir / "marker.txt").unlink()

                restored = setup_ep._restore_backup_zip_bytes(backup_bytes)
                self.assertIn("amadeus.db", restored)
                self.assertIn("memory_db/", restored)

                conn2 = sqlite3.connect(str(db_path))
                row = conn2.execute("SELECT v FROM notes WHERE k='worldline'").fetchone()
                conn2.close()
                self.assertEqual(row[0], "1.048596")
                self.assertEqual((chroma_dir / "marker.txt").read_text(encoding="utf-8"), "chroma-ok")

                # Zip-slip in restore must be blocked
                from fastapi import HTTPException
                bad_buf = io.BytesIO()
                with zipfile.ZipFile(bad_buf, "w") as zf:
                    zf.writestr("../escape.db", b"SQLite format 3\x00")
                with self.assertRaises(HTTPException):
                    setup_ep._restore_backup_zip_bytes(bad_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
