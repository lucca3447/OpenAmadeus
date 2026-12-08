import asyncio
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core import config
from app.services import voice_hub
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.local_stt import LocalSTTService


class TestVoiceHubAndSlice3(unittest.TestCase):
    def test_catalog_is_immutable_https_only_and_covers_all_5_items(self):
        expected_ids = {"kokoro_onnx", "whisper_local", "smart_turn", "kurisu_rvc", "kurisu_qwen3"}
        self.assertEqual(set(voice_hub.VOICE_HUB_CATALOG.keys()), expected_ids)
        for item in voice_hub.VOICE_HUB_CATALOG.values():
            for fspec in item.files:
                self.assertTrue(fspec.url.startswith("https://"))
                self.assertNotIn("..", fspec.rel_dest)

    def test_kokoro_trilingual_voice_resolution(self):
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("pt"), ("pf_dora", "pt-br"))
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("en"), ("af_heart", "en-us"))
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("ja"), ("jf_alpha", "ja"))
        with patch.object(KokoroTTSManager, "is_onnx_available", return_value=True):
            self.assertTrue(KokoroTTSManager.supports_language("pt"))
            self.assertTrue(KokoroTTSManager.supports_language("en"))
            self.assertTrue(KokoroTTSManager.supports_language("ja"))

    def test_download_file_atomic_with_part_resume_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.onnx"
            part = dest.with_suffix(".onnx.part")
            part.write_bytes(b"ABCD")

            mock_res = MagicMock()
            mock_res.status_code = 206
            mock_res.headers = {"content-length": "4"}
            mock_res.iter_bytes.return_value = [b"EF", b"GH"]
            mock_res.__enter__.return_value = mock_res
            mock_res.__exit__.return_value = None

            mock_client = MagicMock()
            mock_client.stream.return_value = mock_res
            mock_client.__enter__.return_value = mock_client
            mock_client.__exit__.return_value = None

            with patch("app.services.voice_hub.httpx.Client", return_value=mock_client):
                out = voice_hub.download_file_atomic("https://huggingface.co/test/model.onnx", dest)
                self.assertEqual(out, dest)
                self.assertEqual(dest.read_bytes(), b"ABCDEFGH")
                self.assertFalse(part.exists())

            # Cancellation must raise InterruptedError and keep .part intact for later resume
            cancel_ev = threading.Event()
            cancel_ev.set()
            dest2 = Path(tmp) / "model2.onnx"
            with patch("app.services.voice_hub.httpx.Client", return_value=mock_client):
                with self.assertRaises(InterruptedError):
                    voice_hub.download_file_atomic("https://huggingface.co/test/model2.onnx", dest2, cancel_event=cancel_ev)
                self.assertFalse(dest2.exists())

    def test_idle_unload_minutes_persistence_and_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "STORAGE_CONFIG_PATH", tmp_path / "storage_config.json"):
                self.assertEqual(voice_hub.get_idle_unload_minutes(), 0)
                self.assertEqual(voice_hub.set_idle_unload_minutes(15), 15)
                self.assertEqual(voice_hub.get_idle_unload_minutes(), 15)
                self.assertEqual(voice_hub.set_idle_unload_minutes(999), 240)
                self.assertEqual(voice_hub.set_idle_unload_minutes(-5), 0)

    def test_unload_vram_workers_invokes_all_managers(self):
        with patch("app.services.voice_hub.QwenTTSManager.unload", new_callable=AsyncMock, return_value=True), \
             patch("app.services.voice_hub.RVCManager.unload", return_value=False), \
             patch("app.services.voice_hub.LocalSTTService.unload", return_value=True):
            res = asyncio.run(voice_hub.unload_vram_workers())
            self.assertTrue(res["qwen_unloaded"])
            self.assertFalse(res["rvc_unloaded"])
            self.assertTrue(res["stt_unloaded"])

    def test_local_stt_rejects_empty_and_oversized_audio(self):
        with self.assertRaises(ValueError):
            asyncio.run(LocalSTTService.transcribe(b"", lang="pt"))
        with self.assertRaises(ValueError):
            asyncio.run(LocalSTTService.transcribe(b"x" * (10 * 1024 * 1024 + 1), lang="pt"))


if __name__ == "__main__":
    unittest.main()
