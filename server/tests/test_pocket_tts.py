"""Tests for Pocket TTS ONNX INT8 (sherpa-onnx), Kokoro RAM mutual exclusion, D1 routing, and ADR-02 consent."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import wave

from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np

SERVER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from app.core import config  # noqa: E402
from app.services.kokoro_tts import kokoro_manager  # noqa: E402
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager  # noqa: E402
from app.services.pocket_tts import pocket_manager  # noqa: E402
from app.services.pocket_tts.pocket_manager import PocketTTSManager  # noqa: E402
from app.services.voice_service import resolve_tts_lang_code, synthesize_speech  # noqa: E402
import main as server_main  # noqa: E402


def _make_wav_bytes(duration_sec: float = 1.0, sr: int = 24000) -> bytes:
    n = int(duration_sec * sr)
    pcm = (np.sin(np.linspace(0, 40 * np.pi, n)) * 8000).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _write_fake_pocket_dir(base: Path) -> Path:
    d = base / "tts" / "pocket-tts-en-int8"
    d.mkdir(parents=True, exist_ok=True)
    for fname in (
        "lm_flow.int8.onnx",
        "lm_main.int8.onnx",
        "encoder.onnx",
        "decoder.int8.onnx",
        "text_conditioner.onnx",
        "vocab.json",
        "token_scores.json",
    ):
        (d / fname).write_bytes(b"{}")
    (d / "default_voice_bria.wav").write_bytes(_make_wav_bytes(1.0))
    return d


class TestPocketTtsAndMutualExclusion(unittest.TestCase):
    def tearDown(self) -> None:
        PocketTTSManager.unload()
        KokoroTTSManager.unload()

    def test_language_resolution_preserves_hybrid_zh_cn_plus_ja_canonical(self) -> None:
        self.assertEqual(resolve_tts_lang_code("en-US", "Hello lab member."), "en")
        self.assertEqual(resolve_tts_lang_code("pt-BR", "Olá laboratório."), "pt")
        self.assertEqual(resolve_tts_lang_code("zh-CN", "你好世界"), "zh")
        # Hybrid mode: UI/lang is zh-CN, spoken canonical voice text contains Japanese Kana -> strictly `ja`!
        self.assertEqual(resolve_tts_lang_code("zh-CN", "おはよう、岡部。"), "ja")
        self.assertEqual(resolve_tts_lang_code("ja-JP", "紅莉栖です。"), "ja")

        # Kokoro maps zh -> (zf_xiaobei, cmn)
        voice, espeak_lang = KokoroTTSManager.resolve_voice_and_lang("zh")
        self.assertEqual(voice, "zf_xiaobei")
        self.assertEqual(espeak_lang, "cmn")

    def test_ram_mutual_exclusion_between_pocket_and_kokoro(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = _write_fake_pocket_dir(Path(tmp))
            kdir = Path(tmp) / "kokoro_onnx"
            kdir.mkdir(parents=True, exist_ok=True)
            (kdir / "kokoro-v1.0.onnx").write_bytes(b"FAKE")
            (kdir / "voices-v1.0.bin").write_bytes(b"FAKE")

            fake_gen_audio = MagicMock(samples=np.zeros(4800, dtype=np.float32), sample_rate=24000)
            fake_offline_tts = MagicMock()
            fake_offline_tts.generate.return_value = fake_gen_audio

            fake_sherpa = MagicMock()
            fake_sherpa.OfflineTtsPocketModelConfig.return_value = MagicMock()
            fake_sherpa.OfflineTtsModelConfig.return_value = MagicMock()
            fake_cfg = MagicMock()
            fake_cfg.validate.return_value = True
            fake_sherpa.OfflineTtsConfig.return_value = fake_cfg
            fake_sherpa.OfflineTts.return_value = fake_offline_tts
            fake_sherpa.GenerationConfig.side_effect = lambda: MagicMock()

            fake_kokoro_mod = MagicMock()
            fake_kokoro_inst = MagicMock()
            fake_kokoro_mod.Kokoro.return_value = fake_kokoro_inst

            with patch.object(pocket_manager.model_hub, "get_pocket_tts_model_dir", return_value=pdir), \
                 patch.object(pocket_manager.importlib.util, "find_spec", return_value=object()), \
                 patch.object(kokoro_manager, "_find_onnx_files", return_value=(kdir / "kokoro-v1.0.onnx", kdir / "voices-v1.0.bin")), \
                 patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa, "kokoro_onnx": fake_kokoro_mod}):
                # 1. Load Kokoro first
                k_eng = KokoroTTSManager._get_onnx_engine()
                self.assertIsNotNone(k_eng)
                self.assertIsNotNone(kokoro_manager._onnx_instance)

                # 2. Loading Pocket TTS MUST unload Kokoro first
                wav = asyncio.run(PocketTTSManager.synthesize("Hello Okabe!", speed=1.0))
                self.assertIsNotNone(wav)
                assert wav is not None
                self.assertTrue(wav.startswith(b"RIFF"))
                self.assertIsNone(kokoro_manager._onnx_instance)
                self.assertIsNotNone(pocket_manager._tts_instance)

                # 3. Loading Kokoro again MUST unload Pocket TTS first
                k_eng2 = KokoroTTSManager._get_onnx_engine()
                self.assertIsNotNone(k_eng2)
                self.assertIsNone(pocket_manager._tts_instance)
                self.assertIsNotNone(kokoro_manager._onnx_instance)

    def test_d1_routing_en_to_pocket_and_pt_ja_zh_hybrid_to_kokoro(self) -> None:
        meta_en: dict = {}
        meta_pt: dict = {}
        meta_zh: dict = {}
        meta_hybrid: dict = {}

        with patch.object(PocketTTSManager, "is_available", return_value=True), \
             patch.object(PocketTTSManager, "synthesize", new_callable=AsyncMock, return_value=b"RIFFpocket") as mock_pocket, \
             patch.object(KokoroTTSManager, "is_onnx_available", return_value=True), \
             patch.object(KokoroTTSManager, "supports_language", return_value=True), \
             patch.object(KokoroTTSManager, "synthesize", new_callable=AsyncMock, return_value=b"RIFFkokoro") as mock_kokoro:
            # EN -> Pocket TTS
            ct, gen = asyncio.run(
                synthesize_speech(text="Welcome back to the lab.", lang="en-US", engine="pocket", metrics_out=meta_en)
            )
            self.assertEqual(ct, "audio/wav")
            asyncio.run(gen.__anext__())
            self.assertEqual(meta_en["engine_used"], "pocket")
            mock_pocket.assert_awaited_once()

            # PT-BR -> seamlessly routed to Kokoro ONNX
            _, gen_pt = asyncio.run(
                synthesize_speech(text="Bem-vindo ao laboratório.", lang="pt-BR", engine="pocket", metrics_out=meta_pt)
            )
            asyncio.run(gen_pt.__anext__())
            self.assertEqual(meta_pt["engine_used"], "kokoro")

            # ZH -> seamlessly routed to Kokoro ONNX (`zh` -> `zf_xiaobei` / `cmn`)
            _, gen_zh = asyncio.run(
                synthesize_speech(text="欢迎来到实验室。", lang="zh-CN", engine="pocket", metrics_out=meta_zh)
            )
            asyncio.run(gen_zh.__anext__())
            self.assertEqual(meta_zh["engine_used"], "kokoro")
            self.assertEqual(meta_zh["lang"], "zh")

            # Hybrid zh-CN UI + JA canonical voice -> Kokoro ONNX (`ja`)
            _, gen_hyb = asyncio.run(
                synthesize_speech(text="おはよう、岡部。", lang="zh-CN", engine="pocket", metrics_out=meta_hybrid)
            )
            asyncio.run(gen_hyb.__anext__())
            self.assertEqual(meta_hybrid["engine_used"], "kokoro")
            self.assertEqual(meta_hybrid["lang"], "ja")
            self.assertEqual(mock_kokoro.await_count, 3)

    def test_adr02_custom_reference_requires_explicit_consent_fail_closed(self) -> None:
        # 1. synthesize_speech blocks custom ref without consent=True
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                synthesize_speech(
                    text="Hello world.",
                    lang="en",
                    engine="pocket",
                    pocket_ref_voice="my_voice",
                    pocket_voice_consent=False,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)

        # 2. HTTP upload endpoint blocks without consent=true and succeeds when consent=true
        wav_bytes = _make_wav_bytes(1.0)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "DATA_DIR", Path(tmp)):
                client = TestClient(server_main.app)
                r_deny = client.post(
                    "/api/voice/pocket/reference",
                    files={"file": ("voice_sample.wav", wav_bytes, "audio/wav")},
                    data={"consent": "false"},
                )
                self.assertEqual(r_deny.status_code, 400)

                r_ok = client.post(
                    "/api/voice/pocket/reference",
                    files={"file": ("voice_sample.wav", wav_bytes, "audio/wav")},
                    data={"consent": "true"},
                )
                self.assertEqual(r_ok.status_code, 200)
                body = r_ok.json()
                self.assertEqual(body["ref_id"], "voice_sample")
                self.assertIn("voice_sample", body["pocket_ref_voices"])

                # Path traversal rejected
                with self.assertRaises(ValueError):
                    PocketTTSManager.resolve_reference_wav_path("../outside")

                # Delete cleans up file
                r_del = client.delete("/api/voice/pocket/reference/voice_sample")
                self.assertEqual(r_del.status_code, 200)
                self.assertTrue(r_del.json()["removed"])
                self.assertEqual(r_del.json()["pocket_ref_voices"], [])

    def test_wav_decoding_works_without_soundfile_stdlib_fallback(self) -> None:
        wav_bytes = _make_wav_bytes(1.0, sr=24000)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "DATA_DIR", Path(tmp)), \
                 patch.dict(sys.modules, {"soundfile": None}):
                ref_id = PocketTTSManager.save_custom_reference("ci_fallback.wav", wav_bytes)
                self.assertEqual(ref_id, "ci_fallback")
                ref_path = PocketTTSManager.resolve_reference_wav_path("ci_fallback")
                assert ref_path is not None
                arr, sr = pocket_manager._load_wav_mono_float32(ref_path)
                self.assertEqual(sr, 24000)
                self.assertEqual(arr.dtype, np.float32)
                self.assertEqual(arr.size, 24000)


if __name__ == "__main__":
    unittest.main()
