"""Tests for pluggable WakeWordBackend (SherpaKeywordSpotterBackend) and pure-Python BPE tokenization."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

SERVER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

from app.services import wake_word_service as wws  # noqa: E402


def _write_fake_kws_dir(base: Path) -> Path:
    d = base / "kws" / "zipformer-gigaspeech-en-int8"
    d.mkdir(parents=True, exist_ok=True)
    for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (d / fname).write_bytes(b"FAKE_ONNX")
    vocab_entries = [
        ("<blk>", 0.0),
        ("<sos/eos>", 0.0),
        ("<unk>", 0.0),
        ("\u2581A", -3.93),
        ("MA", -4.80),
        ("DE", -4.70),
        ("US", -4.60),
        ("\u2581K", -5.00),
        ("UR", -4.90),
        ("IS", -4.20),
        ("U", -4.50),
        ("\u2581HE", -4.10),
        ("Y", -4.51),
        ("\u2581MA", -4.85),
        ("K", -5.20),
        ("E", -4.19),
        ("O", -4.25),
        ("H", -4.95),
        ("\u2581", -4.00),
        ("A", -4.10),
    ]
    (d / "tokens.txt").write_text(
        "".join(f"{tok} {idx}\n" for idx, (tok, _) in enumerate(vocab_entries)),
        encoding="utf-8",
    )
    (d / "bpe.vocab").write_text(
        "".join(f"{tok}\t{score}\n" for tok, score in vocab_entries),
        encoding="utf-8",
    )
    return d


class _FakeOnlineStream:
    def __init__(self) -> None:
        self.waveforms = []

    def accept_waveform(self, sr: int, samples) -> None:
        self.waveforms.append((sr, len(samples)))


class _FakeKeywordSpotter:
    created_configs = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.keywords_text = Path(kwargs["keywords_file"]).read_text(encoding="utf-8")
        self.created_configs.append(kwargs)
        self.pending_result = ""
        self.reset_count = 0

    def create_stream(self):
        return _FakeOnlineStream()

    def is_ready(self, stream) -> bool:
        return bool(self.pending_result)

    def decode_stream(self, stream) -> None:
        pass

    def get_result(self, stream) -> str:
        res = self.pending_result
        self.pending_result = ""
        return res

    def reset_stream(self, stream) -> None:
        self.reset_count += 1


class TestWakeWordService(unittest.TestCase):
    def setUp(self) -> None:
        _FakeKeywordSpotter.created_configs.clear()

    def test_bpe_tokenization_amadeus_kurisu_and_non_latin_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = _write_fake_kws_dir(Path(tmp))
            scores, valid = wws.load_bpe_vocab(d / "bpe.vocab", d / "tokens.txt")

            self.assertEqual(wws.tokenize_phrase_to_bpe("Amadeus", scores, valid), ["\u2581A", "MA", "DE", "US"])
            self.assertEqual(wws.tokenize_phrase_to_bpe("Kurisu", scores, valid), ["\u2581K", "UR", "IS", "U"])
            self.assertEqual(
                wws.tokenize_phrase_to_bpe("Hey Amadeus!", scores, valid),
                ["\u2581HE", "Y", "\u2581A", "MA", "DE", "US"],
            )
            # Diacritics normalized gracefully
            self.assertEqual(wws.tokenize_phrase_to_bpe("Ámadéus", scores, valid), ["\u2581A", "MA", "DE", "US"])
            # Pure Kana/CJK cannot be encoded into GigaSpeech English BPE -> returns None cleanly
            self.assertIsNone(wws.tokenize_phrase_to_bpe("クリス", scores, valid))

            content, active = wws.build_keywords_file_content(
                ["Amadeus", "クリス", "Kurisu"],
                scores,
                valid,
                boost_score=1.5,
                trigger_threshold=0.25,
            )
            self.assertEqual(active, ["Amadeus", "Kurisu"])
            self.assertIn("\u2581A MA DE US :1.50 #0.25 @AMADEUS", content)
            self.assertIn("\u2581K UR IS U :1.50 #0.25 @KURISU", content)

    def test_sherpa_backend_workload_budget_smtc_calibration_cooldown_and_clean_reload(self) -> None:
        fake_sherpa = MagicMock()
        fake_sherpa.KeywordSpotter.side_effect = lambda **kw: _FakeKeywordSpotter(**kw)

        with tempfile.TemporaryDirectory() as tmp:
            kws_dir = _write_fake_kws_dir(Path(tmp))
            backend = wws.SherpaKeywordSpotterBackend()
            with patch.object(wws.model_hub, "get_kws_en_model_dir", return_value=kws_dir), \
                 patch.object(wws.importlib.util, "find_spec", return_value=object()), \
                 patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
                self.assertTrue(backend.is_available())
                session = backend.create_stream_session(["Amadeus", "Kurisu"], media_playing=False)
                self.assertIsNotNone(session)
                assert session is not None
                self.assertEqual(len(_FakeKeywordSpotter.created_configs), 1)
                # WorkloadClass.WAKE_WORD strictly enforces 1 intra-op CPU thread
                self.assertEqual(_FakeKeywordSpotter.created_configs[0]["num_threads"], 1)
                self.assertEqual(_FakeKeywordSpotter.created_configs[0]["provider"], "cpu")
                self.assertAlmostEqual(_FakeKeywordSpotter.created_configs[0]["keywords_threshold"], wws.NORMAL_KEYWORDS_THRESHOLD)

                # Loud speech followed by trailing silence (Zipformer lookahead emits on silence tail)
                loud_pcm = (np.ones(1600, dtype=np.int16) * 8000).tobytes()
                silent_pcm = np.zeros(1024, dtype=np.int16).tobytes()
                self.assertIsNone(backend.feed_pcm16(session, loud_pcm, media_playing=False))
                backend._spotter.pending_result = "AMADEUS"
                hit = backend.feed_pcm16(session, silent_pcm, media_playing=False)
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertEqual(hit.keyword, "AMADEUS")
                self.assertEqual(hit.raw_phrase, "Amadeus")
                self.assertFalse(hit.media_calibrated)

                # Cooldown suppresses second hit right away
                backend._spotter.pending_result = "AMADEUS"
                suppressed = backend.feed_pcm16(session, loud_pcm, media_playing=False)
                self.assertIsNone(suppressed)

                # Flipping media_playing=True cleanly reloads spotter with stricter threshold + RMS gate
                session.last_triggered_at = 0.0
                quiet_bleed = (np.ones(1600, dtype=np.int16) * 100).tobytes()  # RMS ~0.003 < MEDIA_MIN_RMS
                backend._spotter.pending_result = "AMADEUS"
                hit_quiet = backend.feed_pcm16(session, quiet_bleed, media_playing=True)
                self.assertIsNone(hit_quiet)
                self.assertEqual(len(_FakeKeywordSpotter.created_configs), 2)
                self.assertAlmostEqual(_FakeKeywordSpotter.created_configs[1]["keywords_threshold"], wws.MEDIA_KEYWORDS_THRESHOLD)
                self.assertEqual(_FakeKeywordSpotter.created_configs[0]["max_active_paths"], wws.KWS_MAX_ACTIVE_PATHS)
                self.assertTrue(session.media_calibrated)

                # Changing persona phrases cleanly reloads spotter (old keywords removed)
                session2 = backend.create_stream_session(["Maho"], media_playing=False)
                self.assertIsNotNone(session2)
                self.assertNotIn("AMADEUS", backend._spotter.keywords_text)
                self.assertIn("MAHO", backend._spotter.keywords_text)

                # Unload releases spotter and removes temp active keywords file
                self.assertTrue(backend.unload())
                self.assertFalse(backend.unload())
                self.assertFalse((kws_dir / ".active_keywords.txt").exists())

    def test_real_sherpa_kws_format_and_offline_audio_detection_when_weights_installed(self) -> None:
        backend = wws.SherpaKeywordSpotterBackend()
        if not backend.is_available():
            self.skipTest("Local sherpa-onnx KWS weights or sherpa_onnx package not installed")

        # 1. Verify real sherpa_onnx.KeywordSpotter accepts generated keywords file format with phonetic variants
        session = backend.create_stream_session(["amadeus", "kurisu"], media_playing=False)
        self.assertIsNotNone(session)
        assert session is not None
        try:
            self.assertEqual(session.active_phrases, ("amadeus", "kurisu"))
            assert backend._keywords_file_path is not None
            kw_lines = [
                ln.strip()
                for ln in backend._keywords_file_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(any("@AMADEUS" in ln for ln in kw_lines))
            self.assertTrue(any("@KURISU" in ln for ln in kw_lines))
            self.assertGreater(len(kw_lines), 2)  # canonical + phonetic variants

            # 2. If offline Kokoro TTS weights are also installed, verify real speech detection + neutral non-detection
            kokoro_dir = Path(SERVER_DIR) / "weights" / "kokoro_onnx"
            model_p = next(kokoro_dir.glob("*.onnx"), None) if kokoro_dir.is_dir() else None
            voices_p = next(kokoro_dir.glob("*.bin"), None) if kokoro_dir.is_dir() else None
            if model_p is None or voices_p is None or wws.importlib.util.find_spec("kokoro_onnx") is None:
                return

            from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

            kok = Kokoro(str(model_p), str(voices_p))

            def _synth_16k_pcm16(text: str, voice: str, lang: str) -> bytes:
                samples, sr = kok.create(text, voice=voice, speed=1.0, lang=lang)
                n_out = int(round(len(samples) * 16000.0 / sr))
                x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
                resampled = np.interp(x_new, x_old, samples).astype(np.float32)
                return np.round(np.clip(resampled, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

            def _feed_streaming(pcm: bytes):
                session.last_triggered_at = 0.0
                session.rms_window.clear()
                session.rms_window_samples = 0
                backend._spotter.reset_stream(session.stream)
                padded = pcm + (b"\x00\x00" * 12000)  # trailing silence matching real hands-free pauses
                for off in range(0, len(padded), 1024):  # 512-sample Silero frames
                    hit = backend.feed_pcm16(session, padded[off : off + 1024], media_playing=False)
                    if hit is not None:
                        return hit
                return None

            hit_en = _feed_streaming(_synth_16k_pcm16("Amadeus", "af_heart", "en-us"))
            self.assertIsNotNone(hit_en)
            assert hit_en is not None
            self.assertEqual(hit_en.keyword, "AMADEUS")

            hit_pt_ama = _feed_streaming(_synth_16k_pcm16("Amadeus, que horas são?", "pm_alex", "pt-br"))
            self.assertIsNotNone(hit_pt_ama)
            assert hit_pt_ama is not None
            self.assertEqual(hit_pt_ama.keyword, "AMADEUS")

            hit_pt_kur = _feed_streaming(_synth_16k_pcm16("Kurisu", "pf_dora", "pt-br"))
            self.assertIsNotNone(hit_pt_kur)
            assert hit_pt_kur is not None
            self.assertEqual(hit_pt_kur.keyword, "KURISU")

            hit_neutral = _feed_streaming(
                _synth_16k_pcm16("Hoje eu vou trabalhar no projeto e tomar café.", "pf_dora", "pt-br")
            )
            self.assertIsNone(hit_neutral)
        finally:
            backend.close_stream_session(session)
            backend.unload()


if __name__ == "__main__":
    unittest.main()
