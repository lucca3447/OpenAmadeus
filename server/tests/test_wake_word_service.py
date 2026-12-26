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

                # Loud PCM triggers wake word, then cooldown suppresses immediate repeat
                loud_pcm = (np.ones(1600, dtype=np.int16) * 8000).tobytes()
                backend._spotter.pending_result = "AMADEUS"
                hit = backend.feed_pcm16(session, loud_pcm, media_playing=False)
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
                hit_quiet = backend.feed_pcm16(session, quiet_bleed, media_playing=True)
                self.assertIsNone(hit_quiet)
                self.assertEqual(len(_FakeKeywordSpotter.created_configs), 2)
                self.assertAlmostEqual(_FakeKeywordSpotter.created_configs[1]["keywords_threshold"], wws.MEDIA_KEYWORDS_THRESHOLD)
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


if __name__ == "__main__":
    unittest.main()
