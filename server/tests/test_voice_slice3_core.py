import asyncio
import io
import sys
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.db.hybrid_search import PrefetchedRagBundle, is_rag_bundle_valid
from app.schemas.chat import ChatRequest
from app.services import local_stt
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.sensors import media_sensor
from app.services.turn_detector import (
    DEFAULT_HOLD_MS,
    MAX_CALIBRATED_THRESHOLD,
    MEDIA_PLAYING_HOLD_MS,
    MEDIA_PLAYING_THRESHOLD_BOOST,
    SmartTurnDetector,
)
from app.services.vision.screen_worker import ScreenPerceptionWorker
from app.services.vision.world_state import WorldStateBuffer, world_state_buffer


class TestVoiceBusyYield(unittest.TestCase):
    def setUp(self) -> None:
        world_state_buffer.clear()

    def tearDown(self) -> None:
        world_state_buffer.clear()

    def test_refcounted_leases_and_ttl_expiry(self) -> None:
        buf = WorldStateBuffer()
        self.assertFalse(buf.is_voice_busy())
        t1 = buf.begin_voice_busy(reason="ws_speech", ttl_sec=5.0)
        t2 = buf.begin_voice_busy(reason="http_tts", ttl_sec=5.0)
        self.assertTrue(buf.is_voice_busy())
        status = buf.get_voice_busy_status()
        self.assertEqual(status["count"], 2)
        self.assertEqual(status["reasons"], ["http_tts", "ws_speech"])

        buf.end_voice_busy(t1)
        self.assertTrue(buf.is_voice_busy())
        buf.end_voice_busy(t2)
        self.assertFalse(buf.is_voice_busy())

        # Expired lease auto-prunes
        tok = buf.begin_voice_busy(reason="stale", ttl_sec=0.5)
        buf._voice_busy_leases[tok] = ("stale", time.monotonic() - 0.1)
        self.assertFalse(buf.is_voice_busy())

    def test_screen_worker_yields_when_voice_busy(self) -> None:
        worker = ScreenPerceptionWorker()
        with world_state_buffer.voice_busy_scope(reason="ws_speech"):
            with patch("app.services.vision.screen_worker.get_active_window_title") as mock_win:
                res = asyncio.run(worker.run_once(session_id="s1"))
        self.assertEqual(res["status"], "yielded_voice_busy")
        mock_win.assert_not_called()


class TestSmartTurnSmtcCalibration(unittest.TestCase):
    def tearDown(self) -> None:
        with media_sensor._cache_lock:
            media_sensor._cached_at = 0.0
            media_sensor._cached_snapshot = None

    def test_cached_media_helper_never_spawns_subprocess(self) -> None:
        with media_sensor._cache_lock:
            media_sensor._cached_at = time.monotonic()
            media_sensor._cached_snapshot = {"status": "playing", "title": "Hacking to the Gate"}
        with patch.object(media_sensor, "_query_windows_smtc", side_effect=AssertionError("must not spawn")):
            self.assertTrue(media_sensor.is_media_playing_cached())

        with media_sensor._cache_lock:
            media_sensor._cached_at = time.monotonic() - 30.0
        self.assertFalse(media_sensor.is_media_playing_cached(max_age_sec=15.0))

    def test_smart_turn_raises_threshold_and_hold_when_media_playing(self) -> None:
        det = SmartTurnDetector(model_path=Path("nonexistent_smart_turn.onnx"), threshold=0.5)
        self.assertAlmostEqual(det.resolve_effective_threshold(media_playing=False), 0.5)
        self.assertAlmostEqual(
            det.resolve_effective_threshold(media_playing=True),
            min(MAX_CALIBRATED_THRESHOLD, 0.5 + MEDIA_PLAYING_THRESHOLD_BOOST),
        )
        self.assertAlmostEqual(
            det.resolve_effective_threshold(threshold=0.85, media_playing=True),
            MAX_CALIBRATED_THRESHOLD,
        )

        wav = np.zeros(16000, dtype=np.float32)
        p_quiet = det.predict(wav, media_playing=False)
        p_media = det.predict(wav, media_playing=True)
        self.assertFalse(p_quiet.media_calibrated)
        self.assertEqual(p_quiet.recommended_hold_ms, DEFAULT_HOLD_MS)
        self.assertTrue(p_media.media_calibrated)
        self.assertEqual(p_media.recommended_hold_ms, MEDIA_PLAYING_HOLD_MS)
        self.assertGreater(p_media.threshold, p_quiet.threshold)


class TestSpeculativeRagBundle(unittest.TestCase):
    def _make_bundle(self, **overrides) -> PrefetchedRagBundle:
        base = dict(
            query="tell me about steins gate attractor field",
            persona_id="amadeus_kurisu",
            lang="en",
            memories=[{"id": "mem_1", "title": "Attractor Field", "content": "Attractor field theory", "source": "kurisu"}],
            exemplars=[{"user": "hi", "assistant": "hmph", "lang": "en"}],
            created_at=time.monotonic(),
            model_id="e5-small",
            require_ja=False,
            query_embedding=(1.0, 0.0, 0.0),
        )
        base.update(overrides)
        return PrefetchedRagBundle(**base)

    def test_bundle_validation_lexical_vector_and_rejections(self) -> None:
        bundle = self._make_bundle()
        ok, reason = is_rag_bundle_valid(
            bundle,
            "tell me about steins gate attractor field convergence",
            persona_id="amadeus_kurisu",
            lang="en",
            model_id="e5-small",
            require_ja=False,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "lexical_hit")

        # Persona mismatch
        ok, reason = is_rag_bundle_valid(
            bundle,
            bundle.query,
            persona_id="other_persona",
            lang="en",
            model_id="e5-small",
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "persona_mismatch")

        # Expired TTL
        old = self._make_bundle(created_at=time.monotonic() - 25.0)
        ok, reason = is_rag_bundle_valid(
            old,
            old.query,
            persona_id="amadeus_kurisu",
            lang="en",
            model_id="e5-small",
            max_age_sec=12.0,
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "expired")

        # Vector cosine fallback on borderline lexical overlap
        ok, reason = is_rag_bundle_valid(
            bundle,
            "steins divergence timeline mechanics worldline theory",
            persona_id="amadeus_kurisu",
            lang="en",
            model_id="e5-small",
            min_overlap=0.5,
            min_borderline_overlap=0.1,
            embed_fn=lambda _q: (0.99, 0.1, 0.0),
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "vector_hit")

    def test_prepare_turn_context_reuses_valid_prefetched_bundle(self) -> None:
        orch = LLMOrchestrator()
        req = ChatRequest(
            message="tell me about steins gate attractor field convergence",
            sessionId="sess_spec_rag",
            personaId="amadeus_kurisu",
            lang="en",
            history=[],
        )
        bundle = self._make_bundle()
        with patch("app.services.llm.orchestrator.memory_store") as mock_store:
            mock_store.connection_scope.return_value.__enter__.return_value = None
            mock_store.connection_scope.return_value.__exit__.return_value = None
            mock_store.validate_rag_bundle.return_value = (True, "lexical_hit")
            mock_store.get_session_messages.return_value = []
            mock_store.get_session_context_summary.return_value = ""
            mock_store.get_affect_state.return_value = {"rapport": 0.5, "pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
            mock_store.get_recent_lore_ages.return_value = {}
            mock_store.get_temporal_and_episodic_context.return_value = {"gapSeconds": 0, "lastSessionTopic": ""}
            mock_store.get_persona_memory_snapshot.return_value = {}
            mock_store.get_core_memory_snapshot.return_value = {}
            mock_store.format_core_memory_block.return_value = ""

            ctx, _sys_prompt = orch._prepare_turn_context(req, build_prompt=True, prefetched_rag=bundle)

        mock_store.search_memories.assert_not_called()
        mock_store.search_exemplars.assert_not_called()
        self.assertIn("mem_1", ctx[8])  # recalled_ids


class TestLocalSttPcm16Partial(unittest.TestCase):
    def test_partial_skips_non_moonshine_and_honors_cancel_and_busy_lock(self) -> None:
        pcm = (np.sin(np.linspace(0, 120, 16000)) * 12000).astype("<i2").tobytes()

        with patch.object(local_stt.LocalSTTService, "resolve_engine", return_value="parakeet"):
            res = local_stt.LocalSTTService.transcribe_pcm16_sync(pcm, lang="pt", is_partial=True)
        self.assertEqual(res.get("skipped"), "unsupported_partial_engine")

        ev = threading.Event()
        ev.set()
        with patch.object(local_stt.LocalSTTService, "resolve_engine", return_value="moonshine"):
            res_cancel = local_stt.LocalSTTService.transcribe_pcm16_sync(
                pcm, lang="en", is_partial=True, cancel_event=ev
            )
        self.assertEqual(res_cancel.get("skipped"), "cancelled")

        # Non-blocking lock check: if _model_lock is held, partial skips immediately as 'busy'
        local_stt._model_lock.acquire()
        try:
            with patch.object(local_stt.LocalSTTService, "resolve_engine", return_value="moonshine"):
                res_busy = local_stt.LocalSTTService.transcribe_pcm16_sync(pcm, lang="en", is_partial=True)
        finally:
            local_stt._model_lock.release()
        self.assertEqual(res_busy.get("skipped"), "busy")

    def test_whisper_http_and_ws_parity_reuses_cached_model_and_disables_cuda_on_error(self) -> None:
        # Build 1.5s 16 kHz mono PCM16LE + matching WAV
        samples_i16 = (np.sin(np.linspace(0, 180, 24000)) * 10000).astype("<i2")
        pcm_bytes = samples_i16.tobytes()
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_bytes)
        wav_bytes = wav_buf.getvalue()

        recorded_calls: list[tuple[np.ndarray, dict]] = []

        class _FakeSeg:
            text = "teste de paridade whisper"
            no_speech_prob = 0.05
            avg_logprob = -0.2
            compression_ratio = 1.1

        fake_info = MagicMock(language="pt", duration=1.5)
        fake_model = MagicMock()

        def _fake_transcribe(audio_input, **kwargs):
            recorded_calls.append((np.asarray(audio_input, dtype=np.float32).copy(), dict(kwargs)))
            return [_FakeSeg()], fake_info

        fake_model.transcribe.side_effect = _fake_transcribe

        prev_state = (
            local_stt._model_instance,
            local_stt._loaded_device,
            local_stt._loaded_compute,
            local_stt._loaded_model_name,
            local_stt._cuda_runtime_disabled,
        )
        try:
            local_stt._model_instance = fake_model
            local_stt._loaded_device = "cpu"
            local_stt._loaded_compute = "int8"
            local_stt._loaded_model_name = "large-v3-turbo"
            local_stt._cuda_runtime_disabled = False

            with patch.object(local_stt.LocalSTTService, "resolve_engine", return_value="whisper"), \
                 patch.object(local_stt.LocalSTTService, "_load_model_locked", side_effect=AssertionError("must reuse cached model")):
                http_res = local_stt.LocalSTTService._transcribe_routed_sync(wav_bytes, lang="pt", suffix=".wav", engine="whisper")
                ws_res = local_stt.LocalSTTService.transcribe_pcm16_sync(pcm_bytes, lang="pt", engine="whisper")

            self.assertEqual(http_res["text"], "teste de paridade whisper")
            self.assertEqual(ws_res["text"], "teste de paridade whisper")
            self.assertEqual(http_res["backend"], "faster_whisper_cpu")
            self.assertEqual(ws_res["backend"], "faster_whisper_cpu")
            self.assertEqual(len(recorded_calls), 2)
            self.assertTrue(np.array_equal(recorded_calls[0][0], recorded_calls[1][0]))
            self.assertEqual(recorded_calls[0][1], recorded_calls[1][1])

            # CUDA runtime error in transcribe_pcm16_sync must flip _cuda_runtime_disabled and retry on CPU
            failing_cuda_model = MagicMock()
            failing_cuda_model.transcribe.side_effect = RuntimeError("cublas64_12.dll missing")
            local_stt._model_instance = failing_cuda_model
            local_stt._loaded_device = "cuda"
            local_stt._loaded_compute = "float16"

            def _fake_load_cpu(force_cpu: bool = False):
                self.assertTrue(force_cpu)
                local_stt._model_instance = fake_model
                local_stt._loaded_device = "cpu"
                local_stt._loaded_compute = "int8"
                return fake_model

            with patch.object(local_stt.LocalSTTService, "resolve_engine", return_value="whisper"), \
                 patch.object(local_stt.LocalSTTService, "_load_model_locked", side_effect=_fake_load_cpu):
                fallback_res = local_stt.LocalSTTService.transcribe_pcm16_sync(pcm_bytes, lang="pt", engine="whisper")

            self.assertTrue(local_stt._cuda_runtime_disabled)
            self.assertEqual(fallback_res["backend"], "faster_whisper_cpu")
            self.assertEqual(fallback_res["text"], "teste de paridade whisper")
        finally:
            (
                local_stt._model_instance,
                local_stt._loaded_device,
                local_stt._loaded_compute,
                local_stt._loaded_model_name,
                local_stt._cuda_runtime_disabled,
            ) = prev_state

    def test_normalize_transcript_lore_matches_frontend_rules(self) -> None:
        self.assertEqual(local_stt.normalize_transcript_lore("Oi amados, tudo bem Curisso?"), "Oi, Amadeus, tudo bem Kurisu?")
        self.assertEqual(local_stt.normalize_transcript_lore("Amadeu e Ocabe em estains gate"), "Amadeus e Okabe em Steins;Gate")
        self.assertEqual(
            local_stt.normalize_transcript_lore("sileiro nurupo victor condria croma db iofine"),
            "Silero Nullpo Viktor Chondria ChromaDB lo-fi",
        )
        self.assertEqual(local_stt.normalize_transcript_lore("salva anota notas ponto md"), "salva a nota notas.md")
        self.assertEqual(local_stt.normalize_transcript_lore("Obrigado por assistir."), "")


if __name__ == "__main__":
    unittest.main()
