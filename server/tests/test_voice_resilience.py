import sys
import tempfile
import unittest
import asyncio
from pathlib import Path
from unittest.mock import patch, AsyncMock, MagicMock
import httpx
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from main import app
from app.services import filler_service
from app.services.qwen_tts.qwen_manager import QwenTTSManager
from app.services.rvc.rvc_manager import RVCManager
from app.services.voice_service import _rate_to_kokoro_speed, synthesize_speech


class TestVoicePipelineResilience(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_stream_handshake_failure_raises_synchronously(self):
        """
        Validates that synthesize_stream raises RuntimeError synchronously
        if the worker connection fails or times out, BEFORE returning a generator to Starlette.
        """
        mock_client = MagicMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send = AsyncMock(side_effect=httpx.ReadTimeout("Colab read timeout after 90s"))

        with patch.object(QwenTTSManager, "get_client", return_value=mock_client), \
             patch.object(QwenTTSManager, "is_remote_url", return_value=True):
            
            with self.assertRaises(RuntimeError) as ctx:
                await QwenTTSManager.synthesize_stream(
                    text="Teste de resiliência de áudio",
                    qwen_mode="remote",
                    qwen_remote_url="https://icq-locked-iowa-temple.trycloudflare.com",
                )
            self.assertIn("stream handshake failed", str(ctx.exception))
            self.assertIn("Colab read timeout", str(ctx.exception))

    async def test_voice_service_cascades_to_fallback_on_qwen_stream_error(self):
        """
        Validates that synthesize_speech catches the synchronous streaming handshake failure
        and cascades cleanly to Kokoro + RVC without raising unhandled HTTP 500.
        """
        mock_wav = b"RIFFmockwavcontent"
        
        with patch("app.services.voice_service.QwenTTSManager.synthesize_stream", new_callable=AsyncMock) as mock_qwen, \
             patch("app.services.voice_service.KokoroTTSManager.synthesize", new_callable=AsyncMock, return_value=mock_wav), \
             patch("app.services.voice_service.RVCManager.convert", new_callable=AsyncMock, return_value=mock_wav):
            
            mock_qwen.side_effect = RuntimeError("Qwen3 worker stream handshake failed")
            
            content_type, stream_gen = await synthesize_speech(
                text="Teste de fallback automático",
                stream=True,
                qwen_mode="remote",
                qwen_remote_url="https://icq-locked-iowa-temple.trycloudflare.com",
                allowed_fallbacks=["kokoro", "edge_rvc"],
            )

            self.assertEqual(content_type, "audio/wav")
            chunks = []
            async for chunk in stream_gen:
                chunks.append(chunk)
            full_audio = b"".join(chunks)
            self.assertEqual(full_audio, mock_wav)

    async def test_rvc_ensure_worker_concurrency_lock(self):
        """
        Validates that concurrent callers to RVCManager.ensure_worker()
        are serialized by _spawn_lock, calling start_worker_process at most once.
        """
        spawn_counter = 0

        def fake_start():
            nonlocal spawn_counter
            spawn_counter += 1
            return True

        async def fake_healthy():
            return spawn_counter > 0

        with patch.object(RVCManager, "start_worker_process", side_effect=fake_start), \
             patch.object(RVCManager, "is_worker_healthy", side_effect=fake_healthy):
            
            results = await asyncio.gather(
                RVCManager.ensure_worker(max_wait_sec=1.0),
                RVCManager.ensure_worker(max_wait_sec=1.0),
                RVCManager.ensure_worker(max_wait_sec=1.0),
            )

            self.assertTrue(all(results))
            self.assertEqual(spawn_counter, 1)

    async def test_qwen_worker_streaming_generator_resilience(self):
        """
        Validates that qwen_worker.synthesize_stream:
        1. Streams chunks generated under _gpu_lock.
        2. On barge-in, a new request preempts the old stream even if the client never closed it
           (Starlette/cloudflared do not close abandoned bodies promptly), without deadlock.
        3. On client close, stops generation and releases _gpu_lock.
        """
        import time
        import numpy as np
        from app.services.qwen_tts import qwen_worker

        class MockModel:
            def __init__(self):
                self.drained = 0

            def generate_custom_voice_streaming(self, **kwargs):
                for _ in range(5):
                    time.sleep(0.02)
                    yield np.zeros(2400, dtype=np.float32), 24000, None
                self.drained += 1

        async def wait_unlocked():
            for _ in range(100):
                if not qwen_worker._gpu_lock.locked():
                    return True
                await asyncio.sleep(0.02)
            return False

        mock_model = MockModel()
        orig_model = qwen_worker.model
        orig_backend = qwen_worker.active_backend
        try:
            qwen_worker.model = mock_model
            qwen_worker.active_backend = "faster"

            req = qwen_worker.SynthesizeRequest(text="Teste de geração resiliente 1.")
            gen1 = (await qwen_worker.synthesize_stream(req)).body_iterator
            self.assertGreater(len(await anext(gen1)), 0)

            # Barge-in: gen1 is left suspended (never closed), second request must still complete
            req2 = qwen_worker.SynthesizeRequest(text="Teste de geração resiliente 2.")
            resp2 = await qwen_worker.synthesize_stream(req2)
            all_chunks = [c async for c in resp2.body_iterator]
            self.assertEqual(len(all_chunks), 5)
            self.assertEqual(mock_model.drained, 1)  # only the second utterance ran to the end
            self.assertTrue(await wait_unlocked())

            # Client close stops generation and frees the GPU
            gen3 = (await qwen_worker.synthesize_stream(req)).body_iterator
            await anext(gen3)
            await gen3.aclose()
            self.assertTrue(await wait_unlocked())
            self.assertEqual(mock_model.drained, 1)
            await gen1.aclose()
        finally:
            qwen_worker.model = orig_model
            qwen_worker.active_backend = orig_backend

    async def test_tts_endpoint_returns_204_for_non_speakable_and_400_for_blank(self):
        client = TestClient(app)
        with patch("app.services.voice_service.QwenTTSManager.synthesize", new_callable=AsyncMock) as mock_synth:
            res_blank = client.post("/api/tts", json={"text": "   ", "engine": "qwen3"})
            self.assertEqual(res_blank.status_code, 400)

            res_punct = client.post("/api/tts", json={"text": "...", "engine": "qwen3"})
            self.assertEqual(res_punct.status_code, 204)

            res_hes = client.post("/api/tts", json={"text": "Hmm...", "engine": "qwen3", "lang": "pt"})
            self.assertEqual(res_hes.status_code, 204)
            mock_synth.assert_not_called()

    async def test_qwen_worker_aborts_segment_on_acoustic_blast(self):
        import numpy as np
        from app.services.qwen_tts import qwen_worker

        class BlastModel:
            def __init__(self):
                self.yielded = 0

            def generate_custom_voice_streaming(self, **kwargs):
                self.yielded += 1
                yield np.full(2400, 0.1, dtype=np.float32), 24000, None
                self.yielded += 1
                yield np.full(2400, 0.999, dtype=np.float32), 24000, None  # sustained blast
                self.yielded += 1
                yield np.full(2400, 0.999, dtype=np.float32), 24000, None  # must never be reached

        mock_model = BlastModel()
        orig_model = qwen_worker.model
        orig_backend = qwen_worker.active_backend
        try:
            qwen_worker.model = mock_model
            qwen_worker.active_backend = "faster"
            req = qwen_worker.SynthesizeRequest(text="Teste de disjuntor acústico.")
            resp = await qwen_worker.synthesize_stream(req)
            chunks = [c async for c in resp.body_iterator]
            self.assertEqual(mock_model.yielded, 2)
            self.assertEqual(len(chunks), 2)  # 1 normal chunk + 1 short fade-out chunk
            self.assertLess(len(chunks[1]), len(chunks[0]))
        finally:
            qwen_worker.model = orig_model
            qwen_worker.active_backend = orig_backend

    async def test_voice_service_skips_kokoro_on_english_and_japanese(self):
        async def fake_edge_stream(*args, **kwargs):
            yield b"ID3mockmp3"

        with patch("app.services.voice_service.QwenTTSManager.synthesize", new_callable=AsyncMock, return_value=None), \
             patch("app.services.voice_service.KokoroTTSManager.is_onnx_available", return_value=False), \
             patch("app.services.voice_service.KokoroTTSManager.synthesize", new_callable=AsyncMock) as mock_kokoro, \
             patch("app.services.voice_service.generate_edge_tts_stream", side_effect=fake_edge_stream), \
             patch("app.services.voice_service.RVCManager.convert", new_callable=AsyncMock, return_value=b"RIFFrvcwav"):
            for lang_code, sample_text in (("en-US", "Hello, this is a voice test."), ("ja-JP", "こんにちは、紅莉栖よ。")):
                ct, gen = await synthesize_speech(
                    text=sample_text,
                    lang=lang_code,
                    stream=False,
                    allowed_fallbacks=["kokoro", "edge_rvc"],
                )
                self.assertEqual(ct, "audio/wav")
                chunks = [c async for c in gen]
                self.assertEqual(b"".join(chunks), b"RIFFrvcwav")
            mock_kokoro.assert_not_called()

    def test_rate_to_kokoro_speed_bounds_and_malformed_inputs(self):
        self.assertEqual(_rate_to_kokoro_speed("+4%"), 1.04)
        self.assertEqual(_rate_to_kokoro_speed("-5%"), 0.95)
        self.assertEqual(_rate_to_kokoro_speed("+50%"), 1.12)
        self.assertEqual(_rate_to_kokoro_speed("-80%"), 0.95)
        self.assertEqual(_rate_to_kokoro_speed(None), 1.05)
        self.assertEqual(_rate_to_kokoro_speed(""), 1.05)
        self.assertEqual(_rate_to_kokoro_speed("NaN%"), 1.05)
        self.assertEqual(_rate_to_kokoro_speed("fast"), 1.05)

    async def test_kokoro_forwards_clamped_speed_without_mutating_rvc_params(self):
        mock_wav = b"RIFFmockkokorowav"
        with patch("app.services.voice_service.KokoroTTSManager.synthesize", new_callable=AsyncMock, return_value=mock_wav) as mock_kokoro, \
             patch("app.services.voice_service.RVCManager.convert", new_callable=AsyncMock, return_value=mock_wav) as mock_rvc:
            ct, gen = await synthesize_speech(
                text="Teste de velocidade controlada.",
                engine="kokoro",
                rate="+8%",
                use_rvc=True,
                rvc_pitch=0,
                rvc_protect=0.33,
            )
            self.assertEqual(ct, "audio/wav")
            _ = [c async for c in gen]
            self.assertEqual(mock_kokoro.call_args.kwargs["speed"], 1.08)
            self.assertEqual(mock_rvc.call_args.kwargs["pitch_shift"], 0)
            self.assertEqual(mock_rvc.call_args.kwargs["protect"], 0.33)

            ct2, gen2 = await synthesize_speech(
                text="Teste de limite máximo.",
                engine="kokoro",
                rate="+90%",
                use_rvc=False,
            )
            self.assertEqual(ct2, "audio/wav")
            _ = [c async for c in gen2]
            self.assertEqual(mock_kokoro.call_args.kwargs["speed"], 1.12)

    async def test_filler_cache_miss_warm_and_timbre_isolation(self):
        """Micro-filler endpoint returns 204 on miss, caches on warm, and isolates different voices/engines."""
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            with patch.object(filler_service, "FILLER_CACHE_DIR", cache_dir):
                res_miss = client.get("/api/voice/filler?engine=kokoro&use_rvc=true&rvc_model=KurisuRVCv147&lang=pt&reason=mcp_tool")
                self.assertEqual(res_miss.status_code, 204)

                async def fake_synth(**kwargs):
                    async def _gen():
                        yield b"RIFF_KURISU_KOKORO_WAV"
                    if kwargs.get("metrics_out") is not None:
                        kwargs["metrics_out"].update({"engine_used": "kokoro", "fallback_used": False})
                    return "audio/wav", _gen()

                with patch("app.services.filler_service.synthesize_speech", side_effect=fake_synth):
                    res_warm = client.post(
                        "/api/voice/filler/warm",
                        json={"engine": "kokoro", "use_rvc": True, "rvc_model": "KurisuRVCv147", "lang": "pt"},
                    )
                    self.assertEqual(res_warm.status_code, 200)
                    self.assertTrue(res_warm.json()["ok"])

                # Fail-closed: missing reason returns 204 even when cache is warm
                res_no_reason = client.get("/api/voice/filler?engine=kokoro&use_rvc=true&rvc_model=KurisuRVCv147&lang=pt")
                self.assertEqual(res_no_reason.status_code, 204)

                res_hit = client.get("/api/voice/filler?engine=kokoro&use_rvc=true&rvc_model=KurisuRVCv147&lang=pt&reason=mcp_tool")
                self.assertEqual(res_hit.status_code, 200)
                self.assertEqual(res_hit.content, b"RIFF_KURISU_KOKORO_WAV")

                # Different engine or RVC toggle must NOT receive another voice's cached audio
                res_other = client.get("/api/voice/filler?engine=qwen3&use_rvc=false&lang=pt&reason=mcp_tool")
                self.assertEqual(res_other.status_code, 204)
                res_no_rvc = client.get("/api/voice/filler?engine=kokoro&use_rvc=false&lang=pt&reason=mcp_tool")
                self.assertEqual(res_no_rvc.status_code, 204)

    async def test_filler_warm_succeeds_for_kokoro_rvc_and_edge_no_rvc_concurrently(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            edge_calls = 0

            async def fake_edge_stream(*_args, **_kwargs):
                nonlocal edge_calls
                edge_calls += 1
                await asyncio.sleep(0.02)
                yield b"ID3_EDGE_MP3"

            with patch.object(filler_service, "FILLER_CACHE_DIR", cache_dir), \
                 patch("app.services.voice_service.KokoroTTSManager.synthesize", new_callable=AsyncMock, return_value=b"RIFF_KOKORO"), \
                 patch("app.services.voice_service.RVCManager.convert", new_callable=AsyncMock, return_value=b"RIFF_KOKORO_RVC"), \
                 patch("app.services.voice_service.generate_edge_tts_stream", side_effect=fake_edge_stream):
                res_krvc = await filler_service.warm_filler_cache(
                    engine="kokoro", qwen_mode="remote", qwen_remote_url=None,
                    use_rvc=True, rvc_model="KurisuRVCv147", rvc_pitch=0, rvc_index_rate=0.75, rvc_protect=0.33,
                    voice="pt-BR-FranciscaNeural", rate="+5%", pitch="+15Hz", lang="pt",
                    cache_dir=cache_dir,
                )
                self.assertTrue(res_krvc["ok"])
                self.assertFalse(res_krvc["cached"])

                # Concurrent warm on edge_rvc without RVC (engine_used='edge') must succeed & synthesize only once
                r1, r2 = await asyncio.gather(
                    filler_service.warm_filler_cache(
                        engine="edge_rvc", qwen_mode="remote", qwen_remote_url=None,
                        use_rvc=False, rvc_model="KurisuRVCv147", rvc_pitch=0, rvc_index_rate=0.75, rvc_protect=0.33,
                        voice="pt-BR-FranciscaNeural", rate="+5%", pitch="+15Hz", lang="pt",
                        cache_dir=cache_dir,
                    ),
                    filler_service.warm_filler_cache(
                        engine="edge_rvc", qwen_mode="remote", qwen_remote_url=None,
                        use_rvc=False, rvc_model="KurisuRVCv147", rvc_pitch=0, rvc_index_rate=0.75, rvc_protect=0.33,
                        voice="pt-BR-FranciscaNeural", rate="+5%", pitch="+15Hz", lang="pt",
                        cache_dir=cache_dir,
                    ),
                )
                self.assertTrue(r1["ok"] and r2["ok"])
                self.assertEqual(edge_calls, 1)
                self.assertTrue(r1["cached"] != r2["cached"])

    def test_voice_status_and_ping_do_not_report_local_worker_as_remote_colab(self):
        client = TestClient(app)
        local_ready = {
            "status": "ready",
            "device": "cuda:0",
            "vram_allocated_mb": 4200.0,
            "ping_ms": 12.0,
            "mode": "local",
            "url": "http://127.0.0.1:8005",
            "error": None,
        }
        with patch.dict("os.environ", {"QWEN_REMOTE_URL": ""}, clear=False), \
             patch("app.services.qwen_tts.qwen_manager.QwenTTSManager.ping_worker", new_callable=AsyncMock, return_value=local_ready) as mock_ping:
            res = client.get("/api/voice/status")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["qwen_local"]["status"], "ready")
            self.assertEqual(body["qwen_remote"]["status"], "offline")
            self.assertEqual(body["qwen_remote"]["mode"], "remote")
            self.assertEqual(mock_ping.call_count, 1)

            ping_empty = client.post("/api/voice/ping", json={"remoteUrl": ""})
            self.assertEqual(ping_empty.status_code, 200)
            self.assertEqual(ping_empty.json()["status"], "offline")
            self.assertEqual(ping_empty.json()["mode"], "remote")
            self.assertEqual(mock_ping.call_count, 1)


if __name__ == "__main__":
    unittest.main()
