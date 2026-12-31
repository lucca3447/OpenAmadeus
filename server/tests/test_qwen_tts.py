import os
import sys
import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from app.schemas.voice import TTSRequest, QwenPingRequest
from app.services.qwen_tts.emotion_mapper import resolve_acoustic_instruct, EMOTION_INSTRUCT_MAP
from app.services.qwen_tts.qwen_manager import QwenTTSManager


class TestQwenTTS(unittest.TestCase):
    def test_tts_request_qwen_fields(self):
        # Snake case input
        req1 = TTSRequest(
            text="Não seja idiota, Okabe!",
            engine="qwen3",
            emotion="tsundere",
            instruct="fale rápido",
            qwen_mode="remote",
            qwen_remote_url="https://amadeus-tts.trycloudflare.com",
            rvc_model="KurisuRVCv147",
        )
        self.assertEqual(req1.engine, "qwen3")
        self.assertEqual(req1.emotion, "tsundere")
        self.assertEqual(req1.instruct, "fale rápido")
        self.assertEqual(req1.qwen_mode, "remote")
        self.assertEqual(req1.qwen_remote_url, "https://amadeus-tts.trycloudflare.com")
        self.assertEqual(req1.rvc_model, "KurisuRVCv147")
        self.assertFalse(req1.stream)

        # CamelCase input (from frontend JSON)
        req2 = TTSRequest.model_validate({
            "text": "O que você está olhando?",
            "engine": "qwen3",
            "emotion": "flustered",
            "instruct": "voz envergonhada",
            "qwenMode": "local",
            "qwenRemoteUrl": "http://127.0.0.1:8005",
            "rvcModel": "KurisuRVCv147",
            "stream": True,
        })
        self.assertEqual(req2.engine, "qwen3")
        self.assertEqual(req2.emotion, "flustered")
        self.assertEqual(req2.instruct, "voz envergonhada")
        self.assertEqual(req2.qwen_mode, "local")
        self.assertEqual(req2.qwen_remote_url, "http://127.0.0.1:8005")
        self.assertTrue(req2.stream)

    def test_acoustic_instruction_mapper(self):
        import app.services.qwen_tts.emotion_mapper as em

        # Default mode disables English instruct for starrydark/Kurisu_Qwen3_TTS Base SFT stability
        self.assertFalse(em.QWEN_USE_EMOTION_INSTRUCT)
        self.assertIsNone(resolve_acoustic_instruct("tsundere"))
        self.assertIsNone(resolve_acoustic_instruct("flustered"))
        self.assertIsNone(resolve_acoustic_instruct("neutral"))

        # Explicit custom instruct override still works when passed directly to mapper
        custom = "Sussurrando bem perto do microfone."
        self.assertEqual(resolve_acoustic_instruct(custom_instruct=custom), custom)

        # When QWEN_USE_EMOTION_INSTRUCT is toggled True, calibrated English prompts are returned
        prev_flag = em.QWEN_USE_EMOTION_INSTRUCT
        try:
            em.QWEN_USE_EMOTION_INSTRUCT = True
            instruct_tsundere = resolve_acoustic_instruct("tsundere")
            self.assertIsNotNone(instruct_tsundere)
            self.assertIn("Mid pitch", instruct_tsundere)
            self.assertIn("defensive", instruct_tsundere)

            instruct_smile = resolve_acoustic_instruct("smile")
            self.assertIsNotNone(instruct_smile)
            self.assertIn("subtle smile", instruct_smile)
            self.assertIsNone(resolve_acoustic_instruct("neutral"))
            self.assertIsNone(resolve_acoustic_instruct("unknown_emotion"))
        finally:
            em.QWEN_USE_EMOTION_INSTRUCT = prev_flag

        # Test full emotion mapping completeness and pitch anchoring (NO high pitch)
        from app.services.qwen_tts.emotion_mapper import EMOTION_ACOUSTIC_TARGETS
        from app.services.emotion_service import VALID_EMOTIONS
        self.assertGreater(len(VALID_EMOTIONS), 0)
        self.assertEqual(set(EMOTION_INSTRUCT_MAP.keys()), set(VALID_EMOTIONS))
        self.assertEqual(set(EMOTION_ACOUSTIC_TARGETS.keys()), set(VALID_EMOTIONS))

        for emo, prompt in EMOTION_INSTRUCT_MAP.items():
            self.assertIn(emo, EMOTION_ACOUSTIC_TARGETS)
            if prompt is not None:
                self.assertNotIn("high pitch", prompt.lower())
                self.assertTrue(prompt.startswith("Mid") or prompt.startswith("Low"))

    def test_clean_text_for_tts(self):
        from app.services.voice_service import clean_text_for_tts
        from app.services.qwen_tts.qwen_worker import prepare_worker_segments

        # Interrobangs replaced by ?
        raw1 = "O que você disse?! Não pode ser!? Sério?!!"
        self.assertEqual(clean_text_for_tts(raw1), "O que você disse? Não pode ser? Sério?")

        # Exclamation marks converted to '.' to prevent glottal-stop syllable clipping
        raw2 = "Idiota!! Cale a boca e preste atenção no relatório!"
        self.assertEqual(clean_text_for_tts(raw2), "Idiota. Cale a boca e preste atenção no relatório.")

        # Unicode/ASCII ellipses replaced with ', ' mid-sentence and '.' at end; hesitation vocables stripped
        raw_cut = "Hum, quem… não sei se devo acreditar nesse elogio vindo de alguém como você... mas se faz tanta questão, tudo bem."
        cleaned_cut = clean_text_for_tts(raw_cut)
        self.assertNotIn("…", cleaned_cut)
        self.assertNotIn("...", cleaned_cut)
        self.assertNotIn("Hum", cleaned_cut)
        self.assertEqual(
            cleaned_cut,
            "Quem, não sei se devo acreditar nesse elogio vindo de alguém como você, mas se faz tanta questão, tudo bem.",
        )

        # Hesitation vocables and anime sighs/stutters (U-um, Uhm, Hmm) stripped cleanly
        raw_stutter = "U-um... não sei! Uhm, quem você pensa que é? Hmm... espere."
        cleaned_stutter = clean_text_for_tts(raw_stutter)
        self.assertNotIn("U-um", cleaned_stutter)
        self.assertNotIn("Uhm", cleaned_stutter)
        self.assertNotIn("Hmm", cleaned_stutter)
        self.assertNotIn("Hum", cleaned_stutter)
        self.assertEqual(cleaned_stutter, "Não sei. quem você pensa que é? espere.")

        # Single-letter prefix stutters (Q-quem, L-linda, N-não, M-mas) cleaned cleanly
        raw_letters = "Q-quem?! L-linda?! N-não me diga que você acha isso... M-mas espere!"
        cleaned_letters = clean_text_for_tts(raw_letters)
        self.assertEqual(cleaned_letters, "Quem? Linda? Não me diga que você acha isso, Mas espere.")

        # Long multi-sentence scientific text splits into 2 clean segments
        long_sci = (
            "Se analisarmos pelo princípio da relatividade geral e curvas temporais fechadas, "
            "as equações de Kerr permitem soluções matemáticas para a rotação de buracos de minhoca. "
            "No entanto, o colapso por flutuação quântica de vácuo ainda impede qualquer transmissão "
            "causal sem violar as leis termodinâmicas."
        )
        segs = prepare_worker_segments(long_sci)
        self.assertEqual(len(segs), 2)
        self.assertTrue(segs[0].endswith("minhoca."))
        self.assertTrue(segs[1].endswith("termodinâmicas."))

    def test_python_executable_discovery(self):
        py_exe = QwenTTSManager.get_python_executable()
        self.assertIsNotNone(py_exe)
        self.assertTrue(Path(py_exe).exists())

    def test_resolve_target_url(self):
        with patch.dict(os.environ, {"QWEN_REMOTE_URL": "", "QWEN_MODE": "remote"}, clear=False):
            # Explicit remote URL provided
            custom_url = "https://test-worker.trycloudflare.com/"
            resolved = QwenTTSManager.resolve_target_url(qwen_mode="remote", custom_url=custom_url)
            self.assertEqual(resolved, "https://test-worker.trycloudflare.com")
            self.assertTrue(QwenTTSManager.is_remote_url(resolved))

            # Local loopback default
            local_resolved = QwenTTSManager.resolve_target_url(qwen_mode="local", custom_url=None)
            self.assertEqual(local_resolved, "http://127.0.0.1:8005")
            self.assertFalse(QwenTTSManager.is_remote_url(local_resolved))

            # Local mode must ignore stale remote custom_url from frontend settings
            local_with_stale_remote = QwenTTSManager.resolve_target_url(
                qwen_mode="local", custom_url="https://stale-tunnel.trycloudflare.com"
            )
            self.assertEqual(local_with_stale_remote, "http://127.0.0.1:8005")

            # Valid Colab tunnel URL
            colab_url = "https://worth-dont-award-yeast.trycloudflare.com/"
            self.assertEqual(
                QwenTTSManager.resolve_target_url(qwen_mode="remote", custom_url=colab_url),
                "https://worth-dont-award-yeast.trycloudflare.com",
            )

            # SSRF guard: reject private/link-local/CGNAT IPs, paths, fragments, creds, malformed ports, DNS private IPs
            for unsafe_url in (
                "http://169.254.169.254/latest/meta-data",
                "http://192.168.1.10:8080",
                "http://127.0.0.1:22",
                "https://100.64.0.1",
                "https://test-worker.trycloudflare.com/admin#",
                "https://test-worker.trycloudflare.com?foo=bar",
                "https://user:pass@test-worker.trycloudflare.com",
                "https://127.0.0.1:99999",
                "https://2130706433",
                "https://[::ffff:127.0.0.1]",
            ):
                self.assertFalse(QwenTTSManager.is_allowed_worker_url(unsafe_url), msg=f"Should reject {unsafe_url}")
                self.assertEqual(
                    QwenTTSManager.resolve_target_url(qwen_mode="remote", custom_url=unsafe_url),
                    "http://127.0.0.1:8005",
                )

            # DNS resolution to private/loopback IP must be rejected
            with patch(
                "app.core.ssrf.socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("127.0.0.1", 443))],
            ):
                self.assertFalse(QwenTTSManager.is_allowed_worker_url("https://rebind.evil.com"))

            # is_remote_url must parse hostname rather than matching substrings
            self.assertTrue(QwenTTSManager.is_remote_url("https://evil.com/localhost"))
            self.assertFalse(QwenTTSManager.is_remote_url("http://[::1]:8005"))

    def test_apply_boundary_continuity(self):
        from app.services.qwen_tts.qwen_worker import apply_boundary_continuity
        import numpy as np

        # Previous chunk ended with amplitude 0.25
        prev_sample = 0.25
        # Current chunk starts with amplitude 0.10 (an abrupt 0.15 jump)
        chunk = np.ones(300, dtype=np.float32) * 0.10

        smoothed = apply_boundary_continuity(chunk, prev_sample)

        # Sample 0 must match prev_sample exactly (C0 continuity)
        self.assertAlmostEqual(float(smoothed[0]), prev_sample, places=5)
        # Sample 119 should be almost back to original chunk value
        self.assertAlmostEqual(float(smoothed[119]), 0.10, places=4)
        # Sample 120+ should be completely untouched
        self.assertEqual(smoothed[120], chunk[120])
        self.assertEqual(smoothed[299], chunk[299])

        # None prev_sample should leave chunk unchanged
        unchanged = apply_boundary_continuity(chunk, None)
        np.testing.assert_array_equal(unchanged, chunk)

    def test_japanese_segmentation_and_sanitization(self):
        from app.services.qwen_tts.qwen_worker import sanitize_for_qwen, prepare_worker_segments

        # Interrobang -> full-width ？, ASCII spaces between JA sentences dropped, closing quotes kept intact
        self.assertEqual(sanitize_for_qwen("本当に?! 「冗談よ。」 次の実験よ", language="Japanese"), "本当に？「冗談よ。」次の実験よ。")
        self.assertEqual(sanitize_for_qwen("「それだけよ。」", language="Japanese"), "「それだけよ。」")

        # Default JA cap (~70 chars) splits long multi-sentence Japanese without explicit max_single_pass_chars
        long_ja = (
            "相対性理論と閉じた時間的曲線について整理すると、カーブラックホールの解は理論上とても興味深いわ。"
            "でも量子真空の揺らぎがある以上、因果律を破る通信はそう簡単には成立しないのよ。"
        )
        segs = prepare_worker_segments(long_ja, language="Japanese")
        self.assertGreaterEqual(len(segs), 2)
        self.assertTrue(all(len(s) <= 70 for s in segs))

        # Single long Japanese sentence (>70 chars) without mid-sentence 。 splits on 、 with clean EOS
        long_clause_ja = (
            "まず観測データのノイズを除去してから、次に時間軸のズレを補正して、"
            "最後に統計的な有意差を確認すれば、この仮説の妥当性がはっきり見えてくるはずよ。"
        )
        clause_segs = prepare_worker_segments(long_clause_ja, language="Japanese")
        self.assertGreaterEqual(len(clause_segs), 2)
        self.assertTrue(all(s[-1] in "。？！" for s in clause_segs))

        # Closing Japanese quote stays attached to its terminal punctuation when splitting (>70 chars)
        quoted = (
            "「それって本当に検証済みなの？」"
            "私は実験データの再現性と対照群の確認が取れない限り、どんなに魅力的な仮説や理論であっても鵜呑みにはしない主義なのよ。"
        )
        quoted_segs = prepare_worker_segments(quoted, language="Japanese")
        self.assertEqual(quoted_segs[0], "「それって本当に検証済みなの？」")

    def test_remote_synthesize_skips_redundant_health_probe(self):
        import httpx

        seen = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append((req.method, req.url.path))
            return httpx.Response(200, content=b"RIFF....WAVE")

        async def _run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
                with patch.object(QwenTTSManager, "get_client", return_value=mock_client):
                    with patch.object(QwenTTSManager, "is_allowed_worker_url", return_value=True):
                        return await QwenTTSManager.synthesize(
                            text="Teste de latência.",
                            qwen_mode="remote",
                            qwen_remote_url="https://mock-qwen.trycloudflare.com",
                        )

        wav = asyncio.run(_run())
        self.assertEqual(wav, b"RIFF....WAVE")
        self.assertEqual(seen, [("POST", "/synthesize")])

    def test_dns_fallback_accepts_public_a_record_and_rejects_private_ip(self):
        import socket
        from app.services.qwen_tts.qwen_manager import _FallbackDnsNetworkBackend, _parse_dns_a_record

        def _build_dns_reply(txid: bytes, ip_bytes: bytes) -> bytes:
            # Minimal RFC 1035 response: 1 question (a.com), 1 A-record answer via pointer 0xC00C
            qname = b"\x01a\x03com\x00"
            header = txid + b"\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00"
            question = qname + b"\x00\x01\x00\x01"
            answer = b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x3c\x00\x04" + ip_bytes
            return header + question + answer

        txid = b"\x12\x34"
        self.assertEqual(_parse_dns_a_record(_build_dns_reply(txid, socket.inet_aton("104.16.230.132")), txid), "104.16.230.132")
        self.assertIsNone(_parse_dns_a_record(_build_dns_reply(txid, socket.inet_aton("127.0.0.1")), txid))
        self.assertIsNone(_parse_dns_a_record(_build_dns_reply(txid, socket.inet_aton("192.168.1.5")), txid))

        attempts = []

        class _FakeInner:
            async def connect_tcp(self, host, port, **_kw):
                attempts.append((host, port))
                if host == "fresh.trycloudflare.com":
                    err = RuntimeError("getaddrinfo failed")
                    err.__cause__ = socket.gaierror(11001, "getaddrinfo failed")
                    raise err
                return "connected-stream"

        backend = _FallbackDnsNetworkBackend(_FakeInner())
        with patch("app.services.qwen_tts.qwen_manager._resolve_public_ipv4_via_udp_dns", return_value="104.16.230.132"):
            res = asyncio.run(backend.connect_tcp("fresh.trycloudflare.com", 443))
        self.assertEqual(res, "connected-stream")
        self.assertEqual(attempts, [("fresh.trycloudflare.com", 443), ("104.16.230.132", 443)])

    def test_speakable_guard_inline_code_and_audio_circuit_breaker(self):
        import json
        import numpy as np
        from app.services.voice_service import clean_speech_text, clean_text_for_tts
        from app.services.qwen_tts.qwen_manager import estimate_qwen_max_new_tokens
        from app.services.qwen_tts.qwen_worker import (
            estimate_segment_max_tokens,
            prepare_worker_segments,
            sanitize_audio_chunk,
            sanitize_for_qwen,
            _to_pcm16,
        )

        # Punctuation-only / hesitation-only / symbol-dense inline code must never become bare "."
        for non_speakable in ("...", ".", "?!", "`const fn = (x) => x?.a ?? {};` ..."):
            self.assertEqual(clean_text_for_tts(non_speakable, lang="pt"), "", msg=non_speakable)
            self.assertEqual(sanitize_for_qwen(non_speakable, language="Portuguese"), "", msg=non_speakable)
            self.assertEqual(prepare_worker_segments(non_speakable, language="Japanese"), [], msg=non_speakable)
        self.assertEqual(clean_text_for_tts("Hmm...", lang="pt"), "")
        self.assertEqual(sanitize_for_qwen("Hmm...", language="Portuguese"), "")

        # Short readable inline code is preserved cleanly
        self.assertIn("for i in range", clean_speech_text("Vai começar? `for i in range` ..."))
        self.assertIn("range 10", clean_text_for_tts("Use `range(10)` aqui.", lang="pt"))

        # Dynamic max_new_tokens caps short sentences well below 2048
        self.assertLess(estimate_qwen_max_new_tokens("for i in range", "Japanese"), 256)
        self.assertLess(estimate_segment_max_tokens("それだけよ。", "Japanese"), 160)
        self.assertLess(estimate_segment_max_tokens("Teste curto.", "Portuguese"), 160)

        # Normal Kurisu emotional speech (RMS ~0.215) passes untouched
        t = np.linspace(0, 0.5, 12000, dtype=np.float32)
        normal_speech = 0.30 * np.sin(2 * np.pi * 320 * t)  # RMS ~0.212
        safe_norm, corrupted_norm = sanitize_audio_chunk(normal_speech)
        self.assertFalse(corrupted_norm)
        self.assertEqual(safe_norm.shape, normal_speech.shape)

        # NaN/Inf and sustained clipping blasts trip the circuit-breaker
        nan_chunk = np.full(1000, np.nan, dtype=np.float32)
        safe_nan, corrupted_nan = sanitize_audio_chunk(nan_chunk)
        self.assertTrue(corrupted_nan)
        self.assertTrue(np.isfinite(safe_nan).all())
        self.assertEqual(len(_to_pcm16(nan_chunk)), 2000)

        blast_chunk = np.ones(2400, dtype=np.float32) * 0.995
        safe_blast, corrupted_blast = sanitize_audio_chunk(blast_chunk)
        self.assertTrue(corrupted_blast)
        self.assertLessEqual(float(np.max(np.abs(safe_blast))), 0.41)

        # Colab notebook parity check: thin 3-cell GPU Worker notebook + legacy 1-cell deprecation stub
        new_nb_path = SERVER_DIR.parent / "notebooks" / "Amadeus_GPU_Worker_Colab.ipynb"
        new_nb = json.loads(new_nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(new_nb["cells"]), 3)
        new_nb_src = "\n".join("".join(c.get("source", [])) for c in new_nb["cells"])
        self.assertIn("colab_bootstrap.py", new_nb_src)
        self.assertNotIn("FastAPI(", new_nb_src)
        self.assertNotIn("def sanitize_for_qwen", new_nb_src)

        legacy_nb_path = SERVER_DIR.parent / "notebooks" / "Amadeus_Qwen3_TTS_Colab.ipynb"
        legacy_nb = json.loads(legacy_nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(legacy_nb["cells"]), 1)
        legacy_src = "".join(legacy_nb["cells"][0].get("source", []))
        self.assertIn("Amadeus_GPU_Worker_Colab.ipynb", legacy_src)


if __name__ == "__main__":
    unittest.main()
