import asyncio
import io
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core import config
from app.services import local_stt
from app.services.local_stt import LocalSTTService, find_local_whisper_dir, is_hallucination_text


def _make_wav_bytes(
    duration_s: float = 0.8,
    sample_rate: int = 16000,
    channels: int = 1,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
) -> bytes:
    n_frames = int(round(duration_s * sample_rate))
    t = np.arange(n_frames, dtype=np.float32) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels > 1:
        interleaved = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    else:
        interleaved = mono
    pcm16 = np.clip(interleaved * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class _Seg:
    def __init__(self, text, no_speech_prob=0.05, avg_logprob=-0.25, compression_ratio=1.1):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob
        self.compression_ratio = compression_ratio


class _Info:
    def __init__(self, language="pt", duration=1.0):
        self.language = language
        self.duration = duration


class TestLocalSTTPipeline(unittest.TestCase):
    def tearDown(self):
        LocalSTTService.unload()
        local_stt._cuda_runtime_disabled = False

    def test_model_dir_priority_prefers_higher_quality_over_alphabetical(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            for name in ("base", "small", "tiny", "medium.part"):
                d = wdir / "faster_whisper" / name
                d.mkdir(parents=True)
                (d / "model.bin").write_bytes(b"weights")
            with patch.object(config, "get_weights_search_roots", return_value=[wdir]):
                chosen = find_local_whisper_dir()
                self.assertEqual(chosen, wdir / "faster_whisper" / "small")

    def test_wav_decoding_resamples_stereo_48k_to_16k_mono_and_discards_silence(self):
        silent_wav = _make_wav_bytes(duration_s=0.6, sample_rate=16000, amplitude=0.0)
        called = []

        class _ShouldNotRun:
            def transcribe(self, *_args, **_kwargs):
                called.append(True)
                return [], _Info()

        with patch.object(local_stt, "find_local_parakeet_dir", return_value=None), \
             patch.object(local_stt, "find_local_moonshine_dir", return_value=None), \
             patch.object(LocalSTTService, "_get_model", return_value=_ShouldNotRun()):
            res = asyncio.run(LocalSTTService.transcribe(silent_wav, lang="pt", mime_type="audio/wav"))
        self.assertEqual(res["text"], "")
        self.assertEqual(res.get("discarded_reason"), "silence")
        self.assertEqual(called, [])

        # Stereo 48 kHz voiced WAV decodes cleanly to 16 kHz mono float32 ndarray
        voiced_48k = _make_wav_bytes(duration_s=0.5, sample_rate=48000, channels=2, amplitude=0.3)
        seen = {}

        class _CaptureModel:
            def transcribe(self, audio_input, **kwargs):
                seen["audio"] = audio_input
                seen["kwargs"] = kwargs
                return [_Seg("ola kurisu")], _Info(language="pt", duration=0.5)

        with patch.object(local_stt, "find_local_parakeet_dir", return_value=None), \
             patch.object(local_stt, "find_local_moonshine_dir", return_value=None), \
             patch.object(LocalSTTService, "_get_model", return_value=_CaptureModel()):
            res = asyncio.run(LocalSTTService.transcribe(voiced_48k, lang="pt-BR", mime_type="audio/wav"))

        self.assertEqual(res["text"], "ola kurisu")
        self.assertIsInstance(seen["audio"], np.ndarray)
        self.assertEqual(seen["audio"].dtype, np.float32)
        self.assertAlmostEqual(seen["audio"].size, 8000, delta=32)
        # Short clip <= 1.2s disables internal faster-whisper VAD so short words are not dropped
        self.assertEqual(seen["kwargs"]["language"], "pt")
        self.assertFalse(seen["kwargs"]["condition_on_previous_text"])
        self.assertGreaterEqual(seen["kwargs"]["beam_size"], 3)
        self.assertFalse(seen["kwargs"]["vad_filter"])

    def test_long_clip_enables_tuned_vad_and_filters_hallucinations_and_low_confidence(self):
        long_wav = _make_wav_bytes(duration_s=2.0, sample_rate=16000, amplitude=0.25)
        captured_kwargs = {}

        class _HallucinatingModel:
            def transcribe(self, _audio, **kwargs):
                captured_kwargs.update(kwargs)
                return [_Seg("Obrigado por assistir.")], _Info(language="pt", duration=2.0)

        with patch.object(local_stt, "find_local_parakeet_dir", return_value=None), \
             patch.object(local_stt, "find_local_moonshine_dir", return_value=None), \
             patch.object(LocalSTTService, "_get_model", return_value=_HallucinatingModel()):
            res = asyncio.run(LocalSTTService.transcribe(long_wav, lang="pt", mime_type="audio/wav"))
        self.assertEqual(res["text"], "")
        self.assertEqual(res.get("discarded_reason"), "hallucination")
        self.assertTrue(captured_kwargs["vad_filter"])
        self.assertEqual(captured_kwargs["vad_parameters"]["threshold"], 0.35)

        class _NoSpeechModel:
            def transcribe(self, _audio, **_kwargs):
                return [_Seg("hmm", no_speech_prob=0.88, avg_logprob=-1.5)], _Info(language="en", duration=2.0)

        with patch.object(local_stt, "find_local_parakeet_dir", return_value=None), \
             patch.object(local_stt, "find_local_moonshine_dir", return_value=None), \
             patch.object(LocalSTTService, "_get_model", return_value=_NoSpeechModel()):
            res2 = asyncio.run(LocalSTTService.transcribe(long_wav, lang="en", mime_type="audio/wav"))
        self.assertEqual(res2["text"], "")
        self.assertEqual(res2.get("discarded_reason"), "low_confidence")

        # Direct hallucination helper checks (PT/EN/JA + repetition loop)
        for sample in (
            "Obrigado por assistir!",
            "Thank you for watching.",
            "ご視聴ありがとうございました。",
            "teste, teste, teste, teste, teste",
        ):
            self.assertTrue(is_hallucination_text(sample), sample)
        self.assertFalse(is_hallucination_text("Abre o VS Code por favor"))

    def test_cuda_load_falls_back_cleanly_to_cpu_int8(self):
        calls = []

        class _FakeWhisperModel:
            def __init__(self, model_dir, device, compute_type):
                calls.append((device, compute_type))
                if device == "cuda":
                    raise RuntimeError("cublas64_12.dll not found")

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "faster_whisper" / "small"
            mdir.mkdir(parents=True)
            (mdir / "model.bin").write_bytes(b"ok")

            fake_fw = type("FakeFW", (), {"WhisperModel": _FakeWhisperModel})
            with patch.object(config, "get_weights_search_roots", return_value=[Path(tmp)]), \
                 patch.object(local_stt, "_can_use_cuda", return_value=(True, "cuda_ready")), \
                 patch.dict(sys.modules, {"faster_whisper": fake_fw}):
                model = LocalSTTService._get_model()

            self.assertIsNotNone(model)
            self.assertEqual(calls, [("cuda", "float16"), ("cuda", "int8_float16"), ("cpu", "int8")])
            info = LocalSTTService.get_runtime_info()
            self.assertEqual(info["device"], "cpu")
            self.assertEqual(info["compute_type"], "int8")
            self.assertEqual(info["model"], "small")

    def test_webm_decode_falls_back_to_pyav_when_metadata_errors_unsupported(self):
        try:
            import av
            import faster_whisper  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"Optional STT deps not installed: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            webm_path = Path(tmp) / "clip.webm"
            with av.open(str(webm_path), mode="w", format="webm") as out_c:
                stream = out_c.add_stream("libopus", rate=48000)
                stream.layout = "mono"
                n = 960 * 15  # 300ms at 48 kHz
                t = np.arange(n, dtype=np.float32) / 48000.0
                pcm = (0.35 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype(np.int16)
                for i in range(0, n, 960):
                    frame = av.AudioFrame.from_ndarray(pcm[i : i + 960].reshape(1, -1), format="s16", layout="mono")
                    frame.sample_rate = 48000
                    for pkt in stream.encode(frame):
                        out_c.mux(pkt)
                for pkt in stream.encode(None):
                    out_c.mux(pkt)

            raw = webm_path.read_bytes()
            decoded = local_stt._decode_audio_to_16k_mono(raw, webm_path, ".webm")
            self.assertIsNotNone(decoded)
            samples, duration_s, rms, peak = decoded
            self.assertEqual(samples.dtype, np.float32)
            self.assertGreater(duration_s, 0.2)
            self.assertGreater(rms, 0.05)
            self.assertGreater(peak, 0.1)

    def test_can_use_cuda_skips_when_cublas12_missing(self):
        fake_ct2 = type("FakeCT2", (), {"get_cuda_device_count": staticmethod(lambda: 1)})
        with patch.dict(sys.modules, {"ctranslate2": fake_ct2}), \
             patch.object(local_stt, "_has_cublas12", return_value=False), \
             patch.dict("os.environ", {"AMADEUS_STT_DEVICE": "auto"}):
            ok, reason = local_stt._can_use_cuda()
        self.assertFalse(ok)
        self.assertEqual(reason, "missing_cublas12")

    def test_cuda_runtime_error_disables_cuda_stickily_across_unloads(self):
        voiced = _make_wav_bytes(duration_s=0.8, sample_rate=16000, amplitude=0.25)
        load_devices = []

        class _FailOnCudaModel:
            def __init__(self, _model_dir, device="cpu", compute_type="int8"):
                load_devices.append(device)
                self.device = device

            def transcribe(self, _audio, **_kwargs):
                if self.device == "cuda":
                    raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                return [_Seg("oi kurisu")], _Info(language="pt", duration=0.8)

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "faster_whisper" / "base"
            mdir.mkdir(parents=True)
            (mdir / "model.bin").write_bytes(b"ok")
            fake_fw = type("FakeFW", (), {"WhisperModel": _FailOnCudaModel})
            fake_ct2 = type("FakeCT2", (), {"get_cuda_device_count": staticmethod(lambda: 1)})

            with patch.object(config, "get_weights_search_roots", return_value=[Path(tmp)]), \
                 patch.object(local_stt, "_has_cublas12", return_value=True), \
                 patch.object(local_stt, "probe_nvidia_gpu", return_value={"available": True, "vram_free_mb": 4096}), \
                 patch.dict(sys.modules, {"faster_whisper": fake_fw, "ctranslate2": fake_ct2}):
                res1 = asyncio.run(LocalSTTService.transcribe(voiced, lang="pt", mime_type="audio/wav"))
                LocalSTTService.unload()
                res2 = asyncio.run(LocalSTTService.transcribe(voiced, lang="pt", mime_type="audio/wav"))

        self.assertEqual(res1["text"], "oi kurisu")
        self.assertEqual(res2["text"], "oi kurisu")
        self.assertTrue(local_stt._cuda_runtime_disabled)
        # Second load after unload must skip CUDA directly and go straight to CPU
        self.assertEqual(load_devices, ["cuda", "cpu", "cpu"])

    def test_double_vad_retries_without_internal_vad_on_voiced_clip(self):
        voiced_2s = _make_wav_bytes(duration_s=2.0, sample_rate=16000, amplitude=0.2)
        vad_flags = []

        class _OverAggressiveVadModel:
            def transcribe(self, _audio, **kwargs):
                vad_flags.append(bool(kwargs.get("vad_filter")))
                if kwargs.get("vad_filter"):
                    return [], _Info(language="pt", duration=2.0)
                return [_Seg("tudo certo")], _Info(language="pt", duration=2.0)

        with patch.object(local_stt, "find_local_parakeet_dir", return_value=None), \
             patch.object(local_stt, "find_local_moonshine_dir", return_value=None), \
             patch.object(LocalSTTService, "_get_model", return_value=_OverAggressiveVadModel()):
            res = asyncio.run(LocalSTTService.transcribe(voiced_2s, lang="pt", mime_type="audio/wav"))

        self.assertEqual(vad_flags, [True, False])
        self.assertEqual(res["text"], "tudo certo")

    def test_router_selects_engine_by_language_and_respects_override(self):
        with patch.object(LocalSTTService, "is_parakeet_available", return_value=True), \
             patch.object(LocalSTTService, "is_moonshine_available", return_value=True), \
             patch.object(LocalSTTService, "is_whisper_available", return_value=True):
            self.assertEqual(LocalSTTService.resolve_engine("pt"), "parakeet")
            self.assertEqual(LocalSTTService.resolve_engine("pt-BR"), "parakeet")
            self.assertEqual(LocalSTTService.resolve_engine("en"), "moonshine")
            self.assertEqual(LocalSTTService.resolve_engine("ja"), "whisper")
            self.assertEqual(LocalSTTService.resolve_engine("zh-CN"), "whisper")
            # Explicit override works when installed
            self.assertEqual(LocalSTTService.resolve_engine("pt", requested_engine="whisper"), "whisper")
            self.assertEqual(LocalSTTService.resolve_engine("en", requested_engine="parakeet"), "parakeet")

        # EN falls back to parakeet if moonshine is missing, and PT falls back to whisper if parakeet is missing
        with patch.object(LocalSTTService, "is_parakeet_available", return_value=True), \
             patch.object(LocalSTTService, "is_moonshine_available", return_value=False), \
             patch.object(LocalSTTService, "is_whisper_available", return_value=True):
            self.assertEqual(LocalSTTService.resolve_engine("en"), "parakeet")

        with patch.object(LocalSTTService, "is_parakeet_available", return_value=False), \
             patch.object(LocalSTTService, "is_moonshine_available", return_value=False), \
             patch.object(LocalSTTService, "is_whisper_available", return_value=True):
            self.assertEqual(LocalSTTService.resolve_engine("pt"), "whisper")

    def test_sherpa_parakeet_and_moonshine_use_execution_policy_and_mutual_ram_exclusion(self):
        import types
        from app.core.execution_policy import WorkloadClass, resolve_execution_budget

        expected_threads = resolve_execution_budget(WorkloadClass.STT_BURST).intra_op_threads
        voiced = _make_wav_bytes(duration_s=0.6, sample_rate=16000, amplitude=0.2)
        calls = []

        class _FakeStream:
            def __init__(self, text: str):
                self.result = types.SimpleNamespace(text=text)
                self.accepted = None

            def accept_waveform(self, sr, samples):
                self.accepted = (sr, len(samples))

        class _FakeRecognizer:
            def __init__(self, label: str):
                self.label = label

            def create_stream(self):
                return _FakeStream(f"ok-{self.label}")

            def decode_stream(self, stream):
                return None

        fake_sherpa = types.ModuleType("sherpa_onnx")

        class _FakeOfflineRecognizer:
            @staticmethod
            def from_transducer(**kwargs):
                calls.append(("parakeet", kwargs["num_threads"], kwargs["model_type"], kwargs["provider"]))
                return _FakeRecognizer("parakeet")

            @staticmethod
            def from_moonshine(**kwargs):
                calls.append(("moonshine", kwargs["num_threads"], kwargs["provider"]))
                return _FakeRecognizer("moonshine")

        fake_sherpa.OfflineRecognizer = _FakeOfflineRecognizer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pk_dir = root / "stt" / "parakeet-tdt-0.6b-v3-int8"
            pk_dir.mkdir(parents=True)
            for fname in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
                (pk_dir / fname).write_bytes(b"stub")

            ms_dir = root / "stt" / "moonshine-base-en-int8"
            ms_dir.mkdir(parents=True)
            for fname in ("preprocess.onnx", "encode.int8.onnx", "uncached_decode.int8.onnx", "cached_decode.int8.onnx", "tokens.txt"):
                (ms_dir / fname).write_bytes(b"stub")

            with patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}), \
                 patch.object(local_stt, "_has_sherpa_onnx", return_value=True), \
                 patch.object(local_stt.config, "get_weights_search_roots", return_value=[root]):
                # Pretend whisper was previously loaded in RAM
                local_stt._model_instance = object()

                res_pt = asyncio.run(LocalSTTService.transcribe(voiced, lang="pt", mime_type="audio/wav"))
                self.assertEqual(res_pt["engine"], "parakeet")
                self.assertEqual(res_pt["backend"], "sherpa_parakeet_cpu")
                self.assertEqual(res_pt["text"], "ok-parakeet")
                # Mutual RAM exclusion unloaded whisper
                self.assertIsNone(local_stt._model_instance)
                self.assertEqual(local_stt._sherpa_engine, "parakeet")

                res_en = asyncio.run(LocalSTTService.transcribe(voiced, lang="en", mime_type="audio/wav"))
                self.assertEqual(res_en["engine"], "moonshine")
                self.assertEqual(res_en["backend"], "sherpa_moonshine_cpu")
                self.assertEqual(res_en["text"], "ok-moonshine")
                self.assertEqual(local_stt._sherpa_engine, "moonshine")

        self.assertEqual(calls[0], ("parakeet", expected_threads, "nemo_transducer", "cpu"))
        self.assertEqual(calls[1], ("moonshine", expected_threads, "cpu"))


if __name__ == "__main__":
    unittest.main()
