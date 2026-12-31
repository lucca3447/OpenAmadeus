"""Unit tests for server/app/services/wav2arkit_service.py."""

from __future__ import annotations

import base64
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.execution_policy import WorkloadClass, resolve_execution_budget
from app.services.wav2arkit_service import (
    WAV2ARKIT_52_ORDER,
    Wav2ArkitService,
    build_lowpass_fir_kernel,
    downsample_24k_to_16k_fir,
)


class _FakeIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOrtSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[int, ...]]] = []

    def get_inputs(self):
        return [_FakeIO("audio_waveform")]

    def get_outputs(self):
        return [_FakeIO("blendshapes")]

    def run(self, output_names, feed_dict):
        arr = feed_dict["audio_waveform"]
        self.calls.append((output_names[0], tuple(arr.shape)))
        num_samples = arr.shape[1]
        num_frames = max(1, int(np.ceil(30.0 * num_samples / 16000.0)))
        out = np.full((1, num_frames, 52), 0.25, dtype=np.float32)
        out[0, 0, 24] = 1.4  # jawOpen > 1.0 -> must clamp to 1.0
        out[0, 0, 0] = np.nan  # NaN -> must sanitize to 0.0
        return [out]


class TestWav2ArkitService(unittest.TestCase):
    def test_face_3d_execution_budget_constraints(self) -> None:
        for cores in (2, 4, 8, 16, 32):
            b = resolve_execution_budget(WorkloadClass.FACE_3D, physical_cores=cores)
            self.assertLessEqual(b.intra_op_threads, 2)
            self.assertEqual(b.inter_op_threads, 1)
            self.assertFalse(b.allow_spinning)
            self.assertEqual(b.providers, ("CPUExecutionProvider",))

    def test_fir_anti_aliasing_downsampler_no_raw_np_interp(self) -> None:
        src = (SERVER_DIR / "app" / "services" / "wav2arkit_service.py").read_text(encoding="utf-8")
        self.assertNotIn("np.interp", src)

        kernel = build_lowpass_fir_kernel(num_taps=23, cutoff_hz=7200.0, sample_rate_hz=24000.0)
        self.assertEqual(kernel.shape, (23,))
        self.assertAlmostEqual(float(np.sum(kernel)), 1.0, places=5)

        # 160 ms @ 24 kHz = 3840 samples -> 2560 samples @ 16 kHz
        t = np.arange(24000, dtype=np.float32) / 24000.0
        low_tone = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
        high_tone = np.sin(2.0 * np.pi * 10500.0 * t).astype(np.float32)

        low_16k = downsample_24k_to_16k_fir(low_tone)
        high_16k = downsample_24k_to_16k_fir(high_tone)
        self.assertEqual(low_16k.shape, (16000,))
        self.assertEqual(downsample_24k_to_16k_fir(low_tone[:3840]).shape, (2560,))

        # Trim edge transients: 1 kHz passband preserved, 10.5 kHz stopband attenuated > 25 dB
        low_rms = float(np.sqrt(np.mean(low_16k[200:-200] ** 2)))
        high_rms = float(np.sqrt(np.mean(high_16k[200:-200] ** 2)))
        in_rms = float(np.sqrt(np.mean(low_tone[200:-200] ** 2)))
        self.assertGreater(low_rms / in_rms, 0.90)
        attenuation_db = 20.0 * np.log10(max(1e-7, high_rms) / in_rms)
        self.assertLess(attenuation_db, -25.0)

    def test_arkit_52_alphabetical_order(self) -> None:
        self.assertEqual(len(WAV2ARKIT_52_ORDER), 52)
        self.assertEqual(len(set(WAV2ARKIT_52_ORDER)), 52)
        self.assertEqual(list(WAV2ARKIT_52_ORDER), sorted(WAV2ARKIT_52_ORDER))
        self.assertEqual(WAV2ARKIT_52_ORDER[0], "browDownLeft")
        self.assertEqual(WAV2ARKIT_52_ORDER[24], "jawOpen")
        self.assertEqual(WAV2ARKIT_52_ORDER[51], "tongueOut")

    def test_lazy_load_infer_and_idle_unload(self) -> None:
        now = [100.0]
        created: list[_FakeOrtSession] = []

        def fake_factory(_path: Path) -> _FakeOrtSession:
            s = _FakeOrtSession()
            created.append(s)
            return s

        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "wav2arkit_cpu.onnx"
            model_file.write_bytes(b"fake-onnx")

            svc = Wav2ArkitService(
                idle_unload_sec=60.0,
                model_path_resolver=lambda: model_file,
                session_factory=fake_factory,
                clock_fn=lambda: now[0],
            )
            self.assertTrue(svc.is_installed())
            self.assertFalse(svc.is_loaded())

            # 160 ms of PCM16 LE @ 24 kHz (3840 samples)
            pcm = (np.sin(np.linspace(0, 20, 3840)) * 12000).astype("<i2").tobytes()
            b64 = base64.b64encode(pcm).decode("ascii")
            frames = svc.infer_pcm24k_b64(b64)

            self.assertTrue(svc.is_loaded())
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].calls[0], ("blendshapes", (1, 2560)))
            self.assertEqual(len(frames), 5)  # ceil(30 * 2560 / 16000) == 5
            self.assertEqual(len(frames[0]), 52)
            self.assertEqual(frames[0][0], 0.0)   # NaN sanitized
            self.assertEqual(frames[0][24], 1.0)  # clamped <= 1.0

            # Not yet idle after 30 s
            now[0] += 30.0
            self.assertFalse(svc.unload_if_idle())
            self.assertTrue(svc.is_loaded())

            # Idle after 60 s -> unloads
            now[0] += 31.0
            self.assertTrue(svc.unload_if_idle())
            self.assertFalse(svc.is_loaded())

    def test_fractional_frame_accumulator_prevents_160ms_av_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "wav2arkit_cpu.onnx"
            model_file.write_bytes(b"fake-onnx")
            svc = Wav2ArkitService(
                model_path_resolver=lambda: model_file,
                session_factory=lambda _p: _FakeOrtSession(),
            )
            chunk_24k = np.zeros(3840, dtype=np.float32)  # 160 ms -> 4.8 frames @ 30 FPS
            counts = [len(svc.infer_pcm24k_float32(chunk_24k, turn_id="t1")) for _ in range(5)]
            self.assertEqual(counts, [5, 5, 4, 5, 5])
            self.assertEqual(sum(counts), 24)  # exact 800 ms @ 30 FPS = 24 frames (0 ms drift)
            svc.cancel(turn_id="t1", barge_in_nonce=1)
            self.assertEqual(len(svc.infer_pcm24k_float32(chunk_24k, turn_id="t1")), 5)


if __name__ == "__main__":
    unittest.main()
