"""CPU ONNX audio-to-ARKit-52 facial expression service (`myned-ai/wav2arkit_cpu`).

Design invariants:
- 0 GB neural VRAM: runs strictly via ONNX Runtime CPUExecutionProvider with
  ``WorkloadClass.FACE_3D`` (intra_op_threads <= 2, inter_op_threads = 1, allow_spinning = False).
- Lazy load on first inference + automatic idle unload after 60 s (or immediate unload when
  GPU ``face3d`` activates or VRM 3D closes).
- Anti-aliasing 24 kHz -> 16 kHz resampling in pure NumPy using a 23-tap Hann-windowed sinc
  low-pass FIR filter (cutoff ~7.2 kHz, strictly below 8 kHz target Nyquist; never raw linear interpolation).
- Output order matches ``myned-ai/wav2arkit_cpu`` ``config.json`` (52 alphabetical ARKit names,
  30 fps, values clamped to [0.0, 1.0]).
"""

from __future__ import annotations

import base64
import gc
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.core.execution_policy import WorkloadClass, build_ort_session_config

logger = logging.getLogger("amadeus.wav2arkit")

INPUT_SAMPLE_RATE = 24000
MODEL_SAMPLE_RATE = 16000
OUTPUT_FPS = 30
ARKIT_CHANNEL_COUNT = 52
DEFAULT_IDLE_UNLOAD_SEC = 60.0

# Exact 52-channel alphabetical order verified from myned-ai/wav2arkit_cpu config.json
WAV2ARKIT_52_ORDER: Tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)


def build_lowpass_fir_kernel(
    num_taps: int = 23,
    cutoff_hz: float = 7200.0,
    sample_rate_hz: float = float(INPUT_SAMPLE_RATE),
) -> np.ndarray:
    """Builds a normalized odd-length Hann-windowed sinc low-pass FIR kernel in pure NumPy."""
    taps = max(5, int(num_taps))
    if taps % 2 == 0:
        taps += 1
    fc = max(1e-4, min(0.49, float(cutoff_hz) / float(sample_rate_hz)))
    mid = (taps - 1) / 2.0
    n = np.arange(taps, dtype=np.float64) - mid
    # np.sinc(x) = sin(pi * x) / (pi * x)
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    window = np.hanning(taps)
    kernel = h * window
    total = float(np.sum(kernel))
    if abs(total) > 1e-12:
        kernel /= total
    return kernel.astype(np.float32)


_FIR_LPF_24K_TO_16K: np.ndarray = build_lowpass_fir_kernel(
    num_taps=23,
    cutoff_hz=7200.0,
    sample_rate_hz=float(INPUT_SAMPLE_RATE),
)


def downsample_24k_to_16k_fir(pcm_24k: np.ndarray) -> np.ndarray:
    """Downsamples mono float32 audio from 24 kHz to 16 kHz (exact 3:2 ratio) with FIR anti-aliasing.

    Applies a 23-tap Hann-windowed sinc low-pass filter (~7.2 kHz cutoff) before 3:2 decimation
    so frequencies above the 8 kHz Nyquist ceiling do not alias into speech bands.
    """
    x = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    if n >= _FIR_LPF_24K_TO_16K.shape[0]:
        filtered = np.convolve(x, _FIR_LPF_24K_TO_16K, mode="same").astype(np.float32, copy=False)
    else:
        filtered = x

    out_len = max(1, (n * 2) // 3)
    out = np.empty((out_len,), dtype=np.float32)

    # Exact 3:2 rational mapping: even output index 2k -> input 3k; odd 2k+1 -> midpoint (3k+1, 3k+2)
    even_count = (out_len + 1) // 2
    even_src = np.minimum(np.arange(even_count, dtype=np.int64) * 3, n - 1)
    out[0::2] = filtered[even_src]

    odd_count = out_len // 2
    if odd_count > 0:
        lo = np.minimum(np.arange(odd_count, dtype=np.int64) * 3 + 1, n - 1)
        hi = np.minimum(lo + 1, n - 1)
        out[1::2] = 0.5 * (filtered[lo] + filtered[hi])

    return out


def pcm16le_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Decodes signed 16-bit little-endian mono PCM bytes into [-1.0, 1.0] float32."""
    if not pcm_bytes:
        return np.zeros((0,), dtype=np.float32)
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros((0,), dtype=np.float32)
    raw = np.frombuffer(pcm_bytes[:usable], dtype="<i2")
    return (raw.astype(np.float32) / 32768.0).clip(-1.0, 1.0)


def _default_model_path_resolver() -> Optional[Path]:
    from app.services.model_hub import get_wav2arkit_model_path

    return get_wav2arkit_model_path()


def _default_session_factory(model_path: Path) -> Any:
    import onnxruntime as ort

    providers, so = build_ort_session_config(WorkloadClass.FACE_3D, ort_module=ort)
    return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)


class Wav2ArkitService:
    """Lazy-loaded CPU ONNX service converting 24 kHz PCM windows into 30 FPS ARKit-52 frames."""

    def __init__(
        self,
        *,
        idle_unload_sec: float = DEFAULT_IDLE_UNLOAD_SEC,
        model_path_resolver: Optional[Callable[[], Optional[Path]]] = None,
        session_factory: Optional[Callable[[Path], Any]] = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._idle_unload_sec = max(1.0, float(idle_unload_sec))
        self._model_path_resolver = model_path_resolver or _default_model_path_resolver
        self._session_factory = session_factory or _default_session_factory
        self._clock = clock_fn

        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = "audio_waveform"
        self._output_name: str = "blendshapes"
        self._last_used_monotonic: float = 0.0
        self._idle_timer: Optional[threading.Timer] = None
        self._cancelled_nonce: int = -1
        # Per-turn fractional frame accumulator (prevents +6.67 ms/chunk A/V drift on 160 ms @ 30 FPS)
        self._active_turn_id: Optional[str] = None
        self._turn_samples_16k: int = 0
        self._turn_emitted_frames: int = 0

    def is_installed(self) -> bool:
        path = self._model_path_resolver()
        return path is not None and path.is_file()

    def is_loaded(self) -> bool:
        with self._lock:
            return self._session is not None

    def status_snapshot(self) -> Dict[str, Any]:
        installed = self.is_installed()
        with self._lock:
            loaded = self._session is not None
            last_used = self._last_used_monotonic
        return {
            "provider": "wav2arkit_cpu",
            "installed": installed,
            "loaded": loaded,
            "running": loaded,
            "face_only": True,
            "arkit_order": "alphabetical",
            "fps": OUTPUT_FPS,
            "idle_unload_sec": self._idle_unload_sec,
            "last_used_monotonic": last_used,
        }

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_timer_locked(self) -> None:
        self._cancel_idle_timer_locked()
        timer = threading.Timer(self._idle_unload_sec, self.unload_if_idle)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _ensure_session_locked(self) -> Any:
        if self._session is not None:
            return self._session
        model_path = self._model_path_resolver()
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError("wav2arkit_cpu ONNX pack is not installed in Model Hub.")
        sess = self._session_factory(model_path)
        try:
            inputs = sess.get_inputs()
            if inputs:
                self._input_name = str(inputs[0].name)
        except Exception:
            self._input_name = "audio_waveform"
        try:
            outputs = sess.get_outputs()
            if outputs:
                self._output_name = str(outputs[0].name)
        except Exception:
            self._output_name = "blendshapes"
        self._session = sess
        logger.info("Loaded wav2arkit_cpu ONNX session (%s)", model_path.name)
        return sess

    def unload_if_idle(self) -> bool:
        """Unloads the ONNX session if idle for >= ``idle_unload_sec``."""
        with self._lock:
            if self._session is None:
                self._cancel_idle_timer_locked()
                return False
            elapsed = self._clock() - self._last_used_monotonic
            if elapsed < self._idle_unload_sec - 1e-6:
                remaining = max(0.05, self._idle_unload_sec - elapsed)
                self._cancel_idle_timer_locked()
                timer = threading.Timer(remaining, self.unload_if_idle)
                timer.daemon = True
                timer.start()
                self._idle_timer = timer
                return False
            self._session = None
            self._cancel_idle_timer_locked()
        gc.collect()
        logger.info("Unloaded idle wav2arkit_cpu ONNX session.")
        return True

    def unload(self) -> None:
        """Immediately releases the ONNX session and cancels any pending idle timer."""
        with self._lock:
            self._cancel_idle_timer_locked()
            was_loaded = self._session is not None
            self._session = None
        if was_loaded:
            gc.collect()

    def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        _ = turn_id
        with self._lock:
            self._cancelled_nonce = max(self._cancelled_nonce, int(barge_in_nonce or 0))
            self._active_turn_id = None
            self._turn_samples_16k = 0
            self._turn_emitted_frames = 0

    def _fit_frame_budget_locked(self, arr: np.ndarray, num_samples_16k: int, turn_id: Optional[str]) -> np.ndarray:
        """Aligns emitted 30 FPS frame count to exact cumulative audio duration (zero drift)."""
        if not turn_id:
            return arr
        if turn_id != self._active_turn_id:
            self._active_turn_id = turn_id
            self._turn_samples_16k = 0
            self._turn_emitted_frames = 0
        self._turn_samples_16k += int(num_samples_16k)
        target_total = max(self._turn_emitted_frames + 1, int(round(self._turn_samples_16k * OUTPUT_FPS / MODEL_SAMPLE_RATE)))
        want = max(1, target_total - self._turn_emitted_frames)
        got = int(arr.shape[0])
        if got > want:
            arr = arr[:want]
        elif got < want and got > 0:
            pad = np.repeat(arr[-1:], want - got, axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        self._turn_emitted_frames += int(arr.shape[0])
        return arr

    def infer_pcm24k_float32(self, pcm_24k: np.ndarray, *, turn_id: Optional[str] = None) -> List[List[float]]:
        """Runs CPU ONNX inference on mono 24 kHz float32 audio -> list of 52-float ARKit frames."""
        audio_16k = downsample_24k_to_16k_fir(pcm_24k)
        if audio_16k.shape[0] == 0:
            return []

        with self._lock:
            sess = self._ensure_session_locked()
            self._last_used_monotonic = self._clock()
            self._schedule_idle_timer_locked()
            feed = {self._input_name: audio_16k[np.newaxis, :].astype(np.float32, copy=False)}
            raw_out = sess.run([self._output_name], feed)[0]

            arr = np.asarray(raw_out, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            elif arr.ndim == 1:
                if arr.shape[0] == ARKIT_CHANNEL_COUNT:
                    arr = arr[np.newaxis, :]
                else:
                    return []
            if arr.ndim != 2 or arr.shape[1] < ARKIT_CHANNEL_COUNT:
                raise ValueError(f"Unexpected wav2arkit_cpu output shape: {tuple(arr.shape)}")

            arr = np.nan_to_num(arr[:, :ARKIT_CHANNEL_COUNT], nan=0.0, posinf=1.0, neginf=0.0)
            arr = np.clip(arr, 0.0, 1.0)
            arr = self._fit_frame_budget_locked(arr, int(audio_16k.shape[0]), turn_id)
            return arr.tolist()

    def infer_pcm24k_b64(self, pcm24k_b64: str, *, turn_id: Optional[str] = None) -> List[List[float]]:
        """Decodes base64 PCM16 LE 24 kHz audio and runs ``wav2arkit_cpu`` inference."""
        if not pcm24k_b64:
            return []
        raw = base64.b64decode(pcm24k_b64)
        pcm_f32 = pcm16le_bytes_to_float32(raw)
        if pcm_f32.shape[0] == 0:
            return []
        return self.infer_pcm24k_float32(pcm_f32, turn_id=turn_id)


wav2arkit_service = Wav2ArkitService()
