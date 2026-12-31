"""Semantic end-of-turn detector (DuplexTurn Nano CPU ONNX -> Smart Turn v3 -> acoustic fallback)."""

from __future__ import annotations

import base64
import hashlib
import logging
import math
import os
import re
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import httpx
import numpy as np

from app.core import config as app_config
from app.core.config import WEIGHTS_DIR
from app.core.execution_policy import WorkloadClass, build_ort_session_config

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 8
MAX_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS  # 128,000 samples (8s @ 16 kHz)
MAX_PCM_BYTES = MAX_SAMPLES * 2            # 256,000 bytes (PCM16 mono)
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
NB_MAX_FRAMES = 800
DUPLEX_TURN_WINDOW_SECONDS = 6.0
DUPLEX_TURN_MAX_FRAMES = 600
DUPLEX_TURN_SMALL_TIMEOUT_MS = 80.0
DUPLEX_TURN_SMALL_ALLOWED_TIERS = frozenset({"16gb", "16gb_plus", "24gb_plus"})

SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
SMART_TURN_FILENAME = "smart-turn-v3.2-cpu.onnx"
SMART_TURN_CANDIDATES = (
    "smart-turn-v3.2-cpu.onnx",
    "smart-turn-v3.1-cpu.onnx",
    "smart-turn-v3.0.onnx",
)
SMART_TURN_URL = f"https://huggingface.co/{SMART_TURN_REPO}/resolve/main/{SMART_TURN_FILENAME}"
DEFAULT_MODEL_PATH = WEIGHTS_DIR / "smart_turn" / SMART_TURN_FILENAME
DEFAULT_THRESHOLD = 0.5
MEDIA_PLAYING_THRESHOLD_BOOST = 0.14
MAX_CALIBRATED_THRESHOLD = 0.88
DEFAULT_HOLD_MS = 600
MEDIA_PLAYING_HOLD_MS = 950
MIN_ONNX_BYTES = 1_000_000
MAX_ONNX_BYTES = 200 * 1024 * 1024


def _hertz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    freq_arr = np.asarray(freq, dtype=np.float64)
    mel = 3.0 * freq_arr / 200.0
    if np.ndim(freq_arr) == 0:
        if freq_arr >= min_log_hertz:
            return float(min_log_mel + np.log(freq_arr / min_log_hertz) * logstep)
        return float(mel)
    mask = freq_arr >= min_log_hertz
    mel[mask] = min_log_mel + np.log(freq_arr[mask] / min_log_hertz) * logstep
    return mel


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    mask = mels >= min_log_mel
    freq[mask] = min_log_hertz * np.exp(logstep * (mels[mask] - min_log_mel))
    return freq


def _build_whisper_mel_filters(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Slaney mel filterbank matching WhisperFeatureExtractor, shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)
    mel_min = float(_hertz_to_mel_slaney(fmin))
    mel_max = float(_hertz_to_mel_slaney(fmax))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_pts)
    filter_diff = np.diff(filter_freqs)

    slopes = filter_freqs[np.newaxis, :] - fft_freqs[:, np.newaxis]
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))

    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= enorm[np.newaxis, :]
    return fb.T.astype(np.float32)


_MEL_FILTERS = _build_whisper_mel_filters()
_HANN_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def pcm16le_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw PCM16 little-endian mono bytes into normalized float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32)
    return samples / 32768.0


def compute_whisper_log_mel(
    audio: np.ndarray,
    *,
    max_seconds: float = CHUNK_SECONDS,
    nb_max_frames: Optional[int] = None,
) -> np.ndarray:
    """Compute Whisper-compatible (1, 80, nb_max_frames) float32 log10-mel features in pure NumPy.

    Matches both Smart Turn v3 (8.0 s / 800 frames) and DuplexTurn Nano (6.0 s / 600 frames):
    identical Slaney mel filterbank, periodic Hann window, left-zero padding, and (log10+4)/4 scaling.
    """
    max_samples = max(HOP_LENGTH, int(round(float(max_seconds) * SAMPLE_RATE)))
    max_frames = int(nb_max_frames) if nb_max_frames is not None else (max_samples // HOP_LENGTH)
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size > max_samples:
        wav = wav[-max_samples:]
    elif wav.size < max_samples:
        pad_left = max_samples - wav.size
        wav = np.pad(wav, (pad_left, 0), mode="constant", constant_values=0.0)

    pad = N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    # WhisperFeatureExtractor drops the trailing center-padded frame so 128000->800, 96000->600 frames.
    frames = frames[:max_frames]

    windowed = frames * _HANN_WINDOW[np.newaxis, :]
    spectrum = np.fft.rfft(windowed, n=N_FFT, axis=-1)
    magnitudes = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)

    mel_spec = _MEL_FILTERS @ magnitudes.T
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _heuristic_turn_probability(audio: np.ndarray) -> float:
    """Fast (< 2ms) acoustic tail-energy heuristic used when ONNX weights are unavailable."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    active_idx = np.flatnonzero(np.abs(wav) >= 0.015)
    if active_idx.size > 0:
        wav = wav[active_idx[0] :]
    if wav.size < int(0.35 * SAMPLE_RATE):
        return 0.65

    tail_len = min(int(0.25 * SAMPLE_RATE), max(1, wav.size // 3))
    tail = wav[-tail_len:]
    body = wav[:-tail_len] if wav.size > tail_len else wav

    tail_rms = float(np.sqrt(np.mean(tail ** 2) + 1e-9))
    body_rms = float(np.sqrt(np.mean(body ** 2) + 1e-9))
    ratio = tail_rms / max(body_rms, 1e-4)

    # Clear trailing drop favors complete turn; only stall when trailing 250ms still has strong voice energy.
    if tail_rms < 0.022 or ratio < 0.58:
        return 0.75
    if tail_rms >= 0.025 and ratio >= 0.62:
        return 0.38
    return 0.62


@dataclass(frozen=True)
class TurnPrediction:
    complete: bool
    probability: float
    backend: str
    latency_ms: float
    threshold: float
    media_calibrated: bool = False
    recommended_hold_ms: int = DEFAULT_HOLD_MS


class SmartTurnDetector:
    """Lazy CPU ONNX runner prioritizing DuplexTurn Nano (opt-in Model Hub) -> Smart Turn v3 -> acoustic fallback."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        threshold: float = DEFAULT_THRESHOLD,
        allow_background_download: bool = False,
    ) -> None:
        self._explicit_model_path = Path(model_path) if model_path is not None else None
        self.model_path = self._explicit_model_path or (app_config.get_weights_dir() / "smart_turn" / SMART_TURN_FILENAME)
        self.threshold = float(threshold)
        self.allow_background_download = allow_background_download
        self._lock = threading.Lock()
        self._download_lock = threading.Lock()
        self._session: Optional[Any] = None
        self._session_path: Optional[Path] = None
        self._active_backend: str = "heuristic_fallback"
        self._input_name: str = "input_features"
        self._output_name: str = "logits"
        self._load_failed = False
        self._failed_paths: set[str] = set()
        self._downloading = False
        self._next_download_retry_at = 0.0
        self._gpu_turn_timeout_ms: float = DUPLEX_TURN_SMALL_TIMEOUT_MS
        self._gpu_turn_worker_url_override: Optional[str] = None
        self._gpu_turn_tier_override: Optional[str] = None

    def configure_gpu_turn_small(
        self,
        *,
        worker_url: Optional[str] = None,
        vram_tier: Optional[str] = None,
        timeout_ms: Optional[float] = None,
    ) -> None:
        if worker_url is not None:
            self._gpu_turn_worker_url_override = worker_url.strip().rstrip("/") or None
        if vram_tier is not None:
            self._gpu_turn_tier_override = vram_tier.strip().lower() or None
        if timeout_ms is not None:
            self._gpu_turn_timeout_ms = max(10.0, float(timeout_ms))

    def _resolve_local_duplex_turn_small_url(self) -> Optional[str]:
        """Returns local loopback gpu_worker URL only on 16gb/24gb_plus local GPUs (!is_remote_url)."""
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        if self._gpu_turn_tier_override is not None:
            tier = self._gpu_turn_tier_override
        else:
            try:
                from app.services.vram_profile import vram_profile_coordinator

                tier = str(vram_profile_coordinator.evaluate().vram_tier or "cpu_only").lower()
            except Exception:
                tier = "cpu_only"
        if tier not in DUPLEX_TURN_SMALL_ALLOWED_TIERS:
            return None

        if self._gpu_turn_worker_url_override:
            url = self._gpu_turn_worker_url_override
        else:
            if os.environ.get("AMADEUS_DUPLEX_TURN_SMALL_ENABLED", "0").strip().lower() not in ("1", "true", "yes"):
                return None
            remote_url, _ = QwenTTSManager.get_remote_config()
            if remote_url or not QwenTTSManager.is_running_local():
                return None
            url = QwenTTSManager.resolve_target_url(qwen_mode="local")

        if not url or QwenTTSManager.is_remote_url(url):
            return None
        return url.rstrip("/")

    def _try_predict_duplex_turn_small(
        self,
        wav: np.ndarray,
        *,
        thresh: float,
        hold_ms: int,
        media_playing: bool,
        start_ts: float,
    ) -> Optional[TurnPrediction]:
        worker_url = self._resolve_local_duplex_turn_small_url()
        if not worker_url:
            return None
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        clipped = np.clip(wav, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
        audio_b64 = base64.b64encode(pcm16).decode("ascii")
        timeout_sec = max(0.01, float(self._gpu_turn_timeout_ms) / 1000.0)
        headers = QwenTTSManager.build_auth_headers(worker_url)
        try:
            with httpx.Client(
                timeout=httpx.Timeout(timeout_sec, connect=min(timeout_sec, 0.04)),
                follow_redirects=False,
            ) as client:
                resp = client.post(
                    f"{worker_url}/v1/turn/predict",
                    json={
                        "audio_pcm16_b64": audio_b64,
                        "sample_rate": SAMPLE_RATE,
                        "threshold": thresh,
                    },
                    headers=headers,
                )
                resp.raise_for_status()
                payload = resp.json()
            prob = float(payload["probability"])
            if not math.isfinite(prob):
                return None
            prob = max(0.0, min(1.0, prob))
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            return TurnPrediction(
                complete=prob >= thresh,
                probability=round(prob, 4),
                backend="duplex_turn_small_gpu",
                latency_ms=latency_ms,
                threshold=thresh,
                media_calibrated=bool(media_playing),
                recommended_hold_ms=hold_ms,
            )
        except Exception as exc:
            logger.debug("DuplexTurn Small GPU unavailable/timed out (>%.0f ms), falling back to Nano CPU: %s", self._gpu_turn_timeout_ms, exc)
            return None

    def _find_duplex_turn_nano_path(self) -> Optional[Path]:
        try:
            from app.services.model_hub import get_duplex_turn_nano_model_path

            return get_duplex_turn_nano_model_path()
        except Exception:
            return None

    def _find_legacy_smart_turn_path(self) -> Optional[Path]:
        if self.model_path.is_file():
            return self.model_path
        for root in app_config.get_weights_search_roots():
            st_dir = root / "smart_turn"
            for candidate in SMART_TURN_CANDIDATES:
                cand = st_dir / candidate
                if cand.is_file():
                    return cand
        return None

    def _resolve_candidate_model(self) -> Tuple[Optional[Path], str]:
        if self._explicit_model_path is not None:
            if not self._explicit_model_path.exists():
                return None, "heuristic_fallback"
            backend = (
                "duplex_turn_nano_onnx"
                if "duplexturn" in self._explicit_model_path.name.lower()
                else "smart_turn_onnx"
            )
            return self._explicit_model_path, backend

        duplex_path = self._find_duplex_turn_nano_path()
        if duplex_path is not None and str(duplex_path) not in self._failed_paths:
            return duplex_path, "duplex_turn_nano_onnx"

        legacy_path = self._find_legacy_smart_turn_path()
        if legacy_path is not None and str(legacy_path) not in self._failed_paths:
            return legacy_path, "smart_turn_onnx"

        return None, "heuristic_fallback"

    def is_model_ready(self) -> bool:
        if self._session is not None:
            return True
        cand, _ = self._resolve_candidate_model()
        return cand is not None

    def active_backend_name(self) -> str:
        if self._session is not None:
            return self._active_backend
        cand, backend = self._resolve_candidate_model()
        return backend if cand is not None else "heuristic_fallback"

    def unload(self) -> bool:
        with self._lock:
            was_loaded = self._session is not None
            self._session = None
            self._session_path = None
            self._active_backend = "heuristic_fallback"
            self._load_failed = False
            self._failed_paths.clear()
            return was_loaded

    def download_weights_sync(
        self,
        timeout: float = 25.0,
        expected_sha256: Optional[str] = None,
    ) -> bool:
        """Synchronously downloads legacy Smart Turn v3 ONNX weights with fail-closed SSRF + SHA-256 checks."""
        expected = (expected_sha256 or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            logger.warning("Smart Turn ad-hoc download blocked: pinned 64-char SHA-256 is required (fail-closed).")
            return False

        from app.services.model_hub import validate_hub_download_url

        with self._download_lock:
            if self.model_path.exists():
                return True
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = (
                self.model_path.parent
                / f".{self.model_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            for filename in SMART_TURN_CANDIDATES:
                url = f"https://huggingface.co/{SMART_TURN_REPO}/resolve/main/{filename}"
                try:
                    safe_url = validate_hub_download_url(url)
                    logger.info("Downloading Smart Turn v3 ONNX weights from %s", safe_url)
                    req = urllib.request.Request(safe_url, headers={"User-Agent": "OpenAmadeus/0.10.5"})
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        final_url = getattr(resp, "geturl", lambda: safe_url)()
                        if final_url:
                            validate_hub_download_url(final_url)
                        try:
                            payload = resp.read(MAX_ONNX_BYTES + 1)
                        except TypeError:
                            payload = resp.read()
                    if len(payload) <= MIN_ONNX_BYTES or len(payload) > MAX_ONNX_BYTES:
                        logger.warning(
                            "Smart Turn candidate %s invalid size (%d bytes)", filename, len(payload)
                        )
                        continue
                    actual_sha = hashlib.sha256(payload).hexdigest().lower()
                    if actual_sha != expected:
                        logger.warning(
                            "Smart Turn candidate %s SHA-256 mismatch (expected %s..., got %s...)",
                            filename,
                            expected[:12],
                            actual_sha[:12],
                        )
                        continue
                    tmp_path.write_bytes(payload)
                    tmp_path.replace(self.model_path)
                    logger.info(
                        "Smart Turn v3 weights ready (%d bytes) at %s", len(payload), self.model_path
                    )
                    with self._lock:
                        self._load_failed = False
                        self._failed_paths.discard(str(self.model_path))
                        self._next_download_retry_at = 0.0
                    return True
                except Exception as exc:
                    logger.warning("Smart Turn candidate %s failed (%s)", filename, exc)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            return False

    def _trigger_background_download(self) -> None:
        if not self.allow_background_download:
            return
        now = time.monotonic()
        with self._lock:
            if self._downloading or self.model_path.exists() or now < self._next_download_retry_at:
                return
            self._downloading = True

        def _worker() -> None:
            try:
                ok = self.download_weights_sync(timeout=25.0)
                if not ok:
                    with self._lock:
                        self._next_download_retry_at = time.monotonic() + 60.0
            finally:
                with self._lock:
                    self._downloading = False

        threading.Thread(target=_worker, name="smart-turn-download", daemon=True).start()

    def _ensure_session(self) -> Optional[Any]:
        cand_path, cand_backend = self._resolve_candidate_model()
        if self._session is not None:
            if (
                self._explicit_model_path is None
                and cand_path is not None
                and self._session_path is not None
                and cand_path != self._session_path
            ):
                self.unload()
            else:
                return self._session
        if cand_path is None:
            self._trigger_background_download()
            return None
        if self._explicit_model_path is not None and self._load_failed:
            return None

        with self._lock:
            if self._session is not None:
                return self._session
            cand_path, cand_backend = self._resolve_candidate_model()
            if cand_path is None:
                return None
            if self._explicit_model_path is not None and self._load_failed:
                return None
            try:
                import onnxruntime as ort

                providers, opts = build_ort_session_config(
                    WorkloadClass.TURN_DETECTOR,
                    ort_module=ort,
                )
                session = ort.InferenceSession(
                    str(cand_path),
                    sess_options=opts,
                    providers=providers,
                )
                inputs = session.get_inputs()
                outputs = session.get_outputs()
                if inputs:
                    self._input_name = inputs[0].name
                if outputs:
                    self._output_name = outputs[0].name
                self._session = session
                self._session_path = cand_path
                self._active_backend = cand_backend
                return self._session
            except Exception as exc:
                logger.warning("Failed to initialize %s ONNX session (%s): %s", cand_backend, cand_path, exc)
                self._failed_paths.add(str(cand_path))
                if self._explicit_model_path is not None:
                    self._load_failed = True
                    return None

        # If primary DuplexTurn Nano failed to load, try secondary Smart Turn v3 on disk once.
        fallback_path, fallback_backend = self._resolve_candidate_model()
        if fallback_path is not None and fallback_path != cand_path:
            return self._ensure_session()
        return None

    def _detect_session_backend(self, session: Any) -> str:
        if self._session is session and self._active_backend != "heuristic_fallback":
            return self._active_backend
        if hasattr(session, "get_inputs"):
            try:
                inputs = session.get_inputs()
                if inputs:
                    in0 = inputs[0]
                    name = str(getattr(in0, "name", "") or "").lower()
                    shape = getattr(in0, "shape", None)
                    if name == "mel":
                        return "duplex_turn_nano_onnx"
                    if isinstance(shape, (list, tuple)) and shape and shape[-1] == DUPLEX_TURN_MAX_FRAMES:
                        return "duplex_turn_nano_onnx"
            except Exception:
                pass
        if self._explicit_model_path is not None and "duplexturn" in self._explicit_model_path.name.lower():
            return "duplex_turn_nano_onnx"
        return "smart_turn_onnx"

    def _infer_probability(
        self,
        session: Any,
        features: np.ndarray,
        *,
        backend: str = "smart_turn_onnx",
    ) -> float:
        input_name = self._input_name
        output_name = self._output_name
        if hasattr(session, "get_inputs"):
            inputs = session.get_inputs()
            if inputs:
                input_name = inputs[0].name
        if hasattr(session, "get_outputs"):
            outputs = session.get_outputs()
            if outputs:
                output_name = outputs[0].name

        raw_out = session.run([output_name], {input_name: features})[0]
        raw_arr = np.asarray(raw_out, dtype=np.float64).reshape(-1)
        if raw_arr.size == 0:
            return 0.5
        if backend == "duplex_turn_nano_onnx" and raw_arr.size >= 3:
            # DuplexTurn Nano EoU emits 3-class logits [complete, incomplete_hold, filler_hesitation].
            logits = raw_arr[:3]
            shifted = logits - np.max(logits)
            exp = np.exp(shifted)
            return float(exp[0] / np.sum(exp))
        if raw_arr.size >= 2:
            # Smart Turn v3 binary logits [incomplete, complete] -> softmax probability for class 1
            shifted = raw_arr[:2] - np.max(raw_arr[:2])
            exp = np.exp(shifted)
            return float(exp[1] / np.sum(exp))

        val = float(raw_arr[0])
        if val < 0.0 or val > 1.0:
            return _sigmoid(val)
        return val

    def resolve_effective_threshold(
        self,
        threshold: Optional[float] = None,
        *,
        media_playing: bool = False,
    ) -> float:
        base = self.threshold if threshold is None else float(threshold)
        base = max(0.05, min(0.95, base))
        if media_playing:
            return round(min(MAX_CALIBRATED_THRESHOLD, base + MEDIA_PLAYING_THRESHOLD_BOOST), 4)
        return round(base, 4)

    def predict(
        self,
        audio: np.ndarray,
        threshold: Optional[float] = None,
        *,
        media_playing: bool = False,
    ) -> TurnPrediction:
        start = time.perf_counter()
        thresh = self.resolve_effective_threshold(threshold, media_playing=media_playing)
        hold_ms = MEDIA_PLAYING_HOLD_MS if media_playing else DEFAULT_HOLD_MS
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)

        gpu_pred = self._try_predict_duplex_turn_small(
            wav,
            thresh=thresh,
            hold_ms=hold_ms,
            media_playing=media_playing,
            start_ts=start,
        )
        if gpu_pred is not None:
            return gpu_pred

        session = self._ensure_session()
        if session is not None:
            backend = self._detect_session_backend(session)
            try:
                if backend == "duplex_turn_nano_onnx":
                    features = compute_whisper_log_mel(
                        wav,
                        max_seconds=DUPLEX_TURN_WINDOW_SECONDS,
                        nb_max_frames=DUPLEX_TURN_MAX_FRAMES,
                    )
                else:
                    features = compute_whisper_log_mel(wav)
                prob = self._infer_probability(session, features, backend=backend)
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return TurnPrediction(
                    complete=prob >= thresh,
                    probability=round(prob, 4),
                    backend=backend,
                    latency_ms=latency_ms,
                    threshold=thresh,
                    media_calibrated=bool(media_playing),
                    recommended_hold_ms=hold_ms,
                )
            except Exception as exc:
                logger.warning("%s inference error, using fallback: %s", backend, exc)

        prob = _heuristic_turn_probability(wav)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return TurnPrediction(
            complete=prob >= thresh,
            probability=round(prob, 4),
            backend="heuristic_fallback",
            latency_ms=latency_ms,
            threshold=thresh,
            media_calibrated=bool(media_playing),
            recommended_hold_ms=hold_ms,
        )


# Never silently download unpinned legacy weights in the background; DuplexTurn Nano is installed via Model Hub.
smart_turn_detector = SmartTurnDetector(allow_background_download=False)
