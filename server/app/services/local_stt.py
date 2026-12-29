"""Offline Whisper STT via faster-whisper (CUDA float16 with clean CPU INT8 fallback), Windows temp-file safe."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import importlib.util
import io
import logging
import os
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from app.core import config
from app.core.execution_policy import WorkloadClass, resolve_execution_budget
from app.services.system_probe import probe_nvidia_gpu

logger = logging.getLogger(__name__)

MAX_STT_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB
TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION_SEC = 0.12
MIN_AUDIO_RMS = 0.0015
MIN_AUDIO_PEAK = 0.008
MIN_CUDA_FREE_VRAM_MB = 1500
SHORT_CLIP_NO_VAD_SEC = 1.2

_MODEL_PRIORITY: Tuple[str, ...] = (
    "large-v3-turbo",
    "turbo",
    "large-v3",
    "large-v2",
    "large",
    "medium",
    "small",
    "base",
    "tiny",
)

_DOMAIN_PROMPTS: Dict[str, str] = {
    "pt": "Amadeus, Makise Kurisu, Steins;Gate, Okabe, Silero, ChromaDB.",
    "en": "Amadeus, Makise Kurisu, Steins;Gate, Okabe, Silero, ChromaDB.",
    "ja": "Amadeus, 牧瀬紅莉栖, Steins;Gate, 岡部, Silero, ChromaDB.",
    "zh": "Amadeus, OpenAmadeus, 牧濑红莉栖, 命运石之门, Steins;Gate, 冈部, Silero VAD, Kokoro, sqlite-vec, Ollama, VS Code.",
}

_HALLUCINATION_RE = re.compile(
    r"^(?:"
    r"obrigad[oa](?:\s+por\s+assistir)?|"
    r"legendas?\s+pela\s+comunidade.*|"
    r"inscreva-se(?:\s+no\s+canal)?|"
    r"amara\.org.*|"
    r"subtitles?\s+by.*|"
    r"thank\s+you(?:\s+for\s+watching)?.*|"
    r"thanks\s+for\s+watching.*|"
    r"you|"
    r"m[uú]sica|music|aplausos|applause|risos|laughter|sil[eê]ncio|silence|"
    r"[\[(]\s*(?:m[uú]sica|music|aplausos|risos|sil[eê]ncio|inaud[ií]vel|barulho|ru[ií]do)[^\]\)]*[\])]|"
    r"♪+|"
    r"ご視聴ありがとうございました[。.]*|"
    r"チャンネル登録.*|"
    r"字幕.*|"
    r"おやすみなさい[。.]*|"
    r"\.+|,|\?+|!+|\s*"
    r")$",
    re.IGNORECASE,
)

_REPETITION_LOOP_RE = re.compile(r"\b(\w+(?:\s+\w+){0,2})(?:[,\s]+\1){3,}\b", re.IGNORECASE)

_LORE_TRANSCRIPT_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:makise\s+)?(?:curisso|kurisso|curisu|crisu)\b", re.IGNORECASE), "Kurisu"),
    (re.compile(r"\b(?:ocabe|okabi|ocabi)\b", re.IGNORECASE), "Okabe"),
    (
        re.compile(
            r"\b(?:estains?\s*gate|steins?\s*gate|stains?\s*gate|steins\s*gueite)\b",
            re.IGNORECASE,
        ),
        "Steins;Gate",
    ),
    (re.compile(r"\b(?:amadeu)\b", re.IGNORECASE), "Amadeus"),
    (
        re.compile(
            r"\b(oi|ol[aá]|e\s+a[ií]|ei|fala|bom\s+dia|boa\s+tarde|boa\s+noite),?\s+amados\b",
            re.IGNORECASE,
        ),
        r"\1, Amadeus",
    ),
    (re.compile(r"\b(?:sileiro)\b", re.IGNORECASE), "Silero"),
    (re.compile(r"\b(?:nulpo|nurupo|nupo)\b", re.IGNORECASE), "Nullpo"),
    (re.compile(r"\b(?:v[ií]ctor\s+c[oô]ndria|viktor\s+condria)\b", re.IGNORECASE), "Viktor Chondria"),
    (re.compile(r"\b(?:croma\s*d\s*b|chroma\s*d\s*b)\b", re.IGNORECASE), "ChromaDB"),
    (re.compile(r"\b(?:iofine|lo\s+fi|lofi)\b", re.IGNORECASE), "lo-fi"),
    (re.compile(r"([a-zA-Z0-9_-]+)\s+ponto\s+m\s*d\b", re.IGNORECASE), r"\1.md"),
    (
        re.compile(
            r"\b(?:s[oó]\s+vou\s+(?:uma\s+|a\s+)?anota|s[oó]\s+vou\s+(?:uma\s+|a\s+)?nota|salva\s+anota)\b",
            re.IGNORECASE,
        ),
        "salva a nota",
    ),
)

_model_instance = None
_loaded_device: Optional[str] = None
_loaded_compute: Optional[str] = None
_loaded_model_name: Optional[str] = None
_sherpa_recognizer = None
_sherpa_engine: Optional[str] = None  # "parakeet" | "moonshine"
_sherpa_model_name: Optional[str] = None
_cuda_runtime_disabled: bool = False
_model_lock = threading.Lock()

VALID_STT_ENGINES = frozenset({"auto", "parakeet", "moonshine", "whisper"})
_PARAKEET_SUBDIR = Path("stt") / "parakeet-tdt-0.6b-v3-int8"
_PARAKEET_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
_MOONSHINE_SUBDIR = Path("stt") / "moonshine-base-en-int8"
_MOONSHINE_FILES = (
    "preprocess.onnx",
    "encode.int8.onnx",
    "uncached_decode.int8.onnx",
    "cached_decode.int8.onnx",
    "tokens.txt",
)


def _find_complete_stt_dir(rel_subdir: Path, required_files: Tuple[str, ...]) -> Optional[Path]:
    for root in config.get_weights_search_roots():
        cand = root / rel_subdir
        if cand.is_dir() and all((cand / fname).is_file() for fname in required_files):
            return cand
    return None


def find_local_parakeet_dir() -> Optional[Path]:
    return _find_complete_stt_dir(_PARAKEET_SUBDIR, _PARAKEET_FILES)


def find_local_moonshine_dir() -> Optional[Path]:
    return _find_complete_stt_dir(_MOONSHINE_SUBDIR, _MOONSHINE_FILES)


_sherpa_spec_available: Optional[bool] = None


def _has_sherpa_onnx() -> bool:
    """Lightweight cached spec check so event-loop routing never runs a blocking import."""
    global _sherpa_spec_available
    if _sherpa_spec_available is None:
        _sherpa_spec_available = importlib.util.find_spec("sherpa_onnx") is not None
    return _sherpa_spec_available


def _model_rank(name: str) -> Tuple[int, str]:
    norm = (name or "").strip().lower()
    for idx, prefix in enumerate(_MODEL_PRIORITY):
        if norm == prefix or norm.startswith(prefix + "-") or norm.startswith(prefix + "_"):
            return (idx, norm)
    return (len(_MODEL_PRIORITY), norm)


def find_local_whisper_dir() -> Optional[Path]:
    """Finds the best installed faster-whisper CTranslate2 model directory containing model.bin."""
    candidates: List[Path] = []
    for root in config.get_weights_search_roots():
        cand = root / "faster_whisper"
        if not cand.is_dir():
            continue
        if (cand / "model.bin").is_file():
            candidates.append(cand)
        for sub in cand.iterdir():
            if sub.is_dir() and not sub.name.endswith(".part") and (sub / "model.bin").is_file():
                candidates.append(sub)
    if not candidates:
        return None
    candidates.sort(key=lambda p: _model_rank(p.name))
    return candidates[0]


def _suffix_from_mime(mime_type: str) -> str:
    mt = (mime_type or "").lower()
    if "wav" in mt:
        return ".wav"
    if "mp4" in mt or "m4a" in mt:
        return ".m4a"
    if "ogg" in mt:
        return ".ogg"
    return ".webm"


def _normalize_lang(lang: str) -> str:
    lc = (lang or "pt").strip().lower()[:2]
    return lc if lc in ("pt", "en", "ja", "zh") else "pt"


def _normalize_engine(engine: Optional[str]) -> str:
    raw = (engine or "auto").strip().lower()
    return raw if raw in VALID_STT_ENGINES else "auto"


def _has_cublas12() -> bool:
    """Checks whether CUDA 12 cuBLAS runtime is loadable before spending seconds initializing CUDA."""
    lib_name = "cublas64_12.dll" if os.name == "nt" else "libcublas.so.12"
    try:
        ctypes.CDLL(lib_name)
        return True
    except OSError:
        return False


def _can_use_cuda() -> Tuple[bool, str]:
    pref = (os.environ.get("AMADEUS_STT_DEVICE") or "auto").strip().lower()
    if pref == "cpu":
        return False, "env=cpu"
    if _cuda_runtime_disabled and pref != "cuda":
        return False, "cuda_runtime_disabled"

    try:
        import ctranslate2

        cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        return False, f"ctranslate2_check_failed:{exc}"

    if cuda_count <= 0:
        return False, "no_cuda_device"

    if pref == "cuda":
        return True, "env=cuda"

    if not _has_cublas12():
        return False, "missing_cublas12"

    gpu = probe_nvidia_gpu()
    free_mb = int(gpu.get("vram_free_mb") or 0)
    if gpu.get("available") and free_mb < MIN_CUDA_FREE_VRAM_MB:
        return False, f"low_vram({free_mb}MB<{MIN_CUDA_FREE_VRAM_MB}MB)"
    return True, f"cuda_ready(free_vram={free_mb}MB)"


def _decode_wav_16k_mono(audio_bytes: bytes) -> Tuple[np.ndarray, float, float, float]:
    """Decodes a standard RIFF/WAVE PCM payload to 16 kHz mono float32 without external decoders."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    if channels > 1 and samples.size > 0:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    if sample_rate > 0 and sample_rate != TARGET_SAMPLE_RATE and samples.size > 1:
        target_len = max(1, int(round(samples.size * (TARGET_SAMPLE_RATE / float(sample_rate)))))
        src_x = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        dst_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
        samples = np.interp(dst_x, src_x, samples).astype(np.float32)

    duration_s = float(samples.size) / float(TARGET_SAMPLE_RATE) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return samples, duration_s, rms, peak


def _decode_audio_pyav(path: Path, sampling_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """PyAV 19+ safe audio decoder (av.open removed metadata_errors used by faster-whisper 1.2.x)."""
    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )
    raw_buffer = io.BytesIO()
    dtype = np.int16

    with av.open(str(path), mode="r") as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        for packet in container.demux(audio=0):
            try:
                decoded_frames = packet.decode()
            except av.InvalidDataError:
                continue
            for frame in decoded_frames:
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    dtype = arr.dtype
                    raw_buffer.write(arr.tobytes())
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            dtype = arr.dtype
            raw_buffer.write(arr.tobytes())

    del resampler
    gc.collect()

    if raw_buffer.tell() == 0:
        return np.zeros(0, dtype=np.float32)
    audio = np.frombuffer(raw_buffer.getbuffer(), dtype=dtype)
    return audio.astype(np.float32) / 32768.0


def _decode_audio_to_16k_mono(
    audio_bytes: bytes,
    tmp_path: Path,
    suffix: str,
) -> Optional[Tuple[np.ndarray, float, float, float]]:
    """Decodes real audio payloads into 16 kHz mono float32; returns None for tiny synthetic stubs."""
    if suffix == ".wav" and len(audio_bytes) >= 44 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return _decode_wav_16k_mono(audio_bytes)

    if len(audio_bytes) < 32:
        return None

    try:
        from faster_whisper.audio import decode_audio
    except ImportError:
        return None

    try:
        samples = decode_audio(str(tmp_path), sampling_rate=TARGET_SAMPLE_RATE)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise ValueError(f"Audio decode failed ({suffix}): {exc}") from exc
        try:
            samples = _decode_audio_pyav(tmp_path, sampling_rate=TARGET_SAMPLE_RATE)
        except Exception as pyav_exc:
            raise ValueError(f"Audio decode failed ({suffix}): {pyav_exc}") from pyav_exc
    except Exception as exc:
        raise ValueError(f"Audio decode failed ({suffix}): {exc}") from exc

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = float(arr.size) / float(TARGET_SAMPLE_RATE) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    return arr, duration_s, rms, peak


def is_hallucination_text(text: str) -> bool:
    clean = (text or "").strip()
    if not clean:
        return True
    stripped = re.sub(r"[.!?,。！？、]+$", "", clean).strip()
    if not stripped or _HALLUCINATION_RE.match(stripped):
        return True
    if _REPETITION_LOOP_RE.search(stripped):
        return True
    return False


def normalize_transcript_lore(raw_text: str, lang: str = "pt") -> str:
    """Filters silence hallucinations and normalizes phonetic lore/tech terms (parity with TS normalizeTranscriptLore)."""
    _ = lang
    trimmed = (raw_text or "").strip()
    if not trimmed or is_hallucination_text(trimmed):
        return ""
    text = trimmed
    for pattern, repl in _LORE_TRANSCRIPT_RULES:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def _filter_segments(segments: Iterable[Any]) -> Tuple[str, Optional[str], str]:
    """Filters low-confidence and hallucinated Whisper segments; returns (text, discard_reason, raw_text)."""
    raw_parts: List[str] = []
    kept_parts: List[str] = []
    had_segments = False
    dropped_no_speech = 0

    for seg in segments:
        had_segments = True
        seg_text = (getattr(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        raw_parts.append(seg_text)

        no_speech_prob = getattr(seg, "no_speech_prob", None)
        avg_logprob = getattr(seg, "avg_logprob", None)
        compression_ratio = getattr(seg, "compression_ratio", None)

        if isinstance(no_speech_prob, (int, float)) and no_speech_prob >= 0.72:
            dropped_no_speech += 1
            continue
        if isinstance(compression_ratio, (int, float)) and compression_ratio >= 2.6:
            dropped_no_speech += 1
            continue
        word_count = len(seg_text.split())
        if isinstance(avg_logprob, (int, float)) and avg_logprob <= -1.15 and word_count <= 3:
            dropped_no_speech += 1
            continue

        kept_parts.append(seg_text)

    raw_text = " ".join(raw_parts).strip()
    joined = " ".join(kept_parts).strip()

    if not joined:
        if not had_segments or not raw_text:
            return "", "empty", raw_text
        if dropped_no_speech > 0:
            return "", "low_confidence", raw_text
        return "", "empty", raw_text

    if is_hallucination_text(joined):
        return "", "hallucination", raw_text

    return joined, None, raw_text


def _is_cuda_runtime_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "cublas", "cudnn", "out of memory", "curand"))


class LocalSTTService:
    @classmethod
    def is_whisper_available(cls) -> bool:
        if find_local_whisper_dir() is None:
            return False
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def is_parakeet_available(cls) -> bool:
        return find_local_parakeet_dir() is not None and _has_sherpa_onnx()

    @classmethod
    def is_moonshine_available(cls) -> bool:
        return find_local_moonshine_dir() is not None and _has_sherpa_onnx()

    @classmethod
    def is_available(cls) -> bool:
        return (
            cls.is_parakeet_available()
            or cls.is_moonshine_available()
            or cls.is_whisper_available()
        )

    @classmethod
    def is_loaded(cls) -> bool:
        return _model_instance is not None or _sherpa_recognizer is not None

    @classmethod
    def get_engines_status(cls) -> Dict[str, Any]:
        active_engine: Optional[str] = None
        if _sherpa_recognizer is not None and _sherpa_engine:
            active_engine = _sherpa_engine
        elif _model_instance is not None:
            active_engine = "whisper"
        return {
            "parakeet": cls.is_parakeet_available(),
            "moonshine": cls.is_moonshine_available(),
            "whisper": cls.is_whisper_available(),
            "active_engine": active_engine,
        }

    @classmethod
    def resolve_engine(cls, lang: str = "pt", requested_engine: str = "auto") -> Optional[str]:
        """Language-aware CPU STT router (Option B: pure sherpa-onnx + faster-whisper OSI fallback)."""
        norm_lang = _normalize_lang(lang)
        req = _normalize_engine(requested_engine)
        avail = {
            "parakeet": cls.is_parakeet_available(),
            "moonshine": cls.is_moonshine_available(),
            "whisper": cls.is_whisper_available() or _model_instance is not None,
        }
        if req != "auto" and avail.get(req):
            return req
        if norm_lang == "pt":
            order = ("parakeet", "whisper")
        elif norm_lang == "en":
            order = ("moonshine", "parakeet", "whisper")
        else:
            # JA / ZH use MIT faster-whisper (non-streaming Moonshine JA/ZH & SenseVoice are non-OSI).
            order = ("whisper",)
        for cand in order:
            if avail.get(cand):
                return cand
        for fallback in ("whisper", "parakeet", "moonshine"):
            if avail.get(fallback):
                return fallback
        return None

    @classmethod
    def get_runtime_info(cls) -> Dict[str, Optional[str]]:
        if _sherpa_recognizer is not None and _sherpa_engine:
            return {
                "engine": _sherpa_engine,
                "model": _sherpa_model_name,
                "device": "cpu",
                "compute_type": "int8",
            }
        model_dir = find_local_whisper_dir()
        return {
            "engine": "whisper" if _model_instance is not None else None,
            "model": _loaded_model_name or (model_dir.name if model_dir else None),
            "device": _loaded_device,
            "compute_type": _loaded_compute,
        }

    @classmethod
    def unload(cls) -> bool:
        """Releases CTranslate2 and sherpa-onnx handles so Windows allows deleting weight files."""
        global _model_instance, _loaded_device, _loaded_compute, _loaded_model_name
        global _sherpa_recognizer, _sherpa_engine, _sherpa_model_name
        with _model_lock:
            was_loaded = _model_instance is not None or _sherpa_recognizer is not None
            _model_instance = None
            _loaded_device = None
            _loaded_compute = None
            _loaded_model_name = None
            _sherpa_recognizer = None
            _sherpa_engine = None
            _sherpa_model_name = None
        if was_loaded:
            gc.collect()
        return was_loaded

    @classmethod
    def _load_sherpa_locked(cls, engine: str):
        global _model_instance, _loaded_device, _loaded_compute, _loaded_model_name
        global _sherpa_recognizer, _sherpa_engine, _sherpa_model_name
        if _sherpa_recognizer is not None and _sherpa_engine == engine:
            return _sherpa_recognizer

        # Mutual RAM exclusion: unload any other resident STT engine before loading the target.
        released = False
        if _model_instance is not None:
            _model_instance = None
            _loaded_device = None
            _loaded_compute = None
            _loaded_model_name = None
            released = True
        if _sherpa_recognizer is not None:
            _sherpa_recognizer = None
            _sherpa_engine = None
            _sherpa_model_name = None
            released = True
        if released:
            gc.collect()

        import sherpa_onnx

        budget = resolve_execution_budget(WorkloadClass.STT_BURST)
        num_threads = budget.intra_op_threads

        if engine == "parakeet":
            model_dir = find_local_parakeet_dir()
            if model_dir is None:
                return None
            logger.info("[STT] Loading sherpa-onnx Parakeet TDT v3 INT8 (threads=%d) from %s", num_threads, model_dir)
            _sherpa_recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                joiner=str(model_dir / "joiner.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                model_type="nemo_transducer",
                provider="cpu",
                num_threads=num_threads,
            )
            _sherpa_engine = "parakeet"
            _sherpa_model_name = model_dir.name
            return _sherpa_recognizer

        if engine == "moonshine":
            model_dir = find_local_moonshine_dir()
            if model_dir is None:
                return None
            logger.info("[STT] Loading sherpa-onnx Moonshine Base EN INT8 (threads=%d) from %s", num_threads, model_dir)
            _sherpa_recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
                preprocessor=str(model_dir / "preprocess.onnx"),
                encoder=str(model_dir / "encode.int8.onnx"),
                uncached_decoder=str(model_dir / "uncached_decode.int8.onnx"),
                cached_decoder=str(model_dir / "cached_decode.int8.onnx"),
                tokens=str(model_dir / "tokens.txt"),
                provider="cpu",
                num_threads=num_threads,
            )
            _sherpa_engine = "moonshine"
            _sherpa_model_name = model_dir.name
            return _sherpa_recognizer

        return None

    @classmethod
    def _load_model_locked(cls, force_cpu: bool = False):
        global _model_instance, _loaded_device, _loaded_compute, _loaded_model_name
        global _sherpa_recognizer, _sherpa_engine, _sherpa_model_name
        model_dir = find_local_whisper_dir()
        if model_dir is None:
            return None

        if _sherpa_recognizer is not None:
            _sherpa_recognizer = None
            _sherpa_engine = None
            _sherpa_model_name = None
            gc.collect()

        from faster_whisper import WhisperModel

        use_cuda, reason = (False, "forced_cpu") if force_cpu else _can_use_cuda()
        if use_cuda:
            for compute_type in ("float16", "int8_float16"):
                try:
                    logger.info(
                        "[STT] Loading faster-whisper model=%s device=cuda compute=%s (%s) from %s",
                        model_dir.name,
                        compute_type,
                        reason,
                        model_dir,
                    )
                    _model_instance = WhisperModel(str(model_dir), device="cuda", compute_type=compute_type)
                    _loaded_device = "cuda"
                    _loaded_compute = compute_type
                    _loaded_model_name = model_dir.name
                    return _model_instance
                except Exception as exc:
                    logger.warning(
                        "[STT] CUDA load failed (compute=%s): %s; trying fallback.",
                        compute_type,
                        exc,
                    )

        logger.info(
            "[STT] Loading faster-whisper model=%s device=cpu compute=int8 (%s) from %s",
            model_dir.name,
            reason,
            model_dir,
        )
        _model_instance = WhisperModel(str(model_dir), device="cpu", compute_type="int8")
        _loaded_device = "cpu"
        _loaded_compute = "int8"
        _loaded_model_name = model_dir.name
        return _model_instance

    @classmethod
    def _get_model(cls, force_cpu: bool = False):
        if _model_instance is not None and not force_cpu:
            return _model_instance
        with _model_lock:
            if _model_instance is not None and not force_cpu:
                return _model_instance
            return cls._load_model_locked(force_cpu=force_cpu)

    @classmethod
    def _run_model_transcribe(
        cls,
        model: Any,
        audio_input: Any,
        whisper_lang: str,
        duration_s: Optional[float],
        use_vad: Optional[bool] = None,
    ) -> Tuple[List[Any], Any]:
        is_cuda = _loaded_device == "cuda"
        vad_enabled = (duration_s is None or duration_s > SHORT_CLIP_NO_VAD_SEC) if use_vad is None else bool(use_vad)
        kwargs: Dict[str, Any] = {
            "language": whisper_lang,
            "beam_size": 5 if is_cuda else 3,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.4,
            "initial_prompt": _DOMAIN_PROMPTS.get(whisper_lang, _DOMAIN_PROMPTS["pt"]),
            "vad_filter": vad_enabled,
        }
        if vad_enabled:
            kwargs["vad_parameters"] = {
                "threshold": 0.35,
                "min_speech_duration_ms": 150,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 300,
            }

        segments_iter, info = model.transcribe(audio_input, **kwargs)
        return list(segments_iter), info

    @classmethod
    def _transcribe_sync(cls, audio_bytes: bytes, lang: str = "pt", suffix: str = ".webm") -> Dict[str, Any]:
        t0 = time.perf_counter()
        model = cls._get_model()
        if model is None:
            raise RuntimeError("Whisper Local (faster-whisper) is not installed.")

        whisper_lang = _normalize_lang(lang)
        device = _loaded_device or "cpu"
        compute = _loaded_compute or "int8"
        model_name = _loaded_model_name or "unknown"
        backend_id = "faster_whisper_cuda" if device == "cuda" else "faster_whisper_cpu"

        # Close temp file before passing its path to faster-whisper/PyAV (prevents Errno 13 on Windows).
        tmp_path: Optional[Path] = None
        duration_s: Optional[float] = None
        rms: Optional[float] = None
        peak: Optional[float] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="amadeus_stt_", suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            decoded = _decode_audio_to_16k_mono(audio_bytes, tmp_path, suffix)
            if decoded is not None:
                samples, duration_s, rms, peak = decoded
                if duration_s < MIN_AUDIO_DURATION_SEC or (rms < MIN_AUDIO_RMS and peak < MIN_AUDIO_PEAK):
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    logger.info(
                        "[STT] provider=%s model=%s device=%s:%s lang=%s bytes=%d dur=%.2fs rms=%.4f peak=%.4f latency=%.1fms discarded=silence",
                        backend_id,
                        model_name,
                        device,
                        compute,
                        whisper_lang,
                        len(audio_bytes),
                        duration_s,
                        rms,
                        peak,
                        latency_ms,
                    )
                    return {
                        "text": "",
                        "language": whisper_lang,
                        "latency_ms": latency_ms,
                        "backend": backend_id,
                        "model": model_name,
                        "device": device,
                        "duration_s": round(duration_s, 2),
                        "discarded_reason": "silence",
                    }
                audio_input: Any = samples
            else:
                audio_input = str(tmp_path)

            with _model_lock:
                initial_vad = duration_s is None or duration_s > SHORT_CLIP_NO_VAD_SEC
                try:
                    segments, info = cls._run_model_transcribe(
                        model, audio_input, whisper_lang, duration_s, use_vad=initial_vad
                    )
                except Exception as exc:
                    if _loaded_device == "cuda" and _is_cuda_runtime_error(exc):
                        global _cuda_runtime_disabled
                        _cuda_runtime_disabled = True
                        logger.warning("[STT] CUDA transcribe failed (%s); falling back to CPU INT8.", exc)
                        model = cls._load_model_locked(force_cpu=True)
                        if model is None:
                            raise
                        device = _loaded_device or "cpu"
                        compute = _loaded_compute or "int8"
                        backend_id = "faster_whisper_cpu"
                        segments, info = cls._run_model_transcribe(
                            model, audio_input, whisper_lang, duration_s, use_vad=initial_vad
                        )
                    else:
                        raise

                # Frontend Silero already gated the clip (pre-roll + tail often > 1.2s); retry once without
                # internal VAD if a short/medium voiced clip was stripped completely empty.
                if (
                    initial_vad
                    and not segments
                    and duration_s is not None
                    and duration_s <= 6.0
                    and ((rms is not None and rms >= 0.005) or (peak is not None and peak >= 0.03))
                ):
                    segments, info = cls._run_model_transcribe(
                        model, audio_input, whisper_lang, duration_s, use_vad=False
                    )
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        text, discard_reason, raw_text = _filter_segments(segments)
        detected_lang = getattr(info, "language", whisper_lang) or whisper_lang
        if duration_s is None:
            info_dur = getattr(info, "duration", None)
            if isinstance(info_dur, (int, float)):
                duration_s = float(info_dur)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if discard_reason:
            logger.info(
                "[STT] provider=%s model=%s device=%s:%s lang=%s->%s bytes=%d dur=%.2fs rms=%.4f latency=%.1fms discarded=%s raw=%r",
                backend_id,
                model_name,
                device,
                compute,
                whisper_lang,
                detected_lang,
                len(audio_bytes),
                duration_s or 0.0,
                rms or 0.0,
                latency_ms,
                discard_reason,
                raw_text[:80],
            )
        else:
            logger.info(
                "[STT] provider=%s model=%s device=%s:%s lang=%s->%s bytes=%d dur=%.2fs rms=%.4f latency=%.1fms chars=%d",
                backend_id,
                model_name,
                device,
                compute,
                whisper_lang,
                detected_lang,
                len(audio_bytes),
                duration_s or 0.0,
                rms or 0.0,
                latency_ms,
                len(text),
            )

        result: Dict[str, Any] = {
            "text": text,
            "language": detected_lang,
            "latency_ms": latency_ms,
            "backend": backend_id,
            "engine": "whisper",
            "model": model_name,
            "device": device,
        }
        if duration_s is not None:
            result["duration_s"] = round(duration_s, 2)
        if discard_reason:
            result["discarded_reason"] = discard_reason
        return result

    @classmethod
    def _transcribe_sherpa_sync(
        cls,
        engine: str,
        audio_bytes: bytes,
        lang: str = "pt",
        suffix: str = ".webm",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        norm_lang = _normalize_lang(lang)
        backend_id = f"sherpa_{engine}_cpu"

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="amadeus_stt_", suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)

            decoded = _decode_audio_to_16k_mono(audio_bytes, tmp_path, suffix)
            if decoded is None:
                raise ValueError("Unable to decode audio into 16 kHz mono PCM for sherpa-onnx.")
            samples, duration_s, rms, peak = decoded
            if duration_s < MIN_AUDIO_DURATION_SEC or (rms < MIN_AUDIO_RMS and peak < MIN_AUDIO_PEAK):
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "text": "",
                    "language": norm_lang,
                    "latency_ms": latency_ms,
                    "backend": backend_id,
                    "engine": engine,
                    "model": _sherpa_model_name or engine,
                    "device": "cpu",
                    "duration_s": round(duration_s, 2),
                    "discarded_reason": "silence",
                }

            with _model_lock:
                recognizer = cls._load_sherpa_locked(engine)
                if recognizer is None:
                    raise RuntimeError(f"Local STT engine '{engine}' is not installed.")
                model_name = _sherpa_model_name or engine
                stream = recognizer.create_stream()
                stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
                recognizer.decode_stream(stream)
                raw_text = str(getattr(getattr(stream, "result", None), "text", "") or "").strip()
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        discard_reason: Optional[str] = None
        text = raw_text
        if not text:
            discard_reason = "empty"
        elif is_hallucination_text(text):
            text = ""
            discard_reason = "hallucination"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        logger.info(
            "[STT] provider=%s engine=%s model=%s lang=%s dur=%.2fs rms=%.4f latency=%.1fms chars=%d%s",
            backend_id,
            engine,
            model_name,
            norm_lang,
            duration_s,
            rms,
            latency_ms,
            len(text),
            f" discarded={discard_reason}" if discard_reason else "",
        )
        result: Dict[str, Any] = {
            "text": text,
            "language": norm_lang,
            "latency_ms": latency_ms,
            "backend": backend_id,
            "engine": engine,
            "model": model_name,
            "device": "cpu",
            "duration_s": round(duration_s, 2),
        }
        if discard_reason:
            result["discarded_reason"] = discard_reason
        return result

    @classmethod
    def _transcribe_routed_sync(
        cls,
        audio_bytes: bytes,
        lang: str = "pt",
        suffix: str = ".webm",
        engine: str = "auto",
    ) -> Dict[str, Any]:
        selected = cls.resolve_engine(lang=lang, requested_engine=engine)
        if selected in ("parakeet", "moonshine"):
            return cls._transcribe_sherpa_sync(selected, audio_bytes, lang=lang, suffix=suffix)
        return cls._transcribe_sync(audio_bytes, lang=lang, suffix=suffix)

    @classmethod
    def transcribe_pcm16_sync(
        cls,
        pcm_bytes: bytes,
        lang: str = "pt",
        engine: str = "auto",
        *,
        is_partial: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Zero-temp-file in-RAM transcription for 16 kHz mono PCM16LE (WebSocket duplex hot path)."""
        t0 = time.perf_counter()
        norm_lang = _normalize_lang(lang)
        selected = cls.resolve_engine(lang=norm_lang, requested_engine=engine)
        if not selected:
            if is_partial:
                return {"text": "", "language": norm_lang, "skipped": "unavailable", "engine": ""}
            raise RuntimeError("No local STT engine is installed.")

        if is_partial and selected != "moonshine":
            return {
                "text": "",
                "language": norm_lang,
                "engine": selected,
                "skipped": "unsupported_partial_engine",
            }

        if cancel_event is not None and cancel_event.is_set():
            return {"text": "", "language": norm_lang, "engine": selected, "skipped": "cancelled"}

        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return {"text": "", "language": norm_lang, "engine": selected, "discarded_reason": "empty"}

        samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        duration_s = float(samples.size) / float(TARGET_SAMPLE_RATE)
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0

        if duration_s < MIN_AUDIO_DURATION_SEC or (rms < MIN_AUDIO_RMS and peak < MIN_AUDIO_PEAK):
            whisper_backend = "faster_whisper_cuda" if _loaded_device == "cuda" else "faster_whisper_cpu"
            return {
                "text": "",
                "language": norm_lang,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "backend": f"sherpa_{selected}_cpu" if selected in ("parakeet", "moonshine") else whisper_backend,
                "engine": selected,
                "duration_s": round(duration_s, 2),
                "discarded_reason": "silence",
            }

        if selected in ("parakeet", "moonshine"):
            backend_id = f"sherpa_{selected}_cpu"
            acquired = _model_lock.acquire(blocking=not is_partial)
            if not acquired:
                return {"text": "", "language": norm_lang, "engine": selected, "skipped": "busy"}
            try:
                if cancel_event is not None and cancel_event.is_set():
                    return {"text": "", "language": norm_lang, "engine": selected, "skipped": "cancelled"}
                recognizer = cls._load_sherpa_locked(selected)
                if recognizer is None:
                    raise RuntimeError(f"Local STT engine '{selected}' is not installed.")
                model_name = _sherpa_model_name or selected
                stream = recognizer.create_stream()
                stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
                recognizer.decode_stream(stream)
                raw_text = str(getattr(getattr(stream, "result", None), "text", "") or "").strip()
            finally:
                _model_lock.release()

            discard_reason: Optional[str] = None
            text = raw_text
            if not text:
                discard_reason = "empty"
            elif is_hallucination_text(text):
                text = ""
                discard_reason = "hallucination"

            result: Dict[str, Any] = {
                "text": text,
                "language": norm_lang,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "backend": backend_id,
                "engine": selected,
                "model": model_name,
                "device": "cpu",
                "duration_s": round(duration_s, 2),
                "partial": bool(is_partial),
            }
            if discard_reason:
                result["discarded_reason"] = discard_reason
            return result

        # Whisper (MIT faster-whisper) accepts 16 kHz mono float32 ndarray directly in RAM
        with _model_lock:
            model = _model_instance if _model_instance is not None else cls._load_model_locked(force_cpu=False)
            if model is None:
                raise RuntimeError("Whisper Local (faster-whisper) is not installed.")
            model_name = _loaded_model_name or "whisper"
            device = _loaded_device or "cpu"
            compute = _loaded_compute or "int8"
            backend_id = "faster_whisper_cuda" if device == "cuda" else "faster_whisper_cpu"
            initial_vad = duration_s > SHORT_CLIP_NO_VAD_SEC
            try:
                segments, info = cls._run_model_transcribe(
                    model, samples, norm_lang, duration_s, use_vad=initial_vad
                )
            except Exception as exc:
                if _loaded_device == "cuda" and _is_cuda_runtime_error(exc):
                    global _cuda_runtime_disabled
                    _cuda_runtime_disabled = True
                    logger.warning("[STT] CUDA transcribe failed (%s); falling back to CPU INT8.", exc)
                    model = cls._load_model_locked(force_cpu=True)
                    if model is None:
                        raise
                    device = _loaded_device or "cpu"
                    compute = _loaded_compute or "int8"
                    backend_id = "faster_whisper_cpu"
                    segments, info = cls._run_model_transcribe(
                        model, samples, norm_lang, duration_s, use_vad=initial_vad
                    )
                else:
                    raise
            if (
                initial_vad
                and not segments
                and duration_s <= 6.0
                and (rms >= 0.005 or peak >= 0.03)
            ):
                segments, info = cls._run_model_transcribe(
                    model, samples, norm_lang, duration_s, use_vad=False
                )

        text, discard_reason, _raw = _filter_segments(segments)
        detected_lang = getattr(info, "language", norm_lang) or norm_lang
        result = {
            "text": text,
            "language": detected_lang,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "backend": backend_id,
            "engine": "whisper",
            "model": model_name,
            "device": device,
            "compute_type": compute,
            "duration_s": round(duration_s, 2),
        }
        if discard_reason:
            result["discarded_reason"] = discard_reason
        return result

    @classmethod
    async def transcribe_pcm16(
        cls,
        pcm_bytes: bytes,
        lang: str = "pt",
        engine: str = "auto",
        *,
        is_partial: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if not pcm_bytes:
            return {"text": "", "language": _normalize_lang(lang), "discarded_reason": "empty"}
        if len(pcm_bytes) > MAX_STT_AUDIO_BYTES:
            raise ValueError("Audio payload exceeds 10 MB limit.")
        return await asyncio.to_thread(
            cls.transcribe_pcm16_sync,
            pcm_bytes,
            lang,
            engine,
            is_partial=is_partial,
            cancel_event=cancel_event,
        )

    @classmethod
    async def transcribe(
        cls,
        audio_bytes: bytes,
        lang: str = "pt",
        mime_type: str = "audio/webm",
        engine: str = "auto",
    ) -> Dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Empty audio payload for transcription.")
        if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
            raise ValueError("Audio payload exceeds 10 MB limit.")
        suffix = _suffix_from_mime(mime_type)
        return await asyncio.to_thread(cls._transcribe_routed_sync, audio_bytes, lang, suffix, engine)
