"""Local CPU English TTS manager via sherpa-onnx OfflineTts (Pocket TTS ONNX INT8).

Design invariants:
- Exclusively via `sherpa-onnx` (`WorkloadClass.TTS_BURST`, zero PyTorch, 0 GB VRAM).
- Strictly English (`en`); PT-BR / JA / ZH (including hybrid zh-CN text + JA canonical voice) stay on Kokoro ONNX.
- Strict RAM mutual exclusion: loading Pocket TTS unloads KokoroTTSManager (`unload() + gc.collect()`) first.
- ADR-02 zero-shot voice cloning safety: custom reference WAVs live strictly inside `DATA_DIR/voice_refs/`
  and require explicit voice-owner consent enforced at API + service layer.
"""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import io
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np

from app.core import config
from app.core.execution_policy import WorkloadClass, resolve_execution_budget
from app.services import model_hub
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager, _samples_to_wav_bytes

logger = logging.getLogger(__name__)

DEFAULT_REF_VOICE_ID = "default"
DEFAULT_REF_WAV_NAME = "default_voice_bria.wav"
MAX_CUSTOM_REF_BYTES = 15 * 1024 * 1024  # 15 MB hard cap
MAX_REF_AUDIO_SECONDS = 12.0
MIN_REF_AUDIO_SECONDS = 0.5
_SAFE_REF_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_tts_instance: Any = None
_tts_lock = threading.Lock()
_ref_cache: Dict[str, Tuple[int, np.ndarray, int]] = {}
_pocket_error: Optional[str] = None


def get_voice_refs_dir() -> Path:
    return config.DATA_DIR / "voice_refs"


def is_custom_ref_voice(ref_voice: Optional[str]) -> bool:
    clean = (ref_voice or "").strip()
    return bool(clean) and clean.lower() not in (DEFAULT_REF_VOICE_ID, "bria", DEFAULT_REF_WAV_NAME)


def sanitize_ref_voice_id(raw_name: str) -> str:
    stem = Path(str(raw_name or "")).stem.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not cleaned:
        cleaned = "custom_voice"
    cleaned = cleaned[:64]
    if not _SAFE_REF_ID_RE.match(cleaned) or cleaned.lower() in (DEFAULT_REF_VOICE_ID, "bria"):
        cleaned = f"ref_{cleaned[:59]}"
    return cleaned


def _atomic_write_bytes(dest_path: Path, payload: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.stem}_", suffix=".tmp", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _decode_wav_mono_float32(src: Path | bytes) -> Tuple[np.ndarray, int]:
    """Decodes WAV to mono float32; prefers soundfile when installed and falls back to stdlib wave (zero libsndfile dep in CI/minimal CPU)."""
    try:
        import soundfile as sf

        reader = str(src) if isinstance(src, Path) else io.BytesIO(src)
        samples, sr = sf.read(reader, dtype="float32")
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr[:, 0]
        return arr, int(sr)
    except (ImportError, OSError):
        pass

    wave_src = str(src) if isinstance(src, Path) else io.BytesIO(src)
    with wave.open(wave_src, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        arr = arr.reshape(-1, channels)[:, 0]
    return arr, int(sr)


def _load_wav_mono_float32(wav_path: Path) -> Tuple[np.ndarray, int]:
    mtime_ns = wav_path.stat().st_mtime_ns
    cache_key = str(wav_path.resolve())
    cached = _ref_cache.get(cache_key)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1], cached[2]

    arr, sr = _decode_wav_mono_float32(wav_path)
    if arr.size == 0 or int(sr) <= 0:
        raise ValueError(f"Reference WAV is empty or invalid: {wav_path.name}")
    max_samples = int(MAX_REF_AUDIO_SECONDS * int(sr))
    if arr.size > max_samples:
        arr = arr[:max_samples].copy()
    _ref_cache[cache_key] = (mtime_ns, arr, int(sr))
    return arr, int(sr)


class PocketTTSManager:
    """Manages local CPU English synthesis via sherpa-onnx Pocket TTS ONNX INT8."""

    @classmethod
    def is_available(cls) -> bool:
        model_dir = model_hub.get_pocket_tts_model_dir()
        if model_dir is None:
            return False
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False
        try:
            import sherpa_onnx  # type: ignore[import-not-found]
            return hasattr(sherpa_onnx, "OfflineTtsPocketModelConfig")
        except Exception:
            return False

    @classmethod
    def supports_language(cls, lang: str = "en") -> bool:
        lc = (lang or "").strip().lower()[:2]
        return lc == "en" and cls.is_available()

    @classmethod
    def list_custom_references(cls) -> List[str]:
        refs_dir = get_voice_refs_dir()
        if not refs_dir.is_dir():
            return []
        names: List[str] = []
        for p in sorted(refs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".wav" and _SAFE_REF_ID_RE.match(p.stem):
                names.append(p.stem)
        return names

    @classmethod
    def resolve_reference_wav_path(cls, ref_voice: Optional[str] = None) -> Optional[Path]:
        if not is_custom_ref_voice(ref_voice):
            model_dir = model_hub.get_pocket_tts_model_dir()
            if model_dir is None:
                return None
            default_wav = (model_dir / DEFAULT_REF_WAV_NAME).resolve()
            return default_wav if default_wav.is_relative_to(model_dir.resolve()) and default_wav.is_file() else None

        clean = (ref_voice or "").strip()
        if clean.lower().endswith(".wav"):
            clean = clean[:-4]
        if not _SAFE_REF_ID_RE.match(clean):
            raise ValueError(f"Invalid custom reference voice id: {ref_voice!r}")
        refs_dir = get_voice_refs_dir().resolve()
        target = (refs_dir / f"{clean}.wav").resolve()
        if not target.is_relative_to(refs_dir):
            raise ValueError("Reference voice path outside voice_refs directory blocked.")
        if not target.is_file():
            raise FileNotFoundError(f"Custom Pocket TTS reference voice '{clean}' not found.")
        return target

    @classmethod
    def save_custom_reference(cls, filename: str, wav_bytes: bytes) -> str:
        if not wav_bytes:
            raise ValueError("Empty WAV reference audio.")
        if len(wav_bytes) > MAX_CUSTOM_REF_BYTES:
            raise ValueError(f"Reference WAV exceeds {MAX_CUSTOM_REF_BYTES // (1024 * 1024)} MB limit.")
        if not wav_bytes.startswith(b"RIFF") or b"WAVE" not in wav_bytes[:16]:
            raise ValueError("Reference voice must be a valid PCM WAV (.wav) file.")

        try:
            arr, sr = _decode_wav_mono_float32(wav_bytes)
        except Exception as exc:
            raise ValueError(f"Could not decode reference WAV: {exc}") from exc

        duration_s = float(arr.size) / float(sr or 1)
        if duration_s < MIN_REF_AUDIO_SECONDS:
            raise ValueError(f"Reference WAV is too short ({duration_s:.2f}s; minimum {MIN_REF_AUDIO_SECONDS}s).")

        ref_id = sanitize_ref_voice_id(filename)
        refs_dir = get_voice_refs_dir().resolve()
        target = (refs_dir / f"{ref_id}.wav").resolve()
        if not target.is_relative_to(refs_dir):
            raise ValueError("Invalid reference destination path.")
        _atomic_write_bytes(target, wav_bytes)
        with _tts_lock:
            _ref_cache.pop(str(target), None)
        return ref_id

    @classmethod
    def delete_custom_reference(cls, ref_id: str) -> bool:
        clean = (ref_id or "").strip()
        if clean.lower().endswith(".wav"):
            clean = clean[:-4]
        if not _SAFE_REF_ID_RE.match(clean):
            raise ValueError(f"Invalid reference voice id: {ref_id!r}")
        refs_dir = get_voice_refs_dir().resolve()
        target = (refs_dir / f"{clean}.wav").resolve()
        if not target.is_relative_to(refs_dir):
            raise ValueError("Reference voice path outside voice_refs directory blocked.")
        existed = target.is_file()
        target.unlink(missing_ok=True)
        with _tts_lock:
            _ref_cache.pop(str(target), None)
        return existed

    @classmethod
    def unload(cls) -> bool:
        """Releases in-memory Pocket TTS ONNX session so RAM stays mutually exclusive with Kokoro and Windows can repair/delete files."""
        global _tts_instance
        with _tts_lock:
            was_loaded = _tts_instance is not None or bool(_ref_cache)
            _tts_instance = None
            _ref_cache.clear()
        if was_loaded:
            gc.collect()
        return was_loaded

    @classmethod
    def _get_engine(cls) -> Any:
        global _tts_instance, _pocket_error
        if _tts_instance is not None:
            return _tts_instance
        with _tts_lock:
            if _tts_instance is not None:
                return _tts_instance
            model_dir = model_hub.get_pocket_tts_model_dir()
            if model_dir is None:
                return None

            # RAM mutual exclusion: always unload Kokoro ONNX before allocating Pocket TTS weights
            KokoroTTSManager.unload()

            try:
                import sherpa_onnx  # type: ignore[import-not-found]

                budget = resolve_execution_budget(WorkloadClass.TTS_BURST)
                tts_cfg = sherpa_onnx.OfflineTtsConfig(
                    model=sherpa_onnx.OfflineTtsModelConfig(
                        pocket=sherpa_onnx.OfflineTtsPocketModelConfig(
                            lm_flow=str(model_dir / "lm_flow.int8.onnx"),
                            lm_main=str(model_dir / "lm_main.int8.onnx"),
                            encoder=str(model_dir / "encoder.onnx"),
                            decoder=str(model_dir / "decoder.int8.onnx"),
                            text_conditioner=str(model_dir / "text_conditioner.onnx"),
                            vocab_json=str(model_dir / "vocab.json"),
                            token_scores_json=str(model_dir / "token_scores.json"),
                            voice_embedding_cache_capacity=50,
                        ),
                        num_threads=int(budget.intra_op_threads),
                        debug=False,
                        provider="cpu",
                    )
                )
                if not tts_cfg.validate():
                    raise ValueError("Invalid sherpa-onnx OfflineTtsPocketModelConfig.")
                logger.info(
                    "[Pocket TTS] Loading sherpa-onnx Pocket TTS INT8 (threads=%d, dir=%s)",
                    budget.intra_op_threads,
                    model_dir,
                )
                _tts_instance = sherpa_onnx.OfflineTts(tts_cfg)
                return _tts_instance
            except Exception as exc:
                _pocket_error = str(exc)
                logger.warning("[Pocket TTS] Init failed: %s", exc)
                return None

    @classmethod
    def _synthesize_sync(
        cls,
        text: str,
        speed: float = 1.0,
        ref_voice: Optional[str] = None,
        num_steps: int = 5,
    ) -> Optional[bytes]:
        if not cls.is_available():
            return None
        ref_path = cls.resolve_reference_wav_path(ref_voice)
        if ref_path is None:
            return None
        engine = cls._get_engine()
        if engine is None:
            return None

        try:
            import sherpa_onnx  # type: ignore[import-not-found]

            with _tts_lock:
                ref_audio, ref_sr = _load_wav_mono_float32(ref_path)
                gen_cfg = sherpa_onnx.GenerationConfig()
                gen_cfg.reference_audio = ref_audio
                gen_cfg.reference_sample_rate = int(ref_sr)
                gen_cfg.num_steps = max(2, min(10, int(num_steps)))
                gen_cfg.speed = max(0.7, min(1.4, float(speed or 1.0)))
                audio = engine.generate(text.strip(), gen_cfg)

            samples = getattr(audio, "samples", None)
            sample_rate = int(getattr(audio, "sample_rate", 24000) or 24000)
            if samples is not None and len(samples) > 0:
                return _samples_to_wav_bytes(np.asarray(samples, dtype=np.float32), sample_rate)
            return None
        except Exception as exc:
            logger.warning("[Pocket TTS] Synthesis error: %s", exc)
            return None

    @classmethod
    async def synthesize(
        cls,
        text: str,
        speed: float = 1.0,
        ref_voice: Optional[str] = None,
        num_steps: int = 5,
    ) -> Optional[bytes]:
        """Synthesizes English speech into 24kHz PCM16 WAV bytes off the asyncio event loop."""
        if not text or not text.strip():
            return None
        return await asyncio.to_thread(cls._synthesize_sync, text, speed, ref_voice, num_steps)
