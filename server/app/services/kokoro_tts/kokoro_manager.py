import asyncio
import gc
import io
import logging
import threading
import wave
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from app.core import config

logger = logging.getLogger(__name__)

_onnx_instance = None
_pipeline_instance = None
_pipeline_lock = threading.Lock()
_kokoro_import_error: Optional[str] = None

# Multilingual default voice + espeak-ng language code for Kokoro ONNX v1.0
KOKORO_LANG_MAP: dict[str, Tuple[str, str]] = {
    "pt": ("pf_dora", "pt-br"),
    "en": ("af_heart", "en-us"),
    "ja": ("jf_alpha", "ja"),
    "zh": ("zf_xiaobei", "cmn"),
}


def _find_onnx_files() -> Tuple[Optional[Path], Optional[Path]]:
    for root in config.get_weights_search_roots():
        model_p = root / "kokoro_onnx" / "kokoro-v1.0.onnx"
        voices_p = root / "kokoro_onnx" / "voices-v1.0.bin"
        if model_p.is_file() and voices_p.is_file():
            return model_p, voices_p
    return None, None


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    arr = np.asarray(samples)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = np.clip(arr, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype("<i2")
    else:
        pcm16 = arr.astype("<i2", copy=False)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate or 24000))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class KokoroTTSManager:
    """
    Manages lightweight local synthesis via Kokoro-TTS (82M).
    Primary backend: kokoro-onnx (pure CPU ONNX, trilingual PT/EN/JA, zero PyTorch/MSI).
    Legacy fallback: kokoro KPipeline (PT-BR).
    """

    @classmethod
    def is_onnx_available(cls) -> bool:
        model_p, voices_p = _find_onnx_files()
        if not (model_p and voices_p):
            return False
        try:
            import kokoro_onnx  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def is_legacy_available(cls) -> bool:
        global _kokoro_import_error
        try:
            import kokoro  # noqa: F401
            return True
        except ImportError as exc:
            _kokoro_import_error = str(exc)
            return False

    @classmethod
    def is_available(cls) -> bool:
        return cls.is_onnx_available() or cls.is_legacy_available()

    @classmethod
    def supports_language(cls, lang: str = "pt") -> bool:
        lc = (lang or "pt").strip().lower()[:2]
        if cls.is_onnx_available():
            return lc in KOKORO_LANG_MAP
        return lc == "pt" and cls.is_legacy_available()

    @classmethod
    def resolve_voice_and_lang(
        cls,
        lang: str = "pt",
        voice_override: Optional[str] = None,
    ) -> Tuple[str, str]:
        lc = (lang or "pt").strip().lower()[:2]
        default_voice, espeak_lang = KOKORO_LANG_MAP.get(lc, ("pf_dora", "pt-br"))
        if voice_override and voice_override.strip():
            return voice_override.strip(), espeak_lang
        return default_voice, espeak_lang

    @classmethod
    def unload(cls) -> bool:
        """Releases in-memory ONNX/legacy handles so Windows allows deleting weight files."""
        global _onnx_instance, _pipeline_instance
        with _pipeline_lock:
            was_loaded = _onnx_instance is not None or _pipeline_instance is not None
            _onnx_instance = None
            _pipeline_instance = None
        if was_loaded:
            gc.collect()
        return was_loaded

    @classmethod
    def _get_onnx_engine(cls):
        global _onnx_instance, _kokoro_import_error
        if _onnx_instance is not None:
            return _onnx_instance
        with _pipeline_lock:
            if _onnx_instance is not None:
                return _onnx_instance
            model_p, voices_p = _find_onnx_files()
            if not (model_p and voices_p):
                return None
            # RAM mutual exclusion: always unload Pocket TTS before allocating Kokoro ONNX weights
            try:
                from app.services.pocket_tts.pocket_manager import PocketTTSManager
                PocketTTSManager.unload()
            except Exception:
                pass
            try:
                from kokoro_onnx import Kokoro
                try:
                    import espeakng_loader
                    espeakng_loader.make_library_available()
                except Exception as exc:
                    logger.debug("[Kokoro ONNX] espeakng_loader bootstrap skipped: %s", exc)
                logger.info("[Kokoro ONNX] Loading %s", model_p)
                _onnx_instance = Kokoro(str(model_p), str(voices_p))
                return _onnx_instance
            except Exception as exc:
                _kokoro_import_error = str(exc)
                logger.warning("[Kokoro ONNX] Init failed: %s", exc)
                return None

    @classmethod
    def get_pipeline(cls):
        global _pipeline_instance, _kokoro_import_error
        if _pipeline_instance is not None:
            return _pipeline_instance

        with _pipeline_lock:
            if _pipeline_instance is not None:
                return _pipeline_instance
            try:
                from app.services.pocket_tts.pocket_manager import PocketTTSManager
                PocketTTSManager.unload()
            except Exception:
                pass
            try:
                from kokoro import KPipeline
                logger.info("[Kokoro Manager] Initializing legacy KPipeline (lang_code='p')...")
                _pipeline_instance = KPipeline(lang_code="p")
                return _pipeline_instance
            except Exception as exc:
                _kokoro_import_error = str(exc)
                logger.warning("[Kokoro Manager] Failed to initialize legacy KPipeline: %s", exc)
                return None

    @classmethod
    def _synthesize_sync(
        cls,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.05,
        lang: str = "pt",
    ) -> Optional[bytes]:
        eff_voice, espeak_lang = cls.resolve_voice_and_lang(lang=lang, voice_override=voice)

        # 1. Primary: kokoro-onnx (pure CPU, trilingual PT/EN/JA)
        if cls.is_onnx_available():
            engine = cls._get_onnx_engine()
            if engine is not None:
                try:
                    with _pipeline_lock:
                        samples, sample_rate = engine.create(
                            text.strip(),
                            voice=eff_voice,
                            speed=speed,
                            lang=espeak_lang,
                        )
                    if samples is not None and len(samples) > 0:
                        return _samples_to_wav_bytes(samples, int(sample_rate or 24000))
                except Exception as exc:
                    logger.warning("[Kokoro ONNX] Synthesis error: %s", exc)

        # 2. Legacy fallback: kokoro KPipeline (PT-BR only)
        if (lang or "pt").strip().lower()[:2] != "pt":
            return None

        pipeline = cls.get_pipeline()
        if pipeline is None:
            return None

        try:
            audio_segments = []
            with _pipeline_lock:
                generator = pipeline(text.strip(), voice=eff_voice or "pf_dora", speed=speed)
                for _, _, audio in generator:
                    if audio is not None and len(audio) > 0:
                        audio_segments.append(audio)

            if not audio_segments:
                return None

            full_audio = np.concatenate(audio_segments)
            return _samples_to_wav_bytes(full_audio, 24000)
        except Exception as exc:
            logger.warning("[Kokoro Manager] Legacy synthesis error: %s", exc)
            return None

    @classmethod
    async def synthesize(
        cls,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.05,
        lang: str = "pt",
    ) -> Optional[bytes]:
        """Synthesizes speech into 24kHz PCM16 WAV bytes off the asyncio event loop."""
        if not text or not text.strip():
            return None
        return await asyncio.to_thread(cls._synthesize_sync, text, voice, speed, lang)
