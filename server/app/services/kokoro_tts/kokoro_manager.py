import asyncio
import io
import logging
import threading
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from app.core import config

logger = logging.getLogger(__name__)

_onnx_instance = None
_pipeline_instance = None
_pipeline_lock = threading.Lock()
_kokoro_import_error: Optional[str] = None

# Trilingual default voice + espeak lang code mapping for Kokoro ONNX v1.0
KOKORO_LANG_MAP: dict[str, Tuple[str, str]] = {
    "pt": ("pf_dora", "pt-br"),
    "en": ("af_heart", "en-us"),
    "ja": ("jf_alpha", "ja"),
}


def _find_onnx_files() -> Tuple[Optional[Path], Optional[Path]]:
    roots = [config.get_weights_dir(), config.SERVER_DIR / "weights"]
    for root in roots:
        model_p = root / "kokoro_onnx" / "kokoro-v1.0.onnx"
        voices_p = root / "kokoro_onnx" / "voices-v1.0.bin"
        if model_p.is_file() and voices_p.is_file():
            return model_p, voices_p
    return None, None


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
        except ImportError as e:
            _kokoro_import_error = str(e)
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
    def resolve_voice_and_lang(cls, lang: str = "pt", voice_override: Optional[str] = None) -> Tuple[str, str]:
        lc = (lang or "pt").strip().lower()[:2]
        default_voice, espeak_lang = KOKORO_LANG_MAP.get(lc, ("pf_dora", "pt-br"))
        if voice_override and voice_override.strip():
            return voice_override.strip(), espeak_lang
        return default_voice, espeak_lang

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
            try:
                from kokoro_onnx import Kokoro
                try:
                    import espeakng_loader
                    espeakng_loader.make_library_available()
                except Exception:
                    pass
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
                from kokoro import KPipeline
                logger.info("[Kokoro Manager] Initializing legacy KPipeline (lang_code='p')...")
                _pipeline_instance = KPipeline(lang_code="p")
                return _pipeline_instance
            except Exception as e:
                _kokoro_import_error = str(e)
                logger.warning("[Kokoro Manager] Failed to initialize legacy KPipeline: %s", e)
                return None

    @classmethod
    def _synthesize_sync(
        cls,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.05,
        lang: str = "pt",
    ) -> Optional[bytes]:
        import soundfile as sf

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
                        buf = io.BytesIO()
                        sf.write(buf, samples, int(sample_rate or 24000), format="WAV", subtype="PCM_16")
                        buf.seek(0)
                        return buf.read()
                except Exception as exc:
                    logger.warning("[Kokoro ONNX] Synthesis error: %s", exc)

        # 2. Legacy fallback: kokoro KPipeline (PT-BR)
        pipeline = cls.get_pipeline()
        if pipeline is None:
            return None

        try:
            audio_segments = []
            sample_rate = 24000

            with _pipeline_lock:
                generator = pipeline(text.strip(), voice=eff_voice or "pf_dora", speed=speed)
                for _, _, audio in generator:
                    if audio is not None and len(audio) > 0:
                        audio_segments.append(audio)

            if not audio_segments:
                return None

            full_audio = np.concatenate(audio_segments)
            buffer = io.BytesIO()
            sf.write(buffer, full_audio, sample_rate, format="WAV", subtype="PCM_16")
            buffer.seek(0)
            return buffer.read()
        except Exception as e:
            logger.warning("[Kokoro Manager] Legacy synthesis error: %s", e)
            return None

    @classmethod
    async def synthesize(
        cls,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.05,
        lang: str = "pt",
    ) -> Optional[bytes]:
        if not text or not text.strip():
            return None
        return await asyncio.to_thread(cls._synthesize_sync, text, voice, speed, lang)
