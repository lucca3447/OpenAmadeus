"""Optional offline CPU Whisper STT via faster-whisper (for Electron desktop & offline mode)."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.core import config

logger = logging.getLogger(__name__)

MAX_STT_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB

_model_instance = None
_model_lock = threading.Lock()


def _find_local_whisper_dir() -> Optional[Path]:
    for root in (config.get_weights_dir(), config.SERVER_DIR / "weights"):
        cand = root / "faster_whisper"
        if cand.is_dir() and any(cand.iterdir()):
            # Either direct model.bin or a nested model folder (e.g. faster_whisper/base/model.bin)
            if (cand / "model.bin").is_file():
                return cand
            for sub in sorted(cand.iterdir()):
                if sub.is_dir() and (sub / "model.bin").is_file():
                    return sub
    return None


class LocalSTTService:
    @classmethod
    def is_available(cls) -> bool:
        if _find_local_whisper_dir() is None:
            return False
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def is_loaded(cls) -> bool:
        return _model_instance is not None

    @classmethod
    def unload(cls) -> bool:
        global _model_instance
        with _model_lock:
            was_loaded = _model_instance is not None
            _model_instance = None
            return was_loaded

    @classmethod
    def _get_model(cls):
        global _model_instance
        if _model_instance is not None:
            return _model_instance
        with _model_lock:
            if _model_instance is not None:
                return _model_instance
            model_dir = _find_local_whisper_dir()
            if model_dir is None:
                return None
            from faster_whisper import WhisperModel
            logger.info("[Local STT] Loading faster-whisper INT8 CPU from %s", model_dir)
            _model_instance = WhisperModel(str(model_dir), device="cpu", compute_type="int8")
            return _model_instance

    @classmethod
    def _transcribe_sync(cls, audio_bytes: bytes, lang: str = "pt", suffix: str = ".webm") -> Dict[str, Any]:
        t0 = time.perf_counter()
        model = cls._get_model()
        if model is None:
            raise RuntimeError("Whisper Local (faster-whisper) nao esta instalado.")

        lc = (lang or "pt").strip().lower()[:2]
        whisper_lang = lc if lc in ("pt", "en", "ja") else "pt"

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="amadeus_stt_", suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)
            with _model_lock:
                segments, info = model.transcribe(
                    str(tmp_path),
                    language=whisper_lang,
                    beam_size=1,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "text": text,
            "language": getattr(info, "language", whisper_lang) or whisper_lang,
            "latency_ms": latency_ms,
            "backend": "faster_whisper_cpu",
        }

    @classmethod
    async def transcribe(cls, audio_bytes: bytes, lang: str = "pt", mime_type: str = "audio/webm") -> Dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Audio vazio para transcricao.")
        if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
            raise ValueError("Audio excede limite de 10 MB.")
        suffix = ".wav" if "wav" in (mime_type or "").lower() else ".webm"
        return await asyncio.to_thread(cls._transcribe_sync, audio_bytes, lang, suffix)
