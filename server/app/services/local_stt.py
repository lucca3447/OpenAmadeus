"""Offline CPU Whisper STT via faster-whisper (INT8), Windows temp-file safe."""

from __future__ import annotations

import asyncio
import gc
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


def find_local_whisper_dir() -> Optional[Path]:
    """Finds an installed faster-whisper CTranslate2 model directory containing model.bin."""
    for root in config.get_weights_search_roots():
        cand = root / "faster_whisper"
        if not cand.is_dir():
            continue
        if (cand / "model.bin").is_file():
            return cand
        for sub in sorted(cand.iterdir()):
            if sub.is_dir() and not sub.name.endswith(".part") and (sub / "model.bin").is_file():
                return sub
    return None


def _suffix_from_mime(mime_type: str) -> str:
    mt = (mime_type or "").lower()
    if "wav" in mt:
        return ".wav"
    if "mp4" in mt or "m4a" in mt:
        return ".m4a"
    if "ogg" in mt:
        return ".ogg"
    return ".webm"


class LocalSTTService:
    @classmethod
    def is_available(cls) -> bool:
        if find_local_whisper_dir() is None:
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
        """Releases CTranslate2 model handles so Windows allows deleting weight files."""
        global _model_instance
        with _model_lock:
            was_loaded = _model_instance is not None
            _model_instance = None
        if was_loaded:
            gc.collect()
        return was_loaded

    @classmethod
    def _get_model(cls):
        global _model_instance
        if _model_instance is not None:
            return _model_instance
        with _model_lock:
            if _model_instance is not None:
                return _model_instance
            model_dir = find_local_whisper_dir()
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
            raise RuntimeError("Whisper Local (faster-whisper) is not installed.")

        lc = (lang or "pt").strip().lower()[:2]
        whisper_lang = lc if lc in ("pt", "en", "ja") else "pt"

        # Close temp file before passing its path to faster-whisper/PyAV (prevents Errno 13 on Windows).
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
            raise ValueError("Empty audio payload for transcription.")
        if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
            raise ValueError("Audio payload exceeds 10 MB limit.")
        suffix = _suffix_from_mime(mime_type)
        return await asyncio.to_thread(cls._transcribe_sync, audio_bytes, lang, suffix)
