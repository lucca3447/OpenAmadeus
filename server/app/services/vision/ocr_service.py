"""CPU OCR service: native winrt-Windows.Media.Ocr (~20 ms, 0 MB) primary + opt-in RapidOCR PP-OCRv5 fallback.

Invariants:
- Zero GPU VRAM; runs on CPU off the FastAPI event loop.
- Lazy/guarded imports so Linux/macOS CI never fails.
- Explicitly blocks RapidOCRLite v5.0 (OpenRAIL-M) model weights (ADR-08).
- Applies redact_secrets() to all OCR output before returning.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import logging
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Optional

import numpy as np

from app.services.vision.privacy import redact_secrets

logger = logging.getLogger(__name__)

OCR_MAX_CHARS = 1600
_BLOCKED_OCR_TOKENS = ("rapidocrlite", "rapidocr_lite", "openrail")


@dataclass(frozen=True)
class OcrResult:
    ok: bool
    text: str
    backend: str  # "winrt_ocr" | "rapidocr" | "none"
    redacted_count: int = 0
    error: Optional[str] = None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def is_winrt_ocr_available() -> bool:
    return (
        sys.platform == "win32"
        and _has_module("winrt.windows.media.ocr")
        and _has_module("winrt.windows.graphics.imaging")
        and _has_module("winrt.windows.storage.streams")
    )


def is_rapidocr_available() -> bool:
    if not _has_module("rapidocr"):
        return False
    try:
        from app.services import model_hub

        return model_hub.get_rapidocr_model_paths() is not None
    except Exception:
        return False


def _validate_ocr_weight_path(path: Optional[Path]) -> None:
    if path is None:
        return
    low = str(path).lower()
    for tok in _BLOCKED_OCR_TOKENS:
        if tok in low:
            raise ValueError(f"Blocked non-OSI OCR weights detected: {path.name}")


def _run_winrt_ocr_sync(rgb: np.ndarray, lang_tag: Optional[str] = None) -> OcrResult:
    if not is_winrt_ocr_available():
        return OcrResult(False, "", "none", error="winrt_ocr_unavailable")
    try:
        from winrt.windows.graphics.imaging import (  # type: ignore[import-not-found]
            BitmapAlphaMode,
            BitmapPixelFormat,
            SoftwareBitmap,
        )
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]
        from winrt.windows.storage.streams import DataWriter  # type: ignore[import-not-found]

        engine = None
        if lang_tag:
            try:
                from winrt.windows.globalization import Language  # type: ignore[import-not-found]

                lang_obj = Language(lang_tag)
                if OcrEngine.is_language_supported(lang_obj):
                    engine = OcrEngine.try_create_from_language(lang_obj)
            except Exception:
                engine = None
        if engine is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            return OcrResult(False, "", "winrt_ocr", error="no_ocr_language_pack")

        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        # Convert RGB -> BGRA8 for WinRT SoftwareBitmap
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb[:, :, 2]
        bgra[:, :, 1] = rgb[:, :, 1]
        bgra[:, :, 2] = rgb[:, :, 0]
        bgra[:, :, 3] = 255

        writer = DataWriter()
        writer.write_bytes(bgra.tobytes())
        ibuf = writer.detach_buffer()
        bitmap = SoftwareBitmap.create_copy_from_buffer(
            ibuf,
            BitmapPixelFormat.BGRA8,
            w,
            h,
            BitmapAlphaMode.PREMULTIPLIED,
        )

        # WinRT recognize_async returns an IAsyncOperation; run it inside a fresh thread-local loop
        res = asyncio.run(engine.recognize_async(bitmap))
        raw_text = str(getattr(res, "text", "") or "").strip()[:OCR_MAX_CHARS]
        clean_text, redacted_n = redact_secrets(raw_text)
        return OcrResult(ok=bool(clean_text), text=clean_text, backend="winrt_ocr", redacted_count=redacted_n)
    except Exception as exc:
        logger.debug("[OCR] WinRT OCR error: %s", exc)
        return OcrResult(False, "", "winrt_ocr", error=type(exc).__name__)


class OcrService:
    """Thread-safe CPU OCR facade (WinRT primary, opt-in RapidOCR PP-OCRv5 fallback)."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus-ocr")
        self._rapid_lock = threading.Lock()
        self._rapid_engine: Any = None

    def status(self) -> Dict[str, Any]:
        return {
            "winrtOcrAvailable": is_winrt_ocr_available(),
            "rapidOcrAvailable": is_rapidocr_available(),
        }

    def _run_rapidocr_sync(self, rgb: np.ndarray) -> OcrResult:
        if not is_rapidocr_available():
            return OcrResult(False, "", "none", error="rapidocr_unavailable")
        try:
            with self._rapid_lock:
                if self._rapid_engine is None:
                    from app.services import model_hub
                    from rapidocr import RapidOCR  # type: ignore[import-not-found]

                    model_paths = model_hub.get_rapidocr_model_paths()
                    if model_paths is None:
                        return OcrResult(False, "", "none", error="rapidocr_weights_not_installed")
                    det_p, rec_p, cls_p = model_paths
                    for mp in (det_p, rec_p, cls_p):
                        _validate_ocr_weight_path(mp)
                    self._rapid_engine = RapidOCR(
                        params={
                            "Det.model_path": str(det_p),
                            "Rec.model_path": str(rec_p),
                            "Cls.model_path": str(cls_p),
                        }
                    )
                engine = self._rapid_engine

            out = engine(rgb)
            txts = getattr(out, "txts", None)
            if txts is None and isinstance(out, tuple) and out:
                first = out[0]
                if isinstance(first, list):
                    txts = [item[1] for item in first if isinstance(item, (list, tuple)) and len(item) >= 2]
            raw_text = " ".join(str(t).strip() for t in (txts or []) if str(t).strip())[:OCR_MAX_CHARS]
            clean_text, redacted_n = redact_secrets(raw_text)
            return OcrResult(ok=bool(clean_text), text=clean_text, backend="rapidocr", redacted_count=redacted_n)
        except Exception as exc:
            logger.debug("[OCR] RapidOCR error: %s", exc)
            return OcrResult(False, "", "rapidocr", error=type(exc).__name__)

    def recognize_sync(self, rgb: np.ndarray, *, lang_tag: Optional[str] = None) -> OcrResult:
        if is_winrt_ocr_available():
            res = _run_winrt_ocr_sync(rgb, lang_tag=lang_tag)
            if res.ok:
                return res
        if is_rapidocr_available():
            return self._run_rapidocr_sync(rgb)
        return OcrResult(False, "", "none", error="no_ocr_backend")

    async def recognize_async(self, rgb: np.ndarray, *, lang_tag: Optional[str] = None) -> OcrResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.recognize_sync(rgb, lang_tag=lang_tag),
        )

    def reset_availability_cache(self) -> None:
        """Clears cached RapidOCR engine and invalidates Python import caches after runtime pip install."""
        importlib.invalidate_caches()
        with self._rapid_lock:
            self._rapid_engine = None

    def shutdown(self) -> None:
        with self._rapid_lock:
            self._rapid_engine = None
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


ocr_service = OcrService()
