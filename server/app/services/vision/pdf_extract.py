"""Lightweight pure-Python PDF text extraction for Tier-3 universal attachment support."""

from __future__ import annotations

import importlib.util
import io
from typing import Any, Dict

from app.core.config import VISION_MAX_PDF_UPLOAD_BYTES, VISION_MAX_SINGLE_ATTACHMENT_CHARS
from app.services.vision.privacy import redact_secrets


def is_pypdf_available() -> bool:
    return importlib.util.find_spec("pypdf") is not None


def extract_pdf_text(
    raw_bytes: bytes,
    *,
    max_pages: int = 20,
    max_chars: int = VISION_MAX_SINGLE_ATTACHMENT_CHARS,
    redact: bool = True,
) -> Dict[str, Any]:
    """Extracts bounded text from a PDF byte payload using pypdf with optional secret scrubbing."""
    if not raw_bytes:
        return {"ok": False, "error": "Empty PDF payload.", "code": 400}
    if len(raw_bytes) > VISION_MAX_PDF_UPLOAD_BYTES:
        return {
            "ok": False,
            "error": f"PDF exceeds maximum allowed size ({VISION_MAX_PDF_UPLOAD_BYTES // (1024 * 1024)} MB).",
            "code": 413,
        }
    if not raw_bytes[:1024].lstrip().startswith(b"%PDF-"):
        return {"ok": False, "error": "Invalid PDF file header.", "code": 400}

    try:
        import pypdf  # type: ignore[import-not-found]
    except ImportError:
        return {
            "ok": False,
            "error": "pypdf is not installed. Run `pip install pypdf` in the backend venv (or paste a screenshot of the page).",
            "code": 501,
        }

    try:
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        total_pages = len(reader.pages)
        pages_to_read = min(total_pages, max(1, int(max_pages)))
        chunks = []
        used_chars = 0
        truncated = total_pages > pages_to_read

        for idx in range(pages_to_read):
            page_text = (reader.pages[idx].extract_text() or "").strip()
            if not page_text:
                continue
            block = f"--- Page {idx + 1} ---\n{page_text}"
            if used_chars + len(block) > max_chars:
                remaining = max(0, max_chars - used_chars)
                if remaining > 64:
                    chunks.append(block[:remaining].rstrip())
                truncated = True
                break
            chunks.append(block)
            used_chars += len(block) + 2

        full_text = "\n\n".join(chunks).strip()
        if not full_text:
            return {
                "ok": False,
                "error": "No extractable text found in this PDF (it may be scanned images — try pasting a screenshot instead).",
                "code": 422,
                "totalPages": total_pages,
            }

        redacted_count = 0
        if redact:
            full_text, redacted_count = redact_secrets(full_text)

        return {
            "ok": True,
            "text": full_text,
            "totalPages": total_pages,
            "pagesRead": pages_to_read,
            "truncated": truncated,
            "redactedCount": redacted_count,
            "chars": len(full_text),
        }
    except Exception as exc:
        return {"ok": False, "error": f"Failed to parse PDF: {exc}", "code": 422}
