"""Async document text extraction backed by Kreuzberg (strictly isolated for single-file swap)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import (
    VISION_MAX_DOCUMENT_UPLOAD_BYTES,
    VISION_MAX_SINGLE_ATTACHMENT_CHARS,
)
from app.services.vision.privacy import redact_secrets

# Study/research formats exposed via API & frontend intake (Kreuzberg Rust core supports 88+ formats)
SUPPORTED_EXTENSION_TO_MIME: Dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "odt": "application/vnd.oasis.opendocument.text",
    "ods": "application/vnd.oasis.opendocument.spreadsheet",
    "odp": "application/vnd.oasis.opendocument.presentation",
    "epub": "application/epub+zip",
    "rtf": "application/rtf",
    "html": "text/html",
    "htm": "text/html",
    "csv": "text/csv",
    "tsv": "text/tab-separated-values",
    "xml": "application/xml",
    "md": "text/markdown",
    "txt": "text/plain",
}

_ZIP_CONTAINER_EXTS = frozenset({"docx", "pptx", "xlsx", "odt", "ods", "odp", "epub"})
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def is_document_extractor_available() -> bool:
    return importlib.util.find_spec("kreuzberg") is not None


def supported_document_extensions() -> List[str]:
    return sorted(SUPPORTED_EXTENSION_TO_MIME.keys())


def _resolve_mime_and_ext(filename: Optional[str], content_type: Optional[str]) -> Tuple[str, str]:
    ext = Path(filename or "").suffix.lstrip(".").lower()
    if ext in SUPPORTED_EXTENSION_TO_MIME:
        return SUPPORTED_EXTENSION_TO_MIME[ext], ext

    raw_ct = (content_type or "").split(";")[0].strip().lower()
    if raw_ct:
        for known_ext, known_mime in SUPPORTED_EXTENSION_TO_MIME.items():
            if raw_ct == known_mime:
                return known_mime, known_ext
        if raw_ct not in ("application/octet-stream", "binary/octet-stream"):
            return raw_ct, ext or "bin"

    return "application/pdf", ext or "pdf"


def _validate_magic(raw_bytes: bytes, ext: str, mime_type: str) -> Optional[str]:
    head = raw_bytes[:1024].lstrip()
    if ext == "pdf" or mime_type == "application/pdf":
        if not head.startswith(b"%PDF-"):
            return "Invalid PDF file header."
    elif ext in _ZIP_CONTAINER_EXTS:
        if not (raw_bytes.startswith(_ZIP_MAGICS) or raw_bytes.startswith(_OLE_MAGIC)):
            return f"Invalid .{ext} archive header."
    return None


def _bounded_chunk_join(blocks: List[str], max_chars: int) -> Tuple[str, bool]:
    chunks: List[str] = []
    used = 0
    truncated = False
    for block in blocks:
        clean = (block or "").strip()
        if not clean:
            continue
        sep_cost = 2 if chunks else 0
        if used + sep_cost + len(clean) > max_chars:
            remaining = max(0, max_chars - used - sep_cost)
            if remaining > 64:
                chunks.append(clean[:remaining].rstrip())
            truncated = True
            break
        chunks.append(clean)
        used += sep_cost + len(clean)
    return "\n\n".join(chunks).strip(), truncated


async def extract_document_text(
    raw_bytes: bytes,
    *,
    filename: str = "document.pdf",
    content_type: Optional[str] = None,
    max_pages: int = 20,
    max_chars: int = VISION_MAX_SINGLE_ATTACHMENT_CHARS,
    redact: bool = True,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extracts bounded Markdown/text from study/research documents asynchronously via Kreuzberg
    (tabular & encrypted PDFs, DOCX with Office Math/OMML -> LaTeX, PPTX, XLSX, ODT, EPUB, RTF, etc.)
    with optional secret scrubbing.
    """
    if not raw_bytes:
        return {"ok": False, "error": "Empty document payload.", "code": 400}
    if len(raw_bytes) > VISION_MAX_DOCUMENT_UPLOAD_BYTES:
        return {
            "ok": False,
            "error": f"Document exceeds maximum allowed size ({VISION_MAX_DOCUMENT_UPLOAD_BYTES // (1024 * 1024)} MB).",
            "code": 413,
        }

    mime_type, ext = _resolve_mime_and_ext(filename, content_type)
    magic_err = _validate_magic(raw_bytes, ext, mime_type)
    if magic_err:
        return {"ok": False, "error": magic_err, "code": 400}

    try:
        import kreuzberg  # type: ignore[import-not-found]
    except ImportError:
        return {
            "ok": False,
            "error": "kreuzberg is not installed. Run `uv pip install kreuzberg` in the backend venv.",
            "code": 501,
        }

    try:
        pdf_opts = kreuzberg.PdfConfig(passwords=[password] if password else None)
        page_opts = kreuzberg.PageConfig(extract_pages=True, insert_page_markers=False)
        cfg = kreuzberg.ExtractionConfig(
            use_cache=False,
            output_format="markdown",
            disable_ocr=True,
            pages=page_opts,
            pdf_options=pdf_opts,
        )
        result = await kreuzberg.extract_bytes(raw_bytes, mime_type=mime_type, config=cfg)
    except Exception as exc:
        msg = str(exc)
        lower_msg = msg.lower()
        if "password" in lower_msg or "encrypt" in lower_msg:
            return {
                "ok": False,
                "error": "Encrypted document requires a valid password (provide X-Document-Password header).",
                "code": 422,
            }
        return {"ok": False, "error": f"Failed to parse {ext.upper()} document: {msg}", "code": 422}

    raw_pages = getattr(result, "pages", None) or []
    total_pages = len(raw_pages)
    if total_pages == 0 and hasattr(result, "get_page_count"):
        try:
            total_pages = int(result.get_page_count() or 0)
        except Exception:
            total_pages = 0

    max_p = max(1, int(max_pages))
    truncated = False
    pages_read = 0

    if raw_pages:
        pages_read = min(len(raw_pages), max_p)
        if len(raw_pages) > pages_read:
            truncated = True
        blocks: List[str] = []
        for idx, page in enumerate(raw_pages[:pages_read], start=1):
            p_content = (
                page.get("content", "")
                if isinstance(page, dict)
                else getattr(page, "content", "")
            )
            p_text = str(p_content or "").strip()
            if not p_text:
                continue
            p_num = (
                page.get("page_number", idx)
                if isinstance(page, dict)
                else getattr(page, "page_number", idx)
            )
            blocks.append(f"--- Page {p_num} ---\n{p_text}")
        full_text, char_truncated = _bounded_chunk_join(blocks, max_chars)
        truncated = truncated or char_truncated
    else:
        raw_content = str(getattr(result, "content", "") or "").strip()
        if len(raw_content) > max_chars:
            full_text = raw_content[:max_chars].rstrip()
            truncated = True
        else:
            full_text = raw_content
        if total_pages == 0 and full_text:
            total_pages = 1
        pages_read = min(total_pages, max_p) if total_pages else 0

    if not full_text:
        return {
            "ok": False,
            "error": (
                f"No extractable text found in this {ext.upper()} document "
                "(it may be scanned images — try pasting a screenshot instead)."
            ),
            "code": 422,
            "totalPages": total_pages,
        }

    redacted_count = 0
    if redact:
        full_text, redacted_count = redact_secrets(full_text)

    tables = getattr(result, "tables", None) or []
    return {
        "ok": True,
        "text": full_text,
        "mimeType": str(getattr(result, "mime_type", None) or mime_type),
        "format": ext,
        "totalPages": total_pages,
        "pagesRead": pages_read,
        "truncated": truncated,
        "redactedCount": redacted_count,
        "chars": len(full_text),
        "tablesCount": len(tables),
    }
