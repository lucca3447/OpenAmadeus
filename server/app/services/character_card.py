"""Secure Character Card V2/V3 (.png / .charx) parser, mapper, and exporter (stdlib + Pillow only)."""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import re
import stat
import struct
import time
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import HTTPException
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from app.services.persona_service import (
    _SAFE_PERSONA_ID,
    get_custom_personas_dir,
    get_persona_avatar_path,
    is_canonical_persona,
    save_custom_persona,
)

# Security & size bounds
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ZIP_SIGNATURE_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06")
MAX_CARD_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload limit
MAX_CARD_JSON_BYTES = 2 * 1024 * 1024  # 2 MB card.json / decoded JSON limit
MAX_PNG_TEXT_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB max text/iTXt chunk payload after decompression
MAX_IMAGE_PIXELS = 25_000_000  # 25M pixels anti-decompression-bomb limit
MAX_CHARX_FILES = 200
MAX_CHARX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB streamed uncompressed limit
MAX_AVATAR_BYTES = 20 * 1024 * 1024
MAX_LOREBOOK_ENTRIES = 100
MAX_LOREBOOK_CONTENT_CHARS = 2000
MAX_LOREBOOK_KEYS_PER_ENTRY = 32
MAX_LOREBOOK_KEY_CHARS = 120
MAX_SYSTEM_PROMPT_CHARS = 32_000
_ZIP_READ_CHUNK = 64 * 1024

# Safe PNG rendering chunks kept before Pillow decode (all text/iCCP/ancillary metadata stripped)
_SAFE_PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"gAMA", b"cHRM", b"sRGB"})
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_VISUAL_DIRECTIVE_BLOCK = (
    "[VISUAL DIRECTIVE GRAMMAR]\n"
    "Begin every spoken reply with an inline emotion tag: "
    "<!--emotion:EMOTION,pose:default,camera:closeup-->\n"
    "Valid emotions: neutral, smile, happy, thinking, analytical, wink, puzzled, surprised, "
    "eyes_closed, serious, worried, sad, blushing, flustered, annoyed, stern, disdain."
)


class CharacterCardError(ValueError):
    """Raised when an imported Character Card is invalid or fails security validation."""


class CharacterCardTooLargeError(CharacterCardError):
    """Raised when an upload, JSON payload, or decompressed archive exceeds safety limits."""


def _clean_text(value: Any, max_chars: int = 8000) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
    return cleaned


def _slugify_persona_id(raw: str) -> str:
    norm = unicodedata.normalize("NFKD", raw or "")
    ascii_str = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", ascii_str)
    slug = re.sub(r"_+", "_", slug).strip("_-")
    if not slug:
        return "custom_persona"
    return slug[:48]


def _decode_base64_json(payload_bytes: bytes) -> Dict[str, Any]:
    if len(payload_bytes) > MAX_PNG_TEXT_CHUNK_BYTES:
        raise CharacterCardTooLargeError("Character card metadata chunk exceeds 4 MB safety limit.")
    compact = b"".join(payload_bytes.split())
    if not compact:
        raise CharacterCardError("Character card metadata chunk is empty.")
    rem = len(compact) % 4
    if rem:
        compact += b"=" * (4 - rem)
    try:
        decoded = base64.b64decode(compact, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise CharacterCardError(f"Invalid base64 in character card metadata: {exc}") from exc
    if len(decoded) > MAX_CARD_JSON_BYTES:
        raise CharacterCardTooLargeError("Decoded character card JSON exceeds 2 MB safety limit.")
    try:
        parsed = json.loads(decoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CharacterCardError(f"Invalid JSON in character card metadata: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CharacterCardError("Character card payload must be a JSON object.")
    return parsed


def _parse_itxt_chunk(chunk_data: bytes) -> Tuple[str, bytes]:
    nul1 = chunk_data.find(b"\x00")
    if nul1 <= 0 or nul1 + 3 > len(chunk_data):
        raise CharacterCardError("Malformed PNG iTXt chunk.")
    keyword = chunk_data[:nul1].decode("latin-1", errors="ignore").strip().lower()
    comp_flag = chunk_data[nul1 + 1]
    comp_method = chunk_data[nul1 + 2]
    rest = chunk_data[nul1 + 3 :]

    nul2 = rest.find(b"\x00")
    if nul2 < 0:
        raise CharacterCardError("Malformed PNG iTXt language tag.")
    rest = rest[nul2 + 1 :]
    nul3 = rest.find(b"\x00")
    if nul3 < 0:
        raise CharacterCardError("Malformed PNG iTXt translated keyword.")
    text_bytes = rest[nul3 + 1 :]

    if comp_flag == 0:
        if len(text_bytes) > MAX_PNG_TEXT_CHUNK_BYTES:
            raise CharacterCardTooLargeError("PNG iTXt chunk exceeds 4 MB safety limit.")
        return keyword, text_bytes
    if comp_flag == 1:
        if comp_method != 0:
            raise CharacterCardError("Unsupported PNG iTXt compression method.")
        decomp = zlib.decompressobj()
        try:
            out = decomp.decompress(text_bytes, MAX_PNG_TEXT_CHUNK_BYTES + 1)
            if len(out) > MAX_PNG_TEXT_CHUNK_BYTES or decomp.unconsumed_tail:
                raise CharacterCardTooLargeError("Compressed PNG iTXt chunk exceeds 4 MB safety limit.")
            tail = decomp.flush(MAX_PNG_TEXT_CHUNK_BYTES + 1 - len(out))
            out += tail
            if len(out) > MAX_PNG_TEXT_CHUNK_BYTES:
                raise CharacterCardTooLargeError("Compressed PNG iTXt chunk exceeds 4 MB safety limit.")
        except zlib.error as exc:
            raise CharacterCardError(f"Corrupted compressed PNG iTXt chunk: {exc}") from exc
        return keyword, out
    raise CharacterCardError("Invalid PNG iTXt compression flag.")


def _extract_png_chunks_and_strip(raw_bytes: bytes) -> Tuple[Dict[str, bytes], bytes]:
    """Validates PNG signature/chunks, extracts ccv3/chara tEXt/iTXt chunks, and strips metadata for Pillow."""
    if len(raw_bytes) < 24 or raw_bytes[:8] != PNG_SIGNATURE:
        raise CharacterCardError("Invalid PNG signature.")

    offset = 8
    total_len = len(raw_bytes)
    text_chunks: Dict[str, bytes] = {}
    safe_out = bytearray(PNG_SIGNATURE)
    seen_ihdr = False
    seen_iend = False

    while offset < total_len:
        if offset + 12 > total_len:
            raise CharacterCardError("Truncated PNG chunk header.")
        length = struct.unpack(">I", raw_bytes[offset : offset + 4])[0]
        chunk_type = raw_bytes[offset + 4 : offset + 8]
        data_start = offset + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > total_len:
            raise CharacterCardError("Truncated PNG chunk payload.")

        chunk_data = raw_bytes[data_start:data_end]
        if chunk_type == b"IHDR":
            if length != 13:
                raise CharacterCardError("Invalid PNG IHDR chunk.")
            w, h = struct.unpack(">II", chunk_data[:8])
            if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                raise CharacterCardError(f"PNG image exceeds {MAX_IMAGE_PIXELS} pixel safety limit.")
            seen_ihdr = True
        elif chunk_type == b"tEXt":
            nul = chunk_data.find(b"\x00")
            if nul > 0:
                kw = chunk_data[:nul].decode("latin-1", errors="ignore").strip().lower()
                if kw in ("ccv3", "chara"):
                    payload = chunk_data[nul + 1 :]
                    if len(payload) > MAX_PNG_TEXT_CHUNK_BYTES:
                        raise CharacterCardTooLargeError("PNG tEXt chunk exceeds 4 MB safety limit.")
                    text_chunks[kw] = payload
        elif chunk_type == b"iTXt":
            # Only inspect/decompress keywords we actually use so unrelated huge chunks cannot waste work
            nul = chunk_data.find(b"\x00")
            if nul > 0:
                kw = chunk_data[:nul].decode("latin-1", errors="ignore").strip().lower()
                if kw in ("ccv3", "chara"):
                    _, payload = _parse_itxt_chunk(chunk_data)
                    text_chunks[kw] = payload

        if chunk_type in _SAFE_PNG_CHUNKS:
            safe_out.extend(raw_bytes[offset:crc_end])

        offset = crc_end
        if chunk_type == b"IEND":
            seen_iend = True
            break

    if not seen_ihdr or not seen_iend:
        raise CharacterCardError("Incomplete PNG structure (missing IHDR or IEND).")

    return text_chunks, bytes(safe_out)


def _sanitize_image_to_png(
    img_bytes: bytes,
    allowed_formats: Sequence[str] = ("PNG", "JPEG", "WEBP"),
) -> bytes:
    """Decodes an untrusted image with strict pixel limits and re-encodes a clean PNG without ancillary chunks."""
    if not img_bytes:
        raise CharacterCardError("Empty image data.")
    if len(img_bytes) > MAX_AVATAR_BYTES:
        raise CharacterCardTooLargeError("Avatar image exceeds 20 MB safety limit.")

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            fmt = (im.format or "").upper()
            if fmt not in allowed_formats:
                raise CharacterCardError(f"Unsupported avatar image format: {fmt or 'unknown'}.")
            w, h = im.size
            if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                raise CharacterCardError(f"Image exceeds {MAX_IMAGE_PIXELS} pixel safety limit.")
            im.load()
            rgba = im.convert("RGBA")
            # Rebuild from raw pixel buffer so zero EXIF/tEXt/iTXt/zTXt metadata survives
            clean = Image.frombytes("RGBA", rgba.size, rgba.tobytes())
            out = io.BytesIO()
            clean.save(out, format="PNG", optimize=True)
            return out.getvalue()
    except Image.DecompressionBombError as exc:
        raise CharacterCardError(f"Image decompression bomb blocked: {exc}") from exc
    except CharacterCardError:
        raise
    except Exception as exc:
        raise CharacterCardError(f"Invalid or corrupted image: {exc}") from exc


def _validate_zip_member(info: zipfile.ZipInfo, virtual_root: Path) -> str:
    """Strictly validates a .charx ZIP entry against zip-slip, drive letters, backslashes, and symlinks."""
    raw_name = info.filename
    if not raw_name or "\x00" in raw_name:
        raise CharacterCardError("Unsafe empty or null-byte entry in .charx archive.")
    if "\\" in raw_name:
        raise CharacterCardError(f"Backslash path blocked in .charx archive: {raw_name}")
    if raw_name.startswith("/") or _DRIVE_LETTER_RE.match(raw_name):
        raise CharacterCardError(f"Absolute or drive-prefixed path blocked in .charx archive: {raw_name}")

    # Check Unix file type bits for symlinks or special devices (FIFO, char/block, socket)
    unix_mode = (info.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(unix_mode):
        raise CharacterCardError(f"Symlink entry blocked in .charx archive: {raw_name}")
    if unix_mode != 0 and unix_mode not in (stat.S_IFREG, stat.S_IFDIR):
        raise CharacterCardError(f"Special file entry blocked in .charx archive: {raw_name}")

    parts = [p for p in raw_name.split("/") if p != ""]
    if any(p in ("..", ".") for p in parts):
        raise CharacterCardError(f"Path traversal blocked in .charx archive (zip-slip): {raw_name}")

    normalized = "/".join(parts)
    if normalized:
        candidate = (virtual_root / normalized).resolve()
        if not candidate.is_relative_to(virtual_root):
            raise CharacterCardError(f"Unsafe zip entry blocked (zip-slip): {raw_name}")
    return normalized


def _resolve_charx_avatar_member(card_dict: Dict[str, Any], member_map: Dict[str, zipfile.ZipInfo]) -> Optional[str]:
    """Resolves the primary icon/main avatar entry inside a .charx archive without network/SSRF."""
    data = card_dict.get("data") if isinstance(card_dict.get("data"), dict) else card_dict
    assets = data.get("assets") if isinstance(data, dict) else None
    candidates: List[str] = []

    if isinstance(assets, list):
        # Priority 1: icon named "main"; Priority 2: any icon asset
        ordered_assets = sorted(
            (a for a in assets if isinstance(a, dict) and str(a.get("type") or "").lower() == "icon"),
            key=lambda a: 0 if str(a.get("name") or "").lower() == "main" else 1,
        )
        for asset in ordered_assets:
            uri = str(asset.get("uri") or "").strip()
            for prefix in ("embeded://", "embedded://"):
                if uri.lower().startswith(prefix):
                    rel = uri[len(prefix) :].lstrip("/")
                    if rel:
                        candidates.append(rel)
                    break

    # Fallback common CCv3 .charx icon paths
    for ext in ("png", "webp", "jpg", "jpeg"):
        candidates.append(f"assets/icon/images/main.{ext}")
        candidates.append(f"assets/icon/image/main.{ext}")

    for cand in candidates:
        if cand in member_map:
            return cand

    # Last fallback: first image file under assets/icon/
    for norm_name in sorted(member_map.keys()):
        low = norm_name.lower()
        if low.startswith("assets/icon/") and PurePosixPath(low).suffix in (".png", ".webp", ".jpg", ".jpeg"):
            return norm_name
    return None


def _stream_zip_entry(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    running_total: int,
    max_entry_bytes: Optional[int],
    retain: bool,
) -> Tuple[int, Optional[bytes]]:
    buf = bytearray() if retain else None
    entry_read = 0
    with zf.open(info, "r") as src:
        while True:
            chunk = src.read(_ZIP_READ_CHUNK)
            if not chunk:
                break
            n = len(chunk)
            running_total += n
            entry_read += n
            if running_total > MAX_CHARX_UNCOMPRESSED_BYTES:
                raise CharacterCardTooLargeError("Uncompressed .charx archive exceeds 50 MB safety limit.")
            if max_entry_bytes is not None and entry_read > max_entry_bytes:
                raise CharacterCardTooLargeError(f".charx entry '{info.filename}' exceeds safety size limit.")
            if buf is not None:
                buf.extend(chunk)
    return running_total, (bytes(buf) if buf is not None else None)


def parse_png_character_card(raw_bytes: bytes) -> Tuple[Dict[str, Any], bytes]:
    """Parses a V2/V3 Character Card PNG (ccv3 > chara) and returns (card_json, clean_avatar_png)."""
    if len(raw_bytes) > MAX_CARD_UPLOAD_BYTES:
        raise CharacterCardTooLargeError("Upload exceeds 25 MB safety limit.")
    chunks, stripped_png = _extract_png_chunks_and_strip(raw_bytes)
    payload_bytes = chunks.get("ccv3") or chunks.get("chara")
    if payload_bytes is None:
        raise CharacterCardError("PNG does not contain a Character Card ('ccv3' or 'chara') chunk.")
    card_json = _decode_base64_json(payload_bytes)
    clean_avatar = _sanitize_image_to_png(stripped_png, allowed_formats=("PNG",))
    return card_json, clean_avatar


def parse_charx_character_card(raw_bytes: bytes) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Parses a CCv3 .charx ZIP archive with anti zip-slip, symlink, and streaming zip-bomb guards."""
    if len(raw_bytes) > MAX_CARD_UPLOAD_BYTES:
        raise CharacterCardTooLargeError("Upload exceeds 25 MB safety limit.")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile as exc:
        raise CharacterCardError("File is not a valid .charx (ZIP) archive.") from exc

    virtual_root = Path("/_amadeus_charx_sandbox").resolve()
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_CHARX_FILES:
            raise CharacterCardTooLargeError(f".charx archive exceeds {MAX_CHARX_FILES} files safety limit.")

        declared_total = sum(max(0, i.file_size) for i in infos if not i.is_dir())
        if declared_total > MAX_CHARX_UNCOMPRESSED_BYTES:
            raise CharacterCardTooLargeError("Uncompressed .charx archive exceeds 50 MB safety limit.")

        member_map: Dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            norm = _validate_zip_member(info, virtual_root)
            if not info.is_dir() and norm:
                member_map[norm] = info

        card_info = member_map.get("card.json")
        if card_info is None:
            raise CharacterCardError(".charx archive is missing root 'card.json'.")

        total_read, card_raw = _stream_zip_entry(
            zf,
            card_info,
            running_total=0,
            max_entry_bytes=MAX_CARD_JSON_BYTES,
            retain=True,
        )
        try:
            card_json = json.loads((card_raw or b"").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CharacterCardError(f"Invalid JSON in .charx card.json: {exc}") from exc
        if not isinstance(card_json, dict):
            raise CharacterCardError(".charx card.json must be a JSON object.")

        avatar_member = _resolve_charx_avatar_member(card_json, member_map)
        avatar_raw: Optional[bytes] = None

        # Stream-verify all remaining entries against forged-header zip-bombs; retain ONLY the avatar
        for norm_name, info in member_map.items():
            if norm_name == "card.json":
                continue
            is_avatar = norm_name == avatar_member
            total_read, data_bytes = _stream_zip_entry(
                zf,
                info,
                running_total=total_read,
                max_entry_bytes=(MAX_AVATAR_BYTES if is_avatar else None),
                retain=is_avatar,
            )
            if is_avatar:
                avatar_raw = data_bytes

    clean_avatar: Optional[bytes] = None
    if avatar_raw:
        # Strip PNG text chunks before Pillow if avatar is PNG
        if avatar_raw[:8] == PNG_SIGNATURE:
            _, avatar_raw = _extract_png_chunks_and_strip(avatar_raw)
        clean_avatar = _sanitize_image_to_png(avatar_raw, allowed_formats=("PNG", "JPEG", "WEBP"))

    return card_json, clean_avatar


def _map_character_book_to_lorebook(raw_book: Any) -> List[Dict[str, Any]]:
    """Maps CCv2/CCv3 character_book entries into OpenAmadeus lorebook with strict anti-ReDoS escaping."""
    if not isinstance(raw_book, dict):
        return []
    raw_entries = raw_book.get("entries")
    if isinstance(raw_entries, dict):
        iterable = list(raw_entries.values())
    elif isinstance(raw_entries, list):
        iterable = raw_entries
    else:
        return []

    lorebook: List[Dict[str, Any]] = []
    for entry in iterable:
        if len(lorebook) >= MAX_LOREBOOK_ENTRIES:
            break
        if not isinstance(entry, dict):
            continue
        if entry.get("enabled") is False:
            continue

        content = _clean_text(entry.get("content"), MAX_LOREBOOK_CONTENT_CHARS)
        if not content:
            continue

        raw_keys = entry.get("keys")
        if isinstance(raw_keys, str):
            raw_keys = [k.strip() for k in raw_keys.split(",")]
        if not isinstance(raw_keys, list):
            continue

        safe_keys: List[str] = []
        seen = set()
        for k in raw_keys:
            if not isinstance(k, str):
                continue
            cleaned_k = _clean_text(k, MAX_LOREBOOK_KEY_CHARS)
            if not cleaned_k:
                continue
            low = cleaned_k.lower()
            if low in seen:
                continue
            seen.add(low)
            safe_keys.append(cleaned_k)
            if len(safe_keys) >= MAX_LOREBOOK_KEYS_PER_ENTRY:
                break

        if not safe_keys:
            continue

        # Anti-ReDoS: NEVER compile arbitrary untrusted regexes (even when use_regex=True).
        # Escape every trigger key literally so matching runs in predictable linear time.
        safe_pattern = "|".join(re.escape(k) for k in safe_keys)
        title = _clean_text(entry.get("name") or entry.get("comment") or safe_keys[0], 120)
        entry_ext = entry.get("extensions") if isinstance(entry.get("extensions"), dict) else {}
        oa_entry_ext = entry_ext.get("openamadeus") if isinstance(entry_ext.get("openamadeus"), dict) else {}
        try:
            cooldown_turns = max(0, min(200, int(oa_entry_ext.get("cooldownTurns") or 0)))
        except (TypeError, ValueError):
            cooldown_turns = 0
        try:
            min_rapport_tier = max(1, min(3, int(oa_entry_ext.get("minRapportTier") or 1)))
        except (TypeError, ValueError):
            min_rapport_tier = 1
        idx = len(lorebook) + 1
        lore_item: Dict[str, Any] = {
            "id": f"lore_{idx:03d}",
            "title": title,
            "pattern": safe_pattern,
            "keys": safe_keys,
            "content": content,
            "emotionalWeight": "Lorebook",
        }
        if cooldown_turns > 0:
            lore_item["cooldownTurns"] = cooldown_turns
        if min_rapport_tier > 1:
            lore_item["minRapportTier"] = min_rapport_tier
        lorebook.append(lore_item)

    return lorebook


def _extract_card_data(card_json: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    spec = str(card_json.get("spec") or "").strip()
    spec_version = str(card_json.get("spec_version") or "").strip()
    if isinstance(card_json.get("data"), dict):
        data = card_json["data"]
        if not spec:
            spec = "chara_card_v3" if spec_version.startswith("3") else "chara_card_v2"
        if not spec_version:
            spec_version = "3.0" if spec == "chara_card_v3" else "2.0"
        return spec, spec_version, data
    if isinstance(card_json.get("name"), str) and card_json.get("name").strip():
        return "chara_card_v1", "1.0", card_json
    raise CharacterCardError("Character card JSON is missing required 'data' object or 'name' field.")


def _build_system_prompt_from_card(data: Dict[str, Any], name: str) -> str:
    sys_prompt = _clean_text(data.get("system_prompt"), 16_000)
    description = _clean_text(data.get("description"), 8000)
    personality = _clean_text(data.get("personality"), 4000)
    scenario = _clean_text(data.get("scenario"), 4000)
    first_mes = _clean_text(data.get("first_mes"), 2000)
    mes_example = _clean_text(data.get("mes_example"), 4000)
    post_hist = _clean_text(data.get("post_history_instructions"), 4000)
    nickname = _clean_text(data.get("nickname"), 100)

    blocks: List[str] = []
    if sys_prompt:
        blocks.append(sys_prompt)
    else:
        nick_note = f" (also known as {nickname})" if nickname and nickname != name else ""
        blocks.append(f"You are {name}{nick_note}. Stay in character consistently and naturally.")

    if description:
        blocks.append(f"[CHARACTER DESCRIPTION]\n{description}")
    if personality:
        blocks.append(f"[PERSONALITY]\n{personality}")
    if scenario:
        blocks.append(f"[SCENARIO]\n{scenario}")
    if first_mes:
        blocks.append(f"[GREETING VOICE SAMPLE]\n{first_mes}")
    if mes_example:
        blocks.append(f"[EXAMPLE DIALOGUE]\n{mes_example}")
    if post_hist:
        blocks.append(f"[POST-HISTORY INSTRUCTIONS]\n{post_hist}")

    combined = "\n\n".join(blocks)
    if "<!--emotion:" not in combined:
        combined = f"{combined}\n\n{_VISUAL_DIRECTIVE_BLOCK}"
    return combined[:MAX_SYSTEM_PROMPT_CHARS]


def _resolve_import_persona_id(
    card_data: Dict[str, Any],
    *,
    filename: Optional[str] = None,
    persona_id_override: Optional[str] = None,
) -> str:
    ext = card_data.get("extensions") if isinstance(card_data.get("extensions"), dict) else {}
    oa_ext = ext.get("openamadeus") if isinstance(ext.get("openamadeus"), dict) else {}

    if persona_id_override and persona_id_override.strip():
        candidate = persona_id_override.strip()
        if not _SAFE_PERSONA_ID.fullmatch(candidate):
            raise CharacterCardError("Invalid persona_id override.")
        if is_canonical_persona(candidate):
            raise HTTPException(status_code=403, detail=f"Canonical persona '{candidate}' cannot be overwritten.")
        return candidate

    ext_id = str(oa_ext.get("id") or "").strip()
    if ext_id and is_canonical_persona(ext_id):
        raise HTTPException(status_code=403, detail=f"Canonical persona '{ext_id}' cannot be overwritten.")

    name_slug = _slugify_persona_id(str(card_data.get("name") or Path(filename or "").stem))
    if is_canonical_persona(name_slug):
        raise HTTPException(status_code=403, detail=f"Canonical persona '{name_slug}' cannot be overwritten.")

    base_id = ext_id if (ext_id and _SAFE_PERSONA_ID.fullmatch(ext_id)) else name_slug
    if is_canonical_persona(base_id):
        raise HTTPException(status_code=403, detail=f"Canonical persona '{base_id}' cannot be overwritten.")

    # Deduplicate custom-on-custom collisions to prevent silent data loss
    custom_dir = get_custom_personas_dir()
    candidate = base_id
    counter = 2
    while (custom_dir / f"{candidate}.json").exists():
        suffix = f"_{counter}"
        candidate = f"{base_id[: 48 - len(suffix)]}{suffix}"
        counter += 1
        if counter > 999:
            raise CharacterCardError("Too many personas with the same base name.")
    return candidate


def card_json_to_persona(
    card_json: Dict[str, Any],
    *,
    filename: Optional[str] = None,
    persona_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Converts a parsed CCv2/CCv3 JSON object into a sanitized OpenAmadeus persona document."""
    spec, spec_version, data = _extract_card_data(card_json)
    name = _clean_text(data.get("name"), 100)
    if not name:
        raise CharacterCardError("Character card is missing a non-empty 'name'.")

    persona_id = _resolve_import_persona_id(
        data,
        filename=filename,
        persona_id_override=persona_id_override,
    )

    ext = data.get("extensions") if isinstance(data.get("extensions"), dict) else {}
    oa_ext = ext.get("openamadeus") if isinstance(ext.get("openamadeus"), dict) else {}

    nickname = _clean_text(data.get("nickname"), 100)
    creator = _clean_text(data.get("creator"), 120)
    creator_notes = _clean_text(data.get("creator_notes"), 2000)
    description_full = _clean_text(data.get("description"), 8000)
    personality = _clean_text(data.get("personality"), 4000)

    short_desc = _clean_text(
        oa_ext.get("description") or description_full or personality or creator_notes or f"Imported character card ({name}).",
        280,
    )
    first_note_line = creator_notes.splitlines()[0].strip() if creator_notes else ""
    title = _clean_text(oa_ext.get("title") or first_note_line or f"Character Card ({spec_version})", 120)
    affiliation = _clean_text(oa_ext.get("affiliation") or creator or "Character Card", 120)
    code_name = _clean_text(oa_ext.get("codeName") or nickname or name, 120)

    descriptions_map: Dict[str, str] = {}
    if isinstance(oa_ext.get("descriptions"), dict):
        for k, v in oa_ext["descriptions"].items():
            if k in ("pt", "en", "ja", "zh") and isinstance(v, str) and v.strip():
                descriptions_map[k] = _clean_text(v, 300)

    system_prompts_map: Dict[str, str] = {}
    if isinstance(oa_ext.get("systemPrompts"), dict):
        for k, v in oa_ext["systemPrompts"].items():
            if k in ("pt", "en", "ja", "zh") and isinstance(v, str) and v.strip():
                cleaned_sp = _clean_text(v, MAX_SYSTEM_PROMPT_CHARS)
                if cleaned_sp:
                    if "<!--emotion:" not in cleaned_sp:
                        cleaned_sp = f"{cleaned_sp}\n\n{_VISUAL_DIRECTIVE_BLOCK}"[:MAX_SYSTEM_PROMPT_CHARS]
                    system_prompts_map[k] = cleaned_sp

    tags: List[str] = []
    if isinstance(data.get("tags"), list):
        tags = [_clean_text(t, 48) for t in data["tags"][:32] if isinstance(t, str) and t.strip()]

    alt_greetings: List[str] = []
    if isinstance(data.get("alternate_greetings"), list):
        alt_greetings = [_clean_text(g, 2000) for g in data["alternate_greetings"][:16] if isinstance(g, str) and g.strip()]

    lorebook = _map_character_book_to_lorebook(data.get("character_book"))
    system_prompt = _build_system_prompt_from_card(data, name)

    card_data_preserved = {
        "spec": spec,
        "spec_version": spec_version,
        "name": name,
        "nickname": nickname,
        "description": description_full,
        "personality": personality,
        "scenario": _clean_text(data.get("scenario"), 4000),
        "first_mes": _clean_text(data.get("first_mes"), 2000),
        "mes_example": _clean_text(data.get("mes_example"), 4000),
        "creator_notes": creator_notes,
        "system_prompt": _clean_text(data.get("system_prompt"), 16_000),
        "post_history_instructions": _clean_text(data.get("post_history_instructions"), 4000),
        "alternate_greetings": alt_greetings,
        "tags": tags,
        "creator": creator,
        "character_version": _clean_text(data.get("character_version"), 48),
    }

    return {
        "id": persona_id,
        "name": name,
        "codeName": code_name,
        "title": title,
        "affiliation": affiliation,
        "canonScope": "custom_card",
        "description": short_desc,
        "descriptions": descriptions_map,
        "avatarPrefix": "CRS_JLD_",
        "cardSpec": spec,
        "systemPrompt": system_prompt,
        **({"systemPrompts": system_prompts_map} if system_prompts_map else {}),
        "lorebook": lorebook,
        "memories": [],
        "cardData": card_data_preserved,
    }


def import_character_card_bytes(
    raw_bytes: bytes,
    *,
    filename: Optional[str] = None,
    persona_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Detects PNG or .charx format, validates security limits, saves to DATA_DIR/personas, and returns summary."""
    if not raw_bytes:
        raise CharacterCardError("Uploaded character card is empty.")
    if len(raw_bytes) > MAX_CARD_UPLOAD_BYTES:
        raise CharacterCardTooLargeError("Upload exceeds 25 MB safety limit.")

    suffix = Path(filename or "").suffix.lower()
    if raw_bytes[:8] == PNG_SIGNATURE:
        fmt = "png"
        card_json, avatar_png = parse_png_character_card(raw_bytes)
    elif raw_bytes[:4] in ZIP_SIGNATURE_PREFIXES or suffix == ".charx":
        fmt = "charx"
        card_json, avatar_png = parse_charx_character_card(raw_bytes)
    else:
        raise CharacterCardError("Unsupported file format. Upload a Character Card .png or .charx archive.")

    persona_doc = card_json_to_persona(
        card_json,
        filename=filename,
        persona_id_override=persona_id_override,
    )
    summary = save_custom_persona(persona_doc, avatar_png=avatar_png)
    return {
        "ok": True,
        "persona": summary,
        "lorebookEntries": len(persona_doc.get("lorebook") or []),
        "format": fmt,
    }


def _load_font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_institutional_card_png(persona: Dict[str, Any]) -> bytes:
    """Generates a clean institutional OpenAmadeus portrait card in Pillow (zero copyrighted Steins;Gate assets)."""
    w, h = 600, 900
    img = Image.new("RGBA", (w, h), (11, 12, 16, 255))
    draw = ImageDraw.Draw(img)

    # Subtle CRT engineering grid
    for x in range(0, w, 40):
        draw.line([(x, 0), (x, h)], fill=(38, 24, 14, 110), width=1)
    for y in range(0, h, 40):
        draw.line([(0, y), (w, y)], fill=(38, 24, 14, 110), width=1)

    # Copper-amber HUD frame
    draw.rectangle([(24, 24), (w - 24, h - 24)], outline=(217, 119, 6, 220), width=2)
    draw.rectangle([(34, 34), (w - 34, h - 34)], outline=(146, 64, 14, 160), width=1)

    # Top header bar
    draw.rectangle([(34, 34), (w - 34, 96)], fill=(28, 17, 10, 230))
    draw.line([(34, 96), (w - 34, 96)], fill=(245, 158, 11, 200), width=2)

    font_header = _load_font(18)
    font_title = _load_font(34)
    font_sub = _load_font(20)
    font_body = _load_font(16)
    font_small = _load_font(14)

    draw.text((54, 56), "OPENAMADEUS // CHARACTER CARD V3", fill=(251, 191, 36, 255), font=font_header)

    # Geometric hexagonal neural emblem (original vector-style Pillow art)
    cx, cy, r_outer = w // 2, 310, 125
    hex_outer = [
        (cx + r_outer * math.cos(math.radians(60 * i - 30)), cy + r_outer * math.sin(math.radians(60 * i - 30)))
        for i in range(6)
    ]
    hex_inner = [
        (cx + (r_outer - 28) * math.cos(math.radians(60 * i - 30)), cy + (r_outer - 28) * math.sin(math.radians(60 * i - 30)))
        for i in range(6)
    ]
    draw.polygon(hex_outer, fill=(24, 16, 12, 240), outline=(245, 158, 11, 230))
    draw.polygon(hex_inner, outline=(251, 146, 60, 180))
    draw.ellipse([(cx - 46, cy - 46), (cx + 46, cy + 46)], outline=(251, 191, 36, 210), width=2)
    draw.ellipse([(cx - 14, cy - 14), (cx + 14, cy + 14)], fill=(249, 115, 22, 230))
    for i in range(6):
        draw.line([(cx, cy), hex_inner[i]], fill=(180, 83, 9, 130), width=1)

    # Persona metadata panel
    name = _clean_text(persona.get("name") or persona.get("id") or "OpenAmadeus", 42)
    code_name = _clean_text(persona.get("codeName") or name, 54)
    title = _clean_text(persona.get("title") or "Cognitive AI Persona", 56)
    affiliation = _clean_text(persona.get("affiliation") or "OpenAmadeus Local Runtime", 56)
    scope = _clean_text(persona.get("canonScope") or "openamadeus", 24).upper()

    draw.rectangle([(52, 490), (w - 52, 770)], fill=(18, 14, 12, 235), outline=(180, 83, 9, 190), width=1)
    draw.text((74, 514), name, fill=(254, 243, 199, 255), font=font_title)
    draw.text((74, 566), code_name, fill=(251, 146, 60, 255), font=font_sub)
    draw.line([(74, 606), (w - 74, 606)], fill=(120, 53, 15, 180), width=1)
    draw.text((74, 626), f"ROLE: {title}", fill=(212, 212, 216, 255), font=font_body)
    draw.text((74, 662), f"ORIGIN: {affiliation}", fill=(161, 161, 170, 255), font=font_body)
    draw.text((74, 698), f"SCOPE: {scope}", fill=(251, 191, 36, 235), font=font_body)

    # Footer
    draw.line([(34, 822), (w - 34, 822)], fill=(146, 64, 14, 160), width=1)
    draw.text((54, 838), "OPENAMADEUS INSTITUTIONAL CARD  |  AGPL-3.0-OR-LATER", fill=(161, 161, 170, 220), font=font_small)

    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _extract_keys_from_lore_entry(entry: Dict[str, Any]) -> List[str]:
    stored_keys = entry.get("keys")
    if isinstance(stored_keys, list):
        clean = [str(k).strip() for k in stored_keys if isinstance(k, str) and k.strip()]
        if clean:
            return clean[:MAX_LOREBOOK_KEYS_PER_ENTRY]

    # Canonical personas store regex patterns; derive readable literal keys for portable CCv2/CCv3 export
    pat = str(entry.get("pattern") or "")
    derived: List[str] = []
    for part in pat.split("|"):
        cleaned = part.replace(r"\b", "").replace(r"\s+", " ").replace(r"\s*", " ")
        cleaned = re.sub(r"\\([()\[\].+*?^${}|\\-])", r"\1", cleaned)
        cleaned = re.sub(r"[\[\]()?+*^$]", "", cleaned).strip()
        if cleaned and cleaned not in derived:
            derived.append(cleaned[:MAX_LOREBOOK_KEY_CHARS])
        if len(derived) >= 12:
            break
    if not derived and entry.get("title"):
        derived.append(str(entry["title"])[:MAX_LOREBOOK_KEY_CHARS])
    return derived


def _build_character_book_for_export(persona: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw_lore = persona.get("lorebook")
    if not isinstance(raw_lore, list) or not raw_lore:
        return None

    entries: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_lore[:MAX_LOREBOOK_ENTRIES]):
        if not isinstance(item, dict):
            continue
        content = _clean_text(item.get("content"), MAX_LOREBOOK_CONTENT_CHARS)
        keys = _extract_keys_from_lore_entry(item)
        if not content or not keys:
            continue
        try:
            cooldown_turns = max(0, min(200, int(item.get("cooldownTurns") or 0)))
        except (TypeError, ValueError):
            cooldown_turns = 0
        try:
            min_rapport_tier = max(1, min(3, int(item.get("minRapportTier") or 1)))
        except (TypeError, ValueError):
            min_rapport_tier = 1
        oa_lore_ext: Dict[str, Any] = {}
        if cooldown_turns > 0:
            oa_lore_ext["cooldownTurns"] = cooldown_turns
        if min_rapport_tier > 1:
            oa_lore_ext["minRapportTier"] = min_rapport_tier
        entries.append({
            "id": idx,
            "keys": keys,
            "content": content,
            "extensions": {"openamadeus": oa_lore_ext} if oa_lore_ext else {},
            "enabled": True,
            "insertion_order": idx,
            "case_sensitive": False,
            "use_regex": False,
            "constant": False,
            "name": _clean_text(item.get("title") or keys[0], 120),
            "priority": 10,
            "comment": _clean_text(item.get("title") or "", 120),
            "secondary_keys": [],
        })

    if not entries:
        return None
    return {
        "name": f"{persona.get('name') or persona.get('id')} Lorebook",
        "entries": entries,
    }


def _build_export_payloads(persona: Dict[str, Any], *, include_charx_asset: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds portable CCv3 and CCv2 JSON payloads from an OpenAmadeus persona."""
    pid = str(persona.get("id") or "persona")
    card_data = persona.get("cardData") if isinstance(persona.get("cardData"), dict) else {}
    now_ts = int(time.time())

    name = str(card_data.get("name") or persona.get("name") or pid)
    description = str(card_data.get("description") or persona.get("description") or "")
    personality = str(card_data.get("personality") or persona.get("title") or "")
    scenario = str(card_data.get("scenario") or "")
    first_mes = str(card_data.get("first_mes") or "")
    mes_example = str(card_data.get("mes_example") or "")
    creator_notes = str(card_data.get("creator_notes") or persona.get("description") or "")
    system_prompt = str(card_data.get("system_prompt") or persona.get("systemPrompt") or "")
    post_hist = str(card_data.get("post_history_instructions") or "")
    alt_greetings = list(card_data.get("alternate_greetings") or [])
    tags = list(card_data.get("tags") or [])
    creator = str(card_data.get("creator") or persona.get("affiliation") or "OpenAmadeus")
    char_version = str(card_data.get("character_version") or "1.0")
    nickname = str(card_data.get("nickname") or persona.get("codeName") or name)

    char_book = _build_character_book_for_export(persona)
    raw_sys_prompts = persona.get("systemPrompts")
    exported_sys_prompts: Dict[str, str] = {}
    if isinstance(raw_sys_prompts, dict):
        for k, v in raw_sys_prompts.items():
            if k in ("pt", "en", "ja", "zh") and isinstance(v, str) and v.strip():
                exported_sys_prompts[k] = _clean_text(v, MAX_SYSTEM_PROMPT_CHARS)

    oa_ext = {
        "id": pid,
        "codeName": persona.get("codeName") or name,
        "title": persona.get("title") or "",
        "affiliation": persona.get("affiliation") or "",
        "canonScope": persona.get("canonScope") or "custom_card",
        "description": persona.get("description") or "",
        "descriptions": persona.get("descriptions") or {},
        **({"systemPrompts": exported_sys_prompts} if exported_sys_prompts else {}),
    }

    base_data: Dict[str, Any] = {
        "name": name,
        "description": description,
        "personality": personality,
        "scenario": scenario,
        "first_mes": first_mes,
        "mes_example": mes_example,
        "creator_notes": creator_notes,
        "system_prompt": system_prompt,
        "post_history_instructions": post_hist,
        "alternate_greetings": alt_greetings,
        "tags": tags,
        "creator": creator,
        "character_version": char_version,
        "extensions": {"openamadeus": oa_ext},
    }
    if char_book is not None:
        base_data["character_book"] = char_book

    v3_data = {
        **base_data,
        "nickname": nickname,
        "group_only_greetings": [],
        "creation_date": now_ts,
        "modification_date": now_ts,
        "assets": (
            [{"type": "icon", "uri": "embeded://assets/icon/images/main.png", "name": "main", "ext": "png"}]
            if include_charx_asset
            else [{"type": "icon", "uri": "ccdefault:", "name": "main", "ext": "png"}]
        ),
    }

    ccv3 = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": v3_data,
    }
    ccv2 = {
        "spec": "chara_card_v2",
        "spec_version": "2.0",
        "data": base_data,
    }
    return ccv3, ccv2


def _get_export_avatar_png(persona: Dict[str, Any]) -> bytes:
    pid = str(persona.get("id") or "")
    # Canonical personas ALWAYS export with the institutional OpenAmadeus Pillow card (never Steins;Gate assets)
    if not is_canonical_persona(pid):
        avatar_path = get_persona_avatar_path(pid)
        if avatar_path and avatar_path.is_file():
            return _sanitize_image_to_png(avatar_path.read_bytes(), allowed_formats=("PNG",))
    return render_institutional_card_png(persona)


def export_character_card(persona: Dict[str, Any], fmt: str = "png") -> Tuple[bytes, str, str]:
    """Exports a persona as a Character Card (.png with ccv3 + chara chunks, or .charx CCv3 ZIP)."""
    clean_fmt = (fmt or "png").strip().lower()
    if clean_fmt not in ("png", "charx"):
        raise CharacterCardError("Export format must be 'png' or 'charx'.")

    pid = str(persona.get("id") or "persona")
    avatar_png = _get_export_avatar_png(persona)

    if clean_fmt == "png":
        ccv3, ccv2 = _build_export_payloads(persona, include_charx_asset=False)
        b64_v3 = base64.b64encode(json.dumps(ccv3, ensure_ascii=False).encode("utf-8")).decode("ascii")
        b64_v2 = base64.b64encode(json.dumps(ccv2, ensure_ascii=False).encode("utf-8")).decode("ascii")

        png_info = PngImagePlugin.PngInfo()
        png_info.add_text("ccv3", b64_v3)
        png_info.add_text("chara", b64_v2)

        with Image.open(io.BytesIO(avatar_png)) as im:
            out = io.BytesIO()
            im.save(out, format="PNG", pnginfo=png_info, optimize=True)
            return out.getvalue(), "image/png", f"{pid}.png"

    ccv3, _ = _build_export_payloads(persona, include_charx_asset=True)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("card.json", json.dumps(ccv3, indent=2, ensure_ascii=False).encode("utf-8"))
        zf.writestr("assets/icon/images/main.png", avatar_png)
    return zip_buf.getvalue(), "application/zip", f"{pid}.charx"
