"""Streaming MAGES. MPK v2 reader for selective Steins;Gate 0 Kurisu sprite extraction.

Reads only the MPK entry table and seeks directly to the 9 canonical Kurisu pairs
(CRS_J{L,M,S}{D,E,F} .lay + texture), avoiding loading ~1.5 GB of chara.mpk into RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Callable, Dict, Iterable, List, Optional, Set
import zlib

MPK_MAGIC = b"MPK\x00"
MPK_HEADER_SIZE = 64
MPK_ENTRY_SIZE = 256
MAX_MPK_FILE_COUNT = 100_000
MAX_ENTRY_DECOMPRESSED_BYTES = 128 * 1024 * 1024  # 128 MB cap per texture/layout

KURISU_CANONICAL_STEMS: Set[str] = {
    "CRS_JLD", "CRS_JLE", "CRS_JLF",
    "CRS_JMD", "CRS_JME", "CRS_JMF",
    "CRS_JSD", "CRS_JSE", "CRS_JSF",
}

TEXTURE_EXTENSIONS: Set[str] = {".png", ".dds", ".tga", ".bmp", ".webp"}


@dataclass(frozen=True)
class MpkEntry:
    index: int
    name: str
    compression: int
    data_offset: int
    comp_size: int
    uncomp_size: int


def _safe_decompress(blob: bytes) -> bytes:
    """Decompresses a zlib entry with a hard output cap to prevent decompression bombs."""
    decomp = zlib.decompressobj()
    out = decomp.decompress(blob, MAX_ENTRY_DECOMPRESSED_BYTES + 1)
    if len(out) > MAX_ENTRY_DECOMPRESSED_BYTES:
        raise ValueError("MPK entry exceeds 128 MB decompression safety limit.")
    tail = decomp.flush(MAX_ENTRY_DECOMPRESSED_BYTES - len(out) + 1)
    if len(out) + len(tail) > MAX_ENTRY_DECOMPRESSED_BYTES:
        raise ValueError("MPK entry exceeds 128 MB decompression safety limit.")
    return out + tail


def list_mpk_entries(mpk_path: Path) -> List[MpkEntry]:
    """Reads the MPK v2 header and entry table via streaming I/O."""
    if not mpk_path.is_file():
        raise FileNotFoundError(f"MPK file not found: {mpk_path}")

    file_size = mpk_path.stat().st_size
    if file_size < MPK_HEADER_SIZE:
        raise ValueError(f"Invalid or truncated MPK file: {mpk_path}")

    entries: List[MpkEntry] = []
    with open(mpk_path, "rb") as f:
        header = f.read(MPK_HEADER_SIZE)
        if header[:4] != MPK_MAGIC:
            raise ValueError(f"Invalid MPK header (expected MPK\\0): {mpk_path.name}")

        version_minor, version_major, file_count = struct.unpack_from("<HHQ", header, 4)
        if version_major < 2:
            raise ValueError(f"Unsupported MPK version ({version_major}.{version_minor}); expected v2+.")
        if file_count > MAX_MPK_FILE_COUNT:
            raise ValueError(f"MPK entry count exceeds safety limit ({file_count}).")

        table_bytes = file_count * MPK_ENTRY_SIZE
        if MPK_HEADER_SIZE + table_bytes > file_size:
            raise ValueError("MPK entry table exceeds file size.")

        table = f.read(table_bytes)
        for i in range(file_count):
            off = i * MPK_ENTRY_SIZE
            compression, _file_id, data_off, comp_size, uncomp_size = struct.unpack_from("<IIQQQ", table, off)
            raw_name = table[off + 32 : off + MPK_ENTRY_SIZE].split(b"\x00", 1)[0]
            rel_name = raw_name.decode("utf-8", errors="replace").replace("\\", "/").lstrip("/")
            if not rel_name or comp_size == 0:
                continue
            if data_off + comp_size > file_size:
                continue
            entries.append(
                MpkEntry(
                    index=i,
                    name=rel_name,
                    compression=compression,
                    data_offset=data_off,
                    comp_size=comp_size,
                    uncomp_size=uncomp_size,
                )
            )
    return entries


def read_mpk_entry_bytes(mpk_path: Path, entry: MpkEntry) -> bytes:
    """Seeks directly to a single MPK entry and decompresses it if needed."""
    if entry.comp_size > MAX_ENTRY_DECOMPRESSED_BYTES:
        raise ValueError(f"MPK entry '{entry.name}' exceeds size limit.")
    with open(mpk_path, "rb") as f:
        f.seek(entry.data_offset)
        blob = f.read(entry.comp_size)
    if entry.compression == 1 or (entry.comp_size != entry.uncomp_size and entry.uncomp_size > 0):
        try:
            blob = _safe_decompress(blob)
        except zlib.error:
            pass
    return blob


def extract_kurisu_assets(
    mpk_path: Path,
    out_dir: Path,
    stems: Optional[Iterable[str]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Dict[str, Path]]:
    """
    Selectively extracts only the canonical Kurisu .lay + texture pairs from chara.mpk.
    Returns mapping: { "CRS_JLD": {"lay": Path(...), "texture": Path(...)}, ... }.
    """
    target_stems = {s.upper() for s in (stems or KURISU_CANONICAL_STEMS)}
    entries = list_mpk_entries(mpk_path)

    selected: List[tuple[MpkEntry, str, str]] = []
    for entry in entries:
        parts = Path(entry.name).parts
        if ".." in parts:
            raise ValueError(f"Unsafe MPK entry blocked (path traversal): {entry.name}")
        leaf = Path(entry.name).name
        # MAGES. chara.mpk names layout files with a trailing underscore (e.g. CRS_JLD_.lay)
        stem_upper = Path(leaf).stem.upper().rstrip("_")
        ext_lower = Path(leaf).suffix.lower()
        if stem_upper in target_stems and (ext_lower == ".lay" or ext_lower in TEXTURE_EXTENSIONS):
            selected.append((entry, stem_upper, ext_lower))

    if not selected:
        raise ValueError(
            "No Kurisu assets (CRS_JL/JM/JS D/E/F) found in this chara.mpk. "
            "Verify that the file belongs to STEINS;GATE 0 (Steam/GOG)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_resolved = out_dir.resolve()
    pairs: Dict[str, Dict[str, Path]] = {}

    total = len(selected)
    with open(mpk_path, "rb") as f:
        for idx, (entry, stem_upper, ext_lower) in enumerate(selected, 1):
            safe_filename = f"{stem_upper}{ext_lower}"
            target = (out_dir / safe_filename).resolve()
            if not target.is_relative_to(out_resolved):
                raise ValueError(f"Output path outside target directory: {safe_filename}")
            if entry.comp_size > MAX_ENTRY_DECOMPRESSED_BYTES:
                raise ValueError(f"MPK entry '{entry.name}' exceeds size limit.")

            f.seek(entry.data_offset)
            blob = f.read(entry.comp_size)
            if entry.compression == 1 or (entry.comp_size != entry.uncomp_size and entry.uncomp_size > 0):
                try:
                    blob = _safe_decompress(blob)
                except zlib.error:
                    pass
            target.write_bytes(blob)

            slot = pairs.setdefault(stem_upper, {})
            if ext_lower == ".lay":
                slot["lay"] = target
            else:
                slot["texture"] = target

            if progress_cb:
                progress_cb(idx, total, safe_filename)

    return pairs
