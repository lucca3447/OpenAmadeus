#!/usr/bin/env python3
"""Minimal zero-dependency MAGES. MPK v2 unpacker for Steam Steins;Gate & Steins;Gate 0 script.mpk.

Usage:
    python server/scripts/unpack_mpk.py "<path/to/script.mpk>" "server/training/vn_scripts/sg0_scx"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
import zlib


def unpack_mpk(mpk_path: Path, out_dir: Path) -> int:
    data = mpk_path.read_bytes()
    if len(data) < 64 or data[:4] != b"MPK\x00":
        raise ValueError(f"Not a valid MAGES. MPK archive (missing MPK\\0 magic): {mpk_path}")

    version_minor, version_major, file_count = struct.unpack_from("<HHQ", data, 4)
    if version_major < 2:
        raise ValueError(f"Unsupported MPK version {version_major}.{version_minor}; expected v2+.")

    out_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = out_dir.resolve()
    extracted = 0

    for i in range(file_count):
        entry_off = 64 + i * 256
        if entry_off + 256 > len(data):
            break
        compression, _file_id, data_off, comp_size, uncomp_size = struct.unpack_from("<IIQQQ", data, entry_off)
        raw_name = data[entry_off + 32 : entry_off + 256].split(b"\x00", 1)[0]
        rel_name = raw_name.decode("utf-8", errors="replace").replace("\\", "/").lstrip("/")
        if not rel_name or comp_size == 0:
            continue

        target = (out_dir / rel_name).resolve()
        if not target.is_relative_to(base_resolved):
            raise ValueError(f"Refusing path traversal entry in MPK: {rel_name}")
        target.parent.mkdir(parents=True, exist_ok=True)

        blob = data[data_off : data_off + comp_size]
        if compression == 1 or (comp_size != uncomp_size and uncomp_size > 0):
            try:
                blob = zlib.decompress(blob)
            except zlib.error:
                pass
        target.write_bytes(blob)
        extracted += 1

    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Unpack MAGES. MPK v2 script archives into .scx files.")
    parser.add_argument("mpk", type=Path, help="Path to script.mpk (e.g. Steam USRDIR/script.mpk)")
    parser.add_argument("out_dir", type=Path, help="Output directory for extracted .scx files")
    args = parser.parse_args()

    if not args.mpk.is_file():
        print(f"Error: file not found: {args.mpk}", file=sys.stderr)
        return 1

    count = unpack_mpk(args.mpk, args.out_dir)
    print(f"Extracted {count} file(s) from {args.mpk.name} -> {args.out_dir}")
    print("Next step: run Committee of Zero's sc3tools extract-text on the extracted .scx files:")
    print(f"  sc3tools.exe extract-text \"{args.out_dir}\\*.scx\" sg0   # or 'sg' for Steins;Gate 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
