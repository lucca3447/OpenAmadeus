import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

from PIL import Image

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.sprites.lay_compositor import (
    CANONICAL_FILENAMES,
    CANONICAL_STATE_MAP,
    compose_lay_sprites,
    parse_lay_bytes,
)
from app.services.sprites.mpk_reader import extract_kurisu_assets, list_mpk_entries


def _build_synthetic_mpk(path: Path, files: list[tuple[str, bytes, bool]]) -> None:
    """Builds a minimal valid MAGES. MPK v2 archive."""
    count = len(files)
    header = bytearray(64)
    header[0:4] = b"MPK\x00"
    struct.pack_into("<HHQ", header, 4, 0, 2, count)

    table = bytearray(count * 256)
    payload = bytearray()
    data_base = 64 + count * 256

    for idx, (name, raw, compress) in enumerate(files):
        blob = zlib.compress(raw) if compress else raw
        comp_flag = 1 if compress else 0
        off = data_base + len(payload)
        struct.pack_into("<IIQQQ", table, idx * 256, comp_flag, idx, off, len(blob), len(raw))
        name_bytes = name.encode("utf-8")[:223]
        table[idx * 256 + 32 : idx * 256 + 32 + len(name_bytes)] = name_bytes
        payload.extend(blob)

    path.write_bytes(bytes(header) + bytes(table) + bytes(payload))


def _build_synthetic_lay_float16(states: list[tuple[int, list[tuple[float, float, float, float]]]]) -> bytes:
    """Builds a S;G 0 PC-style .lay file (<II header, <III state entries, <ffff tiles)."""
    all_tiles: list[tuple[float, float, float, float]] = []
    state_records: list[tuple[int, int, int]] = []
    for sid, tiles in states:
        start = len(all_tiles)
        all_tiles.extend(tiles)
        state_records.append((sid, start, len(tiles)))

    buf = bytearray(struct.pack("<II", len(state_records), len(all_tiles)))
    for sid, start, cnt in state_records:
        buf.extend(struct.pack("<III", sid, start, cnt))
    for dx, dy, sx, sy in all_tiles:
        buf.extend(struct.pack("<ffff", dx, dy, sx, sy))
    return bytes(buf)


class TestMpkAndLay(unittest.TestCase):
    def test_canonical_sprite_catalog_is_exactly_174(self):
        self.assertEqual(len(CANONICAL_STATE_MAP), 9)
        self.assertEqual(len(CANONICAL_FILENAMES), 174)
        self.assertIn("CRS_JLD_40000100.png", CANONICAL_FILENAMES)
        self.assertIn("CRS_JSE_40000702.png", CANONICAL_FILENAMES)
        self.assertIn("CRS_JLF_00000001.png", CANONICAL_FILENAMES)

    def test_mpk_streaming_selective_extraction_and_zlib(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mpk_file = tmp_path / "chara.mpk"
            _build_synthetic_mpk(
                mpk_file,
                [
                    ("OKR_JLD.lay", b"ignore-okabe", False),
                    ("CRS_JLD.lay", b"LAYDATA1234", True),
                    ("CRS_JLD.png", b"\x89PNG\r\n\x1a\nMOCK", False),
                ],
            )
            entries = list_mpk_entries(mpk_file)
            self.assertEqual(len(entries), 3)

            out_dir = tmp_path / "extracted"
            pairs = extract_kurisu_assets(mpk_file, out_dir)
            self.assertIn("CRS_JLD", pairs)
            self.assertNotIn("OKR_JLD", pairs)
            self.assertEqual(pairs["CRS_JLD"]["lay"].read_bytes(), b"LAYDATA1234")
            self.assertEqual(pairs["CRS_JLD"]["texture"].read_bytes(), b"\x89PNG\r\n\x1a\nMOCK")

    def test_mpk_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mpk_file = tmp_path / "evil.mpk"
            _build_synthetic_mpk(mpk_file, [("../CRS_JLD.lay", b"pwn", False)])
            with self.assertRaises(ValueError):
                extract_kurisu_assets(mpk_file, tmp_path / "out")

    def test_lay_compositor_30x30_shared_canvas_and_alpha_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 64x64 RGBA atlas with two 32x32 cells containing distinct colors inside 1px border
            atlas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            for y in range(1, 31):
                for x in range(1, 31):
                    atlas.putpixel((x, y), (220, 40, 40, 255))       # cell (0,0) = red
                    atlas.putpixel((x + 32, y), (40, 200, 80, 255))  # cell (32,0) = green
            tex_path = tmp_path / "CRS_JLD.png"
            atlas.save(tex_path, format="PNG")

            # Two states: 0x40000100 (left tile only) and 0x40000101 (left + right tile)
            lay_bytes = _build_synthetic_lay_float16([
                (0x40000100, [(0.0, 0.0, 1.0, 1.0)]),
                (0x40000101, [(0.0, 0.0, 1.0, 1.0), (30.0, 0.0, 33.0, 1.0)]),
            ])
            lay_path = tmp_path / "CRS_JLD.lay"
            lay_path.write_bytes(lay_bytes)

            parsed = parse_lay_bytes(lay_bytes)
            self.assertEqual(parsed.tile_w, 30)
            self.assertEqual(len(parsed.states), 2)

            out_dir = tmp_path / "sprites"
            written = compose_lay_sprites(
                stem="CRS_JLD",
                lay_path=lay_path,
                texture_path=tex_path,
                out_dir=out_dir,
                allowed_state_ids={0x40000100, 0x40000101},
                optimize=True,
            )
            self.assertEqual(len(written), 2)

            with Image.open(out_dir / "CRS_JLD_40000100.png") as im0, \
                 Image.open(out_dir / "CRS_JLD_40000101.png") as im1:
                # Shared canvas guarantees zero lip-sync jitter
                self.assertEqual(im0.size, (60, 30))
                self.assertEqual(im1.size, (60, 30))
                rgba0 = im0.convert("RGBA")
                rgba1 = im1.convert("RGBA")
                # Left tile is opaque red in both
                self.assertGreater(rgba0.getpixel((10, 10))[0], 180)
                self.assertEqual(rgba0.getpixel((10, 10))[3], 255)
                # Right half is transparent in state 0, opaque green in state 1
                self.assertEqual(rgba0.getpixel((45, 10))[3], 0)
                self.assertGreater(rgba1.getpixel((45, 10))[1], 160)
                self.assertEqual(rgba1.getpixel((45, 10))[3], 255)

    def test_lay_layered_composition_and_17byte_mask_tail(self):
        """Covers real S;G 0 layered states (0x1 base + 0x20000001 face + 0x40000100 mouth) and trailing mask bytes."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            atlas = Image.new("RGBA", (96, 32), (0, 0, 0, 0))
            for y in range(1, 31):
                for x in range(1, 31):
                    atlas.putpixel((x, y), (30, 80, 200, 255))       # base body (blue)
                    atlas.putpixel((x + 32, y), (220, 180, 40, 255)) # face (gold)
                    atlas.putpixel((x + 64, y), (200, 40, 120, 255)) # mouth (pink)
            tex_path = tmp_path / "CRS_JLE.png"
            atlas.save(tex_path, format="PNG")

            raw_lay = _build_synthetic_lay_float16([
                (0x00000001, [(0.0, 0.0, 1.0, 1.0)]),
                (0x20000001, [(30.0, 0.0, 33.0, 1.0)]),
                (0x40000100, [(60.0, 0.0, 65.0, 1.0)]),
            ])
            # Append 3 trailing 1-byte mask flags (real CRS_JLE_.lay / CRS_JLF_.lay layout)
            lay_path = tmp_path / "CRS_JLE_.lay"
            lay_path.write_bytes(raw_lay + bytes([0, 1, 0]))

            out_dir = tmp_path / "out"
            written = compose_lay_sprites(
                stem="CRS_JLE",
                lay_path=lay_path,
                texture_path=tex_path,
                out_dir=out_dir,
                allowed_state_ids={0x40000100},
                optimize=True,
            )
            self.assertEqual(len(written), 1)
            with Image.open(written[0]) as im:
                self.assertEqual(im.size, (90, 30))
                rgba = im.convert("RGBA")
                self.assertGreater(rgba.getpixel((15, 15))[2], 160)  # base blue
                self.assertGreater(rgba.getpixel((45, 15))[0], 180)  # face gold
                self.assertGreater(rgba.getpixel((75, 15))[0], 160)  # mouth pink


if __name__ == "__main__":
    unittest.main()
