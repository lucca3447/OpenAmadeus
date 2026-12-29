import base64
import io
import json
import stat
import struct
import sys
import tempfile
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import main as server_main
from app.core import config
from app.services import character_card, persona_service
from app.services.llm import prompts


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_chunk_before_iend(png_bytes: bytes, chunk_type: bytes, data: bytes) -> bytes:
    iend_marker = b"\x00\x00\x00\x00IEND"
    idx = png_bytes.rfind(iend_marker)
    assert idx > 0
    return png_bytes[:idx] + _make_png_chunk(chunk_type, data) + png_bytes[idx:]


def _make_base_png(width: int = 32, height: int = 32, color=(120, 40, 200, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_card_png(
    *,
    v2_card: dict | None = None,
    v3_card: dict | None = None,
    use_compressed_itxt_for_v3: bool = False,
    extra_text_chunk: tuple[str, str] | None = None,
    trailing_bytes: bytes = b"",
) -> bytes:
    png_info = PngImagePlugin.PngInfo()
    if v2_card is not None:
        b64_v2 = base64.b64encode(json.dumps(v2_card).encode("utf-8")).decode("ascii")
        png_info.add_text("chara", b64_v2)
    if v3_card is not None and not use_compressed_itxt_for_v3:
        b64_v3 = base64.b64encode(json.dumps(v3_card).encode("utf-8")).decode("ascii")
        png_info.add_text("ccv3", b64_v3)
    if extra_text_chunk is not None:
        png_info.add_text(extra_text_chunk[0], extra_text_chunk[1])

    buf = io.BytesIO()
    Image.new("RGBA", (48, 48), (30, 140, 210, 255)).save(buf, format="PNG", pnginfo=png_info)
    raw = buf.getvalue()

    if v3_card is not None and use_compressed_itxt_for_v3:
        b64_v3 = base64.b64encode(json.dumps(v3_card).encode("utf-8"))
        compressed = zlib.compress(b64_v3)
        itxt_data = b"ccv3\x00\x01\x00\x00\x00" + compressed
        raw = _inject_png_chunk_before_iend(raw, b"iTXt", itxt_data)

    return raw + trailing_bytes


def _make_charx(card_dict: dict, extra_files: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("card.json", json.dumps(card_dict).encode("utf-8"))
        for name, content in (extra_files or {}).items():
            zf.writestr(name, content)
    return buf.getvalue()


class TestCharacterCards(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.custom_dir = self.tmp_path / "personas"
        self._patch_custom = patch.object(persona_service, "CUSTOM_PERSONAS_DIR", self.custom_dir)
        self._patch_custom.start()
        prompts.invalidate_persona_lore_cache()
        self.client = TestClient(server_main.app)

    def tearDown(self):
        prompts.invalidate_persona_lore_cache()
        self._patch_custom.stop()
        self._tmp.cleanup()

    def test_png_v2_v3_priority_itxt_and_clean_reencode(self):
        v2 = {
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": {
                "name": "Old V2 Name",
                "description": "Legacy V2 description",
                "personality": "Calm",
            },
        }
        v3 = {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": "Aria V3",
                "description": "Modern V3 description via compressed iTXt",
                "personality": "Analytical and warm",
                "character_book": {
                    "entries": [
                        {"keys": ["chronos", "clocktower"], "content": "Ancient orbital observatory.", "enabled": True}
                    ]
                },
            },
        }
        png_bytes = _make_card_png(
            v2_card=v2,
            v3_card=v3,
            use_compressed_itxt_for_v3=True,
            extra_text_chunk=("evil_payload", "<script>alert(1)</script>"),
            trailing_bytes=b"TRAILING_POLYGLOT_PAYLOAD",
        )

        res = self.client.post(
            "/api/personas/import",
            content=png_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "aria.png"},
        )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["format"], "png")
        self.assertEqual(body["persona"]["id"], "aria_v3")
        self.assertEqual(body["persona"]["name"], "Aria V3")
        self.assertEqual(body["lorebookEntries"], 1)

        # Verify saved strictly under DATA_DIR/personas (never SERVER_DIR/personas)
        saved_json = self.custom_dir / "aria_v3.json"
        saved_png = self.custom_dir / "aria_v3.png"
        self.assertTrue(saved_json.is_file())
        self.assertTrue(saved_png.is_file())
        self.assertFalse((config.PERSONAS_DIR / "aria_v3.json").exists())

        # Verify clean Pillow re-encode stripped arbitrary tEXt/iTXt chunks and trailing payload
        saved_raw = saved_png.read_bytes()
        self.assertNotIn(b"evil_payload", saved_raw)
        self.assertNotIn(b"TRAILING_POLYGLOT_PAYLOAD", saved_raw)
        self.assertNotIn(b"ccv3", saved_raw)
        self.assertNotIn(b"chara", saved_raw)

        # V2-only PNG import still works cleanly
        v2_only = _make_card_png(v2_card={"spec": "chara_card_v2", "spec_version": "2.0", "data": {"name": "Nova V2", "description": "V2 card"}})
        res_v2 = self.client.post(
            "/api/personas/import",
            content=v2_only,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "nova.png"},
        )
        self.assertEqual(res_v2.status_code, 200, res_v2.text)
        self.assertEqual(res_v2.json()["persona"]["id"], "nova_v2")

    def test_roundtrip_charx_and_png_export(self):
        charx_card = {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": "Luna Astral",
                "description": "Deep-space radio astronomer.",
                "personality": "Dry humor and intense curiosity.",
                "scenario": "Late-night telemetry watch.",
                "assets": [
                    {"type": "icon", "uri": "embeded://assets/icon/images/main.png", "name": "main", "ext": "png"}
                ],
                "character_book": {
                    "entries": [
                        {"keys": ["pulsar", "vela"], "content": "Vela pulsar signal anomaly.", "enabled": True}
                    ]
                },
            },
        }
        charx_bytes = _make_charx(charx_card, {"assets/icon/images/main.png": _make_base_png(64, 64)})

        r_imp = self.client.post(
            "/api/personas/import",
            content=charx_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "luna.charx"},
        )
        self.assertEqual(r_imp.status_code, 200, r_imp.text)
        pid = r_imp.json()["persona"]["id"]
        self.assertEqual(pid, "luna_astral")

        # Canonical personas stay strictly at indices 0..2
        r_list = self.client.get("/api/personas")
        self.assertEqual(r_list.status_code, 200)
        ids = [p["id"] for p in r_list.json()["personas"]]
        self.assertEqual(ids[:3], ["amadeus_kurisu", "makise_kurisu", "amadeus_real"])
        self.assertIn("luna_astral", ids[3:])

        # Avatar endpoint serves clean PNG
        r_av = self.client.get(f"/api/personas/{pid}/avatar")
        self.assertEqual(r_av.status_code, 200)
        self.assertEqual(r_av.headers["content-type"], "image/png")
        self.assertTrue(r_av.content.startswith(character_card.PNG_SIGNATURE))

        # Round-trip export PNG (contains both ccv3 and chara) -> re-import under new ID
        r_exp_png = self.client.get(f"/api/personas/{pid}/export?format=png")
        self.assertEqual(r_exp_png.status_code, 200)
        self.assertEqual(r_exp_png.headers["content-type"], "image/png")
        chunks, _ = character_card._extract_png_chunks_and_strip(r_exp_png.content)
        self.assertIn("ccv3", chunks)
        self.assertIn("chara", chunks)

        r_rt_png = self.client.post(
            "/api/personas/import?persona_id=luna_rt_png",
            content=r_exp_png.content,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "luna.png"},
        )
        self.assertEqual(r_rt_png.status_code, 200, r_rt_png.text)
        self.assertEqual(r_rt_png.json()["persona"]["name"], "Luna Astral")
        self.assertEqual(r_rt_png.json()["lorebookEntries"], 1)

        # Round-trip export .charx -> re-import under new ID
        r_exp_charx = self.client.get(f"/api/personas/{pid}/export?format=charx")
        self.assertEqual(r_exp_charx.status_code, 200)
        self.assertEqual(r_exp_charx.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(r_exp_charx.content), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("card.json", names)
            self.assertIn("assets/icon/images/main.png", names)

        r_rt_charx = self.client.post(
            "/api/personas/import?persona_id=luna_rt_charx",
            content=r_exp_charx.content,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "luna.charx"},
        )
        self.assertEqual(r_rt_charx.status_code, 200, r_rt_charx.text)
        self.assertEqual(r_rt_charx.json()["persona"]["name"], "Luna Astral")
        self.assertEqual(r_rt_charx.json()["lorebookEntries"], 1)

    def test_canonical_export_uses_institutional_pillow_card(self):
        for fmt in ("png", "charx"):
            r = self.client.get(f"/api/personas/amadeus_kurisu/export?format={fmt}")
            self.assertEqual(r.status_code, 200, r.text)
            if fmt == "png":
                chunks, _ = character_card._extract_png_chunks_and_strip(r.content)
                self.assertIn("ccv3", chunks)
                self.assertIn("chara", chunks)
                with Image.open(io.BytesIO(r.content)) as im:
                    self.assertEqual(im.size, (600, 900))
            else:
                with zipfile.ZipFile(io.BytesIO(r.content), "r") as zf:
                    self.assertIn("card.json", zf.namelist())
                    self.assertIn("assets/icon/images/main.png", zf.namelist())

        r_av = self.client.get("/api/personas/amadeus_kurisu/avatar")
        self.assertEqual(r_av.status_code, 200)
        with Image.open(io.BytesIO(r_av.content)) as im:
            self.assertEqual(im.size, (600, 900))

    def test_charx_security_zip_slip_and_symlinks(self):
        base_card = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Safe"}}
        bad_paths = [
            "../../evil.txt",
            "/etc/passwd",
            "C:/Windows/win.ini",
            "assets\\..\\evil.png",
        ]
        for bad in bad_paths:
            payload = _make_charx(base_card, {bad: b"x"})
            r = self.client.post(
                "/api/personas/import",
                content=payload,
                headers={"Content-Type": "application/octet-stream", "X-Filename": "bad.charx"},
            )
            self.assertEqual(r.status_code, 400, f"Expected 400 for path {bad}, got {r.status_code}")

        # Symlink via external_attr
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("card.json", json.dumps(base_card).encode("utf-8"))
            zinfo = zipfile.ZipInfo("assets/icon/images/main.png")
            zinfo.create_system = 3  # Unix
            zinfo.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(zinfo, b"/etc/passwd")
        r_sym = self.client.post(
            "/api/personas/import",
            content=buf.getvalue(),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "symlink.charx"},
        )
        self.assertEqual(r_sym.status_code, 400)
        self.assertIn("Symlink", r_sym.json()["detail"])

    def test_security_zip_bomb_and_png_bombs(self):
        base_card = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "BombTest"}}

        # 1) > 200 files in .charx
        many_files = {f"assets/f_{i}.txt": b"x" for i in range(205)}
        r_many = self.client.post(
            "/api/personas/import",
            content=_make_charx(base_card, many_files),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "many.charx"},
        )
        self.assertEqual(r_many.status_code, 413)

        # 2) > 50 MB uncompressed streaming bomb (highly compressible zeros -> tiny ZIP)
        bomb_data = b"\x00" * (52 * 1024 * 1024)
        r_bomb = self.client.post(
            "/api/personas/import",
            content=_make_charx(base_card, {"assets/bomb.bin": bomb_data}),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "bomb.charx"},
        )
        self.assertEqual(r_bomb.status_code, 413)

        # 3) card.json > 2 MB
        huge_card = {"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Huge", "description": "A" * (2 * 1024 * 1024 + 1024)}}
        r_huge = self.client.post(
            "/api/personas/import",
            content=_make_charx(huge_card),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "huge.charx"},
        )
        self.assertEqual(r_huge.status_code, 413)

        # 4) PNG with crafted IHDR > 25_000_000 pixels (6000x6000 = 36M)
        ihdr = struct.pack(">IIBBBBB", 6000, 6000, 8, 6, 0, 0, 0)
        card_b64 = base64.b64encode(json.dumps(base_card).encode("utf-8"))
        crafted_png = (
            character_card.PNG_SIGNATURE
            + _make_png_chunk(b"IHDR", ihdr)
            + _make_png_chunk(b"tEXt", b"ccv3\x00" + card_b64)
            + _make_png_chunk(b"IEND", b"")
        )
        r_px = self.client.post(
            "/api/personas/import",
            content=crafted_png,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "hugepx.png"},
        )
        self.assertEqual(r_px.status_code, 400)

        # 5) Compressed PNG iTXt zlib bomb (> 4 MB decompressed)
        bomb_itxt_compressed = zlib.compress(b"A" * (5 * 1024 * 1024))
        itxt_png = _inject_png_chunk_before_iend(_make_base_png(), b"iTXt", b"ccv3\x00\x01\x00\x00\x00" + bomb_itxt_compressed)
        r_itxt = self.client.post(
            "/api/personas/import",
            content=itxt_png,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "itxt_bomb.png"},
        )
        self.assertEqual(r_itxt.status_code, 413)

    def test_anti_redos_lorebook_limits_and_cache_invalidation(self):
        entries = [
            {
                "keys": ["(a+)+$", "([a-zA-Z]+)*$", "safe_trigger"],
                "content": "X" * 3500,
                "use_regex": True,
                "enabled": True,
                "name": "ReDoS Entry",
            }
        ]
        for i in range(115):
            entries.append({"keys": [f"kw_{i}"], "content": f"Entry {i}", "enabled": True})

        card = {
            "spec": "chara_card_v3",
            "spec_version": "3.0",
            "data": {
                "name": "ReDoS Guard",
                "description": "Tests lorebook limits.",
                "character_book": {"entries": entries},
            },
        }
        r = self.client.post(
            "/api/personas/import",
            content=_make_card_png(v3_card=card),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "redos.png"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        pid = r.json()["persona"]["id"]
        loaded = persona_service.load_persona(pid)
        self.assertEqual(len(loaded["lorebook"]), character_card.MAX_LOREBOOK_ENTRIES)
        self.assertEqual(len(loaded["lorebook"][0]["content"]), character_card.MAX_LOREBOOK_CONTENT_CHARS)

        # Evil ReDoS input must finish in milliseconds and NOT match escaped literal "(a+)+$"
        t0 = time.perf_counter()
        evil_hits = prompts.match_lorebook("a" * 5000 + "!", persona=loaded)
        elapsed = time.perf_counter() - t0
        self.assertEqual(evil_hits, [])
        self.assertLess(elapsed, 0.1)

        # Literal safe_trigger matches and populates _COMPILED_PERSONA_LORE
        good_hits = prompts.match_lorebook("Tell me about safe_trigger please", persona=loaded)
        self.assertEqual(len(good_hits), 1)
        self.assertTrue(any(k.startswith(f"{pid}:") for k in prompts._COMPILED_PERSONA_LORE))

        # Deleting persona invalidates _COMPILED_PERSONA_LORE
        r_del = self.client.delete(f"/api/personas/{pid}")
        self.assertEqual(r_del.status_code, 200)
        self.assertFalse(any(k.startswith(f"{pid}:") for k in prompts._COMPILED_PERSONA_LORE))
        self.assertEqual(self.client.get(f"/api/personas/{pid}").status_code, 404)

    def test_canonical_403_protection_overwrite_and_delete(self):
        # Delete canonical personas + legacy alias -> 403
        for pid in ("amadeus_kurisu", "makise_kurisu", "amadeus_real", "kurisu"):
            r_del = self.client.delete(f"/api/personas/{pid}")
            self.assertEqual(r_del.status_code, 403, f"Expected 403 deleting {pid}")

        # Import colliding with canonical IDs (by name, extension id, or override) -> 403
        cases = [
            (_make_card_png(v3_card={"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Amadeus [Kurisu]"}}), ""),
            (_make_card_png(v3_card={"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Makise Kurisu"}}), ""),
            (_make_card_png(v3_card={"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Any", "extensions": {"openamadeus": {"id": "amadeus_real"}}}}), ""),
            (_make_card_png(v3_card={"spec": "chara_card_v3", "spec_version": "3.0", "data": {"name": "Custom"}}), "?persona_id=kurisu"),
        ]
        for payload, qs in cases:
            r_imp = self.client.post(
                f"/api/personas/import{qs}",
                content=payload,
                headers={"Content-Type": "application/octet-stream", "X-Filename": "canon.png"},
            )
            self.assertEqual(r_imp.status_code, 403, f"Expected 403 for canonical overwrite ({qs}): {r_imp.text}")

    def test_csrf_guard_on_persona_mutations(self):
        png_bytes = _make_card_png(v2_card={"spec": "chara_card_v2", "spec_version": "2.0", "data": {"name": "CSRF Test"}})

        r_origin = self.client.post(
            "/api/personas/import",
            content=png_bytes,
            headers={"Content-Type": "application/octet-stream", "Origin": "https://evil.example"},
        )
        self.assertEqual(r_origin.status_code, 403)

        r_fetch = self.client.post(
            "/api/personas/import",
            content=png_bytes,
            headers={"Content-Type": "application/octet-stream", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(r_fetch.status_code, 403)

        r_form = self.client.post(
            "/api/personas/import",
            content=b"raw",
            headers={"Content-Type": "multipart/form-data; boundary=abc"},
        )
        self.assertEqual(r_form.status_code, 403)

        r_root_text = self.client.post(
            "/personas/import",
            content=b"raw",
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(r_root_text.status_code, 403)

        r_del_form = self.client.delete(
            "/api/personas/some_custom",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(r_del_form.status_code, 403)

    def test_ccv3_roundtrip_preserves_openamadeus_system_prompts_and_lore_metadata(self):
        for fmt, ext in (("png", "png"), ("charx", "charx")):
            r_exp = self.client.get(f"/api/personas/amadeus_kurisu/export?format={fmt}")
            self.assertEqual(r_exp.status_code, 200, r_exp.text)

            pid = f"amadeus_rt_{fmt}"
            r_imp = self.client.post(
                f"/api/personas/import?persona_id={pid}",
                content=r_exp.content,
                headers={"Content-Type": "application/octet-stream", "X-Filename": f"amadeus.{ext}"},
            )
            self.assertEqual(r_imp.status_code, 200, r_imp.text)

            r_get = self.client.get(f"/api/personas/{pid}")
            self.assertEqual(r_get.status_code, 200, r_get.text)
            doc = r_get.json()
            self.assertIn("systemPrompts", doc)
            for lang in ("en", "pt", "ja", "zh"):
                self.assertIn(lang, doc["systemPrompts"])
                self.assertIn("<!--emotion:", doc["systemPrompts"][lang])
            self.assertIn("pt", doc.get("descriptions") or {})
            self.assertIn("zh", doc.get("descriptions") or {})
            fw = next(e for e in doc.get("lorebook") or [] if "Nakabachi" in e["title"] or "Paterna" in e["title"])
            self.assertEqual(fw.get("cooldownTurns"), 40)
            self.assertEqual(fw.get("minRapportTier"), 3)


if __name__ == "__main__":
    unittest.main()
