"""Unified manager for canonical Kurisu VN sprites, Custom Avatar Packs, and Template export."""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import zipfile

from PIL import Image, ImageDraw

from app.core import config
from app.services import model_hub
from app.services.sprites import depth_generator
from app.services.sprites.lay_compositor import (
    CANONICAL_FILENAMES,
    CANONICAL_STATE_MAP,
    compose_lay_sprites,
    optimize_png_image,
)
from app.services.sprites.mpk_reader import extract_kurisu_assets
from app.services.sprites.steam_locator import find_sg0_chara_mpk

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SAFE_PNG_RE = re.compile(r"^[a-zA-Z0-9_.-]+\.png$")
_RESERVED_PACK_IDS = frozenset({"kurisu", "hologram", "packs"})

MAX_ZIP_FILES = 1000
MAX_ZIP_UNCOMPRESSED_BYTES = 500 * 1024 * 1024  # 500 MB
_ZIP_COPY_CHUNK = 64 * 1024

ProgressCallback = Callable[[str, int, int, str], None]


def _state_path() -> Path:
    return config.SPRITES_DIR / "state.json"


def _kurisu_dir() -> Path:
    return config.SPRITES_DIR / "kurisu"


def _packs_dir() -> Path:
    return config.SPRITES_DIR / "packs"


def get_pack_depth_dir(pack_id: str) -> Optional[Path]:
    """Returns DATA_DIR/sprites/<pack_id>/depth for valid sprite packs (traversal-safe)."""
    clean_pack = (pack_id or "").strip().lower()
    if clean_pack != "kurisu":
        if not _SAFE_ID_RE.fullmatch(clean_pack) or clean_pack in _RESERVED_PACK_IDS:
            return None
    sprites_root = config.SPRITES_DIR.resolve()
    depth_dir = (sprites_root / clean_pack / "depth").resolve()
    if not depth_dir.is_relative_to(sprites_root):
        return None
    return depth_dir


def count_pack_depth_maps(pack_id: str) -> int:
    depth_dir = get_pack_depth_dir(pack_id)
    if not depth_dir or not depth_dir.is_dir():
        return 0
    try:
        return sum(
            1
            for p in depth_dir.iterdir()
            if p.is_file() and p.name.endswith(".depth.png") and _SAFE_PNG_RE.fullmatch(p.name)
        )
    except OSError:
        return 0


def list_pack_sprite_files(pack_id: str) -> List[Path]:
    """Lists unique source .png sprites for a pack (kurisu or custom)."""
    clean_pack = (pack_id or "").strip().lower()
    if clean_pack == "kurisu":
        by_name: Dict[str, Path] = {}
        for root in (_kurisu_dir(), config.PUBLIC_SPRITES_DIR / "kurisu"):
            if root.is_dir():
                for p in sorted(root.iterdir()):
                    if p.is_file() and p.name in CANONICAL_FILENAMES and p.name not in by_name:
                        by_name[p.name] = p
        return [by_name[name] for name in sorted(by_name.keys())]

    if not _SAFE_ID_RE.fullmatch(clean_pack) or clean_pack in _RESERVED_PACK_IDS:
        return []
    pack_root = (_packs_dir() / clean_pack).resolve()
    if not pack_root.is_relative_to(_packs_dir().resolve()) or not pack_root.is_dir():
        return []
    return sorted(p for p in pack_root.iterdir() if p.is_file() and _SAFE_PNG_RE.fullmatch(p.name))


def _load_state() -> Dict[str, Any]:
    p = _state_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"active_pack_id": "kurisu", "revision": 1}


def _save_state(state: Dict[str, Any]) -> Dict[str, Any]:
    config.SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    _state_path().write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state


def bump_revision(active_pack_id: Optional[str] = None) -> int:
    state = _load_state()
    state["revision"] = int(state.get("revision") or 1) + 1
    if active_pack_id is not None:
        state["active_pack_id"] = active_pack_id
    _save_state(state)
    return int(state["revision"])


def _count_kurisu_sprites() -> int:
    seen = set()
    for root in (_kurisu_dir(), config.PUBLIC_SPRITES_DIR / "kurisu"):
        if root.is_dir():
            for p in root.iterdir():
                if p.is_file() and p.name in CANONICAL_FILENAMES:
                    seen.add(p.name)
    return len(seen)


def _list_custom_packs() -> List[Dict[str, Any]]:
    packs: List[Dict[str, Any]] = []
    root = _packs_dir()
    if not root.is_dir():
        return packs
    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue
        manifest_path = subdir / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                continue
            pack_id = subdir.name
            png_count = sum(1 for f in subdir.iterdir() if f.is_file() and f.suffix.lower() == ".png")
            packs.append({
                "id": pack_id,
                "name": str(manifest.get("name") or pack_id),
                "author": str(manifest.get("author") or ""),
                "kind": "custom",
                "count": png_count,
                "depth_count": count_pack_depth_maps(pack_id),
                "manifest": manifest,
            })
        except Exception as exc:
            logger.warning("Skipping invalid custom pack %s: %s", subdir.name, exc)
    return packs


def get_sprites_status(include_steam_probe: bool = True) -> Dict[str, Any]:
    state = _load_state()
    kurisu_count = _count_kurisu_sprites()
    custom_packs = _list_custom_packs()
    active_pack_id = str(state.get("active_pack_id") or "kurisu")
    revision = int(state.get("revision") or 1)

    valid_ids = {"kurisu", "hologram", *{p["id"] for p in custom_packs}}
    if active_pack_id not in valid_ids:
        active_pack_id = "kurisu" if kurisu_count > 0 else "hologram"

    kurisu_depth_count = count_pack_depth_maps("kurisu")
    packs: List[Dict[str, Any]] = [
        {
            "id": "kurisu",
            "name": "Makise Kurisu (STEINS;GATE 0 VN)",
            "kind": "canonical",
            "count": kurisu_count,
            "expected": len(CANONICAL_FILENAMES),
            "depth_count": kurisu_depth_count,
            "ready": kurisu_count > 0,
        },
        {
            "id": "hologram",
            "name": "Amadeus Holographic Core",
            "kind": "builtin",
            "count": 0,
            "expected": 0,
            "depth_count": 0,
            "ready": True,
        },
        *custom_packs,
    ]

    steam_path = find_sg0_chara_mpk() if include_steam_probe else None
    active_manifest = next((p.get("manifest") for p in custom_packs if p["id"] == active_pack_id), None)
    active_depth_count = next((int(p.get("depth_count") or 0) for p in packs if p["id"] == active_pack_id), 0)

    return {
        "count": kurisu_count,
        "expected": len(CANONICAL_FILENAMES),
        "ready": kurisu_count > 0,
        "active_pack_id": active_pack_id,
        "active_manifest": active_manifest,
        "revision": revision,
        "packs": packs,
        "steam_detected_path": str(steam_path) if steam_path else None,
        "sprites_dir": str(config.SPRITES_DIR),
        "depth_count": active_depth_count,
        "depth_model_installed": depth_generator.is_depth_model_available(),
        "lipsync_model_installed": model_hub.get_lipsync_2d_model_path() is not None,
    }


def set_active_pack(pack_id: str) -> Dict[str, Any]:
    cleaned = (pack_id or "").strip().lower()
    status = get_sprites_status(include_steam_probe=False)
    valid = {p["id"] for p in status["packs"]}
    if cleaned not in valid:
        raise ValueError(f"Unknown sprite pack: {pack_id}")
    bump_revision(active_pack_id=cleaned)
    return get_sprites_status(include_steam_probe=False)


def resolve_sprite_file(pack_id: str, filename: str) -> Optional[Path]:
    """Safely resolves a PNG sprite file for GET /api/assets/sprites/{pack_id}/{filename}."""
    if not filename or not _SAFE_PNG_RE.fullmatch(filename) or ".." in filename:
        return None
    clean_pack = (pack_id or "").strip().lower()
    if clean_pack == "kurisu":
        for root in (_kurisu_dir(), config.PUBLIC_SPRITES_DIR / "kurisu"):
            cand = (root / filename).resolve()
            if cand.is_relative_to(root.resolve()) and cand.is_file():
                return cand
        return None
    if not _SAFE_ID_RE.fullmatch(clean_pack):
        return None
    pack_root = (_packs_dir() / clean_pack).resolve()
    if not pack_root.is_relative_to(_packs_dir().resolve()) or not pack_root.is_dir():
        return None
    cand = (pack_root / filename).resolve()
    if cand.is_relative_to(pack_root) and cand.is_file():
        return cand
    return None


def resolve_depth_file(pack_id: str, filename: str) -> Optional[Path]:
    """Safely resolves a cached .depth.png file for GET /api/assets/sprites/{pack_id}/depth/{filename}."""
    if not filename or not _SAFE_PNG_RE.fullmatch(filename) or not filename.endswith(".depth.png") or ".." in filename:
        return None
    depth_root = get_pack_depth_dir(pack_id)
    if not depth_root or not depth_root.is_dir():
        return None
    cand = (depth_root / filename).resolve()
    if cand.is_relative_to(depth_root.resolve()) and cand.is_file():
        return cand
    return None


def generate_pack_depth_maps(
    pack_id: Optional[str] = None,
    overwrite: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Generates cached CPU .depth.png maps for a sprite pack and bumps revision when new maps are created."""
    status = get_sprites_status(include_steam_probe=False)
    target_pack = (pack_id or status["active_pack_id"] or "kurisu").strip().lower()
    if target_pack == "hologram":
        raise ValueError("Hologram mode does not use sprite depth maps.")
    depth_dir = get_pack_depth_dir(target_pack)
    if depth_dir is None:
        raise ValueError(f"Unknown or invalid sprite pack: {target_pack}")
    sprites = list_pack_sprite_files(target_pack)
    if not sprites:
        raise ValueError(f"No sprites found in pack '{target_pack}'.")

    summary = depth_generator.generate_depth_maps_for_files(
        sprites,
        depth_dir,
        overwrite=overwrite,
        progress_cb=progress_cb,
    )
    if summary["generated"] > 0:
        rev = bump_revision()
    else:
        rev = int(_load_state().get("revision") or 1)
    return {
        "pack_id": target_pack,
        "revision": rev,
        "depth_count": count_pack_depth_maps(target_pack),
        **summary,
    }


def _sanitize_pack_id(raw_id: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", (raw_id or "").strip().lower()).strip("-_")
    if not slug or slug in _RESERVED_PACK_IDS:
        slug = f"custom-{int(time.time())}"
    return slug[:48]


def _validate_custom_manifest(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("manifest.json must be a JSON object.")
    emotions_raw = raw.get("emotions")
    if not isinstance(emotions_raw, dict) or not emotions_raw:
        raise ValueError("manifest.json must define a non-empty 'emotions' map.")
    default_sprite = str(raw.get("default_sprite") or "").strip()
    if not default_sprite or not _SAFE_PNG_RE.fullmatch(default_sprite) or ".." in default_sprite:
        raise ValueError("manifest.json must define 'default_sprite' pointing to a valid .png filename.")

    clean_emotions: Dict[str, Dict[str, str]] = {}
    for emo, mapping in emotions_raw.items():
        if not isinstance(emo, str) or not isinstance(mapping, dict):
            continue
        clean_map: Dict[str, str] = {}
        for slot in ("closed", "half", "open", "blink"):
            val = mapping.get(slot)
            if isinstance(val, str):
                fname = val.strip()
                if fname and _SAFE_PNG_RE.fullmatch(fname) and ".." not in fname:
                    clean_map[slot] = fname
        if clean_map:
            clean_emotions[emo.strip().lower()] = clean_map

    if not clean_emotions:
        raise ValueError("manifest.json 'emotions' map contains no valid .png references.")

    return {
        "schema_version": int(raw.get("schema_version") or 1),
        "id": _sanitize_pack_id(str(raw.get("id") or raw.get("name") or "custom-pack")),
        "name": str(raw.get("name") or "Custom Avatar Pack")[:80],
        "author": str(raw.get("author") or "")[:80],
        "default_sprite": default_sprite,
        "emotions": clean_emotions,
    }


def _import_custom_pack_dir(src_dir: Path, progress_cb: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    manifest_file = src_dir / "manifest.json"
    manifest = _validate_custom_manifest(json.loads(manifest_file.read_text(encoding="utf-8")))
    pack_id = manifest["id"]
    dest_dir = _packs_dir() / pack_id
    dest_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(p for p in src_dir.rglob("*.png") if p.is_file() and _SAFE_PNG_RE.fullmatch(p.name))
    if not pngs:
        raise ValueError("No .png files found alongside manifest.json.")

    total = len(pngs)
    for idx, png in enumerate(pngs, 1):
        shutil.copy2(png, dest_dir / png.name)
        if progress_cb:
            progress_cb("copying", idx, total, png.name)

    if not (dest_dir / manifest["default_sprite"]).is_file():
        raise ValueError(f"default_sprite '{manifest['default_sprite']}' not found in package.")

    (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    rev = bump_revision(active_pack_id=pack_id)
    return {"pack_id": pack_id, "imported": total, "revision": rev, "kind": "custom"}


def import_from_mpk(
    mpk_path: Path,
    progress_cb: Optional[ProgressCallback] = None,
    optimize: bool = True,
) -> Dict[str, Any]:
    """Extracts the 9 canonical Kurisu pairs from chara.mpk and composes all 174 PNG sprites."""
    target_dir = _kurisu_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    total_expected = len(CANONICAL_FILENAMES)
    composed = 0

    with tempfile.TemporaryDirectory(prefix="amadeus_mpk_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        if progress_cb:
            progress_cb("extracting_mpk", 0, 18, mpk_path.name)

        pairs = extract_kurisu_assets(
            mpk_path,
            tmp_path,
            progress_cb=(
                lambda cur, tot, name: progress_cb("extracting_mpk", cur, tot, name)
                if progress_cb
                else None
            ),
        )

        for stem in sorted(pairs.keys()):
            pair = pairs[stem]
            lay_file = pair.get("lay")
            tex_file = pair.get("texture")
            if not lay_file or not tex_file:
                logger.warning("Skipping incomplete Kurisu pair %s: %s", stem, pair)
                continue
            allowed = CANONICAL_STATE_MAP.get(stem)

            def _on_sprite(fname: str) -> None:
                nonlocal composed
                composed += 1
                if progress_cb:
                    progress_cb("composing", composed, total_expected, fname)

            compose_lay_sprites(
                stem=stem,
                lay_path=lay_file,
                texture_path=tex_file,
                out_dir=target_dir,
                allowed_state_ids=allowed,
                optimize=optimize,
                progress_cb=_on_sprite,
            )

    if composed == 0:
        raise ValueError("No Kurisu sprites could be composed from this .mpk archive.")

    depth_generated = 0
    if depth_generator.is_depth_model_available():
        try:
            depth_dir = get_pack_depth_dir("kurisu")
            if depth_dir is not None:
                depth_res = depth_generator.generate_depth_maps_for_files(
                    list_pack_sprite_files("kurisu"),
                    depth_dir,
                    overwrite=False,
                    progress_cb=progress_cb,
                )
                depth_generated = int(depth_res.get("generated") or 0)
        except Exception as exc:
            logger.warning("Optional post-import depth generation skipped: %s", exc)

    rev = bump_revision(active_pack_id="kurisu")
    return {
        "pack_id": "kurisu",
        "imported": composed,
        "depth_generated": depth_generated,
        "revision": rev,
        "kind": "canonical",
    }


def _import_canonical_pngs(png_files: List[Path], progress_cb: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    target_dir = _kurisu_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    total = len(png_files)
    imported = 0
    for idx, src in enumerate(png_files, 1):
        if not _SAFE_PNG_RE.fullmatch(src.name):
            continue
        dst = target_dir / src.name
        try:
            if src.stat().st_size >= 256 * 1024:
                with Image.open(src) as im:
                    optimize_png_image(im, dst)
            else:
                shutil.copy2(src, dst)
            imported += 1
        except Exception as exc:
            logger.warning("Failed importing sprite %s: %s", src.name, exc)
        if progress_cb:
            progress_cb("importing", idx, total, src.name)

    if imported == 0:
        raise ValueError("No valid .png files were imported.")
    rev = bump_revision(active_pack_id="kurisu")
    return {"pack_id": "kurisu", "imported": imported, "revision": rev, "kind": "canonical"}


def import_from_zip(zip_path: Path, progress_cb: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    """Safely imports sprites from a .zip (Custom Avatar Pack, Kurisu PNG pack, or zipped chara.mpk)."""
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a valid .zip archive: {zip_path.name}")

    with tempfile.TemporaryDirectory(prefix="amadeus_zip_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if len(infos) > MAX_ZIP_FILES:
                raise ValueError(f"Archive exceeds {MAX_ZIP_FILES} files safety limit.")
            declared_total = sum(i.file_size for i in infos)
            if declared_total > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Uncompressed archive exceeds 500 MB safety limit.")

            extracted_bytes = 0
            for idx, info in enumerate(infos, 1):
                dest = (tmp_root / info.filename).resolve()
                if not dest.is_relative_to(tmp_root):
                    raise ValueError(f"Unsafe zip entry blocked (zip-slip): {info.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                    while True:
                        chunk = src_f.read(_ZIP_COPY_CHUNK)
                        if not chunk:
                            break
                        extracted_bytes += len(chunk)
                        if extracted_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
                            raise ValueError("Uncompressed archive exceeds 500 MB safety limit.")
                        dst_f.write(chunk)
                if progress_cb:
                    progress_cb("extracting_zip", idx, len(infos), Path(info.filename).name)

        return import_from_directory(tmp_root, progress_cb=progress_cb)


def import_from_directory(dir_path: Path, progress_cb: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    """Imports sprites from a directory containing chara.mpk, manifest.json, or Kurisu PNGs."""
    if not dir_path.is_dir():
        raise ValueError(f"Directory not found: {dir_path}")

    mpk_hits = [p for p in dir_path.rglob("*.mpk") if p.name.lower() == "chara.mpk"]
    if mpk_hits:
        return import_from_mpk(mpk_hits[0], progress_cb=progress_cb)

    manifests = list(dir_path.rglob("manifest.json"))
    if manifests:
        return _import_custom_pack_dir(manifests[0].parent, progress_cb=progress_cb)

    pngs = sorted(p for p in dir_path.rglob("*.png") if p.is_file())
    if not pngs:
        raise ValueError("No chara.mpk, manifest.json, or .png files found in this folder.")
    return _import_canonical_pngs(pngs, progress_cb=progress_cb)


def import_from_path(source_path: Path, progress_cb: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    """Auto-detects .mpk, .zip, or directory and runs the appropriate importer."""
    if not source_path.exists():
        raise FileNotFoundError(f"Path not found: {source_path}")
    if source_path.is_dir():
        return import_from_directory(source_path, progress_cb=progress_cb)
    suffix = source_path.suffix.lower()
    if suffix == ".mpk":
        return import_from_mpk(source_path, progress_cb=progress_cb)
    if suffix == ".zip":
        return import_from_zip(source_path, progress_cb=progress_cb)
    raise ValueError("Unsupported format. Use chara.mpk, a .zip archive, or a sprite folder.")


def build_custom_pack_template_zip() -> bytes:
    """Generates an in-memory ready-to-edit Custom Avatar Pack .zip template."""
    manifest = {
        "schema_version": 1,
        "id": "my-custom-avatar",
        "name": "My Custom Avatar Pack",
        "author": "Your Name",
        "default_sprite": "neutral_closed.png",
        "emotions": {
            "neutral": {
                "closed": "neutral_closed.png",
                "half": "neutral_open.png",
                "open": "neutral_open.png",
                "blink": "neutral_closed.png",
            },
            "happy": {
                "closed": "neutral_closed.png",
                "half": "neutral_open.png",
                "open": "neutral_open.png",
            },
        },
    }
    readme = (
        "OpenAmadeus Custom Avatar Pack Template\n"
        "=======================================\n\n"
        "1. Replace neutral_closed.png and neutral_open.png with your own transparent PNG artwork.\n"
        "2. Edit manifest.json to set 'id', 'name', 'author', and map any canonical emotions:\n"
        "   neutral, happy, annoyed, worried, sad, stern, blushing, thinking, analytical,\n"
        "   surprised, wink, eyes_closed, holding_back_tears, disdain.\n"
        "   Unmapped emotions automatically fall back to 'neutral' (and half -> open -> closed).\n"
        "3. Zip this folder (keeping manifest.json + PNGs inside) and Drag & Drop into\n"
        "   OpenAmadeus -> Setup -> DISPLAY -> VN Sprite Studio.\n"
    )

    def _make_sample_png(mouth_open: bool) -> bytes:
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((36, 36, 220, 220), fill=(26, 18, 12, 235), outline=(249, 115, 22, 255), width=4)
        draw.ellipse((86, 102, 106, 122), fill=(251, 191, 36, 255))
        draw.ellipse((150, 102, 170, 122), fill=(251, 191, 36, 255))
        if mouth_open:
            draw.ellipse((112, 152, 144, 178), fill=(249, 115, 22, 255))
        else:
            draw.line((106, 164, 150, 164), fill=(249, 115, 22, 255), width=4)
        out = io.BytesIO()
        img.save(out, format="PNG", optimize=True)
        return out.getvalue()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        zf.writestr("README.txt", readme)
        zf.writestr("neutral_closed.png", _make_sample_png(mouth_open=False))
        zf.writestr("neutral_open.png", _make_sample_png(mouth_open=True))
    return buf.getvalue()
