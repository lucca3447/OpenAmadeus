"""Local storage manager for user-imported .vrm models and .vrma animation clips (DATA_DIR/avatars/vrm)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

from app.core import config

GLB_MAGIC = b"glTF"
GLB_VERSION_2 = 2
MAX_VRM_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_VRMA_BYTES = 50 * 1024 * 1024  # 50 MB

_VALID_KINDS = frozenset({"models", "animations"})
_SAFE_ASSET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
_SAFE_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}\.(vrm|vrma)$")


def _root_dir() -> Path:
    return config.VRM_AVATARS_DIR


def _state_path() -> Path:
    return _root_dir() / "state.json"


def _kind_dir(kind: str) -> Path:
    if kind not in _VALID_KINDS:
        raise ValueError(f"Unsupported VRM asset kind: {kind}")
    d = _root_dir() / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def validate_glb_header(header: bytes) -> None:
    """Validates binary GLB container magic ('glTF') and version 2 (shared by VRM 0.x, VRM 1.0, and VRMA)."""
    if len(header) < 12:
        raise ValueError("File is too small to be a valid .vrm/.vrma (GLB) binary.")
    if header[:4] != GLB_MAGIC:
        raise ValueError("Invalid GLB header: expected 'glTF' binary signature.")
    version, declared_len = struct.unpack_from("<II", header, 4)
    if version != GLB_VERSION_2:
        raise ValueError(f"Unsupported GLB version {version}; expected glTF 2.0 binary.")
    if declared_len < 12:
        raise ValueError("Corrupted GLB header: invalid declared byte length.")


def classify_vrm_upload(raw_name: str) -> Tuple[str, str, str, int]:
    """
    Validates upload filename and returns (kind, extension, display_name, max_bytes).
    Decodes URI-encoded names so Unicode filenames (e.g. Japanese VRoid exports) preserve display labels safely.
    """
    decoded = unquote((raw_name or "").strip())
    leaf = Path(decoded.replace("\\", "/")).name.strip()
    if not leaf:
        raise ValueError("Missing filename for VRM upload.")
    ext = Path(leaf).suffix.lower()
    if ext == ".vrm":
        return "models", ".vrm", leaf, MAX_VRM_BYTES
    if ext == ".vrma":
        return "animations", ".vrma", leaf, MAX_VRMA_BYTES
    raise ValueError("Only .vrm (avatar) and .vrma (VRM animation) files are supported.")


def _make_safe_asset_id(display_name: str, kind: str) -> str:
    stem = Path(display_name).stem.lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_-")[:48]
    if not slug:
        slug = "vrm_model" if kind == "models" else "vrm_anim"
    digest = hashlib.sha1(f"{display_name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _read_state() -> Dict[str, Any]:
    path = _state_path()
    default: Dict[str, Any] = {
        "active_model_id": None,
        "active_animation_id": None,
        "revision": 1,
        "models": {},
        "animations": {},
    }
    if not path.is_file():
        return default
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default
        return {
            "active_model_id": raw.get("active_model_id") or None,
            "active_animation_id": raw.get("active_animation_id") or None,
            "revision": max(1, int(raw.get("revision", 1))),
            "models": raw.get("models") if isinstance(raw.get("models"), dict) else {},
            "animations": raw.get("animations") if isinstance(raw.get("animations"), dict) else {},
        }
    except Exception:
        return default


def _write_state(state: Dict[str, Any]) -> None:
    root = _root_dir()
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_state_path())


def _build_asset_list(state: Dict[str, Any], kind: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Reconciles metadata with files on disk and builds public asset descriptors."""
    meta_map = state.get(kind, {})
    folder = _kind_dir(kind)
    ext = ".vrm" if kind == "models" else ".vrma"
    revision = state["revision"]
    items: List[Dict[str, Any]] = []
    dirty = False

    # Drop stale metadata entries whose files no longer exist
    for asset_id in list(meta_map.keys()):
        entry = meta_map.get(asset_id) or {}
        fname = str(entry.get("filename") or f"{asset_id}{ext}")
        fpath = resolve_vrm_asset_file(kind, fname)
        if not fpath or not fpath.is_file():
            meta_map.pop(asset_id, None)
            dirty = True

    # Discover any valid files placed directly in DATA_DIR/avatars/vrm/<kind>
    try:
        for p in sorted(folder.iterdir()):
            if not p.is_file() or not _SAFE_FILENAME_RE.fullmatch(p.name) or p.suffix.lower() != ext:
                continue
            aid = p.stem
            if aid not in meta_map:
                stat = p.stat()
                meta_map[aid] = {
                    "id": aid,
                    "kind": kind,
                    "filename": p.name,
                    "display_name": p.name,
                    "bytes": stat.st_size,
                    "updated_at": int(stat.st_mtime),
                }
                dirty = True
    except OSError:
        pass

    for aid, entry in meta_map.items():
        fname = str(entry.get("filename") or f"{aid}{ext}")
        items.append(
            {
                "id": aid,
                "kind": kind,
                "filename": fname,
                "display_name": str(entry.get("display_name") or fname),
                "bytes": int(entry.get("bytes") or 0),
                "updated_at": int(entry.get("updated_at") or 0),
                "url": f"/api/assets/vrm/{kind}/{fname}?v={revision}",
            }
        )

    items.sort(key=lambda x: (-x["updated_at"], x["display_name"].lower()))
    return items, dirty


def get_vrm_status() -> Dict[str, Any]:
    state = _read_state()
    models, d1 = _build_asset_list(state, "models")
    animations, d2 = _build_asset_list(state, "animations")
    dirty = d1 or d2

    model_ids = {m["id"] for m in models}
    anim_ids = {a["id"] for a in animations}

    if state["active_model_id"] not in model_ids:
        state["active_model_id"] = models[0]["id"] if models else None
        dirty = True
    if state["active_animation_id"] not in anim_ids:
        state["active_animation_id"] = None
        dirty = True

    if dirty:
        _write_state(state)

    active_model = next((m for m in models if m["id"] == state["active_model_id"]), None)
    active_animation = next((a for a in animations if a["id"] == state["active_animation_id"]), None)

    return {
        "active_model_id": state["active_model_id"],
        "active_model_url": active_model["url"] if active_model else None,
        "active_animation_id": state["active_animation_id"],
        "active_animation_url": active_animation["url"] if active_animation else None,
        "revision": state["revision"],
        "models": models,
        "animations": animations,
    }


def register_uploaded_asset(
    kind: str,
    ext: str,
    temp_path: Path,
    display_name: str,
    byte_size: int,
) -> Dict[str, Any]:
    if kind not in _VALID_KINDS:
        raise ValueError(f"Unsupported VRM asset kind: {kind}")
    asset_id = _make_safe_asset_id(display_name, kind)
    filename = f"{asset_id}{ext}"
    if not _SAFE_FILENAME_RE.fullmatch(filename):
        raise ValueError("Generated asset filename failed safety validation.")

    dest_dir = _kind_dir(kind).resolve()
    dest_path = (dest_dir / filename).resolve()
    if not dest_path.is_relative_to(dest_dir):
        raise ValueError("Path traversal blocked.")

    shutil.move(str(temp_path), str(dest_path))

    state = _read_state()
    state["revision"] = int(state.get("revision", 1)) + 1
    state.setdefault(kind, {})[asset_id] = {
        "id": asset_id,
        "kind": kind,
        "filename": filename,
        "display_name": display_name,
        "bytes": int(byte_size),
        "updated_at": int(time.time()),
    }
    if kind == "models":
        state["active_model_id"] = asset_id
    elif kind == "animations":
        state["active_animation_id"] = asset_id

    _write_state(state)
    status = get_vrm_status()
    return {
        "imported_id": asset_id,
        "kind": kind,
        "filename": filename,
        "display_name": display_name,
        "bytes": int(byte_size),
        "status": status,
    }


def set_active_vrm_assets(
    model_id: Optional[str] = None,
    animation_id: Optional[str] = None,
    *,
    update_model: bool = False,
    update_animation: bool = False,
) -> Dict[str, Any]:
    state = _read_state()
    models, _ = _build_asset_list(state, "models")
    animations, _ = _build_asset_list(state, "animations")
    model_ids = {m["id"] for m in models}
    anim_ids = {a["id"] for a in animations}

    if update_model:
        clean = (model_id or "").strip() or None
        if clean is not None and clean not in model_ids:
            raise ValueError(f"Unknown VRM model id: {clean}")
        state["active_model_id"] = clean

    if update_animation:
        clean = (animation_id or "").strip() or None
        if clean is not None and clean not in anim_ids:
            raise ValueError(f"Unknown VRMA animation id: {clean}")
        state["active_animation_id"] = clean

    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)
    return get_vrm_status()


def delete_vrm_asset(kind: str, asset_id: str) -> Dict[str, Any]:
    if kind not in _VALID_KINDS:
        raise ValueError(f"Unsupported VRM asset kind: {kind}")
    clean_id = (asset_id or "").strip().lower()
    if not _SAFE_ASSET_ID_RE.fullmatch(clean_id):
        raise ValueError("Invalid VRM asset id.")

    state = _read_state()
    meta_map = state.get(kind, {})
    entry = meta_map.pop(clean_id, None)
    ext = ".vrm" if kind == "models" else ".vrma"
    filename = str((entry or {}).get("filename") or f"{clean_id}{ext}")
    fpath = resolve_vrm_asset_file(kind, filename)
    if fpath and fpath.is_file():
        fpath.unlink(missing_ok=True)
    elif entry is None:
        raise FileNotFoundError(f"VRM asset not found: {clean_id}")

    if kind == "models" and state.get("active_model_id") == clean_id:
        state["active_model_id"] = None
    if kind == "animations" and state.get("active_animation_id") == clean_id:
        state["active_animation_id"] = None

    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)
    return get_vrm_status()


def resolve_vrm_asset_file(kind: str, filename: str) -> Optional[Path]:
    """Resolves a stored .vrm or .vrma file strictly inside DATA_DIR/avatars/vrm/<kind>."""
    if kind not in _VALID_KINDS:
        return None
    clean_name = (filename or "").strip()
    if not _SAFE_FILENAME_RE.fullmatch(clean_name):
        return None
    expected_ext = ".vrm" if kind == "models" else ".vrma"
    if not clean_name.endswith(expected_ext):
        return None
    root = _kind_dir(kind).resolve()
    candidate = (root / clean_name).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate if candidate.is_file() else None
