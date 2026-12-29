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
GLB_CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
MAX_GLB_JSON_BYTES = 16 * 1024 * 1024  # 16 MB hard ceiling against JSON chunk DoS / RAM spikes
MAX_VRM_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_VRMA_BYTES = 50 * 1024 * 1024  # 50 MB
INSPECTION_SCHEMA_VERSION = 1

BUDGET_TRIS_TARGET = (25_000, 55_000)
BUDGET_MATS_TARGET = (4, 8)
BUDGET_SPRING_BONES_TARGET = (60, 120)

ARKIT_52_NAMES: Tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)
_ARKIT_LOWER_TO_CANONICAL: Dict[str, str] = {name.lower(): name for name in ARKIT_52_NAMES}

VALID_VRMA_SLOT_TAGS = frozenset(
    {
        "idle",
        "listening",
        "thinking",
        "speaking",
        "happy",
        "tsundere",
        "crossed_arms",
    }
)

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


def _clean_opt_str(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _count_triangles(gltf: Dict[str, Any]) -> int:
    accessors = gltf.get("accessors")
    if not isinstance(accessors, list):
        accessors = []
    meshes = gltf.get("meshes")
    if not isinstance(meshes, list):
        return 0

    total = 0
    for mesh in meshes:
        if not isinstance(mesh, dict):
            continue
        primitives = mesh.get("primitives")
        if not isinstance(primitives, list):
            continue
        for prim in primitives:
            if not isinstance(prim, dict):
                continue
            mode = prim.get("mode", 4)
            if not isinstance(mode, int):
                mode = 4
            if mode not in (4, 5, 6):
                continue

            count = 0
            idx_acc = prim.get("indices")
            if isinstance(idx_acc, int) and 0 <= idx_acc < len(accessors):
                acc = accessors[idx_acc]
                if isinstance(acc, dict) and isinstance(acc.get("count"), int):
                    count = max(0, acc["count"])
            else:
                attrs = prim.get("attributes")
                pos_acc = attrs.get("POSITION") if isinstance(attrs, dict) else None
                if isinstance(pos_acc, int) and 0 <= pos_acc < len(accessors):
                    acc = accessors[pos_acc]
                    if isinstance(acc, dict) and isinstance(acc.get("count"), int):
                        count = max(0, acc["count"])

            if mode == 4:
                total += count // 3
            elif count >= 3:
                total += count - 2
    return total


def _count_spring_bones(gltf: Dict[str, Any], spec_version: str) -> int:
    extensions = gltf.get("extensions")
    if not isinstance(extensions, dict):
        return 0

    if spec_version == "1.0":
        sb = extensions.get("VRMC_springBone")
        if not isinstance(sb, dict):
            return 0
        springs = sb.get("springs")
        if not isinstance(springs, list):
            return 0
        total = 0
        for spring in springs:
            if isinstance(spring, dict) and isinstance(spring.get("joints"), list):
                total += len(spring["joints"])
        return total

    if spec_version == "0.0":
        vrm0 = extensions.get("VRM")
        if not isinstance(vrm0, dict):
            return 0
        sec = vrm0.get("secondaryAnimation")
        if not isinstance(sec, dict):
            return 0
        bone_groups = sec.get("boneGroups")
        if not isinstance(bone_groups, list):
            return 0
        nodes = gltf.get("nodes")
        if not isinstance(nodes, list):
            nodes = []

        # VRM 0.0 lists chain roots in boneGroups[*].bones; traverse descendants safely (cycle-guarded).
        counted_nodes: set[int] = set()
        fallback_count = 0
        for group in bone_groups:
            if not isinstance(group, dict):
                continue
            roots = group.get("bones")
            if not isinstance(roots, list):
                continue
            for root_idx in roots:
                if not isinstance(root_idx, int) or root_idx < 0:
                    continue
                if root_idx >= len(nodes):
                    fallback_count += 1
                    continue
                stack = [root_idx]
                while stack:
                    nid = stack.pop()
                    if nid in counted_nodes or nid < 0 or nid >= len(nodes):
                        continue
                    counted_nodes.add(nid)
                    node = nodes[nid]
                    if isinstance(node, dict) and isinstance(node.get("children"), list):
                        for child in node["children"]:
                            if isinstance(child, int) and child not in counted_nodes:
                                stack.append(child)
        return len(counted_nodes) + fallback_count

    return 0


def _extract_license_meta(gltf: Dict[str, Any], spec_version: str) -> Dict[str, Any]:
    extensions = gltf.get("extensions")
    if not isinstance(extensions, dict):
        extensions = {}

    if spec_version == "1.0":
        vrm1 = extensions.get("VRMC_vrm")
        meta = vrm1.get("meta") if isinstance(vrm1, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        raw_authors = meta.get("authors")
        authors = [a.strip() for a in raw_authors if isinstance(a, str) and a.strip()] if isinstance(raw_authors, list) else []
        allow_redist = meta.get("allowRedistribution")
        redistribution: Optional[str] = None
        if isinstance(allow_redist, bool):
            redistribution = "allowed" if allow_redist else "disallowed"
        return {
            "title": _clean_opt_str(meta.get("name")),
            "authors": authors,
            "version": _clean_opt_str(meta.get("version")),
            "license_name": _clean_opt_str(meta.get("copyrightInformation")) or "VRM 1.0",
            "license_url": _clean_opt_str(meta.get("licenseUrl")),
            "commercial_usage": _clean_opt_str(meta.get("commercialUsage")),
            "credit_notation": _clean_opt_str(meta.get("creditNotation")),
            "redistribution": redistribution,
            "modification": _clean_opt_str(meta.get("modification")),
            "avatar_permission": _clean_opt_str(meta.get("avatarPermission")),
        }

    if spec_version == "0.0":
        vrm0 = extensions.get("VRM")
        meta = vrm0.get("meta") if isinstance(vrm0, dict) else {}
        if not isinstance(meta, dict):
            meta = {}
        author = _clean_opt_str(meta.get("author"))
        license_name = _clean_opt_str(meta.get("licenseName"))
        redistribution = None
        if license_name and "prohibit" in license_name.lower():
            redistribution = "disallowed"
        return {
            "title": _clean_opt_str(meta.get("title")),
            "authors": [author] if author else [],
            "version": _clean_opt_str(meta.get("version")),
            "license_name": license_name,
            "license_url": _clean_opt_str(meta.get("otherLicenseUrl")) or _clean_opt_str(meta.get("otherPermissionUrl")),
            # VRM 0.0 spec uses the typo 'commercialUssageName'; accept both spellings.
            "commercial_usage": _clean_opt_str(meta.get("commercialUssageName")) or _clean_opt_str(meta.get("commercialUsageName")),
            "credit_notation": _clean_opt_str(meta.get("contactInformation")) or _clean_opt_str(meta.get("reference")),
            "redistribution": redistribution,
            "modification": None,
            "avatar_permission": _clean_opt_str(meta.get("allowedUserName")),
        }

    return {
        "title": None,
        "authors": [],
        "version": None,
        "license_name": None,
        "license_url": None,
        "commercial_usage": None,
        "credit_notation": None,
        "redistribution": None,
        "modification": None,
        "avatar_permission": None,
    }


def _extract_expression_names(gltf: Dict[str, Any], spec_version: str) -> List[str]:
    extensions = gltf.get("extensions")
    if not isinstance(extensions, dict):
        return []
    names: List[str] = []

    if spec_version == "1.0":
        vrm1 = extensions.get("VRMC_vrm")
        exprs = vrm1.get("expressions") if isinstance(vrm1, dict) else None
        if isinstance(exprs, dict):
            for bucket_key in ("preset", "custom"):
                bucket = exprs.get(bucket_key)
                if isinstance(bucket, dict):
                    for key in bucket.keys():
                        if isinstance(key, str) and key.strip():
                            names.append(key.strip())
    elif spec_version == "0.0":
        vrm0 = extensions.get("VRM")
        bsm = vrm0.get("blendShapeMaster") if isinstance(vrm0, dict) else None
        groups = bsm.get("blendShapeGroups") if isinstance(bsm, dict) else None
        if isinstance(groups, list):
            for grp in groups:
                if not isinstance(grp, dict):
                    continue
                for field in ("name", "presetName"):
                    val = grp.get(field)
                    if isinstance(val, str) and val.strip():
                        names.append(val.strip())
    return names


def inspect_vrm_glb_metadata(path: Path) -> Dict[str, Any]:
    """
    Pure-Python (stdlib struct + json) VRM 0.0 / 1.0 GLB metadata inspector.
    Enforces a strict 16 MB ceiling on the GLB JSON chunk length before allocating memory.
    """
    file_path = Path(path)
    with open(file_path, "rb") as f:
        header = f.read(12)
        validate_glb_header(header)

        chunk_hdr = f.read(8)
        if len(chunk_hdr) < 8:
            raise ValueError("Missing GLB JSON chunk header.")
        chunk_len, chunk_type = struct.unpack_from("<II", chunk_hdr, 0)
        if chunk_type != GLB_CHUNK_TYPE_JSON:
            raise ValueError("First GLB chunk is not a JSON chunk.")
        if chunk_len <= 0:
            raise ValueError("GLB JSON chunk is empty.")
        if chunk_len > MAX_GLB_JSON_BYTES:
            raise ValueError(
                f"GLB JSON chunk exceeds {MAX_GLB_JSON_BYTES // (1024 * 1024)} MB safety limit."
            )

        raw_json = f.read(chunk_len)
        if len(raw_json) < chunk_len:
            raise ValueError("Truncated GLB JSON chunk.")

    try:
        decoded = raw_json.rstrip(b"\x00 ").decode("utf-8")
        gltf = json.loads(decoded)
    except Exception as exc:
        raise ValueError(f"Invalid GLB JSON payload: {exc}") from exc

    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON root must be an object.")

    extensions = gltf.get("extensions") if isinstance(gltf.get("extensions"), dict) else {}
    if isinstance(extensions.get("VRMC_vrm"), dict):
        spec_version = "1.0"
    elif isinstance(extensions.get("VRM"), dict):
        spec_version = "0.0"
    else:
        spec_version = "unknown"

    expr_names = _extract_expression_names(gltf, spec_version)
    matched_set = {
        _ARKIT_LOWER_TO_CANONICAL[n.lower()]
        for n in expr_names
        if n.lower() in _ARKIT_LOWER_TO_CANONICAL
    }
    missing_keys = [name for name in ARKIT_52_NAMES if name not in matched_set]
    matched_count = len(matched_set)

    triangles = _count_triangles(gltf)
    materials = len(gltf.get("materials")) if isinstance(gltf.get("materials"), list) else 0
    spring_bones = _count_spring_bones(gltf, spec_version)

    tris_status = "warn" if triangles > BUDGET_TRIS_TARGET[1] else "ok"
    mats_status = "warn" if materials > BUDGET_MATS_TARGET[1] else "ok"
    sb_status = "warn" if spring_bones > BUDGET_SPRING_BONES_TARGET[1] else "ok"
    overall_status = "warn" if "warn" in (tris_status, mats_status, sb_status) else "ok"

    return {
        "spec_version": spec_version,
        "license": _extract_license_meta(gltf, spec_version),
        "arkit52": {
            "matched_count": matched_count,
            "total": len(ARKIT_52_NAMES),
            "has_arkit": matched_count >= 12,
            "missing_keys": missing_keys,
        },
        "budget": {
            "triangles": triangles,
            "materials": materials,
            "spring_bones": spring_bones,
            "triangles_status": tris_status,
            "materials_status": mats_status,
            "spring_bones_status": sb_status,
            "overall_status": overall_status,
        },
    }


def _ensure_model_inspection_cached(entry: Dict[str, Any], fpath: Path) -> bool:
    """Computes and caches inspect_vrm_glb_metadata on the model state entry, invalidated by mtime_ns/size."""
    try:
        stat = fpath.stat()
    except OSError:
        return False

    mtime_ns = int(stat.st_mtime_ns)
    size_bytes = int(stat.st_size)
    if (
        entry.get("inspection_schema_version") == INSPECTION_SCHEMA_VERSION
        and entry.get("inspection_mtime_ns") == mtime_ns
        and entry.get("inspection_bytes") == size_bytes
        and "inspection" in entry
    ):
        return False

    try:
        inspection: Optional[Dict[str, Any]] = inspect_vrm_glb_metadata(fpath)
    except (ValueError, OSError):
        inspection = None

    entry["bytes"] = size_bytes
    entry["inspection"] = inspection
    entry["inspection_mtime_ns"] = mtime_ns
    entry["inspection_bytes"] = size_bytes
    entry["inspection_schema_version"] = INSPECTION_SCHEMA_VERSION
    return True


def normalize_vrma_slot_tag(raw_tag: Optional[str]) -> Optional[str]:
    """Normalizes optional VRMA semantic state tag ('auto'/None -> None, else validated slot)."""
    clean = (raw_tag or "").strip().lower()
    if not clean or clean == "auto":
        return None
    if clean not in VALID_VRMA_SLOT_TAGS:
        allowed = ", ".join(["auto", *sorted(VALID_VRMA_SLOT_TAGS)])
        raise ValueError(f"Invalid VRMA slot tag '{raw_tag}'. Expected one of: {allowed}.")
    return clean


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
        fpath = resolve_vrm_asset_file(kind, fname)
        if kind == "models" and fpath:
            if _ensure_model_inspection_cached(entry, fpath):
                dirty = True
        descriptor: Dict[str, Any] = {
            "id": aid,
            "kind": kind,
            "filename": fname,
            "display_name": str(entry.get("display_name") or fname),
            "bytes": int(entry.get("bytes") or 0),
            "updated_at": int(entry.get("updated_at") or 0),
            "url": f"/api/assets/vrm/{kind}/{fname}?v={revision}",
        }
        if kind == "models":
            descriptor["inspection"] = entry.get("inspection")
        else:
            raw_slot = entry.get("slot_tag")
            descriptor["slot_tag"] = raw_slot if raw_slot in VALID_VRMA_SLOT_TAGS else None
        items.append(descriptor)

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


def set_vrma_clip_tag(asset_id: str, slot_tag: Optional[str]) -> Dict[str, Any]:
    """Persists an optional semantic slot tag ('auto' -> None, or idle/listening/thinking/speaking/happy/tsundere/crossed_arms) on a .vrma clip."""
    clean_id = (asset_id or "").strip().lower()
    if not _SAFE_ASSET_ID_RE.fullmatch(clean_id):
        raise ValueError("Invalid VRMA asset id.")
    normalized_tag = normalize_vrma_slot_tag(slot_tag)

    state = _read_state()
    animations, _ = _build_asset_list(state, "animations")
    if clean_id not in {a["id"] for a in animations}:
        raise FileNotFoundError(f"VRMA animation not found: {clean_id}")

    entry = state.setdefault("animations", {}).get(clean_id)
    if not isinstance(entry, dict):
        raise FileNotFoundError(f"VRMA animation not found: {clean_id}")

    if normalized_tag is None:
        entry.pop("slot_tag", None)
    else:
        entry["slot_tag"] = normalized_tag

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
