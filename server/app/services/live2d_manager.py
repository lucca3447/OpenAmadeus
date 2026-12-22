"""Local storage manager for user-imported Live2D runtime & model packages (DATA_DIR/avatars/live2d)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

from app.core import config

MOC3_MAGIC = b"MOC3"

MAX_RUNTIME_JS_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_SDK_ZIP_BYTES = 100 * 1024 * 1024  # 100 MB (official CubismSdkForWeb-*.zip)

# Accommodates large high-res Live2D packs like Kurisu-08-Undertone.zip (~160 MB compressed)
MAX_MODEL_ZIP_BYTES = 300 * 1024 * 1024  # 300 MB compressed
MAX_MODEL_UNCOMPRESSED_BYTES = 600 * 1024 * 1024  # 600 MB total uncompressed
MAX_MODEL_SINGLE_FILE_BYTES = 120 * 1024 * 1024  # 120 MB single asset
MAX_MODEL_FILES = 600
MAX_ZIP_BOMB_RATIO = 100.0
ZIP_BOMB_MIN_BYTES = 10 * 1024 * 1024  # Only enforce ratio guard above 10 MB decompressed

_SAFE_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")

# Verified official Cubism SDK for Web archive hashes (SHA-256)
KNOWN_CUBISM_SDK_ZIP_HASHES: Dict[str, str] = {
    "67064a7fb1812cf502f5c4a03bfe12cc638c75a621bb4acf06bb28763df06ba0": "CubismSdkForWeb-5-r.5",
    "d78904d908bd232b800219e01732e4ea2f0562b5e9f35a2670742a1c16d22942": "CubismSdkForWeb-5-r.4",
}

# Verified official live2dcubismcore.min.js hashes (SHA-256)
KNOWN_CUBISM_CORE_JS_HASHES: Dict[str, str] = {
    "25ae938cb4fe282ce189b357bcc97e603d1e1f7ec78bf04150d401c23cdc792f": "Cubism Core Web (Official)",
}

# Strict Live2D asset allowlist (compound JSON suffixes + binary/image assets)
ALLOWED_LIVE2D_JSON_SUFFIXES: Tuple[str, ...] = (
    ".model3.json",
    ".physics3.json",
    ".pose3.json",
    ".exp3.json",
    ".motion3.json",
    ".cdi3.json",
    ".userdata3.json",
    ".vtube.json",
)
ALLOWED_LIVE2D_SIMPLE_EXTENSIONS = frozenset({".moc3", ".png", ".jpg", ".jpeg", ".webp"})

# Explicitly blocked active web/script/executable extensions (hard-reject entire ZIP)
BLOCKED_LIVE2D_EXTENSIONS = frozenset(
    {
        ".html",
        ".htm",
        ".xhtml",
        ".svg",
        ".svgz",
        ".js",
        ".mjs",
        ".cjs",
        ".jsx",
        ".ts",
        ".tsx",
        ".wasm",
        ".css",
        ".xml",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bat",
        ".cmd",
        ".ps1",
        ".sh",
        ".py",
        ".php",
        ".rb",
        ".jar",
        ".msi",
        ".vbs",
        ".scr",
        ".com",
        ".pif",
    }
)

# Editable editor sources that should be ignored (and explained if no compiled model3.json exists)
EDITABLE_SOURCE_EXTENSIONS = frozenset({".cmo3", ".can3", ".psd"})

# Benign documentation/OS metadata skipped without writing to disk
IGNORED_METADATA_EXTENSIONS = frozenset({".txt", ".md", ".url", ".pdf", ".ico", ".log"})
IGNORED_METADATA_FILENAMES = frozenset({".ds_store", "thumbs.db", "desktop.ini", "license", "readme"})

LIVE2D_ASSET_SECURITY_HEADERS: Dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}

_MEDIA_TYPES: Dict[str, str] = {
    ".json": "application/json; charset=utf-8",
    ".moc3": "application/octet-stream",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class UnverifiedRuntimeHashError(ValueError):
    """Raised when an uploaded live2dcubismcore.min.js hash is not in the verified allowlist."""

    def __init__(self, sha256: str, message: str):
        super().__init__(message)
        self.sha256 = sha256


class RuntimeTamperedError(ValueError):
    """Raised when the on-disk Live2D runtime fails SHA-256 verification before serving."""


def _root_dir() -> Path:
    return config.LIVE2D_AVATARS_DIR


def _state_path() -> Path:
    return _root_dir() / "state.json"


def _runtime_dir() -> Path:
    d = _root_dir() / "runtime"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _runtime_file_path() -> Path:
    return _runtime_dir() / "live2dcubismcore.min.js"


def _models_dir() -> Path:
    d = _root_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_state() -> Dict[str, Any]:
    path = _state_path()
    default: Dict[str, Any] = {
        "runtime": None,
        "active_model_id": None,
        "revision": 1,
        "models": {},
    }
    if not path.is_file():
        return default
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default
        return {
            "runtime": raw.get("runtime") if isinstance(raw.get("runtime"), dict) else None,
            "active_model_id": raw.get("active_model_id") or None,
            "revision": max(1, int(raw.get("revision", 1))),
            "models": raw.get("models") if isinstance(raw.get("models"), dict) else {},
        }
    except Exception:
        return default


def _write_state(state: Dict[str, Any]) -> None:
    root = _root_dir()
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_state_path())


def _make_safe_model_id(display_name: str) -> str:
    stem = Path(display_name).stem.lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_-")[:48]
    if not slug:
        slug = "live2d_model"
    digest = hashlib.sha1(f"{display_name}:{time.time_ns()}".encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def is_allowed_live2d_filename(filename: str) -> bool:
    lower = (filename or "").lower()
    if any(lower.endswith(s) for s in ALLOWED_LIVE2D_JSON_SUFFIXES):
        return True
    ext = Path(lower).suffix
    return ext in ALLOWED_LIVE2D_SIMPLE_EXTENSIONS


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        return True
    # Reject special Unix devices/FIFOs as well
    if mode in (stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFSOCK):
        return True
    return False


def _sanitize_zip_member_path(raw_name: str) -> Optional[PurePosixPath]:
    """
    Validates a ZIP member path against traversal, absolute paths, drive letters, and null bytes.
    Returns None for empty/directory-only or __MACOSX metadata paths.
    """
    if not raw_name or "\x00" in raw_name:
        raise ValueError("Invalid ZIP entry path (null byte or empty).")
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
        raise ValueError(f"Blocked absolute path in ZIP archive: {raw_name}")
    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        raise ValueError(f"Blocked path traversal in ZIP archive: {raw_name}")
    if parts[0] == "__MACOSX":
        return None
    return PurePosixPath(*parts)


def validate_runtime_js_bytes(raw: bytes) -> None:
    """Validates that uploaded bytes look like a valid live2dcubismcore JS runtime (not HTML/SVG/binary)."""
    if not raw:
        raise ValueError("Uploaded Live2D runtime file is empty.")
    if len(raw) > MAX_RUNTIME_JS_BYTES:
        raise ValueError(f"Live2D runtime exceeds {MAX_RUNTIME_JS_BYTES // (1024 * 1024)} MB safety limit.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Live2D runtime must be a valid UTF-8 JavaScript file.") from exc
    head = text.lstrip()[:128].lower()
    if head.startswith(("<!doctype", "<html", "<svg", "<?xml")):
        raise ValueError("Blocked HTML/XML/SVG content uploaded as Live2D runtime.")
    if "Live2DCubismCore" not in text and "csmGetVersion" not in text:
        raise ValueError(
            "File does not appear to be Live2D Cubism Core (missing Live2DCubismCore / csmGetVersion markers)."
        )


def classify_runtime_upload(raw_name: str) -> Tuple[str, str, int]:
    """Classifies runtime upload as 'js' (.js) or 'sdk_zip' (.zip) with display name and byte cap."""
    decoded = unquote((raw_name or "").strip())
    leaf = Path(decoded.replace("\\", "/")).name.strip()
    if not leaf:
        raise ValueError("Missing filename for Live2D runtime upload.")
    ext = Path(leaf).suffix.lower()
    if ext == ".js":
        return "js", leaf, MAX_RUNTIME_JS_BYTES
    if ext == ".zip":
        return "sdk_zip", leaf, MAX_SDK_ZIP_BYTES
    raise ValueError("Upload live2dcubismcore.min.js or the official CubismSdkForWeb-*.zip archive.")


def _extract_core_js_from_sdk_zip(zip_path: Path) -> bytes:
    """Safely extracts Core/live2dcubismcore.min.js from an official CubismSdkForWeb-*.zip archive."""
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Uploaded file is not a valid ZIP archive.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidate: Optional[zipfile.ZipInfo] = None
        for info in zf.infolist():
            if info.is_dir():
                continue
            if _is_zip_symlink(info):
                continue
            rel = _sanitize_zip_member_path(info.filename)
            if rel is None:
                continue
            posix_lower = rel.as_posix().lower()
            if posix_lower.endswith("/core/live2dcubismcore.min.js") or posix_lower == "core/live2dcubismcore.min.js":
                candidate = info
                break
            if rel.name.lower() == "live2dcubismcore.min.js" and candidate is None:
                candidate = info
        if candidate is None:
            raise ValueError(
                "Could not find Core/live2dcubismcore.min.js inside the uploaded Cubism SDK ZIP."
            )
        buf = bytearray()
        with zf.open(candidate, "r") as src:
            while True:
                chunk = src.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_RUNTIME_JS_BYTES:
                    raise ValueError("Extracted live2dcubismcore.min.js exceeds 5 MB safety limit.")
        return bytes(buf)


def register_runtime_upload(
    upload_kind: str,
    temp_path: Path,
    display_name: str,
    *,
    allow_unverified: bool = False,
    runtime_kind: str = "cubism_core",
) -> Dict[str, Any]:
    """
    Validates SHA-256 and persists the local Live2D runtime under DATA_DIR/avatars/live2d/runtime/.
    Fail-closed by default for unknown hashes unless `allow_unverified=True`.
    """
    if runtime_kind not in ("cubism_core", "purism_core"):
        raise ValueError(f"Unsupported Live2D runtime kind: {runtime_kind}")

    verified_label: Optional[str] = None
    source_zip_sha256: Optional[str] = None

    if upload_kind == "sdk_zip":
        zip_hasher = hashlib.sha256()
        with open(temp_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                zip_hasher.update(chunk)
        source_zip_sha256 = zip_hasher.hexdigest().lower()
        verified_label = KNOWN_CUBISM_SDK_ZIP_HASHES.get(source_zip_sha256)
        raw_js = _extract_core_js_from_sdk_zip(temp_path)
    elif upload_kind == "js":
        raw_js = temp_path.read_bytes()
    else:
        raise ValueError(f"Unsupported runtime upload kind: {upload_kind}")

    validate_runtime_js_bytes(raw_js)
    js_sha256 = hashlib.sha256(raw_js).hexdigest().lower()

    if verified_label is None:
        verified_label = KNOWN_CUBISM_CORE_JS_HASHES.get(js_sha256)

    if verified_label is not None:
        verification_status = "verified"
    elif allow_unverified:
        verification_status = "user_trusted"
    else:
        raise UnverifiedRuntimeHashError(
            js_sha256,
            (
                "SHA-256 of live2dcubismcore.min.js is not in the verified official allowlist. "
                "Verify the hash against your official Live2D Cubism SDK download and confirm explicitly to trust it."
            ),
        )

    dest = _runtime_file_path()
    tmp_dest = dest.with_suffix(".js.tmp")
    tmp_dest.write_bytes(raw_js)
    tmp_dest.replace(dest)

    state = _read_state()
    state["runtime"] = {
        "filename": "live2dcubismcore.min.js",
        "display_name": display_name,
        "runtime_kind": runtime_kind,
        "sha256": js_sha256,
        "source_zip_sha256": source_zip_sha256,
        "verification_status": verification_status,
        "sdk_label": verified_label,
        "bytes": len(raw_js),
        "imported_at": int(time.time()),
    }
    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)

    return {
        "ok": True,
        "runtime": state["runtime"],
        "status": get_live2d_status(),
    }


def delete_runtime() -> Dict[str, Any]:
    dest = _runtime_file_path()
    if dest.exists():
        dest.unlink()
    state = _read_state()
    state["runtime"] = None
    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)
    return get_live2d_status()


def verify_and_read_runtime() -> Tuple[bytes, Dict[str, Any]]:
    """
    Re-computes SHA-256 of the on-disk runtime before serving and rejects tampering or untrusted state.
    """
    state = _read_state()
    meta = state.get("runtime")
    dest = _runtime_file_path()
    if not isinstance(meta, dict) or not dest.is_file():
        raise FileNotFoundError("Live2D runtime (live2dcubismcore.min.js) is not installed.")
    if dest.is_symlink():
        raise RuntimeTamperedError("Live2D runtime path cannot be a symlink.")

    expected_sha = str(meta.get("sha256") or "").lower()
    verification_status = str(meta.get("verification_status") or "")
    raw = dest.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest().lower()

    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeTamperedError(
            "Live2D runtime integrity check failed: on-disk SHA-256 does not match registered hash."
        )
    if verification_status not in ("verified", "user_trusted"):
        raise RuntimeTamperedError("Live2D runtime is not trusted.")
    if verification_status == "verified":
        # Verified entries must match either known JS hash or came from a verified official SDK zip
        source_zip_sha = str(meta.get("source_zip_sha256") or "").lower()
        if actual_sha not in KNOWN_CUBISM_CORE_JS_HASHES and source_zip_sha not in KNOWN_CUBISM_SDK_ZIP_HASHES:
            raise RuntimeTamperedError("Verified Live2D runtime hash is no longer in allowlist.")

    return raw, meta


def _validate_relative_model_ref(ref: str, model_dir: Path, extract_root: Path) -> Path:
    """Validates a relative asset path declared inside .model3.json FileReferences."""
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("Empty asset reference in .model3.json.")
    clean = ref.strip().replace("\\", "/")
    if "\x00" in clean:
        raise ValueError("Null byte in .model3.json asset reference.")
    if clean.startswith("/") or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", clean):
        raise ValueError(f"Blocked non-relative path in .model3.json: {ref}")
    parts = [p for p in clean.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Blocked path traversal in .model3.json: {ref}")

    resolved_root = extract_root.resolve()
    target = (model_dir / Path(*parts)).resolve()
    if not target.is_relative_to(resolved_root):
        raise ValueError(f"Asset reference escapes model root in .model3.json: {ref}")
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Referenced asset not found in package: {ref}")
    if not is_allowed_live2d_filename(target.name):
        raise ValueError(f"Referenced asset has disallowed extension: {ref}")
    return target


def _inspect_and_validate_model3(model3_path: Path, extract_root: Path) -> Dict[str, Any]:
    """
    Parses and validates a .model3.json file and every referenced asset inside `extract_root`.
    Returns normalized metadata for the entry.
    """
    try:
        data = json.loads(model3_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in {model3_path.name}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {model3_path.name}.")
    refs = data.get("FileReferences")
    if not isinstance(refs, dict):
        raise ValueError(f"Missing FileReferences object in {model3_path.name}.")

    model_dir = model3_path.parent
    moc_ref = refs.get("Moc")
    if not isinstance(moc_ref, str) or not moc_ref.lower().endswith(".moc3"):
        raise ValueError(f"Missing or invalid FileReferences.Moc in {model3_path.name}.")
    moc_path = _validate_relative_model_ref(moc_ref, model_dir, extract_root)

    header = moc_path.read_bytes()[:8]
    if len(header) < 5 or header[:4] != MOC3_MAGIC:
        raise ValueError(f"Invalid .moc3 binary header in {moc_path.name} (expected 'MOC3').")
    moc_version = int(header[4])

    textures = refs.get("Textures")
    if not isinstance(textures, list) or len(textures) == 0:
        raise ValueError(f"Missing FileReferences.Textures in {model3_path.name}.")
    for tex in textures:
        _validate_relative_model_ref(str(tex), model_dir, extract_root)

    has_physics = False
    for opt_key in ("Physics", "Pose", "DisplayInfo", "UserData"):
        val = refs.get(opt_key)
        if isinstance(val, str) and val.strip():
            _validate_relative_model_ref(val, model_dir, extract_root)
            if opt_key == "Physics":
                has_physics = True

    expression_names: List[str] = []
    expressions = refs.get("Expressions")
    if isinstance(expressions, list):
        for expr in expressions:
            if isinstance(expr, dict) and isinstance(expr.get("File"), str) and expr["File"].strip():
                _validate_relative_model_ref(expr["File"], model_dir, extract_root)
                name = str(expr.get("Name") or Path(expr["File"]).stem).strip()
                if name:
                    expression_names.append(name)

    motion_groups: Dict[str, int] = {}
    motions = refs.get("Motions")
    if isinstance(motions, dict):
        for group_name, entries in motions.items():
            if not isinstance(entries, list):
                continue
            count = 0
            for item in entries:
                if isinstance(item, dict) and isinstance(item.get("File"), str) and item["File"].strip():
                    _validate_relative_model_ref(item["File"], model_dir, extract_root)
                    count += 1
            if count > 0:
                motion_groups[str(group_name)] = count

    hit_areas: List[str] = []
    raw_hits = data.get("HitAreas")
    if isinstance(raw_hits, list):
        for area in raw_hits:
            if isinstance(area, dict):
                name = str(area.get("Name") or area.get("Id") or "").strip()
                if name:
                    hit_areas.append(name)

    rel_model_file = model3_path.resolve().relative_to(extract_root.resolve()).as_posix()
    entry_name = model3_path.name[: -len(".model3.json")] if model3_path.name.lower().endswith(".model3.json") else model3_path.stem
    return {
        "model_file": rel_model_file,
        "name": entry_name,
        "moc_version": moc_version,
        "texture_count": len(textures),
        "has_physics": has_physics,
        "expressions": expression_names,
        "motion_groups": motion_groups,
        "motion_count": sum(motion_groups.values()),
        "hit_areas": hit_areas,
    }


def extract_and_register_model_zip(zip_path: Path, raw_filename: str) -> Dict[str, Any]:
    """
    Hardened manual extraction of a Live2D .zip package into DATA_DIR/avatars/live2d/models/{model_id}/.
    Enforces zip-slip, symlink, zip-bomb, strict extension allowlist, and .model3.json path validation.
    """
    decoded = unquote((raw_filename or "").strip())
    display_name = Path(decoded.replace("\\", "/")).name.strip() or "live2d_model.zip"
    if Path(display_name).suffix.lower() != ".zip":
        raise ValueError("Live2D models must be uploaded as a .zip package.")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Uploaded file is not a valid ZIP archive.")

    model_id = _make_safe_model_id(display_name)
    models_root = _models_dir()
    staging_dir = models_root / f".staging_{model_id}"
    final_dir = models_root / model_id

    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)
    resolved_staging = staging_dir.resolve()

    total_uncompressed = 0
    extracted_files = 0
    saw_editable_sources = False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if _is_zip_symlink(info):
                    raise ValueError(f"Blocked symlink or special file inside ZIP: {info.filename}")

                rel_posix = _sanitize_zip_member_path(info.filename)
                if rel_posix is None:
                    continue

                leaf_lower = rel_posix.name.lower()
                ext = Path(leaf_lower).suffix

                if ext in BLOCKED_LIVE2D_EXTENSIONS:
                    raise ValueError(f"Blocked disallowed file type '{ext}' in Live2D package: {rel_posix.as_posix()}")

                if ext in EDITABLE_SOURCE_EXTENSIONS:
                    saw_editable_sources = True
                    continue

                if leaf_lower in IGNORED_METADATA_FILENAMES or ext in IGNORED_METADATA_EXTENSIONS:
                    continue

                if not is_allowed_live2d_filename(leaf_lower):
                    raise ValueError(
                        f"Unsupported file extension in Live2D package: {rel_posix.as_posix()}"
                    )

                extracted_files += 1
                if extracted_files > MAX_MODEL_FILES:
                    raise ValueError(f"ZIP exceeds maximum allowed file count ({MAX_MODEL_FILES}).")

                dest_path = (resolved_staging / Path(*rel_posix.parts)).resolve()
                if not dest_path.is_relative_to(resolved_staging):
                    raise ValueError(f"Blocked path traversal in ZIP: {info.filename}")
                dest_path.parent.mkdir(parents=True, exist_ok=True)

                file_written = 0
                with zf.open(info, "r") as src, open(dest_path, "wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        file_written += len(chunk)
                        total_uncompressed += len(chunk)
                        if file_written > MAX_MODEL_SINGLE_FILE_BYTES:
                            raise ValueError(
                                f"File '{rel_posix.name}' exceeds {MAX_MODEL_SINGLE_FILE_BYTES // (1024 * 1024)} MB limit."
                            )
                        if total_uncompressed > MAX_MODEL_UNCOMPRESSED_BYTES:
                            raise ValueError(
                                f"Uncompressed ZIP size exceeds {MAX_MODEL_UNCOMPRESSED_BYTES // (1024 * 1024)} MB safety limit."
                            )
                        if file_written > ZIP_BOMB_MIN_BYTES:
                            ratio = file_written / max(1, info.compress_size)
                            if ratio > MAX_ZIP_BOMB_RATIO:
                                raise ValueError("Blocked suspected zip-bomb (abnormal compression ratio).")
                        dst.write(chunk)

        # Discover all .model3.json files deterministically (shallowest first, then lexicographic)
        found_model3 = sorted(
            [p for p in resolved_staging.rglob("*") if p.is_file() and p.name.lower().endswith(".model3.json")],
            key=lambda p: (len(p.relative_to(resolved_staging).parts), p.relative_to(resolved_staging).as_posix().lower()),
        )
        if not found_model3:
            if saw_editable_sources:
                raise ValueError(
                    "This archive appears to be an editable Live2D source pack (.cmo3/.psd) without a compiled "
                    ".model3.json/.moc3. Please import the compiled runtime ZIP instead."
                )
            raise ValueError("No valid .model3.json file found in the uploaded ZIP archive.")

        valid_entries: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None
        for m3 in found_model3:
            try:
                valid_entries.append(_inspect_and_validate_model3(m3, resolved_staging))
            except ValueError as exc:
                last_err = exc
                # If the archive only contains one .model3.json, surface its exact validation error
                if len(found_model3) == 1:
                    raise

        if not valid_entries:
            raise ValueError(f"No valid .model3.json entry passed validation: {last_err}")

        staging_dir.replace(final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.rmtree(final_dir, ignore_errors=True)
        raise

    primary = valid_entries[0]
    state = _read_state()
    record: Dict[str, Any] = {
        "id": model_id,
        "display_name": display_name,
        "bytes": total_uncompressed,
        "file_count": extracted_files,
        "active_model_file": primary["model_file"],
        "entries": valid_entries,
        "moc_version": primary["moc_version"],
        "has_physics": primary["has_physics"],
        "expression_count": len(primary["expressions"]),
        "motion_count": primary["motion_count"],
        "hit_areas": primary["hit_areas"],
        "imported_at": int(time.time()),
    }
    state["models"][model_id] = record
    state["active_model_id"] = model_id
    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)

    return {
        "ok": True,
        "model": _serialize_model_record(model_id, record, state["revision"]),
        "status": get_live2d_status(),
    }


def _serialize_model_record(model_id: str, meta: Dict[str, Any], revision: int) -> Dict[str, Any]:
    active_file = str(meta.get("active_model_file") or "")
    entries = meta.get("entries") if isinstance(meta.get("entries"), list) else []
    active_entry = next((e for e in entries if e.get("model_file") == active_file), entries[0] if entries else {})
    return {
        "id": model_id,
        "display_name": str(meta.get("display_name") or model_id),
        "bytes": int(meta.get("bytes") or 0),
        "file_count": int(meta.get("file_count") or 0),
        "active_model_file": active_entry.get("model_file") or active_file,
        "model_url": (
            f"/api/assets/live2d/{model_id}/{active_entry.get('model_file') or active_file}?v={revision}"
            if (active_entry.get("model_file") or active_file)
            else None
        ),
        "entries": entries,
        "moc_version": int(active_entry.get("moc_version") or meta.get("moc_version") or 0),
        "has_physics": bool(active_entry.get("has_physics", meta.get("has_physics", False))),
        "expressions": active_entry.get("expressions") or [],
        "motion_groups": active_entry.get("motion_groups") or {},
        "motion_count": int(active_entry.get("motion_count") or meta.get("motion_count") or 0),
        "hit_areas": active_entry.get("hit_areas") or meta.get("hit_areas") or [],
        "imported_at": int(meta.get("imported_at") or 0),
    }


def get_live2d_status() -> Dict[str, Any]:
    state = _read_state()
    revision = int(state.get("revision", 1))
    models_root = _models_dir()

    # Verify runtime file still exists on disk
    runtime_meta = state.get("runtime")
    runtime_exists = isinstance(runtime_meta, dict) and _runtime_file_path().is_file()
    runtime_info = (
        {
            "installed": True,
            "runtime_kind": str(runtime_meta.get("runtime_kind") or "cubism_core"),
            "display_name": str(runtime_meta.get("display_name") or "live2dcubismcore.min.js"),
            "sha256": str(runtime_meta.get("sha256") or ""),
            "verification_status": str(runtime_meta.get("verification_status") or "unverified"),
            "sdk_label": runtime_meta.get("sdk_label"),
            "bytes": int(runtime_meta.get("bytes") or 0),
            "imported_at": int(runtime_meta.get("imported_at") or 0),
            "url": f"/api/avatars/live2d/runtime?v={revision}",
        }
        if runtime_exists
        else {
            "installed": False,
            "runtime_kind": "cubism_core",
            "display_name": None,
            "sha256": None,
            "verification_status": "missing",
            "sdk_label": None,
            "bytes": 0,
            "imported_at": 0,
            "url": None,
        }
    )

    items: List[Dict[str, Any]] = []
    dirty = False
    models_map = state.get("models") or {}
    for model_id, meta in list(models_map.items()):
        if not isinstance(meta, dict):
            del models_map[model_id]
            dirty = True
            continue
        model_dir = models_root / model_id
        if not model_dir.is_dir():
            del models_map[model_id]
            dirty = True
            continue
        items.append(_serialize_model_record(model_id, meta, revision))

    items.sort(key=lambda x: (-x["imported_at"], x["id"]))
    active_model_id = state.get("active_model_id")
    if active_model_id and active_model_id not in models_map:
        active_model_id = items[0]["id"] if items else None
        state["active_model_id"] = active_model_id
        dirty = True

    if dirty:
        _write_state(state)

    active_model = next((m for m in items if m["id"] == active_model_id), None)

    return {
        "revision": revision,
        "runtime": runtime_info,
        "supported_runtime_kinds": ["cubism_core", "purism_core"],
        "active_model_id": active_model_id,
        "active_model": active_model,
        "models": items,
        "storage_dir": str(_root_dir()),
        "limits": {
            "max_zip_mb": MAX_MODEL_ZIP_BYTES // (1024 * 1024),
            "max_uncompressed_mb": MAX_MODEL_UNCOMPRESSED_BYTES // (1024 * 1024),
            "max_files": MAX_MODEL_FILES,
        },
    }


def set_active_live2d_model(model_id: Optional[str], model_file: Optional[str] = None) -> Dict[str, Any]:
    state = _read_state()
    if model_id is None:
        state["active_model_id"] = None
    else:
        if not _SAFE_MODEL_ID_RE.match(model_id) or model_id not in state["models"]:
            raise ValueError(f"Live2D model '{model_id}' is not installed.")
        state["active_model_id"] = model_id
        if model_file is not None:
            record = state["models"][model_id]
            entries = record.get("entries") or []
            if not any(e.get("model_file") == model_file for e in entries):
                raise ValueError(f"Model entry '{model_file}' not found in package '{model_id}'.")
            record["active_model_file"] = model_file

    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)
    return get_live2d_status()


def delete_live2d_model(model_id: str) -> Dict[str, Any]:
    if not _SAFE_MODEL_ID_RE.match(model_id):
        raise ValueError(f"Invalid Live2D model ID: {model_id}")
    state = _read_state()
    if model_id not in state["models"]:
        raise FileNotFoundError(f"Live2D model '{model_id}' not found.")

    model_dir = (_models_dir() / model_id).resolve()
    if model_dir.is_relative_to(_models_dir().resolve()) and model_dir.exists():
        shutil.rmtree(model_dir, ignore_errors=True)

    del state["models"][model_id]
    if state.get("active_model_id") == model_id:
        remaining = list(state["models"].keys())
        state["active_model_id"] = remaining[0] if remaining else None
    state["revision"] = int(state.get("revision", 1)) + 1
    _write_state(state)
    return get_live2d_status()


def resolve_live2d_asset_file(model_id: str, rel_path: str) -> Tuple[Optional[Path], str]:
    """Resolves a single allowlisted Live2D asset file safely inside DATA_DIR/avatars/live2d/models/{model_id}/."""
    if not _SAFE_MODEL_ID_RE.match(model_id or ""):
        return None, "application/octet-stream"
    clean = unquote(rel_path or "").replace("\\", "/").lstrip("/")
    if not clean or "\x00" in clean:
        return None, "application/octet-stream"
    parts = [p for p in clean.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return None, "application/octet-stream"

    model_root = (_models_dir() / model_id).resolve()
    if not model_root.is_dir():
        return None, "application/octet-stream"

    target = (model_root / Path(*parts)).resolve()
    if not target.is_relative_to(model_root):
        return None, "application/octet-stream"
    if target.is_symlink() or not target.is_file():
        return None, "application/octet-stream"
    if not is_allowed_live2d_filename(target.name):
        return None, "application/octet-stream"

    ext = target.suffix.lower()
    media_type = _MEDIA_TYPES.get(ext, "application/octet-stream")
    return target, media_type
