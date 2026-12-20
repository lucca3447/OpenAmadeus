import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import HTTPException
from app.core import config
from app.core.config import DEFAULT_PERSONA_ID, PERSONA_ALIASES, PERSONAS_DIR

_SAFE_PERSONA_ID = re.compile(r"^[a-zA-Z0-9_-]+$")
CANONICAL_PERSONA_IDS = ("amadeus_kurisu", "makise_kurisu", "amadeus_real")
_PREFERRED_ORDER = CANONICAL_PERSONA_IDS
PROTECTED_PERSONA_IDS = frozenset((*CANONICAL_PERSONA_IDS, *PERSONA_ALIASES.keys()))

# Optional override for tests; defaults dynamically to config.DATA_DIR / "personas"
CUSTOM_PERSONAS_DIR: Optional[Path] = None


def get_custom_personas_dir() -> Path:
    if CUSTOM_PERSONAS_DIR is not None:
        return CUSTOM_PERSONAS_DIR
    return config.DATA_DIR / "personas"


def resolve_persona_id(persona_id: Optional[str]) -> str:
    raw = (persona_id or "").strip()
    if not raw:
        return DEFAULT_PERSONA_ID
    return PERSONA_ALIASES.get(raw, raw)


def is_canonical_persona(persona_id: Optional[str]) -> bool:
    raw = (persona_id or "").strip()
    if not raw:
        return False
    resolved = resolve_persona_id(raw)
    return raw in PROTECTED_PERSONA_IDS or resolved in PROTECTED_PERSONA_IDS


def _persona_file_path(persona_id: str, base_dir: Optional[Path] = None) -> Path:
    if not _SAFE_PERSONA_ID.fullmatch(persona_id or ""):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    root = (base_dir if base_dir is not None else PERSONAS_DIR).resolve()
    file_path = (root / f"{persona_id}.json").resolve()
    if not file_path.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid persona path.")
    return file_path


def _custom_persona_path(persona_id: str, suffix: str = ".json") -> Path:
    if not _SAFE_PERSONA_ID.fullmatch(persona_id or ""):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    root = get_custom_personas_dir().resolve()
    file_path = (root / f"{persona_id}{suffix}").resolve()
    if not file_path.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid persona path.")
    return file_path


def _invalidate_lore_cache(persona_id: str) -> None:
    from app.services.llm.prompts import invalidate_persona_lore_cache

    invalidate_persona_lore_cache(persona_id)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}_", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def build_persona_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(data.get("id") or "")
    is_canonical = is_canonical_persona(pid) or not bool(data.get("isCustom"))
    is_custom = bool(data.get("isCustom")) and not is_canonical
    has_avatar = bool(data.get("hasAvatar"))
    if is_custom and not has_avatar:
        try:
            has_avatar = _custom_persona_path(pid, ".png").is_file()
        except HTTPException:
            has_avatar = False
    return {
        "id": pid,
        "name": data.get("name", pid),
        "codeName": data.get("codeName", data.get("name", pid)),
        "title": data.get("title", ""),
        "affiliation": data.get("affiliation", ""),
        "description": data.get("description", ""),
        "descriptions": data.get("descriptions") or {},
        "canonScope": data.get("canonScope", "custom_card" if is_custom else "amadeus_sg0"),
        "avatarPrefix": data.get("avatarPrefix", "CRS_JLD_"),
        "isDefault": pid == DEFAULT_PERSONA_ID,
        "isCanonical": is_canonical,
        "isCustom": is_custom,
        "hasAvatar": has_avatar,
        "lorebookCount": len(data.get("lorebook") or []),
        **({"cardSpec": data["cardSpec"]} if data.get("cardSpec") else {}),
    }


def load_persona(persona_id: Optional[str] = None) -> Dict[str, Any]:
    resolved = resolve_persona_id(persona_id)
    file_path = _persona_file_path(resolved)
    if file_path.is_file():
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["id"] = data.get("id") or resolved
        data["isCanonical"] = True
        data["isCustom"] = False
        return data

    # Custom personas live strictly in DATA_DIR/personas and can never shadow canonical IDs
    if not is_canonical_persona(resolved):
        custom_path = _custom_persona_path(resolved, ".json")
        if custom_path.is_file():
            with open(custom_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["id"] = resolved
            data["isCanonical"] = False
            data["isCustom"] = True
            data["hasAvatar"] = _custom_persona_path(resolved, ".png").is_file()
            return data

    # Graceful fallback if legacy id was requested before new files exist
    if persona_id and persona_id != resolved:
        legacy_path = _persona_file_path(persona_id)
        if legacy_path.is_file():
            with open(legacy_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("id", persona_id)
                data["isCanonical"] = True
                data["isCustom"] = False
                return data
    raise HTTPException(status_code=404, detail=f"Persona '{resolved}' not found.")


def list_persona_files() -> List[Dict[str, Any]]:
    """Loads all active canonical and custom persona JSON files with the 3 canonical personas always first."""
    canonical_loaded: Dict[str, Dict[str, Any]] = {}
    base_dir = PERSONAS_DIR.resolve()
    if base_dir.is_dir():
        for path in sorted(base_dir.glob("*.json")):
            pid = path.stem
            if pid in PERSONA_ALIASES:
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("hidden") or data.get("legacyAlias"):
                    continue
                data["id"] = data.get("id") or pid
                data["isCanonical"] = True
                data["isCustom"] = False
                canonical_loaded[data["id"]] = data
            except Exception:
                continue

    custom_loaded: Dict[str, Dict[str, Any]] = {}
    custom_dir = get_custom_personas_dir().resolve()
    if custom_dir.is_dir():
        for path in sorted(custom_dir.glob("*.json")):
            pid = path.stem
            if not _SAFE_PERSONA_ID.fullmatch(pid):
                continue
            if is_canonical_persona(pid) or pid in canonical_loaded:
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or data.get("hidden") or data.get("legacyAlias"):
                    continue
                data["id"] = pid
                data["isCanonical"] = False
                data["isCustom"] = True
                data["hasAvatar"] = (custom_dir / f"{pid}.png").is_file()
                custom_loaded[pid] = data
            except Exception:
                continue

    ordered: List[Dict[str, Any]] = []
    for pid in _PREFERRED_ORDER:
        if pid in canonical_loaded:
            ordered.append(canonical_loaded.pop(pid))
    for pid in sorted(canonical_loaded):
        ordered.append(canonical_loaded[pid])
    for pid in sorted(custom_loaded):
        ordered.append(custom_loaded[pid])
    return ordered


def list_personas() -> List[Dict[str, Any]]:
    """Returns lightweight persona descriptors for UI selection."""
    return [build_persona_summary(data) for data in list_persona_files()]


def get_persona_avatar_path(persona_id: str) -> Optional[Path]:
    resolved = resolve_persona_id(persona_id)
    if not _SAFE_PERSONA_ID.fullmatch(resolved):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    if is_canonical_persona(resolved):
        return None
    avatar_path = _custom_persona_path(resolved, ".png")
    return avatar_path if avatar_path.is_file() else None


def save_custom_persona(
    persona_data: Dict[str, Any],
    avatar_png: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Persists an imported custom persona exclusively under DATA_DIR/personas and invalidates lore cache."""
    pid = str(persona_data.get("id") or "").strip()
    if not _SAFE_PERSONA_ID.fullmatch(pid):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    if is_canonical_persona(pid):
        raise HTTPException(status_code=403, detail=f"Canonical persona '{pid}' cannot be overwritten.")

    json_path = _custom_persona_path(pid, ".json")
    png_path = _custom_persona_path(pid, ".png")

    payload = dict(persona_data)
    payload["id"] = pid
    payload["isCanonical"] = False
    payload["isCustom"] = True
    payload["hasAvatar"] = bool(avatar_png)

    encoded = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(json_path, encoded)
    if avatar_png is not None:
        _atomic_write_bytes(png_path, avatar_png)
    elif png_path.exists():
        png_path.unlink(missing_ok=True)

    _invalidate_lore_cache(pid)
    return build_persona_summary(payload)


def delete_custom_persona(persona_id: str) -> Dict[str, Any]:
    """Deletes a custom persona from DATA_DIR/personas; blocks canonical personas with HTTP 403."""
    raw = (persona_id or "").strip()
    if not _SAFE_PERSONA_ID.fullmatch(raw):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    if is_canonical_persona(raw):
        raise HTTPException(status_code=403, detail=f"Canonical persona '{raw}' cannot be deleted.")

    resolved = resolve_persona_id(raw)
    json_path = _custom_persona_path(resolved, ".json")
    png_path = _custom_persona_path(resolved, ".png")
    if not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Custom persona '{resolved}' not found.")

    json_path.unlink(missing_ok=True)
    png_path.unlink(missing_ok=True)
    _invalidate_lore_cache(resolved)
    return {"ok": True, "deleted": resolved}
