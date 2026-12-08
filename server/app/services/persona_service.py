import json
import re
from typing import Any, Dict, List, Optional
from fastapi import HTTPException
from app.core.config import DEFAULT_PERSONA_ID, PERSONA_ALIASES, PERSONAS_DIR

_SAFE_PERSONA_ID = re.compile(r"^[a-zA-Z0-9_-]+$")
_PREFERRED_ORDER = ("amadeus_kurisu", "makise_kurisu", "amadeus_real")


def resolve_persona_id(persona_id: Optional[str]) -> str:
    raw = (persona_id or "").strip()
    if not raw:
        return DEFAULT_PERSONA_ID
    return PERSONA_ALIASES.get(raw, raw)


def _persona_file_path(persona_id: str):
    if not _SAFE_PERSONA_ID.fullmatch(persona_id or ""):
        raise HTTPException(status_code=400, detail="Invalid persona id.")
    base_dir = PERSONAS_DIR.resolve()
    file_path = (base_dir / f"{persona_id}.json").resolve()
    if not file_path.is_relative_to(base_dir):
        raise HTTPException(status_code=400, detail="Invalid persona path.")
    return file_path


def load_persona(persona_id: Optional[str] = None) -> Dict[str, Any]:
    resolved = resolve_persona_id(persona_id)
    file_path = _persona_file_path(resolved)
    if not file_path.is_file():
        # Graceful fallback if legacy id was requested before new files exist
        if persona_id and persona_id != resolved:
            legacy_path = _persona_file_path(persona_id)
            if legacy_path.is_file():
                with open(legacy_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    data.setdefault("id", persona_id)
                    return data
        raise HTTPException(status_code=404, detail=f"Persona '{resolved}' not found.")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["id"] = data.get("id") or resolved
    return data


def list_persona_files() -> List[Dict[str, Any]]:
    """Loads all active (non-legacy-alias) persona JSON files in canonical display order."""
    base_dir = PERSONAS_DIR.resolve()
    if not base_dir.is_dir():
        return []
    loaded: Dict[str, Dict[str, Any]] = {}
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
            loaded[data["id"]] = data
        except Exception:
            continue

    ordered: List[Dict[str, Any]] = []
    for pid in _PREFERRED_ORDER:
        if pid in loaded:
            ordered.append(loaded.pop(pid))
    for pid in sorted(loaded):
        ordered.append(loaded[pid])
    return ordered


def list_personas() -> List[Dict[str, Any]]:
    """Returns lightweight persona descriptors for UI selection."""
    result: List[Dict[str, Any]] = []
    for data in list_persona_files():
        pid = data["id"]
        result.append({
            "id": pid,
            "name": data.get("name", pid),
            "codeName": data.get("codeName", data.get("name", pid)),
            "title": data.get("title", ""),
            "affiliation": data.get("affiliation", ""),
            "description": data.get("description", ""),
            "descriptions": data.get("descriptions") or {},
            "canonScope": data.get("canonScope", "amadeus_sg0"),
            "avatarPrefix": data.get("avatarPrefix", "CRS_JLD_"),
            "isDefault": pid == DEFAULT_PERSONA_ID,
        })
    return result
