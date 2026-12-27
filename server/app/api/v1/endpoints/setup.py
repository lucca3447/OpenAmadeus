import asyncio
import datetime
import io
import json
import logging
import os
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from app.core import config
from app.db.memory_store import memory_store
from app.db.schema import load_sqlite_vec
from app.services.system_probe import get_system_probe, invalidate_probe_cache

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_BACKUP_RESTORE_BYTES = 250 * 1024 * 1024  # 250 MB
SQLITE_MAGIC = b"SQLite format 3\x00"

_FORBIDDEN_WIN_PREFIXES = (
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata\\microsoft",
)
_FORBIDDEN_POSIX_PREFIXES = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/system", "/proc", "/sys")


class StorageUpdateRequest(BaseModel):
    weights_dir: str


def _detect_server_llm_provider() -> str:
    from app.services.llm.registry import resolve_env_connections

    conns = resolve_env_connections()
    if conns:
        return conns[0].preset_id or "openai_compat"
    return "offline"


def _validate_weights_dir(raw_path: str) -> Path:
    cleaned = (raw_path or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Weights directory path cannot be empty.")
    if ".." in Path(cleaned).parts:
        raise HTTPException(status_code=400, detail="Invalid path (path traversal blocked).")

    candidate = Path(cleaned)
    if not candidate.is_absolute():
        raise HTTPException(status_code=400, detail="Provide an absolute path (e.g., D:\\AmadeusModels).")

    resolved = candidate.resolve()
    norm_lower = str(resolved).lower().rstrip("\\/")
    if os.name == "nt":
        if any(norm_lower == p or norm_lower.startswith(p + "\\") for p in _FORBIDDEN_WIN_PREFIXES):
            raise HTTPException(status_code=400, detail="Protected system directory is not allowed.")
    else:
        if any(norm_lower == p or norm_lower.startswith(p + "/") for p in _FORBIDDEN_POSIX_PREFIXES):
            raise HTTPException(status_code=400, detail="Protected system directory is not allowed.")

    try:
        resolved.mkdir(parents=True, exist_ok=True)
        probe_file = resolved / ".amadeus_write_test"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Directory is not writable: {exc}")

    return resolved


def _create_backup_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix="amadeus_bak_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if config.SQLITE_PATH.is_file():
                snap_db = tmp_path / "amadeus.db"
                src = sqlite3.connect(str(config.SQLITE_PATH))
                dst = sqlite3.connect(str(snap_db))
                try:
                    src.backup(dst)
                finally:
                    dst.close()
                    src.close()
                zf.write(snap_db, arcname="amadeus.db")

            if config.STORAGE_CONFIG_PATH.is_file():
                zf.write(config.STORAGE_CONFIG_PATH, arcname="storage_config.json")

            meta = {
                "app": config.APP_TITLE,
                "version": config.APP_VERSION,
                "storage": "sqlite-vec",
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            zf.writestr("backup_meta.json", json.dumps(meta, indent=2))
    return buf.getvalue()


def _verify_sqlite_integrity(db_path: Path) -> None:
    with open(db_path, "rb") as f:
        if f.read(16) != SQLITE_MAGIC:
            raise HTTPException(status_code=400, detail="Invalid backup: amadeus.db header is corrupted.")
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            load_sqlite_vec(conn)
            row = conn.execute("PRAGMA quick_check;").fetchone()
            if not row or str(row[0]).lower() != "ok":
                raise HTTPException(status_code=400, detail="Invalid backup: SQLite integrity check failed.")
        finally:
            conn.close()
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=400, detail=f"Invalid backup: SQLite error ({exc}).")


def _restore_backup_zip_bytes(
    raw_bytes: bytes,
    store: Optional[Any] = None,
) -> Dict[str, Any]:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Backup file is empty.")
    if len(raw_bytes) > MAX_BACKUP_RESTORE_BYTES:
        raise HTTPException(status_code=413, detail="Backup exceeds the 250 MB size limit.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="File is not a valid .zip archive.")

    with zf, tempfile.TemporaryDirectory(prefix="amadeus_restore_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()
        max_uncompressed = MAX_BACKUP_RESTORE_BYTES * 2
        total_uncompressed = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode in (stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFSOCK):
                raise HTTPException(status_code=400, detail="Archive contains unsafe symlink/special entry (blocked).")
            dest = (tmp_root / info.filename).resolve()
            if not dest.is_relative_to(tmp_root):
                raise HTTPException(status_code=400, detail="Archive contains unsafe path (zip-slip blocked).")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    total_uncompressed += len(chunk)
                    if total_uncompressed > max_uncompressed:
                        raise HTTPException(status_code=413, detail="Uncompressed backup exceeds safety limit.")
                    dst_f.write(chunk)

        extracted_db = tmp_root / "amadeus.db"
        if not extracted_db.is_file():
            raise HTTPException(status_code=400, detail="Invalid backup: amadeus.db not found in archive.")
        _verify_sqlite_integrity(extracted_db)

        extracted_chroma = tmp_root / "memory_db"
        legacy_chroma_src = extracted_chroma if extracted_chroma.is_dir() else None

        active_store = store if store is not None else memory_store
        if (
            active_store is not None
            and hasattr(active_store, "reload_after_restore")
            and Path(active_store.sqlite_path).resolve() == config.SQLITE_PATH.resolve()
        ):
            result = active_store.reload_after_restore(extracted_db, legacy_chroma=legacy_chroma_src)
            restored: List[str] = list(result["restored"])
            restart_required: bool = bool(result["restart_required"])
        else:
            # Isolated/patched config fallback (e.g., offline restore or unit tests patching config paths)
            restored = []
            restart_required = False
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            if config.SQLITE_PATH.is_file():
                shutil.copy2(config.SQLITE_PATH, config.DATA_DIR / "amadeus.db.bak")
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{config.SQLITE_PATH}{suffix}")
                if sidecar.exists():
                    sidecar.unlink(missing_ok=True)
            shutil.copy2(extracted_db, config.SQLITE_PATH)
            restored.append("amadeus.db")

        extracted_cfg = tmp_root / "storage_config.json"
        if extracted_cfg.is_file():
            try:
                parsed = json.loads(extracted_cfg.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    raw_wdir = parsed.get("weights_dir")
                    if raw_wdir is not None:
                        safe_wdir = _validate_weights_dir(str(raw_wdir))
                        parsed = {**parsed, "weights_dir": str(safe_wdir)}
                    if "hf_endpoint" in parsed:
                        raw_hf = parsed.get("hf_endpoint")
                        if isinstance(raw_hf, str) and raw_hf.strip():
                            try:
                                parsed = {**parsed, "hf_endpoint": config.validate_hf_mirror_endpoint(raw_hf)}
                            except ValueError:
                                logger.warning("Skipped unsafe hf_endpoint in restored storage_config.json.")
                                parsed = {k: v for k, v in parsed.items() if k != "hf_endpoint"}
                        else:
                            parsed = {k: v for k, v in parsed.items() if k != "hf_endpoint"}
                    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
                    config.STORAGE_CONFIG_PATH.write_text(
                        json.dumps(parsed, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    restored.append("storage_config.json")
            except HTTPException:
                logger.warning("Skipped unsafe weights_dir in restored storage_config.json.")
            except Exception:
                logger.debug("Skipping malformed storage_config.json in backup archive.")

        invalidate_probe_cache()

    return {"restored": restored, "restart_required": restart_required}


@router.get("/setup/status")
async def get_setup_status(force: bool = Query(default=False)) -> Dict[str, Any]:
    probe = await asyncio.to_thread(get_system_probe, force)
    return {
        **probe,
        "server_llm_provider": _detect_server_llm_provider(),
    }


@router.put("/setup/storage")
async def update_storage_config(req: StorageUpdateRequest) -> Dict[str, Any]:
    resolved = await asyncio.to_thread(_validate_weights_dir, req.weights_dir)
    saved = config.set_weights_dir(resolved)
    invalidate_probe_cache()
    usage = shutil.disk_usage(saved)
    return {
        "status": "ok",
        "weights_dir": str(saved),
        "free_mb": int(usage.free // (1024 * 1024)),
        "total_mb": int(usage.total // (1024 * 1024)),
    }


@router.get("/setup/backup")
async def export_backup() -> Response:
    payload = await asyncio.to_thread(_create_backup_zip_bytes)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return Response(
        content=payload,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="openamadeus-backup-{stamp}.zip"',
            "Cache-Control": "no-store",
        },
    )


@router.post("/setup/restore")
async def restore_backup(request: Request) -> Dict[str, Any]:
    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > MAX_BACKUP_RESTORE_BYTES:
            raise HTTPException(status_code=413, detail="Backup exceeds the 250 MB size limit.")
        chunks.extend(chunk)
    outcome = await asyncio.to_thread(_restore_backup_zip_bytes, bytes(chunks))
    return {
        "status": "ok",
        "restored": outcome["restored"],
        "restart_required": outcome["restart_required"],
    }
