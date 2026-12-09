import asyncio
import datetime
import io
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from app.core import config
from app.services.sprites import sprite_manager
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
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        return "groq"
    if (os.environ.get("GEMINI_API_KEY") or "").strip():
        return "gemini"
    if (os.environ.get("OPENROUTER_API_KEY") or "").strip():
        return "openrouter"
    return "offline"


def _quick_sprite_count() -> int:
    for root in (config.SPRITES_DIR / "kurisu", config.PUBLIC_SPRITES_DIR / "kurisu"):
        if root.is_dir():
            count = sum(1 for f in root.iterdir() if f.is_file() and f.suffix.lower() == ".png")
            if count > 0:
                return count
    return 0


def _validate_weights_dir(raw_path: str) -> Path:
    cleaned = (raw_path or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Caminho de pasta de modelos nao pode ser vazio.")
    if ".." in Path(cleaned).parts:
        raise HTTPException(status_code=400, detail="Caminho invalido (path traversal bloqueado).")

    candidate = Path(cleaned)
    if not candidate.is_absolute():
        raise HTTPException(status_code=400, detail="Informe um caminho absoluto (ex.: D:\\AmadeusModels).")

    resolved = candidate.resolve()
    norm_lower = str(resolved).lower().rstrip("\\/")
    if os.name == "nt":
        if any(norm_lower == p or norm_lower.startswith(p + "\\") for p in _FORBIDDEN_WIN_PREFIXES):
            raise HTTPException(status_code=400, detail="Diretorio de sistema protegido nao permitido.")
    else:
        if any(norm_lower == p or norm_lower.startswith(p + "/") for p in _FORBIDDEN_POSIX_PREFIXES):
            raise HTTPException(status_code=400, detail="Diretorio de sistema protegido nao permitido.")

    try:
        resolved.mkdir(parents=True, exist_ok=True)
        probe_file = resolved / ".amadeus_write_test"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Pasta sem permissao de escrita: {exc}")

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

            if config.CHROMA_DIR.is_dir():
                for file_path in config.CHROMA_DIR.rglob("*"):
                    if file_path.is_file():
                        rel = file_path.relative_to(config.DATA_DIR).as_posix()
                        zf.write(file_path, arcname=rel)

            if config.STORAGE_CONFIG_PATH.is_file():
                zf.write(config.STORAGE_CONFIG_PATH, arcname="storage_config.json")

            meta = {
                "app": config.APP_TITLE,
                "version": config.APP_VERSION,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            zf.writestr("backup_meta.json", json.dumps(meta, indent=2))
    return buf.getvalue()


def _restore_backup_zip_bytes(raw_bytes: bytes) -> List[str]:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Arquivo de backup vazio.")
    if len(raw_bytes) > MAX_BACKUP_RESTORE_BYTES:
        raise HTTPException(status_code=413, detail="Backup excede o limite de 250 MB.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Arquivo nao e um .zip valido.")

    restored: List[str] = []
    with zf, tempfile.TemporaryDirectory(prefix="amadeus_restore_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()
        total_uncompressed = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_BACKUP_RESTORE_BYTES * 2:
                raise HTTPException(status_code=413, detail="Backup descompactado excede limite de seguranca.")
            dest = (tmp_root / info.filename).resolve()
            if not dest.is_relative_to(tmp_root):
                raise HTTPException(status_code=400, detail="Arquivo .zip contem caminho inseguro (zip-slip).")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)

        extracted_db = tmp_root / "amadeus.db"
        if not extracted_db.is_file():
            raise HTTPException(status_code=400, detail="Backup invalido: amadeus.db nao encontrado no .zip.")
        with open(extracted_db, "rb") as f:
            if f.read(16) != SQLITE_MAGIC:
                raise HTTPException(status_code=400, detail="Backup invalido: amadeus.db corrompido.")

        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        if config.SQLITE_PATH.is_file():
            shutil.copy2(config.SQLITE_PATH, config.DATA_DIR / "amadeus.db.bak")
        shutil.copy2(extracted_db, config.SQLITE_PATH)
        restored.append("amadeus.db")

        extracted_chroma = tmp_root / "memory_db"
        if extracted_chroma.is_dir():
            if config.CHROMA_DIR.is_dir():
                shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
            shutil.copytree(extracted_chroma, config.CHROMA_DIR, dirs_exist_ok=True)
            restored.append("memory_db/")

    return restored


@router.get("/setup/status")
async def get_setup_status(force: bool = Query(default=False)) -> Dict[str, Any]:
    probe = await asyncio.to_thread(get_system_probe, force)
    sprites_status = await asyncio.to_thread(sprite_manager.get_sprites_status, True)
    return {
        **probe,
        "server_llm_provider": _detect_server_llm_provider(),
        "sprites": sprites_status,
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
            raise HTTPException(status_code=413, detail="Backup excede o limite de 250 MB.")
        chunks.extend(chunk)
    restored = await asyncio.to_thread(_restore_backup_zip_bytes, bytes(chunks))
    return {"status": "ok", "restored": restored}
