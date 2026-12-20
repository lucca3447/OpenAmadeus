import asyncio
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from app.core.config import DEFAULT_PERSONA_ID
from app.services.character_card import (
    CharacterCardError,
    CharacterCardTooLargeError,
    MAX_CARD_UPLOAD_BYTES,
    export_character_card,
    import_character_card_bytes,
    render_institutional_card_png,
)
from app.services.persona_service import (
    delete_custom_persona,
    get_persona_avatar_path,
    list_personas,
    load_persona,
)

router = APIRouter()


@router.get("/personas")
def get_personas():
    return {
        "personas": list_personas(),
        "defaultPersonaId": DEFAULT_PERSONA_ID,
    }


@router.post("/personas/import")
async def import_persona_card(
    request: Request,
    persona_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    raw_name = unquote((request.headers.get("x-filename") or "character.png").strip())
    leaf = Path(raw_name.replace("\\", "/")).name or "character.png"

    chunks = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > MAX_CARD_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds the 25 MB safety limit.")
        chunks.extend(chunk)

    if not chunks:
        raise HTTPException(status_code=400, detail="Uploaded character card is empty.")

    try:
        return await asyncio.to_thread(
            import_character_card_bytes,
            bytes(chunks),
            filename=leaf,
            persona_id_override=persona_id,
        )
    except HTTPException:
        raise
    except CharacterCardTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except CharacterCardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/personas/{persona_id}")
def get_persona(persona_id: str):
    return load_persona(persona_id)


@router.get("/personas/{persona_id}/export")
async def export_persona_card(
    persona_id: str,
    format: str = Query(default="png"),
) -> Response:
    fmt = (format or "png").strip().lower()
    if fmt not in ("png", "charx"):
        raise HTTPException(status_code=400, detail="Export format must be 'png' or 'charx'.")

    persona = load_persona(persona_id)
    try:
        payload, media_type, out_name = await asyncio.to_thread(export_character_card, persona, fmt)
    except CharacterCardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{out_name}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/personas/{persona_id}/avatar")
async def get_persona_avatar(persona_id: str):
    persona = load_persona(persona_id)
    avatar_path = get_persona_avatar_path(persona["id"])
    if avatar_path is not None:
        return FileResponse(
            str(avatar_path),
            media_type="image/png",
            headers={"Cache-Control": "no-cache"},
        )
    png_bytes = await asyncio.to_thread(render_institutional_card_png, persona)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )


@router.delete("/personas/{persona_id}")
def delete_persona(persona_id: str) -> Dict[str, Any]:
    return delete_custom_persona(persona_id)
