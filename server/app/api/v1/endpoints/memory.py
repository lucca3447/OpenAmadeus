import asyncio
from typing import Annotated, Optional
from fastapi import APIRouter, Body, HTTPException, Query
from app.core.config import CORE_MEMORY_BLOCK_KEYS
from app.db.memory_store import memory_store
from app.schemas.cognitive import CoreMemoryPatch
from app.schemas.memory import AddMemoryRequest
from app.services.cognitive_worker import cognitive_worker

router = APIRouter()

@router.get("/core-memory")
def get_core_memory():
    return {"blocks": memory_store.get_core_memory_snapshot()}

@router.put("/core-memory")
def update_core_memory(patch: CoreMemoryPatch):
    try:
        blocks = memory_store.apply_core_memory_patch(patch.to_non_empty_dict())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "blocks": blocks}

@router.delete("/core-memory/{block_key}")
def delete_core_memory_block(block_key: str):
    if block_key not in CORE_MEMORY_BLOCK_KEYS:
        raise HTTPException(status_code=400, detail=f"Invalid core memory block key '{block_key}'.")
    blocks = memory_store.delete_core_memory_block(block_key)
    return {"ok": True, "deleted": block_key, "blocks": blocks}

@router.get("/affect")
def get_affect_state(
    persona_id: Annotated[str, Query()] = "kurisu",
    lang: Annotated[str, Query()] = "pt",
):
    return memory_store.get_affect_state(persona_id=persona_id, lang=lang)

@router.post("/affect/reset")
def reset_affect_state(
    payload: Optional[dict] = Body(default=None),
    reset_rapport: Annotated[bool, Query()] = False,
    persona_id: Annotated[str, Query()] = "kurisu",
    lang: Annotated[str, Query()] = "pt",
):
    body = payload if isinstance(payload, dict) else {}
    eff_reset_rapport = bool(body.get("resetRapport", body.get("reset_rapport", reset_rapport)))
    eff_persona = str(body.get("personaId", body.get("persona_id", persona_id)) or "kurisu")
    eff_lang = str(body.get("lang", lang) or "pt")
    affect = memory_store.reset_affect_state(
        persona_id=eff_persona,
        reset_rapport=eff_reset_rapport,
        lang=eff_lang,
    )
    return {"ok": True, "affect": affect}

@router.get("/memories")
def get_memories(
    include_history: Annotated[bool, Query()] = False,
    as_of: Annotated[Optional[float], Query()] = None,
):
    return memory_store.get_all_memories(include_history=include_history, as_of=as_of)

@router.get("/memories/{memory_id}/history")
def get_memory_history(memory_id: str):
    return {"memoryId": memory_id, "chain": memory_store.get_memory_history(memory_id)}

@router.post("/memories")
def create_memory(req: AddMemoryRequest):
    try:
        return memory_store.add_memory(
            category=req.category,
            title=req.title,
            content=req.content,
            emotional_weight=req.emotionalWeight or "Factual",
            source=req.source or "custom",
            keywords=" ".join(req.triggerKeywords or []),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.delete("/memories")
def clear_learned_memories():
    count = memory_store.clear_learned_memories()
    return {"ok": True, "deletedCount": count}

@router.delete("/memories/{memory_id}")
def delete_memory(memory_id: str):
    memory_store.delete_memory(memory_id)
    return {"ok": True, "deleted": memory_id}

@router.get("/sessions")
def get_sessions():
    return memory_store.list_sessions()

@router.post("/sessions/new")
def new_session():
    session_id = memory_store.create_session()
    return {"sessionId": session_id}

@router.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    return memory_store.get_session_messages(session_id)

@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    memory_store.delete_session(session_id)
    return {"ok": True, "deleted": session_id}

@router.post("/sessions/{session_id}/close")
async def close_session(session_id: str):
    summary = await asyncio.to_thread(memory_store.close_session, session_id)
    enqueued = cognitive_worker.enqueue_session(session_id, reason="hangup")
    return {
        "ok": True,
        "sessionId": session_id,
        "contextSummary": summary,
        "consolidationQueued": enqueued,
    }
