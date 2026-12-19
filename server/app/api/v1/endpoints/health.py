import os
import time
from fastapi import APIRouter
from app.db.memory_store import memory_store
from app.services.voice_service import check_edge_tts_available
from app.services.metrics import metrics_registry
from app.core.config import APP_VERSION, CHROMA_DIR, DATA_DIR, get_weights_dir
from app.services.llm.registry import get_configured_key_counts, resolve_env_connections
from app.services.vram_profile import vram_coordinator

router = APIRouter()

@router.get("/health")
def health():
    total_memories, total_sessions = memory_store.get_counts()
    key_counts = get_configured_key_counts()
    env_conns = resolve_env_connections()
    local_configured = bool((os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip())
    configured = {
        "groq": key_counts["groq"] > 0,
        "openrouter": key_counts["openrouter"] > 0,
        "gemini": key_counts["gemini"] > 0,
    }
    first_conn = env_conns[0] if env_conns else None
    active_llm_provider = (
        first_conn.preset_id or ("local" if local_configured else "openai_compat")
        if first_conn
        else "offline"
    )
    return {
        "status": "online",
        "system": f"AMADEUS OS v{APP_VERSION}",
        "database": "SQLite (amadeus.db)",
        "vectorStore": f"ChromaDB ({CHROMA_DIR})",
        "dataDir": str(DATA_DIR),
        "weightsDir": str(get_weights_dir()),
        "chromaCount": memory_store.collection.count(),
        "exemplarsCount": memory_store.exemplars_collection.count(),
        "totalMemories": total_memories,
        "totalSessions": total_sessions,
        "edgeTtsAvailable": check_edge_tts_available(),
        "configuredProviders": configured,
        "configuredKeyCounts": key_counts,
        "localLlmConfigured": local_configured,
        "activeLlmProvider": active_llm_provider,
        "vramProfile": vram_coordinator.snapshot()["effective_profile"],
        "uptimeSeconds": round(time.time() - metrics_registry.started_at, 1),
    }


@router.get("/metrics")
def get_metrics():
    return metrics_registry.snapshot()


@router.post("/metrics/reset")
def reset_metrics():
    metrics_registry.reset()
    return {"ok": True}
