import os
import time
from fastapi import APIRouter
from app.db.memory_store import memory_store
from app.services.voice_service import check_edge_tts_available
from app.services.metrics import metrics_registry
from app.core.config import APP_VERSION, DATA_DIR, SQLITE_PATH, get_weights_dir
from app.services.cognitive_worker import cognitive_worker
from app.services.llm.registry import get_configured_key_counts, resolve_env_connections, runtime_connections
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
    runtime_summary = runtime_connections.summary()
    active_llm_provider = (
        first_conn.preset_id or ("local" if local_configured else "openai_compat")
        if first_conn
        else (
            runtime_summary[0]["presetId"] or ("local" if runtime_summary[0]["isLocal"] else "openai_compat")
            if runtime_summary
            else "offline"
        )
    )
    vector_count = memory_store.get_vector_count()
    vram_snap = vram_coordinator.snapshot()
    return {
        "status": "online",
        "system": f"AMADEUS OS v{APP_VERSION}",
        "database": f"SQLite WAL ({SQLITE_PATH.name})",
        "vectorStore": f"sqlite-vec ({SQLITE_PATH.name})",
        "sqliteVecVersion": memory_store.get_sqlite_vec_version(),
        "dataDir": str(DATA_DIR),
        "weightsDir": str(get_weights_dir()),
        "vectorCount": vector_count,
        "chromaCount": vector_count,
        "exemplarsCount": memory_store.get_exemplar_count(),
        "totalMemories": total_memories,
        "totalSessions": total_sessions,
        "edgeTtsAvailable": check_edge_tts_available(),
        "configuredProviders": configured,
        "configuredKeyCounts": key_counts,
        "localLlmConfigured": local_configured,
        "activeLlmProvider": active_llm_provider,
        "vramProfile": vram_snap["effective_profile"],
        "activeSubprofile": vram_snap["active_subprofile"],
        "openaniMode": vram_snap.get("openani_mode", "off"),
        "openaniDevice": vram_snap.get("openani_locked_device") or vram_snap.get("openani_device", "disabled"),
        "cognitiveWorker": cognitive_worker.health_snapshot(),
        "uptimeSeconds": round(time.time() - metrics_registry.started_at, 1),
    }


@router.get("/metrics")
def get_metrics():
    return metrics_registry.snapshot()


@router.post("/metrics/reset")
def reset_metrics():
    metrics_registry.reset()
    return {"ok": True}
