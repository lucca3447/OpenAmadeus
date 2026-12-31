import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.core.config import TRAINING_DIR, SERVER_DIR
from app.db.memory_store import memory_store
from app.services.cognitive_worker import cognitive_worker
from app.services.llm.background import aclose_background_client
from app.services.mcp.mcp_client import mcp_registry
from app.services.vision.camera_worker import camera_telemetry_worker
from app.services.vision.inspect_tool import register_vision_builtin_tools
from app.services.vision.screen_worker import screen_perception_worker

def _seed_and_status_sync() -> None:
    try:
        swept = memory_store.sweep_stale_executing_tool_approvals()
        if swept:
            print(f"[Amadeus Core] Swept {swept} stale executing tool approval(s) on startup.")
    except Exception as e:
        print(f"[Amadeus Core] Tool approval startup sweep skipped: {e}")

    canonical_count = 0
    from app.services.persona_service import list_persona_files

    persona_docs = list_persona_files()
    for pdata in persona_docs:
        pid = pdata["id"]
        memories = pdata.get("memories", [])
        if memories:
            try:
                memory_store.seed_canonical_memories(memories, persona_id=pid)
                canonical_count += len(memories)
            except Exception as e:
                print(f"[Amadeus Core] Error seeding memories for '{pid}': {e}")

    # Seed per-persona dialogue exemplars (curated PT/EN/JA + mined VN scripts coexist via source_tag)
    seeded_any_persona_exemplars = False
    for pdata in persona_docs:
        pid = pdata["id"]
        for source_tag, pack_path in (
            ("curated", TRAINING_DIR / f"exemplars_{pid}.jsonl"),
            ("vn_local", TRAINING_DIR / f"exemplars_{pid}_local.jsonl"),
        ):
            if pack_path.exists():
                try:
                    memory_store.seed_exemplars(pack_path, persona_id=pid, source_tag=source_tag)
                    seeded_any_persona_exemplars = True
                except Exception as e:
                    print(f"[Amadeus Core] Error seeding {source_tag} exemplars for '{pid}': {e}")

    if not seeded_any_persona_exemplars:
        ft_candidates = [
            TRAINING_DIR / "kurisu_finetuning_dataset_enhanced.jsonl",
            TRAINING_DIR / "kurisu_finetuning_dataset.jsonl",
            SERVER_DIR / "kurisu_finetuning_pack" / "kurisu_finetuning_dataset_enhanced.jsonl",
            SERVER_DIR / "kurisu_finetuning_pack" / "kurisu_finetuning_dataset.jsonl",
        ]
        ft_pack = next((p for p in ft_candidates if p.exists()), None)
        if ft_pack:
            try:
                memory_store.seed_exemplars(ft_pack, persona_id="makise_kurisu")
            except Exception as e:
                print(f"[Amadeus Core] Error seeding fine-tuning exemplars: {e}")

    try:
        mig = memory_store.sync_embedding_schema_if_needed(create_backup=True, allow_downgrade=False)
        if mig.get("migrated"):
            print(
                f"[Amadeus Core] Re-indexed vectors {mig.get('from_model')} ({mig.get('from_dim')}-d) "
                f"-> {mig.get('to_model')} ({mig.get('to_dim')}-d) "
                f"({mig.get('memories_reindexed')} memories, {mig.get('exemplars_reindexed')} exemplars)."
            )
        elif mig.get("skipped_reason") == "gpu_worker_warming_up_no_downgrade":
            print(
                f"[Amadeus Core] Preserved {mig.get('from_model')} ({mig.get('from_dim')}-d) vector index "
                f"while local gpu_worker warms up (FTS5 + graph recall active)."
            )
    except Exception as e:
        print(f"[Amadeus Core] Embedding schema migration note: {e}")

    try:
        all_mems = memory_store.get_all_memories()
        learned_count = sum(1 for m in all_mems if m.get("source") != "canonical")
        exemplar_count = memory_store.get_exemplar_count()
        print(
            f"[Amadeus Core] SQLite WAL + sqlite-vec ready: {canonical_count} canonical + "
            f"{learned_count} learned memories | {exemplar_count} dialog exemplars."
        )
    except Exception as e:
        print(f"[Amadeus Core] Startup status check error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    await asyncio.to_thread(_seed_and_status_sync)

    # Warm ONNX embeddings before MCP startup & serving: first-time `import onnxruntime` on Windows
    # holds the Python GIL >10s, starving concurrent MCP handshake timeouts if started in parallel.
    try:
        ms = await asyncio.to_thread(memory_store.warmup_embeddings)
        print(f"[Amadeus Core] ONNX embeddings warm in {ms} ms.")
    except Exception as e:
        print(f"[Amadeus Core] Embedding warmup skipped: {e}")

    # Prime active LLM model discovery in background (network I/O) so Turn 1 stays warm
    async def _bg_warmup() -> None:
        try:
            import httpx
            from app.services.llm.catalog import discover_connection_models
            from app.services.llm.registry import (
                build_target_from_connection,
                normalize_and_validate_base_url,
                resolve_env_connections,
            )

            for conn in resolve_env_connections():
                if not conn.enabled:
                    continue
                validated_url, _ = await normalize_and_validate_base_url(conn.base_url, codec=conn.codec)
                if not validated_url:
                    continue
                target = build_target_from_connection(conn, validated_url)
                async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
                    disc = await discover_connection_models(client, target, timeout_sec=5.0)
                if disc.models:
                    print(
                        f"[Amadeus Core] LLM discovery warm ({target.label}: {len(disc.models)} candidates in {round(disc.latency_ms, 1)} ms)."
                    )
                break
        except Exception as e:
            print(f"[Amadeus Core] LLM discovery warmup skipped: {e}")

    cognitive_worker.start()
    await mcp_registry.startup()
    register_vision_builtin_tools(mcp_registry)
    warmup_task = asyncio.create_task(_bg_warmup())

    yield

    # --- Shutdown ---
    if not warmup_task.done():
        warmup_task.cancel()
    try:
        from app.services.llm.orchestrator import orchestrator
        from app.services.openani_manager import openani_manager
        from app.services.qwen_tts.qwen_manager import QwenTTSManager
        from app.services.rvc.rvc_manager import RVCManager
        await asyncio.to_thread(camera_telemetry_worker.stop)
        await screen_perception_worker.shutdown()
        await mcp_registry.shutdown()
        await cognitive_worker.stop(flush_timeout_sec=5.0)
        await aclose_background_client()
        await orchestrator.aclose()
        await openani_manager.shutdown()
        await QwenTTSManager.shutdown()
        await asyncio.to_thread(RVCManager.shutdown)
    except Exception as e:
        print(f"[Amadeus Core] Worker shutdown note: {e}")
    print("[Amadeus Core] Shutting down cleanly.")
