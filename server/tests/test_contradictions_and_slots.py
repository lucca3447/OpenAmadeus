import asyncio
import hashlib
import tempfile
import time
import unittest
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import numpy as np

from app.core.config import EMBEDDING_DIM, MAX_CONTRADICTIONS_PER_CYCLE
from app.db.memory_store import MemoryStore
from app.schemas.chat import ChatRequest, LlmConnectionInput
from app.schemas.cognitive import ExtractedFact, SleepTimeConsolidation
from app.services.cognitive_worker import CognitiveWorker
from app.services.llm.background import BackgroundResult, _build_bg_targets
from app.services.llm.registry import (
    connection_health,
    resolve_connection_targets,
    runtime_connections,
)


class _StubEmbedder:
    dim = EMBEDDING_DIM
    model_id = "all-minilm-l6-v2"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            digest = hashlib.sha256(str(t).encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
            out.append(v / (float(np.linalg.norm(v)) or 1.0))
        return np.stack(out, axis=0) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


class TestContradictionsAndSlots(unittest.TestCase):
    def setUp(self):
        runtime_connections.clear()
        connection_health.clear()

    def tearDown(self):
        runtime_connections.clear()
        connection_health.clear()

    def test_expire_learned_memories_blocks_canonical_and_enforces_cap(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())

            store.seed_canonical_memories(
                [
                    {
                        "id": "canon_lab_01",
                        "category": "biography",
                        "title": "Future Gadget Lab",
                        "content": "Lab member 004 in Akihabara.",
                        "source": "canonical",
                    }
                ],
                persona_id="amadeus_kurisu",
            )

            learned_ids = []
            for idx in range(6):
                rec = store.add_memory(
                    category="user",
                    title=f"Old Belief {idx}",
                    content=f"The operator previously preferred stack_{idx}.",
                    source="learned",
                    persona_id="amadeus_kurisu",
                )
                learned_ids.append(rec["id"])

            # Cross-persona learned memory must also be immune
            other = store.add_memory(
                category="user",
                title="Other Persona Belief",
                content="Belongs to amadeus_real.",
                source="learned",
                persona_id="amadeus_real",
            )

            before_ts = time.time()
            time.sleep(0.01)

            expired = store.expire_learned_memories(
                "amadeus_kurisu",
                ["canon_lab_01", other["id"], *learned_ids],
                max_expirations=10,  # Must still clamp to MAX_CONTRADICTIONS_PER_CYCLE (4)
            )
            self.assertEqual(len(expired), MAX_CONTRADICTIONS_PER_CYCLE)
            self.assertNotIn("canon_lab_01", expired)
            self.assertNotIn(other["id"], expired)

            active_kurisu = {m["id"] for m in store.get_all_memories(persona_id="amadeus_kurisu")}
            self.assertIn("canon_lab_01", active_kurisu)
            for eid in expired:
                self.assertNotIn(eid, active_kurisu)

            # Historical point-in-time as_of query still sees the expired belief
            past = store.search_memories("stack_0", as_of=before_ts, max_learned=6, persona_id="amadeus_kurisu")
            self.assertTrue(any(m["id"] == learned_ids[0] for m in past))

            # Other persona memory remains active
            active_real = {m["id"] for m in store.get_all_memories(persona_id="amadeus_real")}
            self.assertIn(other["id"], active_real)

    def test_cognitive_worker_expires_contradicted_learned_only_and_ignores_canonical(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())
            store.seed_canonical_memories(
                [
                    {
                        "id": "canon_immutable",
                        "category": "biography",
                        "title": "Viktor Chondria",
                        "content": "Neuroscience researcher at Viktor Chondria University.",
                        "source": "canonical",
                    }
                ],
                persona_id="amadeus_kurisu",
            )
            old_city = store.add_memory(
                category="user",
                title="Cidade Atual",
                content="O operador mora em São Paulo.",
                source="learned",
                persona_id="amadeus_kurisu",
            )

            sid = store.create_session(persona_id="amadeus_kurisu")
            store.save_message(sid, "user", "Me mudei de São Paulo para Curitiba esta semana!")
            store.save_message(sid, "amadeus", "Mudança grande! Como está sendo Curitiba?")

            captured_prompts = []

            async def _fake_complete(prompt, schema_cls, system_prompt=""):
                captured_prompts.append(prompt)
                data = SleepTimeConsolidation(
                    session_summary="Operator relocated from Sao Paulo to Curitiba.",
                    facts=[
                        ExtractedFact(
                            title="Moradia Atual",
                            content="O operador mudou-se para Curitiba.",
                            category="user",
                            confidence=0.95,
                        )
                    ],
                    # Attempt to expire both valid learned ID, canonical ID, and fabricated ID
                    superseded_memory_ids=[old_city["id"], "canon_immutable", "mem_fake_999"],
                )
                return BackgroundResult(
                    data=data,
                    provider="test",
                    model="test-cog",
                    latency_ms=12.0,
                    schema_retries=0,
                    failovers=0,
                )

            worker = CognitiveWorker(store=store, complete_fn=_fake_complete)
            res = asyncio.run(worker.process_session(sid, reason="hangup"))

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["facts_expired"], 1)
            self.assertEqual(res["facts_saved"], 1)
            # Prompt included active learned belief ID and excluded canonical ID
            self.assertIn(old_city["id"], captured_prompts[0])
            self.assertNotIn("canon_immutable", captured_prompts[0])

            active_ids = {m["id"] for m in store.get_all_memories(persona_id="amadeus_kurisu")}
            self.assertNotIn(old_city["id"], active_ids)
            self.assertIn("canon_immutable", active_ids)

    def test_voice_and_cognitive_slot_split_routes_independently(self):
        req = ChatRequest(
            message="Olá",
            selectedConnectionId="conn-voice-groq",
            cognitiveConnectionId="conn-cog-local",
            llmConnections=[
                LlmConnectionInput(
                    id="conn-voice-groq",
                    label="Groq Voice Fast",
                    codec="openai",
                    baseUrl="https://api.groq.com/openai/v1",
                    apiKey="gsk_voice_test_key_1234567890",
                    model="llama-3.3-70b-versatile",
                    enabled=True,
                    presetId="groq",
                ),
                LlmConnectionInput(
                    id="conn-cog-local",
                    label="Local Cognitive Qwen",
                    codec="openai",
                    baseUrl="http://127.0.0.1:11434/v1",
                    apiKey="",
                    model="qwen3:8b",
                    enabled=True,
                    presetId="ollama",
                ),
            ],
        )

        async def _fake_validate(url: str, codec: str = "openai"):
            return url.rstrip("/"), None

        with patch("app.services.llm.registry.normalize_and_validate_base_url", side_effect=_fake_validate), \
             patch.dict("os.environ", {"AMADEUS_BG_PROVIDER": "auto"}, clear=False):
            voice_targets = asyncio.run(resolve_connection_targets(req, remember_runtime=True))
            self.assertEqual(voice_targets[0].connection_id, "conn-voice-groq")
            self.assertEqual(runtime_connections.get_cognitive_connection_id(), "conn-cog-local")

            bg_targets = _build_bg_targets()
            self.assertTrue(len(bg_targets) >= 2)
            # Cognitive slot must be promoted first even though it is local while cloud is also configured
            self.assertEqual(bg_targets[0][0].connection_id, "conn-cog-local")
            # Voice cloud connection remains as automatic fallback
            self.assertEqual(bg_targets[1][0].connection_id, "conn-voice-groq")

            summary = runtime_connections.summary()
            cog_flags = {item["id"]: item["isCognitiveSlot"] for item in summary}
            self.assertTrue(cog_flags["conn-cog-local"])
            self.assertFalse(cog_flags["conn-voice-groq"])

    def test_catalog_refresh_preserves_cognitive_slot_and_auto_clears_it(self):
        from app.api.v1.endpoints.llm import LlmCatalogRequest, llm_catalog

        conns = [
            LlmConnectionInput(
                id="conn-voice-groq",
                label="Groq Voice Fast",
                codec="openai",
                baseUrl="https://api.groq.com/openai/v1",
                apiKey="gsk_voice_test_key_1234567890",
                model="llama-3.3-70b-versatile",
                enabled=True,
                presetId="groq",
            ),
            LlmConnectionInput(
                id="conn-cog-local",
                label="Local Cognitive Qwen",
                codec="openai",
                baseUrl="http://127.0.0.1:11434/v1",
                apiKey="",
                model="qwen3:8b",
                enabled=True,
                presetId="ollama",
            ),
        ]

        async def _fake_validate(url: str, codec: str = "openai"):
            return url.rstrip("/"), None

        async def _fake_catalog_snap(_client, _targets, force_refresh=False):
            return {"ok": True, "connections": [], "models": []}

        with patch("app.services.llm.registry.normalize_and_validate_base_url", side_effect=_fake_validate), \
             patch("app.api.v1.endpoints.llm.normalize_and_validate_base_url", side_effect=_fake_validate), \
             patch("app.api.v1.endpoints.llm.build_catalog_snapshot", side_effect=_fake_catalog_snap), \
             patch.dict("os.environ", {"AMADEUS_BG_PROVIDER": "auto"}, clear=False):
            pinned_req = ChatRequest(
                message="Pin slot",
                selectedConnectionId="conn-voice-groq",
                cognitiveConnectionId="conn-cog-local",
                llmConnections=conns,
            )
            asyncio.run(resolve_connection_targets(pinned_req, remember_runtime=True))
            self.assertEqual(runtime_connections.get_cognitive_connection_id(), "conn-cog-local")

            # Refreshing /api/llm/catalog must not wipe the pinned cognitive slot
            asyncio.run(llm_catalog(LlmCatalogRequest(connections=conns, forceRefresh=False)))
            self.assertEqual(runtime_connections.get_cognitive_connection_id(), "conn-cog-local")

            # Returning to Auto (cognitiveConnectionId omitted/None) explicitly clears the slot
            auto_req = ChatRequest(
                message="Back to auto",
                selectedConnectionId="conn-voice-groq",
                cognitiveConnectionId=None,
                llmConnections=conns,
            )
            asyncio.run(resolve_connection_targets(auto_req, remember_runtime=True))
            self.assertIsNone(runtime_connections.get_cognitive_connection_id())
            bg_targets = _build_bg_targets()
            self.assertEqual(bg_targets[0][0].connection_id, "conn-voice-groq")


if __name__ == "__main__":
    unittest.main()
