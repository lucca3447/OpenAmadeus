import asyncio
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from app.schemas.chat import ChatRequest, ChatTruncateRequest
from app.db.memory_store import memory_store
import app.services.llm.orchestrator as orch_mod
import app.services.llm.stream_orchestrator as stream_mod
from app.services.llm.targets import ProviderTarget


class TestBargeInTurnIdAndTruncate(unittest.TestCase):
    def setUp(self):
        orch_mod.orchestrator._truncation_registry.clear()
        self.client = TestClient(app)

    def test_01_post_persistence_truncate_is_idempotent_and_deletes_when_empty(self):
        sid = memory_store.create_session()
        tid = "turn_post_001"
        memory_store.save_message(sid, "user", "Me explica relatividade.")
        memory_store.save_message(sid, "amadeus", "Relatividade especial trata do espaço-tempo e velocidade da luz.", turn_id=tid)

        res1 = self.client.post("/api/chat/truncate", json={"sessionId": sid, "turnId": tid, "playedText": "Relatividade especial"})
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.json()["status"], "updated")

        # Idempotent retry with same payload
        res2 = self.client.post("/api/chat/truncate", json={"sessionId": sid, "turnId": tid, "playedText": "Relatividade especial"})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["status"], "updated")

        amadeus_msgs = [m for m in memory_store.get_session_messages(sid) if m["sender"] == "amadeus"]
        self.assertEqual(len(amadeus_msgs), 1)
        self.assertEqual(amadeus_msgs[0]["content"], "Relatividade especial")

        # Empty playedText removes unheard assistant row
        res3 = self.client.post("/api/chat/truncate", json={"sessionId": sid, "turnId": tid, "playedText": ""})
        self.assertEqual(res3.status_code, 200)
        self.assertEqual(res3.json()["status"], "deleted")
        amadeus_msgs_after = [m for m in memory_store.get_session_messages(sid) if m["sender"] == "amadeus"]
        self.assertEqual(amadeus_msgs_after, [])

    def test_02_pre_persistence_truncate_upserts_and_prevents_duplicate_on_later_persist(self):
        sid = memory_store.create_session()
        tid = "turn_pre_002"
        memory_store.save_message(sid, "user", "Conta uma história longa.")
        orch_mod.orchestrator._truncation_registry.register_turn(tid, sid)

        # Truncate arrives BEFORE _persist_turn_result runs -> UPSERT inserts played prefix
        res = self.client.post("/api/chat/truncate", json={"sessionId": sid, "turnId": tid, "playedText": "Era uma vez..."})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "inserted")

        # Now _persist_turn_result finishes later with the full unplayed reply -> must NOT duplicate or overwrite!
        orch_mod.orchestrator._persist_turn_result(
            sid,
            "Era uma vez uma história gigantesca que nunca foi ouvida pelo operador.",
            "smile",
            [],
            None,
            turn_id=tid,
        )
        amadeus_msgs = [m for m in memory_store.get_session_messages(sid) if m["sender"] == "amadeus"]
        self.assertEqual(len(amadeus_msgs), 1)
        self.assertEqual(amadeus_msgs[0]["content"], "Era uma vez...")

    def test_03_stream_chat_emits_stable_turn_id_first(self):
        async def _fake_stream(*_args, **_kwargs):
            yield ("model", "mock-model")
            yield ("delta", "<!--emotion:smile,pose:default,camera:closeup--> Primeira frase. Segunda frase.")

        async def _fake_discover(*_args, **_kwargs):
            return (["mock-model"], 1.0)

        fake_target = ProviderTarget(
            provider="openai_compat",
            codec="openai",
            base_url="http://127.0.0.1:9999/v1",
            api_key="test-key",
            label="Mock",
            suffix="(Mock)",
            cooldown_key="mock_local",
            cache_fp="mock_fp",
            is_local=True,
        )

        async def _fake_resolve(_req, **_kwargs):
            return [fake_target]

        sid = memory_store.create_session()
        req = ChatRequest(message="Oi", sessionId=sid, lang="pt")

        async def _run():
            events = []
            with patch.object(stream_mod, "_resolve_provider_targets", side_effect=_fake_resolve), \
                 patch.object(stream_mod, "discover_candidates", side_effect=_fake_discover), \
                 patch.object(stream_mod, "stream_target_candidates", side_effect=_fake_stream):
                async for ev in orch_mod.orchestrator.stream_chat(req):
                    events.append(ev)
            return events

        events = asyncio.run(_run())
        self.assertGreaterEqual(len(events), 3)
        self.assertEqual(events[0]["event"], "turn")
        turn_id = events[0]["turnId"]
        self.assertTrue(turn_id.startswith("turn_"))
        done_ev = [e for e in events if e["event"] == "done"][-1]
        self.assertEqual(done_ev["response"]["turnId"], turn_id)

        # Post-stream truncate finds the exact DB row persisted by stream_chat
        res = asyncio.run(
            orch_mod.orchestrator.truncate_turn(
                ChatTruncateRequest(sessionId=sid, turnId=turn_id, playedText="Primeira frase.")
            )
        )
        self.assertEqual(res.status, "updated")
        amadeus_msgs = [m for m in memory_store.get_session_messages(sid) if m["sender"] == "amadeus"]
        self.assertEqual(amadeus_msgs[-1]["content"], "Primeira frase.")


if __name__ == "__main__":
    unittest.main()
