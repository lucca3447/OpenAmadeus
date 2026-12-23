import asyncio
from datetime import datetime, timezone
import unittest
from unittest.mock import patch

from app.schemas.chat import ChatRequest
from app.services.llm.prompts import (
    _build_call_telemetry,
    _offline_system_event_reply,
    build_system_prompt,
    build_zone3_tail,
    resolve_local_datetime,
)
from app.services.llm.targets import ProviderTarget


class _DummyMemoryStore:
    def get_core_memory_snapshot(self):
        return {"operator_profile": {"content": "Lucca"}}

    def format_core_memory_block(self, lang: str, persona_id=None) -> str:
        return f"[CORE MEMORY {lang}]:\n- operator_profile: Lucca"

    def get_learned_context(self, query: str, precomputed_learned=None, persona_id=None):
        return []

    def search_exemplars(self, *args, **kwargs):
        return []

    def get_affect_state(self, persona_id=None, lang: str = "pt"):
        return {
            "pleasure": 0.16,
            "arousal": -0.02,
            "dominance": 0.20,
            "rapport": 0.45,
            "dominantEmotion": "neutral",
            "tsundereActive": False,
        }


class _DummyMcpRegistry:
    def has_tools(self) -> bool:
        return False


_TEST_PERSONA = {
    "id": "amadeus_kurisu",
    "name": "Amadeus [Kurisu]",
    "canonScope": "amadeus_sg0",
    "systemPrompt": "STATIC_BASE_PROMPT_MARCH_2010",
    "systemPrompts": {
        "pt": "STATIC_BASE_PROMPT_PT_MARCH_2010",
        "en": "STATIC_BASE_PROMPT_EN_MARCH_2010",
        "ja": "STATIC_BASE_PROMPT_JA_MARCH_2010",
    },
    "languageProfiles": {
        "pt": "STATIC_PT_PROFILE",
        "en": "STATIC_EN_PROFILE",
        "ja": "STATIC_JA_PROFILE",
    },
}


class TestTemporalClockAndKvCache(unittest.TestCase):
    def test_01_clock_updates_across_consecutive_turns(self):
        store = _DummyMemoryStore()
        mcp = _DummyMcpRegistry()
        req1 = ChatRequest(message="Que horas são?", lang="pt", clientTimezone="America/Sao_Paulo")
        req2 = ChatRequest(message="E agora?", lang="pt", clientTimezone="America/Sao_Paulo")

        t1 = datetime(2026, 12, 21, 22, 30, tzinfo=timezone.utc)  # 19:30 BRT
        t2 = datetime(2026, 12, 21, 22, 47, tzinfo=timezone.utc)  # 19:47 BRT

        p1 = build_zone3_tail(
            req1, _TEST_PERSONA, [], req1.message, [], "", None, "",
            mem_store=store, now_utc=t1,
        )
        p2 = build_zone3_tail(
            req2, _TEST_PERSONA, [], req2.message,
            [{"role": "user", "content": "Que horas são?"}, {"role": "assistant", "content": "19:30."}],
            "", 1020.0, "",
            mem_store=store, now_utc=t2,
        )

        self.assertIn("<turn_context>", p1)
        self.assertIn("2026-12-21 (Seg) 19:30 UTC-03:00 (Noite)", p1)
        self.assertIn("2026-12-21 (Seg) 19:47 UTC-03:00 (Noite)", p2)
        self.assertNotIn("19:30", p2)
        self.assertIn("Turno #1", p1)
        self.assertIn("Turno #2", p2)
        self.assertIn("Ativa (17 min)", p2)

    def test_02_client_timezone_conversion_not_raw_utc(self):
        # 2026-12-21 22:39 UTC -> 19:39 Mon in Sao Paulo (-03:00), 07:39 Tue in Tokyo (+09:00)
        instant = datetime(2026, 12, 21, 22, 39, tzinfo=timezone.utc)

        tel_br = _build_call_telemetry(
            1, 1, None, "", "pt", persona=_TEST_PERSONA,
            client_timezone="America/Sao_Paulo", now_utc=instant,
        )
        self.assertIn("2026-12-21 (Seg) 19:39 UTC-03:00 (Noite)", tel_br)
        self.assertNotIn("22:39", tel_br)

        tel_jp = _build_call_telemetry(
            1, 1, None, "", "ja", persona=_TEST_PERSONA,
            client_timezone="Asia/Tokyo", now_utc=instant,
        )
        self.assertIn("2026-12-22（火）07:39 UTC+09:00（朝）", tel_jp)
        self.assertNotIn("22:39", tel_jp)

        tel_en = _build_call_telemetry(
            1, 1, None, "", "en", persona=_TEST_PERSONA,
            client_timezone="America/New_York", now_utc=instant,
        )
        self.assertIn("2026-12-21 (Mon) 17:39 UTC-05:00 (Afternoon)", tel_en)
        self.assertNotIn("22:39", tel_en)

    def test_03_invalid_timezone_falls_back_safely(self):
        instant = datetime(2026, 12, 21, 22, 39, tzinfo=timezone.utc)
        expected_local = instant.astimezone()

        for bad_tz in ("Mars/Olympus_Mons", "", "   ", "../etc/passwd", "Invalid\nTZ", None):
            dt, offset_str = resolve_local_datetime(bad_tz, now_utc=instant)
            self.assertIsNotNone(dt.tzinfo)
            self.assertEqual(dt.strftime("%Y-%m-%d %H:%M"), expected_local.strftime("%Y-%m-%d %H:%M"))
            self.assertRegex(offset_str, r"^UTC[+-]\d{2}:\d{2}$")

        tel = _build_call_telemetry(
            1, 0, None, "", "pt", persona=_TEST_PERSONA,
            client_timezone="Mars/Olympus_Mons", now_utc=instant,
        )
        self.assertIn(expected_local.strftime("%Y-%m-%d"), tel)
        self.assertIn(expected_local.strftime("%H:%M"), tel)

    def test_04_static_kv_cache_prefix_unchanged_across_turns_and_timezones(self):
        store = _DummyMemoryStore()
        mcp = _DummyMcpRegistry()

        req_a = ChatRequest(message="Oi", lang="pt", clientTimezone="America/Sao_Paulo")
        req_b = ChatRequest(message="Tudo bem?", lang="pt", clientTimezone="Asia/Tokyo")

        # Zone 1 (system prompt) must remain 100% byte-identical across turns and timezones
        p_a = build_system_prompt(
            req_a, _TEST_PERSONA, [], req_a.message, [], "", None, "",
            mem_store=store, mcp_reg=mcp,
            now_utc=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
        )
        p_b = build_system_prompt(
            req_b, _TEST_PERSONA, [], req_b.message,
            [{"role": "user", "content": "Oi"}, {"role": "assistant", "content": "Oi."}],
            "", 3600.0, "",
            mem_store=store, mcp_reg=mcp,
            now_utc=datetime(2026, 12, 21, 23, 45, tzinfo=timezone.utc),
        )
        self.assertEqual(p_a, p_b)
        self.assertNotIn("UTC", p_a)
        self.assertNotIn("2026-12-21", p_a)
        self.assertNotIn("[TELEMETRIA DA CHAMADA]", p_a)

        # Zone 3 (<turn_context>) carries the per-turn dynamic clock/telemetry
        z3_a = build_zone3_tail(
            req_a, _TEST_PERSONA, [], req_a.message, [], "", None, "",
            mem_store=store, now_utc=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc),
        )
        z3_b = build_zone3_tail(
            req_b, _TEST_PERSONA, [], req_b.message,
            [{"role": "user", "content": "Oi"}, {"role": "assistant", "content": "Oi."}],
            "", 3600.0, "",
            mem_store=store, now_utc=datetime(2026, 12, 21, 23, 45, tzinfo=timezone.utc),
        )
        self.assertNotEqual(z3_a, z3_b)
        self.assertIn("[TELEMETRIA DA CHAMADA]", z3_a)
        self.assertIn("UTC+09:00", z3_b)

    def test_05_offline_greeting_uses_client_timezone_hour(self):
        # 2026-12-21 06:30 UTC -> 03:30 in Sao Paulo (late night < 6h), 15:30 in Tokyo (afternoon)
        instant = datetime(2026, 12, 21, 6, 30, tzinfo=timezone.utc)
        br_reply, br_emo = _offline_system_event_reply(
            "call_greeting", [], None, "", "pt", persona=_TEST_PERSONA,
            client_timezone="America/Sao_Paulo", now_utc=instant,
        )
        jp_reply, _ = _offline_system_event_reply(
            "call_greeting", [], None, "", "pt", persona=_TEST_PERSONA,
            client_timezone="Asia/Tokyo", now_utc=instant,
        )
        self.assertIn("madrugada", br_reply.lower())
        self.assertEqual(br_emo, "wink")
        self.assertNotIn("madrugada", jp_reply.lower())

    def test_06_stream_chat_propagates_client_timezone_to_system_prompt(self):
        import app.services.llm.orchestrator as orch_mod
        import app.services.llm.stream_orchestrator as stream_mod

        captured_prompts = []
        captured_user_prompts = []

        async def _fake_stream_target_candidates(_client, _target, _cands, _allow_fb, **kwargs):
            captured_prompts.append(kwargs.get("system_prompt") or "")
            msgs = kwargs.get("messages") or []
            if msgs:
                last_c = msgs[-1].get("content", "")
                captured_user_prompts.append(last_c if isinstance(last_c, str) else str(last_c))
            yield ("model", "mock-model")
            yield ("delta", "<!--emotion:smile,pose:default,camera:closeup--> Agora são dezenove horas.")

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

        async def _fake_resolve_targets(_req, **_kwargs):
            return [fake_target]

        req = ChatRequest(
            message="Que horas são?",
            lang="pt",
            clientTimezone="Asia/Tokyo",
        )

        async def _run():
            events = []
            with patch.object(stream_mod, "_resolve_provider_targets", side_effect=_fake_resolve_targets), \
                 patch.object(stream_mod, "discover_candidates", side_effect=_fake_discover), \
                 patch.object(stream_mod, "stream_target_candidates", side_effect=_fake_stream_target_candidates), \
                 patch.object(orch_mod.memory_store, "save_message", return_value="m1"), \
                 patch.object(orch_mod.memory_store, "update_affect_state", return_value={"rapport": 0.2}):
                async for ev in orch_mod.orchestrator.stream_chat(req):
                    events.append(ev)
            return events

        asyncio.run(_run())
        self.assertEqual(len(captured_prompts), 1)
        self.assertNotIn("[TELEMETRIA DA CHAMADA]", captured_prompts[0])
        self.assertEqual(len(captured_user_prompts), 1)
        self.assertIn("<turn_context>", captured_user_prompts[0])
        self.assertIn("UTC+09:00", captured_user_prompts[0])
        self.assertIn("[TELEMETRIA DA CHAMADA]", captured_user_prompts[0])


if __name__ == "__main__":
    unittest.main()
