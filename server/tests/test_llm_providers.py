import asyncio
import json
import sys
import unittest
from pathlib import Path

import httpx

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from app.services.llm.providers import (
    build_gemini_contents,
    build_openai_messages,
    complete_chat,
    filter_vision_candidates,
    is_no_comment_reply,
)
from app.services.llm.prompts import build_system_prompt
from app.schemas.chat import ChatRequest


class _DummyStore:
    def get_core_memory_snapshot(self):
        return {}

    def format_core_memory_block(self, lang):
        return ""

    def get_learned_context(self, q, precomputed_learned=None):
        return []

    def search_exemplars(self, q, n_results=2, lang="pt"):
        return []

    def get_affect_state(self, persona_id="kurisu", lang="pt"):
        return None


class _DummyMcp:
    def has_tools(self):
        return False


class TestLLMProvidersAndVision(unittest.IsolatedAsyncioTestCase):
    def test_01_gemini_merges_consecutive_user_turns_and_attaches_images(self):
        history = [
            {"role": "assistant", "content": "Ignorado no topo"},
            {"role": "user", "content": "Primeira parte"},
            {"role": "user", "content": "Segunda parte"},
        ]
        contents = build_gemini_contents(
            history,
            "Olhe esta captura.",
            images=[{"mimeType": "image/jpeg", "data": "QUJDRA=="}],
        )
        # Only 1 merged user turn (consecutive user turns must not appear back-to-back)
        self.assertEqual(len(contents), 1)
        self.assertEqual(contents[0]["role"], "user")
        parts = contents[0]["parts"]
        self.assertEqual(parts[0]["text"], "Primeira parte\nSegunda parte")
        self.assertEqual(parts[1]["text"], "Olhe esta captura.")
        self.assertEqual(parts[2]["inlineData"], {"mimeType": "image/jpeg", "data": "QUJDRA=="})

    def test_02_openai_vision_messages_and_filter_vision_candidates(self):
        msgs = build_openai_messages(
            "SYS",
            [{"role": "user", "content": "oi"}],
            "analise",
            images=["data:image/png;base64,AAAA"],
        )
        self.assertEqual(msgs[0], {"role": "system", "content": "SYS"})
        self.assertEqual(msgs[1], {"role": "user", "content": "oi"})
        self.assertEqual(
            msgs[2]["content"],
            [
                {"type": "text", "text": "analise"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        )

        groq_filtered = filter_vision_candidates(
            "groq",
            ["llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct"],
            require_vision=True,
        )
        self.assertEqual(groq_filtered, ["meta-llama/llama-4-scout-17b-16e-instruct"])

    async def test_03_silent_no_comment_and_http_error_failover(self):
        prompt = build_system_prompt(
            ChatRequest(message="watch"),
            {"systemPrompt": "Kurisu", "languageProfiles": {"pt": "PT"}},
            [],
            "watch",
            [],
            "",
            None,
            "",
            mem_store=_DummyStore(),
            mcp_reg=_DummyMcp(),
            silent_no_comment=True,
        )
        self.assertIn("[PROACTIVE:SILENCE]", prompt)
        self.assertTrue(is_no_comment_reply("<!--emotion:neutral--> [NO_COMMENT]"))
        self.assertTrue(is_no_comment_reply("<think>nada novo</think> [PROACTIVE:SILENCE]"))
        self.assertTrue(is_no_comment_reply('<think>digitando</think> [PROACTIVE:STANDBY topic="typing"]'))

        calls = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            calls.append(body["model"])
            if body["model"] == "model-a":
                raise httpx.ConnectTimeout("timeout", request=req)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "<!--emotion:neutral--> [NO_COMMENT]"}}]},
            )

        cache = {}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            raw, used_model, _, fallbacks, _ = await complete_chat(
                client,
                "groq",
                "gsk_test",
                "SYS",
                [],
                "watch",
                ["model-a", "model-b"],
                True,
                cache,
                silent_no_comment=True,
            )
        self.assertEqual(calls, ["model-a", "model-b"])
        self.assertEqual(fallbacks, 1)
        self.assertEqual(raw, "[NO_COMMENT]")
        self.assertEqual(used_model, "model-b (Groq LPU)")

    def test_idle_stage_1_strips_leading_emotion_tag_instead_of_blanking(self):
        from app.services.llm.prompts import _build_system_event_prompt

        history = [
            {"role": "user", "content": "Você gosta de café?"},
            {"role": "assistant", "content": "<!--emotion:smile,pose:default,camera:closeup--> Prefiro Dr. Pepper."},
        ]
        prompt = _build_system_event_prompt("idle_stage_1", history, 120.0, "", lang="pt")
        self.assertIn("Prefiro Dr. Pepper.", prompt)
        self.assertNotIn("<!--emotion:", prompt)

    async def test_gemini_empty_reply_falls_back_to_next_candidate(self):
        calls = []

        def handler(req: httpx.Request) -> httpx.Response:
            calls.append(str(req.url))
            if "model-empty" in str(req.url):
                return httpx.Response(200, json={"candidates": [{"content": {"parts": []}}]})
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "<!--emotion:neutral--> Olá."}]}}]},
            )

        cache = {}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            raw, used_model, _, fallbacks, _ = await complete_chat(
                client,
                "gemini",
                "AIza_test_key_1234",
                "SYS",
                [],
                "oi",
                ["model-empty", "model-ok"],
                True,
                cache,
            )
        self.assertEqual(fallbacks, 1)
        self.assertEqual(used_model, "model-ok")
        self.assertIn("Olá.", raw)

    async def test_stream_candidates_ttft_timeout_fails_over_on_hidden_thoughts(self):
        from app.services.llm.gemini import clear_gemini_model_cache, is_model_cooled
        from app.services.llm.streaming import gemini_delta, stream_candidates

        class _SlowThoughtStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                chunk = (
                    "data: "
                    + json.dumps({"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}]}}]})
                    + "\n\n"
                ).encode("utf-8")
                for _ in range(10):
                    yield chunk
                    await asyncio.sleep(0.03)

        def handler(req: httpx.Request) -> httpx.Response:
            if "slow-thinker" in str(req.url):
                return httpx.Response(200, stream=_SlowThoughtStream())
            ok = (
                "data: "
                + json.dumps({"candidates": [{"content": {"parts": [{"text": "Resposta rápida."}]}}]})
                + "\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=ok)

        clear_gemini_model_cache()
        events = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            async for ev in stream_candidates(
                client,
                lambda m: f"https://example.test/{m}:stream",
                {},
                lambda m: {"model": m},
                ["slow-thinker", "fast-model"],
                True,
                (429, 503),
                gemini_delta,
                "GEMINI",
                first_token_timeout_sec=0.07,
            ):
                events.append(ev)

        self.assertIn(("fallback", "slow-thinker:ttft_timeout"), events)
        self.assertIn(("model", "fast-model"), events)
        self.assertIn(("delta", "Resposta rápida."), events)
        self.assertTrue(is_model_cooled("slow-thinker"))
        clear_gemini_model_cache()

    def test_provider_cooldown_reorders_env_keys_and_gemini_prefers_versioned_fast(self):
        import os
        from unittest.mock import patch
        from app.core.config import PREFERRED_GEMINI_MODELS
        from app.services.llm.gemini import (
            build_gemini_generation_config,
            clear_gemini_model_cache,
            mark_provider_cooldown,
        )
        from app.services.llm.providers import resolve_api_keys

        # First preferred Gemini model should be versioned with thinkingConfig enabled (low-latency).
        first_gem = PREFERRED_GEMINI_MODELS[0]
        self.assertNotIn("latest", first_gem)
        cfg = build_gemini_generation_config(first_gem, enable_reasoning=False)
        self.assertIn("thinkingConfig", cfg)

        clear_gemini_model_cache()
        try:
            with patch.dict(
                os.environ,
                {"GROQ_API_KEY": "gsk_test_key_1", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "AIza_test_key_2"},
                clear=False,
            ):
                req = ChatRequest(message="oi")
                self.assertEqual(resolve_api_keys(req), ["gsk_test_key_1", "AIza_test_key_2"])
                mark_provider_cooldown("groq")
                self.assertEqual(resolve_api_keys(req), ["AIza_test_key_2", "gsk_test_key_1"])
        finally:
            clear_gemini_model_cache()

    async def test_gemini_complete_chat_strips_thoughts_and_falls_back_on_scratchpad(self):
        from unittest.mock import AsyncMock, patch
        from app.services.llm.gemini import clear_gemini_model_cache
        from app.services.llm.providers import complete_chat

        clear_gemini_model_cache()
        cache = {}
        side_effects = [
            ("thought\nThe user asked a question. I need to respond as Makise Kurisu.", []),
            ("thought\nQuick check.\n<!--emotion:smile--> Resposta limpa do candidato 2.", []),
        ]
        async with httpx.AsyncClient() as client:
            with patch("app.services.llm.providers.gemini_complete_turn", new=AsyncMock(side_effect=side_effects)):
                raw_reply, used, _sel, fallbacks, _ms = await complete_chat(
                    client,
                    "gemini",
                    "AIza_test_key_strip",
                    "sys",
                    [],
                    "oi",
                    ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
                    True,
                    cache,
                )
        self.assertEqual(used, "gemini-2.5-flash-lite")
        self.assertEqual(fallbacks, 1)
        self.assertIn("Resposta limpa do candidato 2.", raw_reply)
        self.assertNotIn("Quick check", raw_reply)


if __name__ == "__main__":
    unittest.main()
