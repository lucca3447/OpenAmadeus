"""Unit tests for v0.7.0 Wave 1: Unified 2-codec SDK adapter, multi-key rotation, local LLM discovery & SSRF."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.chat import ChatRequest, LLMRequestConfig
from app.services.llm.background import _build_candidates, complete_background
from app.services.llm.codecs import openai_complete_turn
from app.services.llm.gemini import clear_gemini_model_cache, is_provider_cooled, mark_provider_cooldown
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.llm.targets import (
    build_cloud_target,
    build_local_target,
    discover_local_llm_endpoints,
    list_openai_compat_models,
    parse_api_key_list,
    resolve_provider_targets,
    validate_llm_base_url,
)


class _DummyBgOut(BaseModel):
    summary: str


class TestUnifiedLlmAndLocal(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        clear_gemini_model_cache()
        LLMOrchestrator().model_cache.clear()

    def tearDown(self) -> None:
        clear_gemini_model_cache()

    async def test_01_multi_key_parsing_and_same_provider_429_rotation(self) -> None:
        keys = parse_api_key_list("gsk_first_key_1111, gsk_second_key_2222\ngsk_first_key_1111")
        self.assertEqual(keys, ["gsk_first_key_1111", "gsk_second_key_2222"])

        t1 = build_cloud_target("gsk_first_key_1111")
        t2 = build_cloud_target("gsk_second_key_2222")
        self.assertNotEqual(t1.cooldown_key, t2.cooldown_key)

        # Cooling key #1 must NOT cool down key #2 of the same provider
        mark_provider_cooldown(t1.cooldown_key)
        self.assertTrue(is_provider_cooled(t1.cooldown_key))
        self.assertFalse(is_provider_cooled(t2.cooldown_key))

        req = ChatRequest(
            message="Oi",
            apiKey="gsk_first_key_1111",
            apiKeys=["gsk_second_key_2222"],
            allowModelFallback=True,
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "OPENROUTER_API_KEY": ""}, clear=False):
            targets = await resolve_provider_targets(req)
        self.assertEqual([t.api_key for t in targets], ["gsk_second_key_2222", "gsk_first_key_1111"])

    async def test_02_auto_routing_cloud_first_and_local_selected_priority(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "OPENROUTER_API_KEY": ""}, clear=False):
            # Auto mode without local model selected -> Cloud first, Local fallback
            req_auto = ChatRequest(
                message="Teste",
                apiKey="gsk_cloud_key_123456",
                llmConfig=LLMRequestConfig(
                    mode="auto",
                    baseUrl="http://127.0.0.1:11434/v1",
                    localModel="qwen2.5:7b",
                ),
                allowModelFallback=True,
            )
            targets_auto = await resolve_provider_targets(req_auto)
            self.assertEqual([t.provider for t in targets_auto], ["groq", "local"])

            # Auto mode with local model explicitly selected -> Local first, Cloud fallback
            req_local_sel = ChatRequest(
                message="Teste",
                apiKey="gsk_cloud_key_123456",
                selectedModel="qwen2.5:7b",
                llmConfig=LLMRequestConfig(
                    mode="auto",
                    baseUrl="http://127.0.0.1:11434/v1",
                    localModel="qwen2.5:7b",
                ),
                allowModelFallback=True,
            )
            targets_local_sel = await resolve_provider_targets(req_local_sel)
            self.assertEqual([t.provider for t in targets_local_sel], ["local", "groq"])

            # Strict mode (allowModelFallback=False) -> only 1 target
            req_strict = ChatRequest(
                message="Teste",
                apiKey="gsk_cloud_key_123456",
                llmConfig=LLMRequestConfig(
                    mode="local",
                    baseUrl="http://127.0.0.1:11434/v1",
                    localModel="qwen2.5:7b",
                ),
                allowModelFallback=False,
            )
            targets_strict = await resolve_provider_targets(req_strict)
            self.assertEqual([t.provider for t in targets_strict], ["local"])

    async def test_03_ssrf_blocks_metadata_private_lan_and_embedded_creds(self) -> None:
        with patch.dict(os.environ, {"AMADEUS_LLM_ALLOWED_HOSTS": "", "AMADEUS_VISION_ALLOWED_HOSTS": ""}, clear=False):
            url_meta, err_meta = await validate_llm_base_url("http://169.254.169.254/v1")
            self.assertIsNone(url_meta)
            self.assertTrue(err_meta)

            url_lan, err_lan = await validate_llm_base_url("http://192.168.1.50:11434/v1")
            self.assertIsNone(url_lan)
            self.assertTrue(err_lan)

            url_creds, err_creds = await validate_llm_base_url("http://admin:secret@127.0.0.1:11434/v1")
            self.assertIsNone(url_creds)
            self.assertTrue(err_creds)

            url_ok, err_ok = await validate_llm_base_url("http://127.0.0.1:11434")
            self.assertEqual(url_ok, "http://127.0.0.1:11434/v1")
            self.assertIsNone(err_ok)

    async def test_04_local_discovery_ollama_and_lmstudio_filters_embeddings(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if u == "http://127.0.0.1:11434/v1/models":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "qwen2.5:7b"},
                            {"id": "nomic-embed-text:latest"},
                            {"id": "llama3.2-vision:11b"},
                        ]
                    },
                )
            if u == "http://127.0.0.1:11434/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen2.5:7b", "size": 4_500_000_000}]},
                )
            if u == "http://127.0.0.1:11434/api/ps":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen2.5:7b", "size_vram": 5_100_000_000}]},
                )
            return httpx.Response(503, text="offline")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await list_openai_compat_models(client, "http://127.0.0.1:11434/v1")
            self.assertTrue(res["ok"])
            self.assertEqual(res["runtime"], "ollama")
            ids = [m["id"] for m in res["models"]]
            self.assertIn("qwen2.5:7b", ids)
            self.assertIn("llama3.2-vision:11b", ids)
            self.assertNotIn("nomic-embed-text:latest", ids)
            qwen_entry = next(m for m in res["models"] if m["id"] == "qwen2.5:7b")
            self.assertTrue(qwen_entry["loaded"])
            self.assertGreater(qwen_entry["vramMb"], 4000)

            auto = await discover_local_llm_endpoints(client)
            self.assertTrue(auto["ok"])
            self.assertEqual(auto["runtime"], "ollama")

    async def test_05_local_model_http_400_unsupported_tools_retries_without_tools(self) -> None:
        seen_payloads = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if "tools" in body:
                return httpx.Response(
                    400,
                    json={"error": {"message": "registry.ollama.ai/library/gemma2 does not support tools"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "created": 123,
                    "model": "gemma2:9b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Resposta local sem tools."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        target = build_local_target("http://127.0.0.1:11434/v1", default_model="gemma2:9b")
        tools = [
            {
                "type": "function",
                "function": {"name": "demo_tool", "description": "demo", "parameters": {"type": "object"}},
            }
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            text, calls = await openai_complete_turn(
                client,
                target,
                "gemma2:9b",
                [{"role": "user", "content": "Oi"}],
                tools=tools,
            )
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("tools", seen_payloads[0])
        self.assertNotIn("tools", seen_payloads[1])
        self.assertEqual(text, "Resposta local sem tools.")
        self.assertEqual(calls, [])

    async def test_06_background_cloud_first_and_offline_local_fallback(self) -> None:
        # Cloud-first in auto: when GEMINI_API_KEY exists, local is NOT appended
        with patch.dict(
            os.environ,
            {
                "AMADEUS_BG_PROVIDER": "auto",
                "GEMINI_API_KEY": "AIzaSy_bg_cloud_key",
                "GROQ_API_KEY": "",
                "OPENROUTER_API_KEY": "",
                "AMADEUS_LOCAL_LLM_URL": "http://127.0.0.1:11434/v1",
                "AMADEUS_LOCAL_LLM_MODEL": "qwen2.5:7b",
            },
            clear=False,
        ):
            cands = _build_candidates()
            self.assertTrue(all(p == "gemini" for p, _, _ in cands))

        # 100% offline in auto (no cloud keys): uses local LLM
        def local_bg_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": '{"summary": "Consolidado offline"}'}}
                    ]
                },
            )

        with patch.dict(
            os.environ,
            {
                "AMADEUS_BG_PROVIDER": "auto",
                "GEMINI_API_KEY": "",
                "GEMINI_API_KEYS": "",
                "GROQ_API_KEY": "",
                "GROQ_API_KEYS": "",
                "OPENROUTER_API_KEY": "",
                "OPENROUTER_API_KEYS": "",
                "AMADEUS_LOCAL_LLM_URL": "http://127.0.0.1:11434/v1",
                "AMADEUS_LOCAL_LLM_MODEL": "qwen2.5:7b",
            },
            clear=False,
        ):
            async with httpx.AsyncClient(transport=httpx.MockTransport(local_bg_handler)) as client:
                bg_res = await complete_background("Resumo", _DummyBgOut, client=client)
            self.assertIsNotNone(bg_res.data)
            self.assertEqual(bg_res.provider, "local")
            self.assertEqual(bg_res.data.summary, "Consolidado offline")

    async def test_07_invalid_primary_key_fails_over_to_backup_and_strict_mode_semantics(self) -> None:
        from app.services.llm import orchestrator as orch_module
        from app.services.llm.gemini import GeminiError
        from app.services.llm.providers import is_provider_failover_error

        # Auth/invalid key errors must trigger inter-target failover
        self.assertTrue(is_provider_failover_error(GeminiError(400, "[GEMINI • gemini-3.5-flash-lite] API key not valid.")))
        self.assertTrue(is_provider_failover_error(GeminiError(401, "[GROQ • llama] Invalid API Key")))
        self.assertTrue(is_provider_failover_error(GeminiError(403, "Forbidden")))

        # Strict mode preserves same-provider backup keys (keeps locked model intact)
        req_same_prov_strict = ChatRequest(
            message="Oi",
            apiKey="garbage_primary_key",
            apiKeys=["AIzaSy_real_backup_gemini"],
            selectedModel="gemini-3.5-flash-lite",
            allowModelFallback=False,
        )
        same_targets = await resolve_provider_targets(req_same_prov_strict)
        self.assertEqual([t.api_key for t in same_targets], ["garbage_primary_key", "AIzaSy_real_backup_gemini"])

        # Strict mode blocks cross-provider backup keys (would switch models)
        req_cross_prov_strict = ChatRequest(
            message="Oi",
            apiKey="garbage_primary_key",
            apiKeys=["gsk_real_backup_groq"],
            selectedModel="gemini-3.5-flash-lite",
            allowModelFallback=False,
        )
        cross_strict_targets = await resolve_provider_targets(req_cross_prov_strict)
        self.assertEqual([t.api_key for t in cross_strict_targets], ["garbage_primary_key"])

        # End-to-end stream_chat failover: bad primary key (400 API key not valid) -> valid Groq backup key
        real_client_cls = httpx.AsyncClient
        seen_hosts = []

        def failover_handler(request: httpx.Request) -> httpx.Response:
            seen_hosts.append(request.url.host)
            if "googleapis.com" in request.url.host:
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}},
                )
            if "api.groq.com" in request.url.host:
                if request.url.path.endswith("/models"):
                    return httpx.Response(200, json={"data": [{"id": "llama-3.3-70b-versatile"}]})
                sse_body = (
                    f"data: {json.dumps({'choices': [{'delta': {'content': '<!--emotion:smile--> Failover funcionou!'}}]})}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(200, content=sse_body)
            return httpx.Response(404)

        def mock_factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(failover_handler)
            return real_client_cls(*args, **kwargs)

        orch = LLMOrchestrator()
        req_cascade = ChatRequest(
            message="ola",
            apiKey="qualquer_coisa_invalida",
            apiKeys=["gsk_real_backup_groq_9999"],
            selectedModel="gemini-3.5-flash-lite",
            allowModelFallback=True,
        )
        events = []
        with patch.object(orch_module.httpx, "AsyncClient", mock_factory):
            async for ev in orch.stream_chat(req_cascade):
                events.append(ev)

        done_ev = next(e for e in events if e["event"] == "done")
        self.assertFalse(done_ev["response"].get("error"))
        self.assertIn("Failover funcionou", done_ev["response"]["response"])
        self.assertIn("generativelanguage.googleapis.com", seen_hosts)
        self.assertIn("api.groq.com", seen_hosts)

        # Strict mode with cross-provider backup returns clear hint about Modo FIXO
        events_strict = []
        with patch.object(orch_module.httpx, "AsyncClient", mock_factory):
            async for ev in orch.stream_chat(req_cross_prov_strict):
                events_strict.append(ev)
        done_strict = next(e for e in events_strict if e["event"] == "done")
        self.assertIn("Modo FIXO", done_strict["response"].get("error") or "")


if __name__ == "__main__":
    unittest.main()
