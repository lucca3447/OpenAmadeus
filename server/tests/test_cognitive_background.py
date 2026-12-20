import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx

from app.schemas.cognitive import SleepTimeConsolidation
from app.services.llm import background as bg_module
from app.services.llm.background import _extract_json_payload, complete_background, sanitize_gemini_schema
from app.services.llm.registry import ConnectionSpec, build_target_from_connection, runtime_connections
from app.services.vram_profile import vram_coordinator

REAL_ASYNC_CLIENT = httpx.AsyncClient

_FORBIDDEN_GEMINI_KEYS = {
    "$defs",
    "definitions",
    "$ref",
    "additionalProperties",
    "title",
    "default",
    "examples",
    "anyOf",
    "oneOf",
    "allOf",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "pattern",
    "const",
}


def _walk_schema_nodes(node, visitor):
    if not isinstance(node, dict):
        return
    visitor(node)
    props = node.get("properties")
    if isinstance(props, dict):
        for prop_schema in props.values():
            _walk_schema_nodes(prop_schema, visitor)
    if isinstance(node.get("items"), dict):
        _walk_schema_nodes(node["items"], visitor)


class TestGeminiSchemaSanitizer(unittest.TestCase):
    def test_01_sanitize_sleep_time_schema_removes_unsupported_keys_and_preserves_structure(self):
        raw = SleepTimeConsolidation.model_json_schema()
        sanitized = sanitize_gemini_schema(raw)

        found_forbidden = []
        object_nodes = []

        def check_node(node):
            for k in node:
                if k in _FORBIDDEN_GEMINI_KEYS:
                    found_forbidden.append(k)
            if node.get("type") == "OBJECT":
                object_nodes.append(node)
                props = node.get("properties")
                self.assertIsInstance(props, dict)
                self.assertGreater(len(props), 0)
                for req in node.get("required", []):
                    self.assertIn(req, props)

        _walk_schema_nodes(sanitized, check_node)
        self.assertEqual(found_forbidden, [])
        self.assertGreaterEqual(len(object_nodes), 3)

        patch_props = sanitized["properties"]["core_memory_updates"]["properties"]
        for key in ("operator_profile", "current_projects", "preferences", "open_loops"):
            self.assertEqual(patch_props[key]["type"], "STRING")
            self.assertTrue(patch_props[key]["nullable"])

        facts_schema = sanitized["properties"]["facts"]
        self.assertEqual(facts_schema["type"], "ARRAY")
        self.assertEqual(facts_schema["items"]["type"], "OBJECT")
        self.assertEqual(facts_schema["items"]["properties"]["category"]["enum"], [
            "user", "research", "relationship", "anecdote", "biography"
        ])


class TestBackgroundRunner(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        runtime_connections.clear()
        vram_coordinator.reset_for_tests()

    def tearDown(self) -> None:
        runtime_connections.clear()
        vram_coordinator.reset_for_tests()

    def _mock_transport(self, handler):
        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return REAL_ASYNC_CLIENT(*args, **kwargs)

        return patch.object(bg_module.httpx, "AsyncClient", factory)

    async def test_01_gemini_happy_path_and_thought_filtering(self):
        captured = {}
        valid_payload = {
            "session_summary": "Debate sobre design de agentes e memória.",
            "core_memory_updates": {"current_projects": "OpenAmadeus Cognitive Core"},
            "facts": [
                {
                    "title": "Foco de Estudo",
                    "content": "Preparando entrevistas de engenharia de IA.",
                    "category": "user",
                    "confidence": 0.92,
                    "emotional_weight": "Determinação",
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "internal scratchpad"},
                                    {"text": json.dumps(valid_payload)},
                                ]
                            }
                        }
                    ]
                },
            )

        env = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "gem_test_key",
            "GROQ_API_KEY": "gsk_test_key",
        }
        with patch.dict(os.environ, env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate session", SleepTimeConsolidation)

        self.assertIsNotNone(res.data)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.schema_retries, 0)
        self.assertEqual(res.failovers, 0)
        self.assertEqual(
            captured["body"]["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertIn("responseSchema", captured["body"]["generationConfig"])
        self.assertEqual(
            res.data.core_memory_updates.current_projects,
            "OpenAmadeus Cognitive Core",
        )
        self.assertEqual(len(res.data.facts), 1)

    async def test_02_schema_validation_retry_recovers_on_second_attempt(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            calls.append(body)
            if len(calls) == 1:
                text = "{not-valid-json"
            else:
                text = "```json\n" + json.dumps({
                    "session_summary": "Resumo corrigido após erro de schema.",
                    "core_memory_updates": {"preferences": "Prefere respostas diretas."},
                    "facts": [],
                }) + "\n```"
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": text}]}}]},
            )

        env = {"AMADEUS_BG_PROVIDER": "gemini", "GEMINI_API_KEY": "gem_retry_key"}
        with patch.dict(os.environ, env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate", SleepTimeConsolidation, max_retries=1)

        self.assertEqual(len(calls), 2)
        self.assertIsNotNone(res.data)
        self.assertEqual(res.schema_retries, 1)
        self.assertEqual(res.failovers, 0)
        self.assertEqual(res.data.core_memory_updates.preferences, "Prefere respostas diretas.")
        self.assertIn("failed validation", calls[1]["contents"][-1]["parts"][0]["text"])

    async def test_03_gemini_failure_fails_over_to_groq(self):
        seen_hosts = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_hosts.append(request.url.host)
            if "googleapis.com" in request.url.host:
                return httpx.Response(429, text="quota exceeded")
            body = json.loads(request.content)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({
                                    "session_summary": "Consolidado via Groq failover.",
                                    "core_memory_updates": {"open_loops": "Revisar fatia 1"},
                                    "facts": [],
                                })
                            }
                        }
                    ]
                },
            )

        env = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "gem_429_key",
            "GROQ_API_KEY": "gsk_ok_key",
        }
        with patch.dict(os.environ, env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate", SleepTimeConsolidation)

        self.assertIsNotNone(res.data)
        self.assertEqual(res.provider, "groq")
        self.assertEqual(res.failovers, 1)
        self.assertEqual(len(seen_hosts), 2)
        self.assertEqual(res.data.core_memory_updates.open_loops, "Revisar fatia 1")

    async def test_04_offline_and_total_failure_degrade_safely(self):
        http_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls
            http_calls += 1
            return httpx.Response(500, text="server error")

        env_offline = {"AMADEUS_BG_PROVIDER": "auto", "GEMINI_API_KEY": "", "GROQ_API_KEY": ""}
        with patch.dict(os.environ, env_offline, clear=False), self._mock_transport(handler):
            res_off = await complete_background("Consolidate", SleepTimeConsolidation)

        self.assertIsNone(res_off.data)
        self.assertEqual(res_off.provider, "offline")
        self.assertEqual(http_calls, 0)

        env_fail = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "gem_fail",
            "GROQ_API_KEY": "gsk_fail",
        }
        with patch.dict(os.environ, env_fail, clear=False), self._mock_transport(handler):
            res_fail = await complete_background("Consolidate", SleepTimeConsolidation)

        self.assertIsNone(res_fail.data)
        self.assertIsNotNone(res_fail.error)
        self.assertEqual(res_fail.failovers, 1)

    async def test_05_http_404_discovers_active_model_fallback(self):
        from app.services.llm.gemini import clear_gemini_model_cache

        clear_gemini_model_cache()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and "models?" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-custom-flash-lite",
                                "supportedGenerationMethods": ["generateContent"],
                            }
                        ]
                    },
                )
            if "gemini-custom-flash-lite:generateContent" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": json.dumps({
                                                "session_summary": "Recuperado via discovery 404.",
                                                "core_memory_updates": {},
                                                "facts": [],
                                            })
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(404, text="model not found")

        env = {
            "AMADEUS_BG_PROVIDER": "gemini",
            "GEMINI_API_KEY": "gem_404_discover",
            "AMADEUS_BG_GEMINI_MODEL": "",
        }
        with patch.dict(os.environ, env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate", SleepTimeConsolidation)

        self.assertIsNotNone(res.data)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.model, "gemini-custom-flash-lite")
        self.assertGreaterEqual(res.failovers, 1)

    def test_06_extract_json_payload_strips_think_tags_fences_and_prose(self):
        wrapped = (
            "<think>Let me analyze {some braces} carefully.</think>\n"
            "Sure, here is the JSON:\n"
            "```json\n"
            '{"session_summary": "Operator uses {React} and Python.", "facts": []}\n'
            "```\n"
            "Hope this helps!"
        )
        extracted = _extract_json_payload(wrapped)
        parsed = json.loads(extracted)
        self.assertEqual(parsed["session_summary"], "Operator uses {React} and Python.")

        thought_prose = (
            "<thought>Internal plan</thought> Result: "
            '{"session_summary": "Clean object", "facts": []} trailing note.'
        )
        self.assertEqual(json.loads(_extract_json_payload(thought_prose))["session_summary"], "Clean object")

        self.assertEqual(_extract_json_payload("<think>unclosed reasoning without json"), "")

    async def test_07_ui_connection_registry_without_env_keys_and_cloud_to_local_failover(self):
        seen_urls = []
        valid_json = json.dumps({
            "session_summary": "Failover para Ollama local com tag think.",
            "core_memory_updates": {"preferences": "Prefere espresso duplo."},
            "facts": [
                {
                    "title": "Cafe Favorito",
                    "content": "Operador toma espresso duplo sem acucar.",
                    "category": "user",
                    "confidence": 0.91,
                    "emotional_weight": "Factual",
                }
            ],
        })

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            if "api.deepseek.com" in str(request.url):
                return httpx.Response(429, text="rate limited")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": f"<think>extracting facts...</think>\n```json\n{valid_json}\n```"
                            }
                        }
                    ]
                },
            )

        cloud_target = build_target_from_connection(
            ConnectionSpec(
                id="ui-deepseek",
                label="DeepSeek",
                codec="openai",
                base_url="https://api.deepseek.com/v1",
                api_key="sk-ui-deepseek-test",
                model="deepseek-chat",
                enabled=True,
                preset_id="deepseek",
            ),
            "https://api.deepseek.com/v1",
        )
        local_target = build_target_from_connection(
            ConnectionSpec(
                id="ui-ollama",
                label="Ollama Local",
                codec="openai",
                base_url="http://127.0.0.1:11434/v1",
                api_key="",
                model="qwen3:8b",
                enabled=True,
                preset_id="ollama",
            ),
            "http://127.0.0.1:11434/v1",
        )
        runtime_connections.remember([local_target, cloud_target])

        empty_env = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "",
            "GEMINI_API_KEYS": "",
            "GROQ_API_KEY": "",
            "GROQ_API_KEYS": "",
            "OPENROUTER_API_KEY": "",
            "OPENROUTER_API_KEYS": "",
            "DEEPSEEK_API_KEY": "",
            "MISTRAL_API_KEY": "",
            "AMADEUS_LOCAL_LLM_URL": "",
            "AMADEUS_LOCAL_LLM_MODEL": "",
        }
        with patch.dict(os.environ, empty_env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate session", SleepTimeConsolidation)

        self.assertIsNotNone(res.data)
        # Cloud-first: DeepSeek tried first, then failed over to local Ollama
        self.assertEqual(len(seen_urls), 2)
        self.assertIn("api.deepseek.com", seen_urls[0])
        self.assertIn("127.0.0.1:11434", seen_urls[1])
        self.assertEqual(res.provider, "local")
        self.assertEqual(res.failovers, 1)
        self.assertEqual(len(res.data.facts), 1)
        self.assertEqual(res.data.facts[0].title, "Cafe Favorito")

    async def test_08_vram_guard_defers_local_bg_during_game_mode(self):
        http_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls
            http_calls += 1
            return httpx.Response(200, json={"choices": []})

        local_target = build_target_from_connection(
            ConnectionSpec(
                id="ui-ollama-game",
                label="Ollama Local",
                codec="openai",
                base_url="http://127.0.0.1:11434/v1",
                api_key="",
                model="qwen3:8b",
                enabled=True,
                preset_id="ollama",
            ),
            "http://127.0.0.1:11434/v1",
        )
        runtime_connections.remember([local_target])
        vram_coordinator.set_game_mode(True)

        empty_env = {
            "AMADEUS_BG_PROVIDER": "auto",
            "GEMINI_API_KEY": "",
            "GROQ_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
            "MISTRAL_API_KEY": "",
            "AMADEUS_LOCAL_LLM_URL": "",
        }
        with patch.dict(os.environ, empty_env, clear=False), self._mock_transport(handler):
            res = await complete_background("Consolidate session", SleepTimeConsolidation)

        self.assertIsNone(res.data)
        self.assertEqual(res.provider, "offline")
        self.assertEqual(res.error_code, "vram_guard_game_mode")
        self.assertEqual(http_calls, 0)


if __name__ == "__main__":
    unittest.main()
