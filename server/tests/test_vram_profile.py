"""Unit tests for v0.7.0 Wave 1: Automatic VRAM Guard (ADR-05) & user TTS/Vision offload toggles."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.v1.endpoints.llm import VramProfileUpdateRequest, llm_status, update_vram_profile
from app.schemas.chat import ChatRequest, LLMRequestConfig, VisionImageAttachment, VisionRequestConfig
from app.services.llm.codecs import (
    _LLAMACPP_SEEN_ZONE1_KEYS,
    _LLAMACPP_ZONE1_CACHE_MAX_ENTRIES,
    _mark_llamacpp_zone1_seen,
    openai_complete_turn,
    openai_stream_turn,
    reset_llamacpp_zone1_cache,
)
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.llm.targets import (
    build_cloud_target,
    build_llamacpp_launch_guard,
    build_local_target,
    inspect_llamacpp_runtime_guard,
)
from app.services.metrics import metrics_registry
from app.services.vram_profile import (
    ANTI_SYSMEM_MARGIN_MB,
    DESKTOP_VRM_RESERVE_MB,
    ENVELOPE_SUBPROFILES,
    RECOMMENDED_KV_CACHE_FLAGS,
    VRAM_SAFETY_MARGIN_MB,
    build_llamacpp_server_flags,
    classify_hardware_envelope,
    detect_llamacpp_kv_reprocess,
    evaluate_vram_policy,
    is_qwen35_model,
    sanitize_llamacpp_env,
    vram_coordinator,
)
from app.services.voice_service import synthesize_speech

_TINY_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"


class TestVramProfileGuard(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        vram_coordinator.reset_for_tests()
        metrics_registry.reset()
        reset_llamacpp_zone1_cache()

    def tearDown(self) -> None:
        vram_coordinator.reset_for_tests()
        metrics_registry.reset()
        reset_llamacpp_zone1_cache()

    def test_01_8gb_gpu_with_local_llm_blocks_local_tts_and_vision_when_toggles_on(self) -> None:
        gpu_8gb = {"available": True, "name": "RTX 4060", "vram_total_mb": 8192, "vram_free_mb": 6500}
        dec = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_8gb,
            local_llm_active=True,
            local_llm_model="qwen2.5:7b",
            estimated_local_llm_mb=5800,
            auto_offload_local_tts=True,
            auto_offload_local_vision=True,
        )
        self.assertEqual(dec.effective_profile, "balanced_8gb")
        self.assertFalse(dec.allow_local_qwen_tts)
        self.assertFalse(dec.allow_local_vision)
        self.assertEqual(dec.reason_code, "local_llm_on_8gb_gpu")

        # User explicitly unchecks both toggles -> neither is offloaded
        dec_kept = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_8gb,
            local_llm_active=True,
            local_llm_model="qwen2.5:7b",
            estimated_local_llm_mb=5800,
            auto_offload_local_tts=False,
            auto_offload_local_vision=False,
        )
        self.assertTrue(dec_kept.allow_local_qwen_tts)
        self.assertTrue(dec_kept.allow_local_vision)

    def test_02_16gb_gpu_allows_8b_coexistence_but_offloads_27b(self) -> None:
        gpu_16gb = {"available": True, "name": "RTX 4080", "vram_total_mb": 16384, "vram_free_mb": 10000}
        dec_8b = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_16gb,
            local_llm_active=True,
            local_llm_model="llama3.1:8b",
            estimated_local_llm_mb=5800,
        )
        self.assertTrue(dec_8b.allow_local_qwen_tts)
        self.assertTrue(dec_8b.allow_local_vision)

        dec_27b = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_16gb,
            local_llm_active=True,
            local_llm_model="gemma3:27b",
            estimated_local_llm_mb=19000,
        )
        self.assertFalse(dec_27b.allow_local_qwen_tts)
        self.assertFalse(dec_27b.allow_local_vision)
        self.assertEqual(dec_27b.reason_code, "vram_budget_exceeded")

    def test_03_manual_never_overrides_and_cloud_cpu_offloads(self) -> None:
        gpu_8gb = {"available": True, "name": "RTX 3070", "vram_total_mb": 8192, "vram_free_mb": 2000}
        dec_manual = evaluate_vram_policy(
            profile="manual",
            gpu=gpu_8gb,
            local_llm_active=True,
            game_mode_active=True,
        )
        self.assertTrue(dec_manual.allow_local_qwen_tts)
        self.assertTrue(dec_manual.allow_local_vision)

        dec_cpu = evaluate_vram_policy(
            profile="cloud_cpu",
            gpu=gpu_8gb,
            local_llm_active=False,
            game_mode_active=False,
        )
        self.assertFalse(dec_cpu.allow_local_qwen_tts)
        self.assertFalse(dec_cpu.allow_local_vision)
        self.assertEqual(dec_cpu.reason_code, "cloud_cpu_profile")

    def test_04_game_mode_offloads_local_vision_to_cloud_when_toggle_on(self) -> None:
        vram_coordinator.set_game_mode(True)
        req = ChatRequest(
            message="Veja isso",
            images=[VisionImageAttachment(data=_TINY_PNG, mimeType="image/png", source="screen")],
            visionConfig=VisionRequestConfig(mode="local", localBaseUrl="http://127.0.0.1:11434/v1", localModel="llava:7b"),
            llmConfig=LLMRequestConfig(vramProfile="auto", autoOffloadLocalVision=True),
        )
        cloud_targets = [build_cloud_target("AIzaSy_cloud_vision_key")]
        orch = LLMOrchestrator()
        vroute = orch._resolve_vision_route(req, cloud_targets, allow_fallback=True)
        self.assertFalse(vroute["is_local_vision"])
        self.assertTrue(vroute["vram_vision_offloaded"])

        # When user disables autoOffloadLocalVision, local VLM stays active
        req_keep = ChatRequest(
            message="Veja isso",
            images=[VisionImageAttachment(data=_TINY_PNG, mimeType="image/png", source="screen")],
            visionConfig=VisionRequestConfig(mode="local", localBaseUrl="http://127.0.0.1:11434/v1", localModel="llava:7b"),
            llmConfig=LLMRequestConfig(vramProfile="auto", autoOffloadLocalVision=False),
        )
        vroute_keep = orch._resolve_vision_route(req_keep, cloud_targets, allow_fallback=True)
        self.assertTrue(vroute_keep["is_local_vision"])
        self.assertFalse(vroute_keep["vram_vision_offloaded"])

    async def test_05_voice_service_offloads_local_qwen_to_kokoro_cpu_on_8gb_conflict(self) -> None:
        gpu_8gb = {"available": True, "name": "RTX 4060", "vram_total_mb": 8192, "vram_free_mb": 4000}
        vram_coordinator.mark_local_llm_active(model="qwen2.5:7b", vram_mb=5500)
        metrics_out = {}

        with (
            patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_8gb),
            patch("app.services.voice_service.QwenTTSManager.is_running_local", return_value=True),
            patch("app.services.voice_service.QwenTTSManager.shutdown", new=AsyncMock(return_value=True)) as mock_shutdown,
            patch("app.services.voice_service.KokoroTTSManager.is_available", return_value=True),
            patch("app.services.voice_service.KokoroTTSManager.supports_language", return_value=True),
            patch("app.services.voice_service.KokoroTTSManager.unload", return_value=False),
            patch("app.services.voice_service.KokoroTTSManager.resolve_voice_and_lang", return_value=("pf_dora", "pt")),
            patch("app.services.voice_service.KokoroTTSManager.synthesize", new=AsyncMock(return_value=b"RIFF\x00\x00\x00\x00WAVE")),
        ):
            ctype, stream = await synthesize_speech(
                text="Teste de guarda de VRAM.",
                engine="qwen3",
                qwen_mode="local",
                qwen_remote_url=None,
                lang="pt",
                vram_profile="auto",
                auto_offload_local_tts=True,
                metrics_out=metrics_out,
            )
            chunks = [c async for c in stream]

        self.assertEqual(ctype, "audio/wav")
        self.assertTrue(chunks)
        mock_shutdown.assert_awaited()
        self.assertEqual(metrics_out.get("engine_used"), "kokoro")
        self.assertIn("offloaded_to_kokoro_cpu", metrics_out.get("vram_action", ""))

    def test_06_envelopes_e0_to_e3_and_6gb_reserve_subprofiles(self) -> None:
        self.assertEqual(DESKTOP_VRM_RESERVE_MB, 973)
        self.assertEqual(ANTI_SYSMEM_MARGIN_MB, 666)
        self.assertEqual(VRAM_SAFETY_MARGIN_MB, 1024)
        self.assertEqual(classify_hardware_envelope(0, False, "auto"), "E0")
        self.assertEqual(classify_hardware_envelope(6144, True, "auto"), "E1")
        self.assertEqual(classify_hardware_envelope(12288, True, "auto"), "E2")
        self.assertEqual(classify_hardware_envelope(16384, True, "auto"), "E3")

        gpu_6gb = {"available": True, "name": "RTX 3060 Laptop", "vram_total_mb": 6144, "vram_free_mb": 5100}
        for key in ("E0", "E1-A", "E1-B", "E1-C", "E1-D"):
            self.assertIn(key, ENVELOPE_SUBPROFILES)
            if key.startswith("E1-"):
                sp = ENVELOPE_SUBPROFILES[key]
                self.assertEqual(sp["vram_ceiling_mb"], 6144)
                self.assertEqual(sp["desktop_reserve_mb"], DESKTOP_VRM_RESERVE_MB)
                self.assertGreaterEqual(sp["expected_free_margin_mb"], ANTI_SYSMEM_MARGIN_MB)

        d_e1a = evaluate_vram_policy(profile="e1_a", gpu=gpu_6gb, local_llm_active=True, local_llm_model="qwen3.5-4b")
        self.assertEqual(d_e1a.envelope, "E1")
        self.assertEqual(d_e1a.active_subprofile, "E1-A")
        self.assertFalse(d_e1a.allow_local_qwen_tts)
        self.assertFalse(d_e1a.allow_local_vision)

        d_e1b = evaluate_vram_policy(profile="e1_b", gpu=gpu_6gb, local_llm_active=False)
        self.assertEqual(d_e1b.active_subprofile, "E1-B")
        self.assertTrue(d_e1b.allow_local_qwen_tts)
        self.assertFalse(d_e1b.allow_local_vision)
        self.assertEqual(d_e1b.llamacpp_flags, ())
        self.assertEqual(d_e1b.kv_cache_flags, ())
        self.assertFalse(any("Qwen3.5-4B" in m for m in d_e1b.coexistence_plan["llm"]))

        d_e1c = evaluate_vram_policy(profile="e1_c", gpu=gpu_6gb, local_llm_active=False)
        self.assertEqual(d_e1c.active_subprofile, "E1-C")
        self.assertFalse(d_e1c.allow_local_qwen_tts)
        self.assertTrue(d_e1c.allow_local_vision)
        self.assertEqual(d_e1c.llamacpp_flags, ())

        d_e1d = evaluate_vram_policy(profile="e1_d", gpu=gpu_6gb, local_llm_active=False)
        self.assertEqual(d_e1d.active_subprofile, "E1-D")
        self.assertFalse(d_e1d.allow_local_qwen_tts)
        self.assertFalse(d_e1d.allow_local_vision)
        self.assertEqual(d_e1d.llamacpp_flags, ())
        self.assertEqual(d_e1d.kv_cache_flags, ())
        self.assertFalse(any("Qwen3.5-4B" in m for m in d_e1d.coexistence_plan["llm"]))

        d_e0 = evaluate_vram_policy(profile="e0", gpu=gpu_6gb, local_llm_active=False)
        self.assertEqual(d_e0.envelope, "E0")
        self.assertEqual(d_e0.active_subprofile, "E0")
        self.assertFalse(d_e0.allow_local_qwen_tts)
        self.assertFalse(d_e0.allow_local_vision)
        self.assertEqual(d_e0.llamacpp_flags, ())
        self.assertEqual(d_e0.kv_cache_flags, ())

    def test_07_llamacpp_cuda_graph_guard_flags_and_reprocess_detection(self) -> None:
        self.assertTrue(is_qwen35_model("Qwen3.5-4B-Q4_K_M.gguf"))
        self.assertTrue(is_qwen35_model("qwen_3.5:9b"))
        self.assertFalse(is_qwen35_model("qwen2.5:7b"))
        self.assertFalse(is_qwen35_model("llama3.1:8b"))

        orig_env = {"GGML_CUDA_GRAPH_OPT": "1", "PATH": "/usr/bin"}
        sanitized, warnings = sanitize_llamacpp_env(orig_env, "Qwen3.5-4B-Instruct")
        self.assertEqual(orig_env["GGML_CUDA_GRAPH_OPT"], "1")
        self.assertEqual(sanitized["GGML_CUDA_GRAPH_OPT"], "0")
        self.assertEqual(len(warnings), 1)
        self.assertIn("GGML_CUDA_GRAPH_OPT", warnings[0])

        sanitized_other, warnings_other = sanitize_llamacpp_env(orig_env, "llama3.1:8b")
        self.assertEqual(sanitized_other["GGML_CUDA_GRAPH_OPT"], "1")
        self.assertEqual(warnings_other, [])

        flags_6gb = build_llamacpp_server_flags("Qwen3.5-4B", cpu_vision_active=True, vram_tier="6gb")
        for expected in RECOMMENDED_KV_CACHE_FLAGS:
            self.assertIn(expected, flags_6gb)
        self.assertIn("--cache-reuse", RECOMMENDED_KV_CACHE_FLAGS)
        self.assertEqual(RECOMMENDED_KV_CACHE_FLAGS[RECOMMENDED_KV_CACHE_FLAGS.index("--cache-reuse") + 1], "256")
        self.assertIn("-np", flags_6gb)
        self.assertEqual(flags_6gb[flags_6gb.index("-np") + 1], "1")
        self.assertIn("--no-mmproj", flags_6gb)
        self.assertIn("q8_0", flags_6gb)

        flags_8gb = build_llamacpp_server_flags("Qwen3.5-4B", cpu_vision_active=True, vram_tier="8gb")
        self.assertIn("-np", flags_8gb)
        self.assertEqual(flags_8gb[flags_8gb.index("-np") + 1], "1")

        flags_16gb_vlm = build_llamacpp_server_flags("Qwen3.5-9B", cpu_vision_active=False, vram_tier="16gb")
        self.assertNotIn("--no-mmproj", flags_16gb_vlm)
        self.assertNotIn("-np", flags_16gb_vlm)
        self.assertIn("f16", flags_16gb_vlm)

        flags_16gb_legacy = build_llamacpp_server_flags("Qwen3.5-9B", cpu_vision_active=False, vram_tier="16gb_plus")
        self.assertIn("f16", flags_16gb_legacy)

        flags_24gb = build_llamacpp_server_flags("Qwen3.5-27B", cpu_vision_active=False, vram_tier="24gb_plus")
        self.assertIn("f16", flags_24gb)

        guard = build_llamacpp_launch_guard("qwen3.5-4b", cpu_vision_active=True, vram_tier="6gb", env=orig_env)
        self.assertEqual(guard["sanitizedEnv"]["GGML_CUDA_GRAPH_OPT"], "0")
        self.assertEqual(guard["blockedEnvVars"], ["GGML_CUDA_GRAPH_OPT"])
        self.assertIn("--no-mmproj", guard["flags"])

        self.assertTrue(detect_llamacpp_kv_reprocess("WARN slot 0: Forcing Full Prompt Re-Processing due to prefix shift"))
        self.assertFalse(detect_llamacpp_kv_reprocess("slot 0: kv cache reused 512 tokens"))

    async def test_08_codecs_llamacpp_kv_reprocess_tracking_and_bounded_cache(self) -> None:
        target = build_local_target("http://127.0.0.1:8080/v1", runtime="llamacpp")
        sys_msg = {"role": "system", "content": "Zone 1 frozen persona prompt"}
        turn1_msgs = [sys_msg, {"role": "user", "content": "oi"}]
        turn2_msgs = [sys_msg, {"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}, {"role": "user", "content": "tudo bem?"}]
        turn3_changed_zone1 = [{"role": "system", "content": "Zone 1 switched persona"}, *turn2_msgs[1:]]

        def _make_resp(timings):
            msg = SimpleNamespace(content="ok", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], timings=timings)

        fake_sdk = MagicMock()
        fake_sdk.chat.completions.create = AsyncMock(
            side_effect=[
                _make_resp({"prompt_n": 300, "cache_n": 0}),   # turn 1 -> no alert
                _make_resp({"prompt_n": 320, "cache_n": 0}),   # turn 2 same Zone 1 -> alert!
                _make_resp({"prompt_n": 40, "cache_n": 280}),  # turn 2 cache hit -> no alert
                _make_resp({"prompt_n": 350, "cache_n": 0}),   # turn 3 new Zone 1 -> no alert
                _make_resp(None),                               # missing timings -> silent noop
            ]
        )

        with patch("app.services.llm.codecs.build_openai_client", return_value=fake_sdk):
            await openai_complete_turn(MagicMock(), target, "qwen3.5-4b", turn1_msgs)
            self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 0)

            await openai_complete_turn(MagicMock(), target, "qwen3.5-4b", turn2_msgs)
            self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 1)

            await openai_complete_turn(MagicMock(), target, "qwen3.5-4b", turn2_msgs)
            self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 1)

            await openai_complete_turn(MagicMock(), target, "qwen3.5-4b", turn3_changed_zone1)
            self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 1)

            await openai_complete_turn(MagicMock(), target, "qwen3.5-4b", turn2_msgs)
            self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 1)

        # Streaming path: timings on final empty-choices chunk triggers increment once
        async def _fake_stream():
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi", tool_calls=None))])
            yield SimpleNamespace(choices=[], model_extra={"timings": {"prompt_n": 250, "cache_n": 0}})

        stream_sdk = MagicMock()
        stream_sdk.chat.completions.create = AsyncMock(return_value=_fake_stream())
        with patch("app.services.llm.codecs.build_openai_client", return_value=stream_sdk):
            events = [ev async for ev in openai_stream_turn(MagicMock(), target, "qwen3.5-4b", turn2_msgs)]
        self.assertEqual(events, [("delta", "hi")])
        self.assertEqual(metrics_registry.get_llamacpp_kv_reprocess_count(), 2)

        # Bounded cache never grows past _LLAMACPP_ZONE1_CACHE_MAX_ENTRIES (128)
        reset_llamacpp_zone1_cache()
        for idx in range(_LLAMACPP_ZONE1_CACHE_MAX_ENTRIES + 40):
            _mark_llamacpp_zone1_seen(("http://127.0.0.1:8080/v1", "qwen3.5-4b", f"hash-{idx}"))
        self.assertEqual(len(_LLAMACPP_SEEN_ZONE1_KEYS), _LLAMACPP_ZONE1_CACHE_MAX_ENTRIES)
        self.assertNotIn(("http://127.0.0.1:8080/v1", "qwen3.5-4b", "hash-0"), _LLAMACPP_SEEN_ZONE1_KEYS)
        self.assertIn(
            ("http://127.0.0.1:8080/v1", "qwen3.5-4b", f"hash-{_LLAMACPP_ZONE1_CACHE_MAX_ENTRIES + 39}"),
            _LLAMACPP_SEEN_ZONE1_KEYS,
        )

    async def test_09_llm_status_and_vram_profile_endpoint_expose_guard_and_subprofiles(self) -> None:
        gpu_6gb = {"available": True, "name": "RTX 3060 Laptop", "vram_total_mb": 6144, "vram_free_mb": 5200}
        vram_coordinator.mark_local_llm_active(model="Qwen3.5-4B-Q4_K_M", vram_mb=4100)
        metrics_registry.record_llamacpp_kv_reprocess()

        with (
            patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_6gb),
            patch.dict(os.environ, {"GGML_CUDA_GRAPH_OPT": "1"}, clear=False),
        ):
            guard = inspect_llamacpp_runtime_guard("Qwen3.5-4B-Q4_K_M", vram_tier="6gb")
            self.assertEqual(os.environ.get("GGML_CUDA_GRAPH_OPT"), "1")
            self.assertEqual(guard["blockedEnvVars"], ["GGML_CUDA_GRAPH_OPT"])

            status = await llm_status()
            self.assertEqual(status["vram"]["envelope"], "E1")
            self.assertEqual(status["vram"]["active_subprofile"], "E1-A")
            self.assertIn("E1-A", status["vram"]["available_subprofiles"])
            self.assertEqual(status["llamacppGuard"]["kvReprocessCount"], 1)
            self.assertIn("--no-mmproj", status["llamacppGuard"]["flags"])
            self.assertEqual(status["llamacppGuard"]["blockedEnvVars"], ["GGML_CUDA_GRAPH_OPT"])

            # Verify legacy + new subprofile payloads are accepted without breaking compatibility
            for prof in ("tier_6gb", "tier_8gb", "tier_12gb", "tier_16gb", "tier_24gb", "auto", "manual", "e0", "e1_a", "e1_d"):
                res = await update_vram_profile(VramProfileUpdateRequest(profile=prof))
                self.assertTrue(res["ok"])
                self.assertEqual(res["vram"]["profile_requested"], prof)

            # /api/health exposes activeSubprofile alongside legacy vramProfile
            from app.api.v1.endpoints.health import health as health_endpoint

            await update_vram_profile(VramProfileUpdateRequest(profile="e1_a"))
            h_body = health_endpoint()
            self.assertEqual(h_body["vramProfile"], "balanced_8gb")
            self.assertEqual(h_body["activeSubprofile"], "E1-A")
            self.assertIn("openaniDevice", h_body)
            self.assertIn("openaniMode", h_body)

    def test_08_openani_dynamic_vram_remote_vs_local_and_hysteresis(self) -> None:
        gpu_6gb = {"available": True, "name": "RTX 3050", "vram_total_mb": 6144, "vram_free_mb": 5200}

        # 1. Remote TTS (Colab) + Cloud LLM on 6 GB GPU -> 0 MB local neural committed -> GPU!
        d_colab = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_6gb,
            local_llm_active=False,
            tts_engine="qwen3",
            qwen_mode="remote",
            qwen_remote_url="https://colab.example.trycloudflare.com",
            openani_mode="auto",
        )
        self.assertTrue(d_colab.tts_is_remote)
        self.assertEqual(d_colab.local_neural_committed_mb, 0)
        self.assertEqual(d_colab.openani_device, "gpu")
        self.assertEqual(d_colab.openani_reason_code, "gpu_headroom_ok")

        # 2. Local E1-B (Qwen3-TTS 1.7B local 4600 MB) on 6 GB GPU -> tight VRAM -> CPU fallback (189 FPS)
        d_local_tts = evaluate_vram_policy(
            profile="e1_b",
            gpu={"available": True, "name": "RTX 3050", "vram_total_mb": 6144, "vram_free_mb": 900},
            local_llm_active=False,
            qwen_local_running=True,
            tts_engine="qwen3",
            qwen_mode="local",
            openani_mode="auto",
        )
        self.assertFalse(d_local_tts.tts_is_remote)
        self.assertEqual(d_local_tts.active_subprofile, "E1-B")
        self.assertEqual(d_local_tts.openani_device, "cpu")
        self.assertEqual(d_local_tts.openani_reason_code, "tight_local_vram_fallback")

        # 3. Hysteresis: between 154 MB and 256 MB effective free VRAM, CPU stays CPU and GPU stays GPU
        gpu_mid = {"available": True, "name": "RTX 3050", "vram_total_mb": 6144, "vram_free_mb": 866}  # 866 - 666 = 200 MB
        d_from_cpu = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_mid,
            local_llm_active=False,
            tts_engine="kokoro",
            openani_mode="auto",
            current_openani_device="cpu",
        )
        d_from_gpu = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_mid,
            local_llm_active=False,
            tts_engine="kokoro",
            openani_mode="auto",
            current_openani_device="gpu",
        )
        self.assertEqual(d_from_cpu.openani_device, "cpu")
        self.assertEqual(d_from_gpu.openani_device, "gpu")

        # 4. E0 / E1-D / game mode / explicit overrides
        d_game = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_6gb,
            local_llm_active=False,
            game_mode_active=True,
            openani_mode="auto",
        )
        self.assertEqual(d_game.openani_device, "cpu")
        self.assertEqual(d_game.active_subprofile, "E1-D")

        d_force_cpu = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_6gb,
            local_llm_active=False,
            openani_mode="cpu",
        )
        self.assertEqual(d_force_cpu.openani_device, "cpu")
        self.assertEqual(d_force_cpu.openani_reason_code, "user_forced_cpu")

        d_off = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_6gb,
            local_llm_active=False,
            openani_mode="off",
        )
        self.assertEqual(d_off.openani_device, "disabled")
        self.assertEqual(d_off.openani_reason_code, "user_disabled")

        # 5. v0.9.5 default: experimental OpenANI-1 is off-by-default (0 MB extra neural VRAM)
        d_default = evaluate_vram_policy(
            profile="auto",
            gpu=gpu_6gb,
            local_llm_active=False,
        )
        self.assertEqual(d_default.openani_mode, "off")
        self.assertEqual(d_default.openani_device, "disabled")

    def test_10_vram_scale_16gb_vs_24gb_plus_aliases_and_remote_gpu_worker(self) -> None:
        gpu_16gb = {"available": True, "name": "RTX 4080", "vram_total_mb": 16384, "vram_free_mb": 15000}
        gpu_24gb = {"available": True, "name": "RTX 4090", "vram_total_mb": 24576, "vram_free_mb": 23000}

        d16 = evaluate_vram_policy(profile="auto", gpu=gpu_16gb, local_llm_active=False)
        self.assertEqual(d16.vram_tier, "16gb")
        self.assertEqual(d16.envelope, "E3")
        self.assertFalse(d16.remote_gpu_worker)

        d24 = evaluate_vram_policy(profile="auto", gpu=gpu_24gb, local_llm_active=False, remote_gpu_worker=True)
        self.assertEqual(d24.vram_tier, "24gb_plus")
        self.assertEqual(d24.envelope, "E3")
        self.assertTrue(d24.remote_gpu_worker)

        # Backward-compat silent aliases in _normalize_profile
        d_alias_16 = evaluate_vram_policy(profile="16gb_plus", gpu=gpu_16gb, local_llm_active=False)
        self.assertEqual(d_alias_16.profile_requested, "tier_16gb")
        self.assertEqual(d_alias_16.vram_tier, "16gb")

        d_alias_24 = evaluate_vram_policy(profile="24gb_plus", gpu=gpu_16gb, local_llm_active=False)
        self.assertEqual(d_alias_24.profile_requested, "tier_24gb")
        self.assertEqual(d_alias_24.vram_tier, "24gb_plus")

        d_abundant = evaluate_vram_policy(profile="gpu_abundant", gpu=gpu_16gb, local_llm_active=False)
        self.assertEqual(d_abundant.vram_tier, "24gb_plus")

        d_tier16 = evaluate_vram_policy(profile="tier_16gb", gpu=gpu_24gb, local_llm_active=False)
        self.assertEqual(d_tier16.vram_tier, "16gb")


if __name__ == "__main__":
    unittest.main()
