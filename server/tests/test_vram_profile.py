"""Unit tests for v0.7.0 Wave 1: Automatic VRAM Guard (ADR-05) & user TTS/Vision offload toggles."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.chat import ChatRequest, LLMRequestConfig, VisionImageAttachment, VisionRequestConfig
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.llm.targets import build_cloud_target
from app.services.vram_profile import evaluate_vram_policy, vram_coordinator
from app.services.voice_service import synthesize_speech

_TINY_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"


class TestVramProfileGuard(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        vram_coordinator.reset_for_tests()

    def tearDown(self) -> None:
        vram_coordinator.reset_for_tests()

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


if __name__ == "__main__":
    unittest.main()
