import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SERVER_DIR / "scripts"
for p in (SERVER_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import benchmark_amadeus as bench
from app.services.turn_detector import smart_turn_detector
from app.services.vision.world_state import world_state_buffer


class TestBenchmarkSuite(unittest.TestCase):
    def test_01_offline_suite_passes_all_v090_checks(self):
        # Use CI-safe node count/budget in unittest; real 25k/25ms gate runs in benchmark_amadeus.py --offline
        report = bench.run_offline_suite(runs=1, ppr_nodes=2_000, ppr_p95_budget_ms=100.0)
        self.assertEqual(report["mode"], "offline")
        checks = report["checks"]
        for key in (
            "health",
            "rag",
            "csr_ppr_ms",
            "duplex_turn_nano_ms",
            "voice_ws_duplex",
            "vram_envelopes",
            "chat_offline",
            "sentence_stream",
            "metrics_api",
        ):
            self.assertIn(key, checks)
            self.assertTrue(checks[key]["pass"], msg=f"Check {key} failed: {checks[key]}")

        self.assertIn("vectorCount", checks["health"])
        self.assertIn("hardware_envelope", checks["health"])
        self.assertIn("effective_profile", checks["health"])
        self.assertIn("active_subprofile", checks["health"])
        self.assertTrue(checks["rag"]["isolated"])
        self.assertGreaterEqual(checks["rag"]["hit_rate"], 0.85)
        self.assertTrue(checks["voice_ws_duplex"]["busy_after_pcm"])
        self.assertTrue(checks["voice_ws_duplex"]["released_after_barge"])
        self.assertFalse(world_state_buffer.is_voice_busy())

        md = bench.format_markdown(report)
        self.assertIn("CSR/PPR Graph", md)
        self.assertIn("/api/voice/ws", md)
        self.assertIn("VRAM Envelopes", md)

    def test_02_duplex_turn_deterministic_skip_when_model_missing(self):
        with patch.object(smart_turn_detector, "is_model_ready", return_value=False), \
             patch.object(smart_turn_detector, "active_backend_name", return_value="heuristic_fallback"):
            res = bench._bench_duplex_turn_nano(runs=2)
        self.assertTrue(res["pass"])
        self.assertTrue(res["skipped"])
        self.assertEqual(res["reason"], "duplex_turn_model_not_downloaded")
        self.assertIsNone(res["latency_ms"])

    def test_03_voice_ws_duplex_releases_voice_busy_on_error(self):
        world_state_buffer.begin_voice_busy(reason="test_pre_existing")
        res = bench._bench_voice_ws_duplex(object())
        self.assertFalse(res["pass"])
        self.assertIsNotNone(res["error"])
        self.assertFalse(world_state_buffer.is_voice_busy())

    def test_04_parse_llamacpp_log_strict_reprocess_and_tolerant_kv_stats(self):
        # 1. Clean JSON/kv stats with >= 95% prefix reuse
        clean_log = (
            'slot 0: {"cache_n": 960, "prompt_n": 40}\n'
            'slot 0: cache_n=1000 prompt_n=20\n'
        )
        ok = bench.parse_llamacpp_log(clean_log)
        self.assertTrue(ok["pass"])
        self.assertEqual(ok["kv_reprocess_count"], 0)
        self.assertGreaterEqual(ok["prefix_reuse_ratio"], 0.95)

        # 2. Alternative n_past / n_eval format
        alt_log = "slot 0: n_past = 980, n_eval = 20\n"
        alt = bench.parse_llamacpp_log(alt_log)
        self.assertTrue(alt["pass"])
        self.assertEqual(alt["turns_with_kv_stats"], 1)
        self.assertAlmostEqual(alt["prefix_reuse_ratio"], 0.98, places=3)

        # 3. Log without numeric token counts (version variation) -> still passes if 0 reprocess
        no_stats = "slot 0: kv cache ready\n"
        ns = bench.parse_llamacpp_log(no_stats)
        self.assertTrue(ns["pass"])
        self.assertIsNone(ns["prefix_reuse_ratio"])

        # 4. Strict detection of full prompt re-processing
        bad_log = (
            "slot 0: cache_n=980 prompt_n=20\n"
            "WARN slot 0: Forcing Full Prompt Re-Processing due to prefix shift\n"
        )
        bad = bench.parse_llamacpp_log(bad_log)
        self.assertFalse(bad["pass"])
        self.assertEqual(bad["kv_reprocess_count"], 1)

        # 5. llama-server 1.1.1-dev task.n_tokens + cached n_tokens (ANSI colored, Zone 1 preserved across Zone 3 turns)
        v111_clean = (
            "\x1b[32m0.19.659 I slot operator(): id 0 | task 0 | new prompt, n_ctx_slot = 8192, task.n_tokens = 3372\x1b[0m\n"
            "0.19.660 I slot operator(): id 0 | task 0 | cached n_tokens = 0, memory_seq_rm [0, end)\n"
            "0.20.931 I slot operator(): id 0 | task 0 | cached n_tokens = 2048, memory_seq_rm [2048, end)\n"
            "0.54.659 I slot operator(): id 0 | task 100 | new prompt, n_ctx_slot = 8192, task.n_tokens = 3551\n"
            "0.54.678 I slot operator(): id 0 | task 100 | cached n_tokens = 2675, memory_seq_rm [2675, end)\n"
            "1.29.821 I slot operator(): id 0 | task 200 | new prompt, n_ctx_slot = 8192, task.n_tokens = 3832\n"
            "1.29.826 I slot operator(): id 0 | task 200 | cached n_tokens = 2806, memory_seq_rm [2806, end)\n"
        )
        v111_ok = bench.parse_llamacpp_log(v111_clean)
        self.assertTrue(v111_ok["pass"])
        self.assertEqual(v111_ok["turns_with_kv_stats"], 2)
        self.assertEqual(v111_ok["zone1_baseline_tokens"], 2675)
        self.assertGreaterEqual(v111_ok["zone1_prefix_reuse_ratio"], 0.95)

        # 6. llama-server 1.1.1-dev with mid-session KV cache eviction -> Zone 1 reuse drops below 0.95
        v111_evicted = v111_clean + (
            "2.05.000 I slot operator(): id 0 | task 300 | new prompt, n_ctx_slot = 8192, task.n_tokens = 3900\n"
            "2.05.004 I slot operator(): id 0 | task 300 | cached n_tokens = 3, memory_seq_rm [3, end)\n"
        )
        v111_bad = bench.parse_llamacpp_log(v111_evicted)
        self.assertFalse(v111_bad["pass"])
        self.assertLess(v111_bad["zone1_prefix_reuse_ratio"], 0.95)

    def test_05_gpu_delta_and_hardware_gates(self):
        before = {"available": True, "name": "RTX 3050", "vram_used_mb": 900, "shared_gpu_mb": 120.0}
        after_ok = {"available": True, "name": "RTX 3050", "vram_used_mb": 4200, "shared_gpu_mb": 120.0}
        after_spill = {"available": True, "name": "RTX 3050", "vram_used_mb": 5900, "shared_gpu_mb": 640.0}

        d_ok = bench.compute_gpu_memory_delta(before, after_ok)
        self.assertEqual(d_ok["dedicated_vram_delta_mb"], 3300)
        self.assertEqual(d_ok["shared_gpu_delta_mb"], 0.0)

        d_spill = bench.compute_gpu_memory_delta(before, after_spill)
        self.assertEqual(d_spill["shared_gpu_delta_mb"], 520.0)

        checks_ok = {
            "vram_envelopes": {"pass": True},
            "voice_ws_duplex": {"pass": True},
            "csr_ppr_ms": {"pass": True, "latency_ms": {"p95": 11.2}},
            "rag": {"pass": True, "hit_rate": 1.0},
        }
        d_jitter_ok = bench.compute_gpu_memory_delta(
            before,
            {"available": True, "name": "RTX 3050", "vram_used_mb": 4200, "shared_gpu_mb": 120.9},
        )
        d_jitter_fail = bench.compute_gpu_memory_delta(
            before,
            {"available": True, "name": "RTX 3050", "vram_used_mb": 4200, "shared_gpu_mb": 122.5},
        )
        self.assertTrue(bench.evaluate_hardware_gate("t1", checks=checks_ok, gpu_delta=d_ok)["pass"])
        self.assertTrue(bench.evaluate_hardware_gate("t1", checks=checks_ok, gpu_delta=d_jitter_ok)["pass"])
        self.assertFalse(bench.evaluate_hardware_gate("t1", checks=checks_ok, gpu_delta=d_jitter_fail)["pass"])
        self.assertFalse(bench.evaluate_hardware_gate("t1", checks=checks_ok, gpu_delta=d_spill)["pass"])
        self.assertTrue(bench.evaluate_hardware_gate("t2", checks=checks_ok)["pass"])
        self.assertTrue(bench.evaluate_hardware_gate("t5", checks=checks_ok)["pass"])
        t6_skip = bench.evaluate_hardware_gate("t6", checks=checks_ok, llamacpp_audit=None)
        self.assertTrue(t6_skip["pass"])
        self.assertTrue(t6_skip["skipped"])

    def test_06_t1_v095_default_vrma_procedural_vs_openani_experimental(self):
        checks_ok = {"vram_envelopes": {"pass": True}}
        d_ok = {"shared_gpu_delta_mb": 0.0, "dedicated_vram_delta_mb": 120}

        # Default v0.9.5 profile: .vrma + Procedural 6L at 0 MB extra neural VRAM
        t1_def = bench.evaluate_hardware_gate(
            "t1",
            checks=checks_ok,
            gpu_delta=d_ok,
            vrm_telemetry={"fps": 60.0, "jankRatio": 0.002, "ramPeakGb": 10.4},
        )
        self.assertTrue(t1_def["pass"])
        self.assertEqual(t1_def["motion_profile"], "vrma_procedural_6l")
        self.assertEqual(t1_def["extra_neural_vram_mb"], 0)

        # Experimental OpenANI-1 opt-in profile
        t1_exp = bench.evaluate_hardware_gate(
            "t1",
            checks=checks_ok,
            gpu_delta=d_ok,
            vrm_telemetry={"fps": 59.2, "jankRatio": 0.005, "ramPeakGb": 11.2},
            motion_profile="openani_experimental",
        )
        self.assertTrue(t1_exp["pass"])
        self.assertEqual(t1_exp["motion_profile"], "openani_experimental")
        self.assertEqual(t1_exp["extra_neural_vram_mb"], 154)

        # Fails when VRM FPS drops below 58 or jank >= 1%
        t1_low_fps = bench.evaluate_hardware_gate(
            "t1",
            checks=checks_ok,
            gpu_delta=d_ok,
            vrm_telemetry={"fps": 52.0, "jankRatio": 0.02},
        )
        self.assertFalse(t1_low_fps["pass"])
        self.assertFalse(t1_low_fps["vrm_perf_ok"])

    def test_07_t3_gate_and_vrm_telemetry_parser(self):
        # 1. Skips cleanly when no telemetry provided
        t3_skip = bench.evaluate_hardware_gate("t3", checks={})
        self.assertTrue(t3_skip["pass"])
        self.assertTrue(t3_skip["skipped"])

        # 2. Invalid JSON raises ValueError
        with self.assertRaises(ValueError):
            bench.parse_vrm_telemetry("[]")

        # 3. Full PASS on v0.9.5 default .vrma + Procedural 6L (pelvis-lock not enforced)
        raw_pass = """{
            "motionEngine": "vrma_state_machine",
            "altTab": {"cycles": 10, "durationSec": 5.0, "maxSubstepDtSec": 0.05, "hairTunnelingDetected": false},
            "vrmSwaps": {
                "count": 5,
                "before": {"geometries": 42, "textures": 18},
                "after": {"geometries": 42, "textures": 18}
            },
            "vrmaCycle": {
                "visitedStates": ["idle", "listening", "thinking", "speaking"],
                "crossfadeSec": 0.45,
                "poppingOrDriftDetected": false
            },
            "maxPelvisDriftCm": 3.5
        }"""
        parsed = bench.parse_vrm_telemetry(raw_pass)
        t3_ok = bench.evaluate_hardware_gate("t3", checks={}, vrm_telemetry=parsed)
        self.assertTrue(t3_ok["pass"], msg=f"T3 should pass: {t3_ok}")
        self.assertFalse(t3_ok["pelvis_lock_enforced"])

        # 4. Same payload FAILS pelvis-lock when OpenANI-1 experimental profile is active
        t3_openani_fail = bench.evaluate_hardware_gate(
            "t3",
            checks={},
            vrm_telemetry=parsed,
            motion_profile="openani_experimental",
        )
        self.assertFalse(t3_openani_fail["pass"])
        self.assertTrue(t3_openani_fail["pelvis_lock_enforced"])
        self.assertFalse(t3_openani_fail["pelvis_lock_ok"])

        # 5. Memory leak after 5 VRM swaps + invalid crossfade FAILS
        leaked = dict(parsed)
        leaked["vrmSwaps"] = {
            "count": 5,
            "before": {"geometries": 42, "textures": 18},
            "after": {"geometries": 48, "textures": 20},
        }
        leaked["vrmaCycle"] = {
            "visitedStates": ["idle", "speaking"],
            "crossfadeSec": 0.15,
            "poppingOrDriftDetected": False,
        }
        t3_leak = bench.evaluate_hardware_gate("t3", checks={}, vrm_telemetry=leaked)
        self.assertFalse(t3_leak["pass"])
        self.assertFalse(t3_leak["vrm_swaps_ok"])
        self.assertFalse(t3_leak["vrma_cycle_ok"])

    def test_08_t4_gate_dual_vrm0_arkit52_and_vrm1(self):
        # 1. Skips cleanly when no telemetry provided
        t4_skip = bench.evaluate_hardware_gate("t4", checks={})
        self.assertTrue(t4_skip["pass"])
        self.assertTrue(t4_skip["skipped"])

        # 2. Full PASS covering VRM 0.0 (ARKIT-52) and VRM 1.0
        good_payload = {
            "models": [
                {
                    "label": "kurisu_vrm0",
                    "metaVersion": "0",
                    "hasArkit": True,
                    "peakEyelidLoad": 0.98,
                    "peakMandibleLoad": 0.95,
                    "maxAbsAudioContextDeltaMs": 22.5,
                    "outlineArtifact1839": False,
                    "arkitChannelPeaks": {
                        "eyeBlinkLeft": 1.0,
                        "eyeSquintLeft": 0.40,
                        "jawOpen": 0.82,
                        "mouthSmileLeft": 0.70,
                    },
                    "scenarios": {
                        "happy_blink_aa_gaze": {"peakEyelidLoad": 0.98, "peakMandibleLoad": 0.95},
                        "surprised_oh": {"peakEyelidLoad": 0.40, "peakMandibleLoad": 0.88},
                        "gentle_smile": {"eyelidLoad": 0.30, "sleepyEyelids": False},
                    },
                },
                {
                    "label": "fixture_vrm1",
                    "metaVersion": "1",
                    "hasArkit": True,
                    "peakEyelidLoad": 0.96,
                    "peakMandibleLoad": 0.92,
                    "maxAbsAudioContextDeltaMs": 18.0,
                    "outlineArtifact1839": False,
                    "scenarios": {
                        "happy_blink_aa_gaze": {"peakEyelidLoad": 0.96},
                        "surprised_oh": {"peakMandibleLoad": 0.92},
                        "gentle_smile": {"eyelidLoad": 0.28, "sleepyEyelids": False},
                    },
                },
            ]
        }
        t4_ok = bench.evaluate_hardware_gate("t4", checks={}, vrm_telemetry=good_payload)
        self.assertTrue(t4_ok["pass"], msg=f"T4 should pass: {t4_ok}")
        self.assertTrue(t4_ok["has_vrm0_arkit52"])
        self.assertTrue(t4_ok["has_vrm1"])
        self.assertTrue(t4_ok["arkit_caps_ok"])
        self.assertTrue(t4_ok["outline_1839_clean"])
        self.assertTrue(t4_ok["gentle_smile_ok"])

        # 3. Fails on eyelid > 1.0, ARKit cap violation, #1839 outline, sleepy GENTLE SMILE, and AudioContext > 50ms
        bad_payload = {
            "metaVersion": "0",
            "hasArkit": True,
            "peakEyelidLoad": 1.15,
            "peakMandibleLoad": 1.05,
            "maxAbsAudioContextDeltaMs": 74.0,
            "outlineArtifact1839": True,
            "arkitChannelPeaks": {"eyeSquintLeft": 0.85, "jawOpen": 0.95},
            "gentleSmileEyelidLoad": 0.72,
            "sleepyEyelids": True,
        }
        t4_bad = bench.evaluate_hardware_gate("t4", checks={}, vrm_telemetry=bad_payload)
        self.assertFalse(t4_bad["pass"])
        self.assertFalse(t4_bad["arkit_caps_ok"])
        self.assertFalse(t4_bad["outline_1839_clean"])
        self.assertFalse(t4_bad["gentle_smile_ok"])
        self.assertGreaterEqual(len(t4_bad["failures"]), 5)


if __name__ == "__main__":
    unittest.main()
