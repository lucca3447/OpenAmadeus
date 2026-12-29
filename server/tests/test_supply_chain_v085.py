"""Supply-chain, zero-pickle, HF_ENDPOINT fail-closed, and SHA-256 lockfile audit tests (ADR-08, v0.8.5)."""

from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from app.services.model_hub import (
    CAMERA_LOCAL_TELEMETRY_ITEM_ID,
    DEFAULT_QWEN_MODEL_COMMIT,
    MODEL_HUB_CATALOG,
    RAPIDOCR_PPOCRV5_ITEM_ID,
    _PINNED_OPTIN_PACKAGES,
    _QWEN_DOWNLOAD_SCRIPT,
    _parse_hash_lockfile_pins,
    _resolve_hf_mirror_url,
    get_vision_mediapipe_requirements_path,
    get_vision_optin_requirements_path,
    validate_hub_download_url,
    validate_weight_filename_safe,
)
from app.services.vram_profile import evaluate_vram_policy, vram_coordinator

REPO_ROOT = Path(__file__).resolve().parents[2]
REQ_DESKTOP_TXT = REPO_ROOT / "server" / "requirements-desktop.txt"
REQ_VISION_OPTIN_TXT = REPO_ROOT / "server" / "requirements-vision-optin.txt"
REQ_VISION_MEDIAPIPE_TXT = REPO_ROOT / "server" / "requirements-vision-mediapipe.txt"
REQ_QWEN_TXT = REPO_ROOT / "server" / "requirements-qwen.txt"


class TestSupplyChainAndVramV085(unittest.TestCase):
    def setUp(self) -> None:
        vram_coordinator.reset_for_tests()

    def tearDown(self) -> None:
        vram_coordinator.reset_for_tests()

    def test_01_requirements_desktop_lockfile_has_sha256_hashes_and_no_forbidden_pkgs(self) -> None:
        text = REQ_DESKTOP_TXT.read_text(encoding="utf-8")
        lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]
        pkg_lines = [l for l in lines if "==" in l and not l.startswith("--hash=")]
        hash_lines = [l for l in lines if l.startswith("--hash=sha256:")]

        self.assertGreater(len(pkg_lines), 20)
        self.assertGreaterEqual(len(hash_lines), len(pkg_lines))

        # Every pinned requirement must include our Windows Canal A base stack
        low = text.lower()
        for required in ("dxcam==0.3.0", "windows-cap==0.1.2", "uiautomation==2.0.29", "winrt-windows-media-ocr=="):
            self.assertIn(required, low, f"Missing base desktop package: {required}")

        # Forbidden / heavy opt-in packages must NEVER enter base desktop lockfile
        for forbidden in (
            "torch==",
            "litellm==",
            "pipecat==",
            "livekit==",
            "docling==",
            "screenpipe==",
            "opencv-python",
            "opencv-contrib",
            "mediapipe==",
            "rapidocr==",
            "insightface==",
        ):
            self.assertNotIn(forbidden, low, f"Forbidden or opt-in package leaked into base lockfile: {forbidden}")

    def test_02_model_hub_catalog_zero_pickle_and_pinned_v085_vision_items(self) -> None:
        for item_id, item in MODEL_HUB_CATALOG.items():
            for fspec in item.files:
                validate_weight_filename_safe(fspec.rel_dest)
                validate_hub_download_url(fspec.url)
                self.assertNotIn(
                    "/resolve/main/",
                    fspec.url,
                    f"Floating /resolve/main/ URL must be commit-pinned: {item_id}:{fspec.url}",
                )
                self.assertTrue(
                    bool(fspec.sha256 and len(fspec.sha256.strip()) == 64),
                    f"Missing pinned 64-char SHA-256 on {item_id}:{fspec.rel_dest}",
                )

        # Subprocess env sanitizer strips all LLM/API/token secrets across every provider
        from app.services.model_hub import sanitize_subprocess_env

        sanitized = sanitize_subprocess_env(
            {
                "PATH": "/usr/bin",
                "GROQ_API_KEY": "gsk_1",
                "GEMINI_API_KEYS": "AIza1,AIza2",
                "DEEPSEEK_API_KEY": "sk-ds",
                "MISTRAL_API_KEY": "ms-1",
                "OPENAI_COMPAT_API_KEY": "sk-compat",
                "HF_TOKEN": "hf_secret",
                "CUSTOM_WEBHOOK_SECRET": "sec",
            }
        )
        self.assertEqual(sanitized, {"PATH": "/usr/bin"})
        kept_hf = sanitize_subprocess_env({"PATH": "/usr/bin", "HF_TOKEN": "hf_secret", "DEEPSEEK_API_KEY": "sk-ds"}, keep_hf_token=True)
        self.assertEqual(kept_hf, {"PATH": "/usr/bin", "HF_TOKEN": "hf_secret"})

        # Every file-backed CPU pack (incl. kokoro_onnx, whisper_local, rapidocr_ppocrv5) must have pinned files
        for item_id in ("kokoro_onnx", "whisper_local", RAPIDOCR_PPOCRV5_ITEM_ID, CAMERA_LOCAL_TELEMETRY_ITEM_ID):
            self.assertGreater(len(MODEL_HUB_CATALOG[item_id].files), 0, f"{item_id} missing pinned HubDownloadFile entries")

        self.assertIn(RAPIDOCR_PPOCRV5_ITEM_ID, MODEL_HUB_CATALOG)
        self.assertEqual(MODEL_HUB_CATALOG[RAPIDOCR_PPOCRV5_ITEM_ID].tier, "vision")
        self.assertIn(CAMERA_LOCAL_TELEMETRY_ITEM_ID, MODEL_HUB_CATALOG)
        self.assertEqual(MODEL_HUB_CATALOG[CAMERA_LOCAL_TELEMETRY_ITEM_ID].tier, "vision")

        for bad in ("weights.pkl", "model.pt", "ckpt.pth", "rapidocrlite_v5.onnx", "insightface_buffalo_l.onnx"):
            with self.assertRaises(ValueError):
                validate_weight_filename_safe(bad)

    def test_03_hf_endpoint_mirror_enforces_https_ssrf_and_mandatory_sha256(self) -> None:
        url = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
        sha = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

        # Without SHA-256 -> fail-closed
        with patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}, clear=False):
            with self.assertRaises(ValueError):
                _resolve_hf_mirror_url(url, expected_sha256=None)

        # HTTP (non-HTTPS) mirror -> rejected
        with patch.dict(os.environ, {"HF_ENDPOINT": "http://hf-mirror.com"}, clear=False):
            with self.assertRaises(ValueError):
                _resolve_hf_mirror_url(url, expected_sha256=sha)

        # Loopback SSRF mirror -> rejected
        with patch.dict(os.environ, {"HF_ENDPOINT": "https://127.0.0.1:8443"}, clear=False):
            with self.assertRaises(ValueError):
                _resolve_hf_mirror_url(url, expected_sha256=sha)

        # storage.googleapis.com restricted strictly to /mediapipe-models/
        with self.assertRaises(ValueError):
            validate_hub_download_url("https://storage.googleapis.com/other-bucket/evil.onnx")

    def test_04_vram_profile_6_8_12_16gb_coexistence_and_cpu_perception_zero_offload(self) -> None:
        gpu_6gb = {"available": True, "name": "RTX 3060 Laptop", "vram_total_mb": 6144, "vram_free_mb": 5200}
        gpu_12gb = {"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000}
        gpu_16gb = {"available": True, "name": "RTX 4080", "vram_total_mb": 16384, "vram_free_mb": 15000}

        # 6 GB tier: Qwen3.5-4B offloads local Qwen3-TTS 1.7B, continuous perception stays 0 GB VRAM
        d6 = evaluate_vram_policy(
            profile="auto", gpu=gpu_6gb, local_llm_active=True, local_llm_model="qwen3.5-4b"
        )
        self.assertEqual(d6.vram_tier, "6gb")
        self.assertEqual(d6.envelope, "E1")
        self.assertEqual(d6.active_subprofile, "E1-A")
        self.assertEqual(d6.desktop_reserve_mb, 973)
        self.assertEqual(d6.anti_sysmem_margin_mb, 666)
        self.assertIn("--no-mmproj", d6.llamacpp_flags)
        self.assertIn("-ctk", d6.kv_cache_flags)
        self.assertEqual(d6.continuous_perception_vram_mb, 0)
        self.assertFalse(d6.allow_local_qwen_tts)

        # 12 GB tier: Qwen3.5-4B (~4.1 GB) + Qwen3-TTS 1.7B (~4.6 GB) + 1 GB margin = 9.7 GB <= 12 GB -> CO-RESIDES!
        d12 = evaluate_vram_policy(
            profile="auto", gpu=gpu_12gb, local_llm_active=True, local_llm_model="qwen3.5-4b"
        )
        self.assertEqual(d12.vram_tier, "12gb")
        self.assertTrue(d12.allow_local_qwen_tts)
        self.assertIn("--kv-unified", d12.kv_cache_flags)

        # 16 GB tier: Qwen3.5-9B (~7.7 GB) + Qwen3-TTS 1.7B (~4.6 GB) + 1 GB margin = 13.3 GB <= 16 GB -> CO-RESIDES!
        d16 = evaluate_vram_policy(
            profile="auto", gpu=gpu_16gb, local_llm_active=True, local_llm_model="qwen3.5-9b"
        )
        self.assertEqual(d16.vram_tier, "16gb_plus")
        self.assertTrue(d16.allow_local_qwen_tts)

        # Continuous CPU perception (local_vlm_requested=False) NEVER triggers offload even on 6 GB GPU!
        with patch("app.services.vram_profile.probe_nvidia_gpu", return_value=gpu_6gb):
            vram_coordinator.mark_local_llm_active(model="qwen3.5-4b")
            offload_cpu, _ = vram_coordinator.should_offload_local_vision(local_vlm_requested=False)
            self.assertFalse(offload_cpu)
            offload_gpu_vlm, _ = vram_coordinator.should_offload_local_vision(local_vlm_requested=True)
            self.assertTrue(offload_gpu_vlm)

        # Gemma 4 E4B must NOT be recommended in v0.8.5 (deferred to v0.10.0)
        self.assertNotIn("gemma", str(d12.coexistence_plan).lower())
        self.assertNotIn("gemma", str(d16.coexistence_plan).lower())

    def test_05_optin_vision_manifest_qwen_unification_and_download_guard(self) -> None:
        import ast

        # Opt-in vision packages live in hash-pinned Trivy/Dependabot-visible lockfiles synced with model_hub & desktop
        self.assertEqual(get_vision_optin_requirements_path().resolve(), REQ_VISION_OPTIN_TXT.resolve())
        self.assertEqual(get_vision_mediapipe_requirements_path().resolve(), REQ_VISION_MEDIAPIPE_TXT.resolve())
        optin_text = REQ_VISION_OPTIN_TXT.read_text(encoding="utf-8")
        mp_text = REQ_VISION_MEDIAPIPE_TXT.read_text(encoding="utf-8")
        self.assertIn("--only-binary :all:", optin_text)
        self.assertIn("--only-binary :all:", mp_text)

        optin_pins = _parse_hash_lockfile_pins(REQ_VISION_OPTIN_TXT)
        mp_pins = _parse_hash_lockfile_pins(REQ_VISION_MEDIAPIPE_TXT)
        desktop_pins = _parse_hash_lockfile_pins(REQ_DESKTOP_TXT)

        # Every package in both vision lockfiles must have SHA-256 hashes (strict --require-hashes format)
        optin_hashes = [l.strip() for l in optin_text.splitlines() if l.strip().startswith("--hash=sha256:")]
        mp_hashes = [l.strip() for l in mp_text.splitlines() if l.strip().startswith("--hash=sha256:")]
        self.assertGreaterEqual(len(optin_hashes), len(optin_pins))
        self.assertGreaterEqual(len(mp_hashes), 5)  # win_amd64/arm64 + manylinux x64/arm64 + macosx_arm64
        self.assertNotIn("mediapipe", optin_pins)
        self.assertNotIn("opencv-contrib-python", optin_pins)
        self.assertEqual(list(mp_pins.keys()), ["mediapipe"])

        # Shared packages between vision-optin and desktop sidecar must have zero version drift
        for pkg, spec in optin_pins.items():
            if pkg in desktop_pins:
                self.assertEqual(spec, desktop_pins[pkg], f"Version drift vs requirements-desktop.txt for {pkg}")

        for pkg in ("rapidocr", "opencv-python-headless", "mediapipe", "absl-py", "flatbuffers", "certifi", "matplotlib"):
            self.assertIn(pkg, _PINNED_OPTIN_PACKAGES)
            self.assertIn(_PINNED_OPTIN_PACKAGES[pkg], optin_text + "\n" + mp_text)

        # requirements-qwen.txt delegates to requirements-qwen-gpu.txt without duplicating transformers pin
        qwen_manual_lines = [
            ln.split("#", 1)[0].strip()
            for ln in REQ_QWEN_TXT.read_text(encoding="utf-8").splitlines()
            if ln.split("#", 1)[0].strip()
        ]
        self.assertIn("-r requirements-qwen-gpu.txt", qwen_manual_lines)
        self.assertFalse(any(ln.lower().startswith("transformers") for ln in qwen_manual_lines))

        # Qwen download script is valid Python, enforces validate_weight_filename_safe, and default commit is pinned
        self.assertRegex(DEFAULT_QWEN_MODEL_COMMIT, r"^[0-9a-f]{40}$")
        tree = ast.parse(_QWEN_DOWNLOAD_SCRIPT)
        ns: dict = {"pathlib": __import__("pathlib")}
        keep_assigns = {"ALLOWED_EXTS", "BLOCKED_EXTS", "BLOCKED_TOKENS"}
        prefix_nodes = [
            n for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep_assigns for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "validate_weight_filename_safe")
        ]
        exec(compile(ast.Module(body=prefix_nodes, type_ignores=[]), "<qwen_dl>", "exec"), ns)
        fn = ns["validate_weight_filename_safe"]
        self.assertTrue(fn("model.safetensors"))
        self.assertTrue(fn("sub/config.json"))
        self.assertFalse(fn("legacy_weights.pt"))
        self.assertFalse(fn("evil.pkl"))
        with self.assertRaises(ValueError):
            fn("../escape.safetensors")
        with self.assertRaises(ValueError):
            fn("rapidocrlite_v5.onnx")


if __name__ == "__main__":
    unittest.main()
