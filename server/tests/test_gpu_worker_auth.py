"""Unit tests for Unified GPU Worker auth (HTTP/WS Bearer), TTS model selection,
ADR-02 voice clone consent, sidecar /api/gpu-worker/config, and unified venv ref-counting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gpu_worker import main as gpu_main  # noqa: E402
from gpu_worker.auth import mask_url_secrets, verify_bearer_token  # noqa: E402
from gpu_worker.modules.tts import (  # noqa: E402
    QWEN_MODEL_0_6B_BASE,
    QWEN_MODEL_1_7B_BASE,
    QWEN_MODEL_KURISU_SFT,
    VoiceClonePromptCache,
    select_default_qwen_model,
)
from app.services.qwen_tts.qwen_manager import QwenTTSManager, mask_url_for_log  # noqa: E402
from app.services import model_hub  # noqa: E402
from app.core import config as app_config  # noqa: E402


class TestGpuWorkerAuthAndLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_token = os.environ.get("AMADEUS_WORKER_TOKEN")
        self._orig_preload = os.environ.get("AMADEUS_GPU_PRELOAD_MODULES")
        os.environ["AMADEUS_WORKER_TOKEN"] = "test-secret-bearer-token-32bytes"
        os.environ["AMADEUS_GPU_PRELOAD_MODULES"] = "none"
        gpu_main.tts_module.status = "idle"
        gpu_main.tts_module.model = None
        QwenTTSManager.set_remote_config(remote_url="", clear_token=True)

    def tearDown(self) -> None:
        if self._orig_token is None:
            os.environ.pop("AMADEUS_WORKER_TOKEN", None)
        else:
            os.environ["AMADEUS_WORKER_TOKEN"] = self._orig_token
        if self._orig_preload is None:
            os.environ.pop("AMADEUS_GPU_PRELOAD_MODULES", None)
        else:
            os.environ["AMADEUS_GPU_PRELOAD_MODULES"] = self._orig_preload
        QwenTTSManager.set_remote_config(remote_url="", clear_token=True)

    def test_01_default_bind_is_loopback_and_http_requires_bearer(self) -> None:
        self.assertEqual(gpu_main.DEFAULT_HOST, "127.0.0.1")
        with TestClient(gpu_main.app) as client:
            # Missing header -> 401
            r_no_auth = client.get("/health")
            self.assertEqual(r_no_auth.status_code, 401)

            # Wrong token -> 401
            r_bad = client.get("/health", headers={"Authorization": "Bearer wrong-token"})
            self.assertEqual(r_bad.status_code, 401)

            # Valid Bearer -> 200 warming_up + per-module map
            r_ok = client.get("/health", headers={"Authorization": "Bearer test-secret-bearer-token-32bytes"})
            self.assertEqual(r_ok.status_code, 200)
            body = r_ok.json()
            self.assertEqual(body["status"], "warming_up")
            self.assertIn("modules", body)
            self.assertEqual(body["modules"]["tts"], "idle")
            self.assertEqual(body["modules"]["face3d"], "idle")
            self.assertEqual(body["modules"]["rag_gpu"], "idle")

    def test_02_websocket_requires_bearer_header(self) -> None:
        with TestClient(gpu_main.app) as client:
            with self.assertRaises(Exception):
                with client.websocket_connect("/v1/motion/ws"):
                    pass
            with self.assertRaises(Exception):
                with client.websocket_connect("/v1/motion/ws", headers={"Authorization": "Bearer bad"}):
                    pass
            with client.websocket_connect(
                "/v1/motion/ws",
                headers={"Authorization": "Bearer test-secret-bearer-token-32bytes"},
            ) as ws:
                status_msg = ws.receive_json()
                self.assertEqual(status_msg["type"], "status")
                ws.send_json({"type": "ping"})
                pong = ws.receive_json()
                self.assertEqual(pong["type"], "pong")

    def test_03_auto_model_selection_t4_vs_l4_and_voice_clone_adr02_gate(self) -> None:
        # Default CustomVoice path always keeps Kurisu SFT (even on T4, with non-blocking warning)
        t4_id, t4_warn = select_default_qwen_model(gpu_name="Tesla T4", vram_total_mb=15360)
        self.assertEqual(t4_id, QWEN_MODEL_KURISU_SFT)
        self.assertIsNotNone(t4_warn)

        # Opt-in Base voice-clone mode auto-selects 0.6B-Base on T4 vs 1.7B-Base on L4
        t4_base_id, t4_base_warn = select_default_qwen_model(
            gpu_name="Tesla T4", vram_total_mb=15360, use_base_model=True
        )
        self.assertEqual(t4_base_id, QWEN_MODEL_0_6B_BASE)
        self.assertIsNone(t4_base_warn)

        l4_base_id, l4_base_warn = select_default_qwen_model(
            gpu_name="NVIDIA L4", vram_total_mb=24576, use_base_model=True
        )
        self.assertEqual(l4_base_id, QWEN_MODEL_1_7B_BASE)
        self.assertIsNone(l4_base_warn)

        t4_forced, t4_forced_warn = select_default_qwen_model(
            gpu_name="Tesla T4", vram_total_mb=15360, requested_model="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        )
        self.assertEqual(t4_forced, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        self.assertIsNotNone(t4_forced_warn)

        l4_id, l4_warn = select_default_qwen_model(gpu_name="NVIDIA L4", vram_total_mb=24576)
        self.assertEqual(l4_id, QWEN_MODEL_KURISU_SFT)
        self.assertIsNone(l4_warn)

        # ADR-02 consent gate on VoiceClonePromptCache
        cache = VoiceClonePromptCache(max_entries=2)

        class _FakeModel:
            def __init__(self) -> None:
                self.calls = 0

            def create_voice_clone_prompt(self, *, ref_audio, ref_text, x_vector_only_mode):
                self.calls += 1
                return {"xvec": x_vector_only_mode, "calls": self.calls}

        fake = _FakeModel()
        with self.assertRaises(PermissionError):
            cache.get_or_build(fake, ref_audio_bytes=b"abc", voice_consent=False)

        import numpy as np
        with patch("gpu_worker.modules.tts.sf") as mock_sf:
            mock_sf.read.return_value = (np.zeros(2400, dtype=np.float32), 24000)
            p1 = cache.get_or_build(fake, ref_audio_bytes=b"wav1", x_vector_only_mode=True, voice_consent=True)
            p2 = cache.get_or_build(fake, ref_audio_bytes=b"wav1", x_vector_only_mode=True, voice_consent=True)
            self.assertEqual(p1, p2)
            self.assertEqual(fake.calls, 1)

    def test_04_sidecar_config_endpoint_and_warming_up_status(self) -> None:
        from main import app as sidecar_app

        with TestClient(sidecar_app) as client:
            # Rejects #fragment URL (SSRF fail-closed)
            bad = client.post(
                "/api/gpu-worker/config",
                json={"remoteUrl": "https://example.trycloudflare.com#token=leak"},
            )
            self.assertEqual(bad.status_code, 400)

            # Accepts clean URL + token via header, never echoes token back
            ok = client.post(
                "/api/gpu-worker/config",
                headers={"X-Amadeus-Worker-Token": "header-secret-xyz"},
                json={"remoteUrl": "https://example.trycloudflare.com/"},
            )
            self.assertEqual(ok.status_code, 200)
            data = ok.json()
            self.assertEqual(data["remote_url"], "https://example.trycloudflare.com")
            self.assertTrue(data["token_configured"])
            self.assertNotIn("header-secret-xyz", json.dumps(data))

            saved_url, saved_tok = QwenTTSManager.get_remote_config()
            self.assertEqual(saved_url, "https://example.trycloudflare.com")
            self.assertEqual(saved_tok, "header-secret-xyz")

        # Per-module warming_up vs ready distinction
        st_warm, ready_warm = QwenTTSManager._extract_tts_health({"status": "warming_up", "modules": {"tts": "loading"}})
        self.assertEqual((st_warm, ready_warm), ("warming_up", False))
        st_ok, ready_ok = QwenTTSManager._extract_tts_health({"status": "ready", "modules": {"tts": "ready"}})
        self.assertEqual((st_ok, ready_ok), ("ready", True))

        # Secret masking
        self.assertEqual(
            mask_url_for_log("https://x.trycloudflare.com#token=abc123"),
            "https://x.trycloudflare.com#token=[REDACTED]",
        )
        self.assertEqual(
            mask_url_secrets("https://x.trycloudflare.com?token=abc123"),
            "https://x.trycloudflare.com?token=[REDACTED]",
        )
        self.assertFalse(verify_bearer_token("Bearer x", expected_token=""))

    def test_05_unified_venv_ref_counting_on_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            weights_dir = root / "weights"
            unified_venv = data_dir / "venvs" / "gpu_worker"
            py_rel = Path("Scripts/python.exe") if sys.platform == "win32" else Path("bin/python")
            (unified_venv / py_rel).parent.mkdir(parents=True, exist_ok=True)
            (unified_venv / py_rel).write_bytes(b"py")
            (unified_venv / ".ready.json").write_text(
                json.dumps({
                    "venv_kind": "gpu_worker",
                    "requirements_sha256": model_hub.get_gpu_worker_requirements_hash(),
                    "python_minor": model_hub.get_expected_python_minor(),
                }),
                encoding="utf-8",
            )
            (weights_dir / "qwen3").mkdir(parents=True, exist_ok=True)
            (weights_dir / "qwen3" / "model.safetensors").write_bytes(b"w")
            (weights_dir / "openani_1").mkdir(parents=True, exist_ok=True)
            (weights_dir / "openani_1" / "openani-1-body.safetensors").write_bytes(b"b")
            (weights_dir / "openani_1" / "openani-1-face.safetensors").write_bytes(b"f")

            with (
                patch.object(app_config, "DATA_DIR", data_dir),
                patch.object(app_config, "get_weights_dir", return_value=weights_dir),
                patch.object(app_config, "get_weights_search_roots", return_value=[weights_dir]),
                patch.object(model_hub, "_unload_item_runtime"),
                patch.object(model_hub, "invalidate_probe_cache"),
            ):
                # Both items see unified venv as ready
                self.assertTrue(model_hub.inspect_qwen_ready_state()["installed"])
                self.assertFalse(model_hub.inspect_qwen_ready_state()["using_legacy_venv"])

                # Deleting qwen3_tts_gpu MUST keep unified venv while openani_1 weights remain
                model_hub.delete_item_weights(model_hub.QWEN_GPU_ITEM_ID)
                self.assertTrue(unified_venv.is_dir(), "Unified venv deleted while openani_1 still depended on it!")
                self.assertFalse((weights_dir / "qwen3").exists())

                # Deleting openani_1 (last dependent) removes unified venv cleanly
                model_hub.delete_item_weights(model_hub.OPENANI_ITEM_ID)
                self.assertFalse(unified_venv.exists(), "Unified venv should be removed once last dependent is deleted")

    def test_06_gpu_worker_requirements_strictly_pinned(self) -> None:
        gpu_dir = SERVER_DIR / "gpu_worker"
        for fname in ("requirements-base.txt", "requirements-cu128.txt", "requirements-cu124.txt"):
            path = gpu_dir / fname
            self.assertTrue(path.is_file(), f"Missing {fname}")
            for ln in path.read_text(encoding="utf-8").splitlines():
                clean = ln.split("#", 1)[0].strip()
                if not clean or clean.startswith(("--", "-r ")):
                    continue
                self.assertIn("==", clean, f"Unpinned package in {fname}: {clean}")
        base_txt = (gpu_dir / "requirements-base.txt").read_text(encoding="utf-8")
        self.assertIn("transformers==5.15.1", base_txt)
        self.assertIn("faster-qwen3-tts==0.5.4", base_txt)

    def test_07_rag_and_turn_routes_require_bearer_and_report_health(self) -> None:
        import base64
        from fastapi.testclient import TestClient
        import gpu_worker.main as gw_main

        token = "test-rag-turn-bearer-token-999"
        with (
            patch.dict(os.environ, {"AMADEUS_WORKER_TOKEN": token, "AMADEUS_GPU_PRELOAD_MODULES": "none"}),
            patch.object(gw_main.rag_gpu_module, "embed_sync", return_value=[[0.1] * 1024]),
            patch.object(gw_main.rag_gpu_module, "rerank_sync", return_value=[0.88]),
            patch.object(
                gw_main.turn_gpu_module,
                "predict_sync",
                return_value={"complete": True, "probability": 0.9, "backend": "duplex_turn_small_gpu", "latency_ms": 12.0},
            ),
            TestClient(gw_main.app) as client,
        ):
            headers = {"Authorization": f"Bearer {token}"}
            audio_b64 = base64.b64encode(b"\x00\x00" * 160).decode("ascii")

            # Without Bearer -> 401 on every new route
            self.assertEqual(client.post("/v1/rag/embed", json={"texts": ["hi"]}).status_code, 401)
            self.assertEqual(client.post("/v1/rag/rerank", json={"query": "q", "documents": ["d"]}).status_code, 401)
            self.assertEqual(client.post("/v1/turn/predict", json={"audio_pcm16_b64": audio_b64}).status_code, 401)

            # Wrong Bearer -> 401
            bad_h = {"Authorization": "Bearer wrong-token"}
            self.assertEqual(client.post("/v1/rag/embed", headers=bad_h, json={"texts": ["hi"]}).status_code, 401)
            self.assertEqual(client.post("/v1/rag/rerank", headers=bad_h, json={"query": "q", "documents": ["d"]}).status_code, 401)
            self.assertEqual(client.post("/v1/turn/predict", headers=bad_h, json={"audio_pcm16_b64": audio_b64}).status_code, 401)

            # Valid Bearer -> 200
            r_emb = client.post("/v1/rag/embed", headers=headers, json={"texts": ["hi"], "is_query": True, "mrl_dim": 1024})
            self.assertEqual(r_emb.status_code, 200)
            self.assertEqual(r_emb.json()["dim"], 1024)

            r_rer = client.post("/v1/rag/rerank", headers=headers, json={"query": "q", "documents": ["d"]})
            self.assertEqual(r_rer.status_code, 200)
            self.assertEqual(r_rer.json()["scores"], [0.88])

            r_trn = client.post("/v1/turn/predict", headers=headers, json={"audio_pcm16_b64": audio_b64})
            self.assertEqual(r_trn.status_code, 200)
            self.assertEqual(r_trn.json()["backend"], "duplex_turn_small_gpu")

            # GET /health reports rag_gpu, turn_gpu, and face3d modules
            r_hp = client.get("/health", headers=headers)
            self.assertEqual(r_hp.status_code, 200)
            mods = r_hp.json()["modules"]
            self.assertIn("rag_gpu", mods)
            self.assertIn("turn_gpu", mods)
            self.assertIn("face3d", mods)

    def test_08_face3d_module_routes_and_motion_ws_audio_window(self) -> None:
        import base64
        from fastapi.testclient import TestClient
        import gpu_worker.main as gw_main

        token = "test-face3d-bearer-token-888"
        fake_frames = [[0.5 if i == 17 else 0.0 for i in range(52)] for _ in range(5)]
        with (
            patch.dict(os.environ, {"AMADEUS_WORKER_TOKEN": token, "AMADEUS_GPU_PRELOAD_MODULES": "none"}),
            patch.object(gw_main.face3d_module, "trigger_load_async") as mock_load,
            patch.object(gw_main.face3d_module, "unload") as mock_unload,
            patch.object(gw_main.face3d_module, "infer_pcm24k_b64_sync", return_value=fake_frames),
            TestClient(gw_main.app) as client,
        ):
            headers = {"Authorization": f"Bearer {token}"}
            self.assertEqual(client.post("/v1/modules/face3d/load").status_code, 401)
            r_ld = client.post("/v1/modules/face3d/load", headers=headers)
            self.assertEqual(r_ld.status_code, 200)
            mock_load.assert_called_once()

            r_ul = client.post("/v1/modules/face3d/unload", headers=headers)
            self.assertEqual(r_ul.status_code, 200)
            mock_unload.assert_called_once()

            pcm_b64 = base64.b64encode(b"\x00\x00" * 160).decode("ascii")
            with client.websocket_connect("/v1/motion/ws", headers=headers) as ws:
                _ = ws.receive_json()
                ws.send_json(
                    {"type": "audio_window", "turn_id": "t_gpu", "audio_clock_ms": 160.0, "pcm24k_b64": pcm_b64}
                )
                pose = ws.receive_json()
                self.assertEqual(pose["type"], "pose_frames")
                self.assertEqual(pose["provider"], "face3d_lam")
                self.assertEqual(pose["arkit_order"], "apple")
                self.assertEqual(len(pose["arkit_52"]), 5)

                ws.send_json({"type": "cancel", "turn_id": "t_gpu", "barge_in_nonce": 4})
                cancelled = ws.receive_json()
                self.assertEqual(cancelled["type"], "cancelled")
                self.assertEqual(cancelled["barge_in_nonce"], 4)


if __name__ == "__main__":
    unittest.main()
