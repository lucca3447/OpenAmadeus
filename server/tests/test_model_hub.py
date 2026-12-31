import asyncio
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core import config
from app.services import model_hub, system_probe
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.local_stt import LocalSTTService, MAX_STT_AUDIO_BYTES, find_local_whisper_dir
from app.services.voice_service import synthesize_speech
import main as server_main


class TestModelHubAndEngines(unittest.TestCase):
    def tearDown(self):
        KokoroTTSManager.unload()
        LocalSTTService.unload()
        system_probe.invalidate_probe_cache()

    def test_catalog_is_scoped_and_anti_ssrf_blocks_untrusted_urls(self):
        self.assertEqual(
            set(model_hub.MODEL_HUB_CATALOG.keys()),
            {
                "kokoro_onnx",
                "pocket_tts_en_int8",
                "qwen3-tts-gpu",
                "parakeet_tdt_v3_int8",
                "moonshine_base_en_int8",
                "kws_zipformer_en_int8",
                "duplex_turn_nano",
                "duplex_turn_small",
                "whisper_local",
                "lipsync_2d",
                "depth_anything_v2_small",
                "callable_lipsync_tiny",
                "wav2arkit_cpu",
                "face3d_lam",
                "openani_1",
                "rapidocr_ppocrv5",
                "camera_local_telemetry",
                "multilingual_e5_small",
                "hs_rerank_1",
            },
        )
        for avatar_id in ("lipsync_2d", "depth_anything_v2_small"):
            item = model_hub.MODEL_HUB_CATALOG[avatar_id]
            self.assertEqual(item.tier, "avatar")
            self.assertFalse(item.requires_gpu)
            self.assertEqual(len(item.files), 1)
            self.assertTrue(item.files[0].url.startswith("https://huggingface.co/"))
            self.assertIsNotNone(item.files[0].sha256)

        cl_item = model_hub.MODEL_HUB_CATALOG["callable_lipsync_tiny"]
        self.assertEqual(cl_item.tier, "avatar")
        self.assertFalse(cl_item.requires_gpu)
        self.assertEqual(len(cl_item.files), 21)
        for f in cl_item.files:
            self.assertIn(model_hub._CALLABLE_LIPSYNC_COMMIT, f.url)
            self.assertNotIn("/main/", f.url)
            self.assertIsNotNone(f.sha256)
            self.assertEqual(len(f.sha256), 64)
            model_hub.validate_hub_download_url(f.url)
            self.assertEqual(len(item.files[0].sha256), 64)
            model_hub.validate_hub_download_url(item.files[0].url)
        # Valid allowlisted HTTPS URL passes
        safe = model_hub.validate_hub_download_url(
            "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
        )
        self.assertTrue(safe.startswith("https://github.com/"))

        # Untrusted host, HTTP, and loopback/private targets are blocked
        for bad_url in (
            "http://github.com/file.onnx",
            "https://127.0.0.1/file.onnx",
            "https://169.254.169.254/latest/meta-data",
            "https://evil.example.com/model.bin",
        ):
            with self.assertRaises(ValueError):
                model_hub.validate_hub_download_url(bad_url)

    def test_download_file_atomic_resume_cancel_and_redirect_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "kokoro_onnx" / "sample.bin"
            part = dest.with_suffix(dest.suffix + ".part")

            # 1. Partial resume (HTTP 206) -> atomic rename
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"ABCD")
            seen_ranges = []

            def _handler_resume(request: httpx.Request) -> httpx.Response:
                seen_ranges.append(request.headers.get("range"))
                return httpx.Response(206, content=b"EFGH", headers={"content-length": "4"})

            real_client = httpx.Client

            def _mock_client(*args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(_handler_resume)
                return real_client(*args, **kwargs)

            progress = []
            expected_full_sha = hashlib.sha256(b"ABCDEFGH").hexdigest()
            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client):
                out = model_hub.download_file_atomic(
                    "https://huggingface.co/test/repo/resolve/main/sample.bin",
                    dest,
                    progress_cb=lambda d, t: progress.append((d, t)),
                    expected_sha256=expected_full_sha,
                )
            self.assertEqual(out, dest)
            self.assertEqual(seen_ranges, ["bytes=4-"])
            self.assertEqual(dest.read_bytes(), b"ABCDEFGH")
            self.assertFalse(part.exists())
            self.assertTrue(progress and progress[-1] == (8, 8))

            # 1b. Missing SHA-256 fails closed before network access
            with self.assertRaises(ValueError):
                model_hub.download_file_atomic(
                    "https://huggingface.co/test/repo/resolve/main/nohash.bin",
                    Path(tmp) / "kokoro_onnx" / "nohash.bin",
                    expected_sha256=None,
                )

            # 2. Cooperative cancellation stops cleanly
            dest2 = Path(tmp) / "kokoro_onnx" / "cancel.bin"
            cancel_ev = threading.Event()
            cancel_ev.set()

            def _handler_full(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, content=b"0123456789", headers={"content-length": "10"})

            def _mock_client_full(*args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(_handler_full)
                return real_client(*args, **kwargs)

            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client_full):
                with self.assertRaises(InterruptedError):
                    model_hub.download_file_atomic(
                        "https://huggingface.co/test/repo/resolve/main/cancel.bin",
                        dest2,
                        cancel_event=cancel_ev,
                        expected_sha256=hashlib.sha256(b"0123456789").hexdigest(),
                    )
            self.assertFalse(dest2.exists())

            # 3. Redirect to untrusted host is blocked by response event hook
            dest3 = Path(tmp) / "kokoro_onnx" / "redir.bin"

            def _handler_bad_redirect(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(302, headers={"location": "https://127.0.0.1/secret"})

            def _mock_client_redir(*args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(_handler_bad_redirect)
                return real_client(*args, **kwargs)

            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client_redir):
                with self.assertRaises(ValueError):
                    model_hub.download_file_atomic(
                        "https://github.com/org/repo/releases/download/v1/redir.bin",
                        dest3,
                        expected_sha256="a" * 64,
                    )
            self.assertFalse(dest3.exists())

            # 4. SHA-256 verification: valid hash passes, mismatch deletes .part and fails closed
            dest_ok = Path(tmp) / "lipsync_2d" / "good.onnx"
            good_bytes = b"ONNX_VERIFIED_PAYLOAD"
            good_sha = hashlib.sha256(good_bytes).hexdigest()

            def _handler_good(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, content=good_bytes, headers={"content-length": str(len(good_bytes))})

            def _mock_client_good(*args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(_handler_good)
                return real_client(*args, **kwargs)

            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client_good):
                out_ok = model_hub.download_file_atomic(
                    "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/good.onnx",
                    dest_ok,
                    expected_sha256=good_sha,
                )
            self.assertEqual(out_ok, dest_ok)
            self.assertEqual(dest_ok.read_bytes(), good_bytes)

            dest_bad = Path(tmp) / "lipsync_2d" / "bad.onnx"
            part_bad = dest_bad.with_suffix(dest_bad.suffix + ".part")
            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client_good):
                with self.assertRaises(ValueError) as sha_ctx:
                    model_hub.download_file_atomic(
                        "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/bad.onnx",
                        dest_bad,
                        expected_sha256="0" * 64,
                    )
            self.assertIn("SHA-256", str(sha_ctx.exception))
            self.assertFalse(dest_bad.exists())
            self.assertFalse(part_bad.exists())

            # 5. Oversized download stream exceeding max_bytes fails closed and deletes .part
            dest_big = Path(tmp) / "lipsync_2d" / "big.onnx"
            part_big = dest_big.with_suffix(dest_big.suffix + ".part")
            with patch.object(model_hub.httpx, "Client", side_effect=_mock_client_good):
                with self.assertRaises(ValueError) as cap_ctx:
                    model_hub.download_file_atomic(
                        "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/big.onnx",
                        dest_big,
                        expected_sha256=good_sha,
                        max_bytes=8,
                    )
            self.assertIn("cap", str(cap_ctx.exception).lower())
            self.assertFalse(dest_big.exists())
            self.assertFalse(part_big.exists())

    def test_kokoro_trilingual_routing_and_wav_encoding_offline(self):
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("pt-BR"), ("pf_dora", "pt-br"))
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("en-US"), ("af_heart", "en-us"))
        self.assertEqual(KokoroTTSManager.resolve_voice_and_lang("ja-JP"), ("jf_alpha", "ja"))

        calls = []

        class _FakeKokoro:
            def create(self, text, voice, speed, lang):
                calls.append((text, voice, speed, lang))
                return np.linspace(-0.2, 0.2, 240, dtype=np.float32), 24000

        with patch.object(KokoroTTSManager, "is_onnx_available", return_value=True), \
             patch.object(KokoroTTSManager, "_get_onnx_engine", return_value=_FakeKokoro()):
            for lang_code, expected_voice, expected_espeak in (
                ("pt", "pf_dora", "pt-br"),
                ("en", "af_heart", "en-us"),
                ("ja", "jf_alpha", "ja"),
            ):
                self.assertTrue(KokoroTTSManager.supports_language(lang_code))
                wav_bytes = asyncio.run(KokoroTTSManager.synthesize("Hello", speed=1.0, lang=lang_code))
                self.assertIsNotNone(wav_bytes)
                with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 1)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertEqual(wf.getframerate(), 24000)
                    self.assertEqual(wf.getnframes(), 240)
                self.assertEqual(calls[-1][1], expected_voice)
                self.assertEqual(calls[-1][3], expected_espeak)

    def test_voice_service_uses_kokoro_for_en_and_ja_when_onnx_ready(self):
        mock_wav = b"RIFFkokoro_trilingual"

        with patch("app.services.voice_service.KokoroTTSManager.supports_language", return_value=True), \
             patch("app.services.voice_service.KokoroTTSManager.synthesize", return_value=mock_wav) as mock_synth:
            ct, gen = asyncio.run(
                synthesize_speech(
                    text="Good morning, lab member.",
                    engine="kokoro",
                    lang="en-US",
                    use_rvc=False,
                    allow_fallback=False,
                )
            )
            self.assertEqual(ct, "audio/wav")

            async def _collect():
                return b"".join([c async for c in gen])

            self.assertEqual(asyncio.run(_collect()), mock_wav)
            self.assertEqual(mock_synth.call_args.kwargs["voice"], "af_heart")
            self.assertEqual(mock_synth.call_args.kwargs["lang"], "en")

    def test_local_stt_windows_temp_file_closed_and_cleaned_up(self):
        seen_paths = []

        class _FakeSeg:
            text = "ola amadeus"

        class _FakeInfo:
            language = "pt"

        class _FakeModel:
            def transcribe(self, path, **_kwargs):
                p = Path(path)
                seen_paths.append(p)
                # Reading the file inside transcribe proves the handle was closed (no WinError 13)
                assert p.read_bytes() == b"RIFFfakewav"
                return [_FakeSeg()], _FakeInfo()

        with patch.object(LocalSTTService, "_get_model", return_value=_FakeModel()):
            res = asyncio.run(
                LocalSTTService.transcribe(b"RIFFfakewav", lang="pt", mime_type="audio/wav", engine="whisper")
            )
        self.assertEqual(res["text"], "ola amadeus")
        self.assertEqual(res["backend"], "faster_whisper_cpu")
        self.assertEqual(len(seen_paths), 1)
        self.assertFalse(seen_paths[0].exists())

        # Cleanup also happens when model.transcribe raises
        err_paths = []

        class _BoomModel:
            def transcribe(self, path, **_kwargs):
                err_paths.append(Path(path))
                raise RuntimeError("decode boom")

        with patch.object(LocalSTTService, "_get_model", return_value=_BoomModel()):
            with self.assertRaises(RuntimeError):
                asyncio.run(LocalSTTService.transcribe(b"bad", lang="en", mime_type="audio/webm", engine="whisper"))
        self.assertEqual(len(err_paths), 1)
        self.assertFalse(err_paths[0].exists())

        # Empty and oversized payload checks
        with self.assertRaises(ValueError):
            asyncio.run(LocalSTTService.transcribe(b"", lang="pt"))
        with self.assertRaises(ValueError):
            asyncio.run(LocalSTTService.transcribe(b"x" * (MAX_STT_AUDIO_BYTES + 1), lang="pt"))

    def test_whisper_dir_ignores_part_staging_and_delete_unloads_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            part_dir = wdir / "faster_whisper" / "base.part"
            part_dir.mkdir(parents=True)
            (part_dir / "model.bin").write_bytes(b"partial")

            with patch.object(config, "get_weights_search_roots", return_value=[wdir]):
                self.assertIsNone(find_local_whisper_dir())

                real_dir = wdir / "faster_whisper" / "base"
                real_dir.mkdir(parents=True)
                (real_dir / "model.bin").write_bytes(b"complete")
                self.assertEqual(find_local_whisper_dir(), real_dir)

                with patch.object(LocalSTTService, "unload", return_value=True) as mock_unload:
                    out = model_hub.delete_item_weights("whisper_local")
                mock_unload.assert_called_once()
                self.assertTrue(out["removed"])
                self.assertFalse((wdir / "faster_whisper").exists())

    def test_hub_and_transcribe_http_endpoints_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            with patch.object(config, "get_weights_dir", return_value=wdir), \
                 patch.object(config, "get_weights_search_roots", return_value=[wdir]):
                client = TestClient(server_main.app)

                # Catalog lists Kokoro, Qwen3 GPU, Whisper, and Living 2.5D avatar models
                cat_res = client.get("/api/voice/hub/catalog?force=true")
                self.assertEqual(cat_res.status_code, 200)
                body = cat_res.json()
                ids = {item["id"] for item in body["items"]}
                self.assertEqual(
                    ids,
                    {
                        "kokoro_onnx",
                        "pocket_tts_en_int8",
                        "qwen3-tts-gpu",
                        "parakeet_tdt_v3_int8",
                        "moonshine_base_en_int8",
                        "kws_zipformer_en_int8",
                        "duplex_turn_nano",
                        "duplex_turn_small",
                        "whisper_local",
                        "lipsync_2d",
                        "depth_anything_v2_small",
                        "callable_lipsync_tiny",
                        "wav2arkit_cpu",
                        "face3d_lam",
                        "openani_1",
                        "rapidocr_ppocrv5",
                        "camera_local_telemetry",
                        "multilingual_e5_small",
                        "hs_rerank_1",
                    },
                )
                self.assertIn("gpu", body)

                # GET /api/assets/models/callable-lipsync/... returns 404 until downloaded & blocks traversal
                self.assertEqual(client.get("/api/assets/models/callable-lipsync/tiny/meta.json").status_code, 404)
                self.assertIsNone(model_hub.get_callable_lipsync_asset_path("tiny", "../secret.txt"))
                self.assertIsNone(model_hub.get_callable_lipsync_asset_path("nano", "meta.json"))
                cl_meta = wdir / "callable_lipsync" / "tiny" / "meta.json"
                cl_meta.parent.mkdir(parents=True, exist_ok=True)
                cl_meta.write_text('{"ok":true}', encoding="utf-8")
                r_cl = client.get("/api/assets/models/callable-lipsync/tiny/meta.json")
                self.assertEqual(r_cl.status_code, 200)
                self.assertEqual(r_cl.json(), {"ok": True})

                # GET /api/assets/models/lipsync-2d.onnx returns 404 until locally downloaded, then 200
                self.assertEqual(client.get("/api/assets/models/lipsync-2d.onnx").status_code, 404)
                lip_path = wdir / "lipsync_2d" / "lipsync_student_streaming_fp16.onnx"
                lip_path.parent.mkdir(parents=True, exist_ok=True)
                lip_path.write_bytes(b"FAKE_LIPSYNC_ONNX")
                r_lip = client.get("/api/assets/models/lipsync-2d.onnx")
                self.assertEqual(r_lip.status_code, 200)
                self.assertEqual(r_lip.content, b"FAKE_LIPSYNC_ONNX")

                # Unknown item_id returns 404
                bad_res = client.post("/api/voice/hub/install/nonexistent")
                self.assertEqual(bad_res.status_code, 404)

                # Simple-form CSRF content-type is blocked on /api/voice/hub/
                csrf_res = client.post(
                    "/api/voice/hub/install/kokoro_onnx",
                    content="a=1",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(csrf_res.status_code, 403)

                # Mocked install job + SSE stream completes cleanly without network
                def _fake_install(job, _item):
                    job.stage = "downloading"
                    job.percent = 50
                    job.downloaded_mb = 50.0

                with patch.object(model_hub, "_run_install_job", side_effect=_fake_install):
                    inst_res = client.post(
                        "/api/voice/hub/install/kokoro_onnx",
                        headers={"X-Amadeus-Request": "1"},
                    )
                    self.assertEqual(inst_res.status_code, 200)
                    job_id = inst_res.json()["job_id"]

                    events = []
                    with client.stream("GET", f"/api/voice/hub/jobs/{job_id}/events") as sse_res:
                        self.assertEqual(sse_res.status_code, 200)
                        for line in sse_res.iter_lines():
                            if line.startswith("data: "):
                                events.append(json.loads(line[6:]))
                    self.assertTrue(events)
                    self.assertTrue(events[-1]["done"])
                    self.assertEqual(events[-1]["stage"], "done")
                    self.assertIn("catalog", events[-1])

                # /api/voice/transcribe returns 503 when not installed
                with patch.object(LocalSTTService, "is_available", return_value=False):
                    unavail = client.post("/api/voice/transcribe?lang=pt", content=b"RIFF")
                    self.assertEqual(unavail.status_code, 503)

                # /api/voice/transcribe returns 400 on empty payload and 200 when mocked
                with patch.object(LocalSTTService, "is_available", return_value=True):
                    empty = client.post("/api/voice/transcribe?lang=pt", content=b"")
                    self.assertEqual(empty.status_code, 400)

                    with patch.object(
                        LocalSTTService,
                        "transcribe",
                        return_value={"text": "teste local", "language": "pt", "latency_ms": 12.0, "backend": "faster_whisper_cpu"},
                    ):
                        ok = client.post(
                            "/api/voice/transcribe?lang=pt",
                            content=b"RIFFwav",
                            headers={"Content-Type": "audio/wav"},
                        )
                        self.assertEqual(ok.status_code, 200)
                        self.assertEqual(ok.json()["text"], "teste local")

    def test_missing_pip_packages_skips_prebundled_modules(self):
        with patch.object(
            model_hub.importlib.util,
            "find_spec",
            side_effect=lambda name: object() if name == "kokoro_onnx" else None,
        ):
            missing = model_hub._missing_pip_packages(("kokoro-onnx", "espeakng-loader"))
        self.assertEqual(missing, ("espeakng-loader",))

    def test_qwen_gpu_preflight_blocks_missing_gpu_and_low_disk(self):
        item = model_hub.MODEL_HUB_CATALOG[model_hub.QWEN_GPU_ITEM_ID]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            weights_dir = data_dir / "weights"
            data_dir.mkdir(parents=True, exist_ok=True)
            weights_dir.mkdir(parents=True, exist_ok=True)

            # 1. Missing NVIDIA GPU fails fast without creating venv
            job = model_hub.HubJob(job_id="j_nogpu", item_id=item.id)
            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": False, "name": None, "vram_total_mb": 0, "vram_free_mb": 0, "driver_version": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    model_hub._run_install_job(job, item)
                self.assertIn("NVIDIA", str(ctx.exception))
                self.assertFalse((data_dir / "venvs" / "qwen3").exists())

            # 2. Insufficient free disk space (< 10 GB) fails fast
            job2 = model_hub.HubJob(job_id="j_disk", item_id=item.id)
            fake_usage = MagicMock(free=2 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "find_uv_executable", return_value="uv.exe"), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage):
                with self.assertRaises(RuntimeError) as ctx2:
                    model_hub._run_install_job(job2, item)
                self.assertIn("Insufficient free", str(ctx2.exception))
                self.assertFalse((data_dir / "venvs" / "qwen3").exists())

    def test_qwen_gpu_phased_install_ready_manifest_and_uninstall(self):
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        item = model_hub.MODEL_HUB_CATALOG[model_hub.QWEN_GPU_ITEM_ID]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            weights_dir = data_dir / "weights"
            data_dir.mkdir(parents=True, exist_ok=True)
            weights_dir.mkdir(parents=True, exist_ok=True)
            fake_usage = MagicMock(free=30 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
            seen_stages = []

            def _fake_subproc(cmd, env, cancel_event=None, on_line=None):
                seen_stages.append(job.stage)
                if job.stage == "creating_venv":
                    py = model_hub.get_qwen_venv_python(data_dir / "venvs" / "qwen3")
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_bytes(b"exe")
                    return 0, ["Created venv"]
                if job.stage == "installing_cuda_runtime":
                    if on_line:
                        on_line("Installed 24 packages")
                    return 0, ["Installed 24 packages"]
                if job.stage == "downloading_weights":
                    qdir = weights_dir / "qwen3"
                    qdir.mkdir(parents=True, exist_ok=True)
                    (qdir / "model.safetensors").write_bytes(b"weights")
                    if on_line:
                        on_line("PROGRESS:1048576:2097152:model.safetensors")
                    return 0, ["DOWNLOAD_OK"]
                if job.stage == "verifying_cuda":
                    return 0, [json.dumps({"torch_version": "2.6.0+cu124", "cuda_version": "12.4", "gpu_name": "RTX 4070"})]
                return 0, []

            job = model_hub.HubJob(job_id="j_ok", item_id=item.id)
            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(config, "get_weights_search_roots", return_value=[weights_dir]), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "find_uv_executable", return_value="uv.exe"), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_fake_subproc), \
                 patch.object(QwenTTSManager, "shutdown_sync", return_value=True) as mock_shutdown:
                model_hub._run_install_job(job, item)

                self.assertEqual(
                    seen_stages,
                    ["creating_venv", "installing_cuda_runtime", "downloading_weights", "verifying_cuda"],
                )
                self.assertTrue(model_hub.is_item_installed(model_hub.QWEN_GPU_ITEM_ID))
                manifest = model_hub.read_qwen_ready_manifest()
                self.assertIsNotNone(manifest)
                self.assertEqual(manifest["schema_version"], 2)
                self.assertEqual(manifest["torch_version"], "2.6.0+cu124")
                self.assertEqual(manifest["requirements_sha256"], model_hub.get_qwen_requirements_hash())
                self.assertEqual(manifest["python_minor"], model_hub.get_expected_python_minor())

                # Uninstall shuts down active worker and removes venv + weights
                mock_shutdown.reset_mock()
                res = model_hub.delete_item_weights(model_hub.QWEN_GPU_ITEM_ID)
                mock_shutdown.assert_called_once()
                self.assertTrue(res["removed"])
                self.assertFalse((data_dir / "venvs" / "qwen3").exists())
                self.assertFalse((weights_dir / "qwen3").exists())
                self.assertFalse(model_hub.is_item_installed(model_hub.QWEN_GPU_ITEM_ID))

    def test_qwen_gpu_cancel_and_selftest_failure_rollback_cleanly(self):
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        item = model_hub.MODEL_HUB_CATALOG[model_hub.QWEN_GPU_ITEM_ID]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            weights_dir = data_dir / "weights"
            data_dir.mkdir(parents=True, exist_ok=True)
            weights_dir.mkdir(parents=True, exist_ok=True)
            fake_usage = MagicMock(free=30 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)

            def _cancel_on_pip(cmd, env, cancel_event=None, on_line=None):
                if job.stage == "creating_venv":
                    py = model_hub.get_qwen_venv_python(data_dir / "venvs" / "qwen3")
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_bytes(b"exe")
                    return 0, []
                raise InterruptedError("Installation cancelled.")

            job = model_hub.HubJob(job_id="j_cancel", item_id=item.id)
            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(config, "get_weights_search_roots", return_value=[weights_dir]), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "find_uv_executable", return_value="uv.exe"), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_cancel_on_pip), \
                 patch.object(QwenTTSManager, "shutdown_sync", return_value=False):
                with self.assertRaises(InterruptedError):
                    model_hub._run_install_job(job, item)
                self.assertFalse((data_dir / "venvs" / "qwen3").exists())
                self.assertFalse(model_hub.is_item_installed(model_hub.QWEN_GPU_ITEM_ID))

            # Failure during CUDA self-test also rolls back venv + weights
            def _fail_selftest(cmd, env, cancel_event=None, on_line=None):
                if job2.stage == "creating_venv":
                    py = model_hub.get_qwen_venv_python(data_dir / "venvs" / "qwen3")
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_bytes(b"exe")
                    return 0, []
                if job2.stage == "downloading_weights":
                    qdir = weights_dir / "qwen3"
                    qdir.mkdir(parents=True, exist_ok=True)
                    (qdir / "model.safetensors").write_bytes(b"w")
                    return 0, []
                if job2.stage == "verifying_cuda":
                    return 1, ["AssertionError: torch.cuda.is_available() returned False"]
                return 0, []

            job2 = model_hub.HubJob(job_id="j_fail_cuda", item_id=item.id)
            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(config, "get_weights_search_roots", return_value=[weights_dir]), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "find_uv_executable", return_value="uv.exe"), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_fail_selftest), \
                 patch.object(QwenTTSManager, "shutdown_sync", return_value=False):
                with self.assertRaises(RuntimeError) as ctx:
                    model_hub._run_install_job(job2, item)
                self.assertIn("CUDA self-test failed", str(ctx.exception))
                self.assertFalse((data_dir / "venvs" / "qwen3").exists())
                self.assertFalse((weights_dir / "qwen3").exists())

    def test_qwen_manager_python_priority_readiness_and_voice_unload_endpoint(self):
        import os
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            fake_server = root / "server"
            explicit_py = root / "custom_python.exe"
            explicit_py.write_bytes(b"custom")
            managed_py = model_hub.get_qwen_venv_python(data_dir / "venvs" / "qwen3")
            managed_py.parent.mkdir(parents=True, exist_ok=True)
            managed_py.write_bytes(b"managed")
            dev_py = fake_server / "rvc_env" / ("Scripts" if sys.platform == "win32" else "bin") / (
                "python.exe" if sys.platform == "win32" else "python"
            )
            dev_py.parent.mkdir(parents=True, exist_ok=True)
            dev_py.write_bytes(b"dev")

            with patch.object(config, "DATA_DIR", data_dir), \
                 patch("app.services.qwen_tts.qwen_manager.SERVER_DIR", str(fake_server)):
                # 1. Explicit AMADEUS_QWEN_PYTHON wins
                with patch.dict(os.environ, {"AMADEUS_QWEN_PYTHON": str(explicit_py), "QWEN_PYTHON": "", "AMADEUS_DESKTOP": "1"}):
                    self.assertEqual(QwenTTSManager.get_python_executable(), str(explicit_py))

                # 2. Managed venv ignored without .ready.json or with corrupt/drifted .ready.json -> falls through to dev venv
                with patch.dict(os.environ, {"AMADEUS_QWEN_PYTHON": "", "QWEN_PYTHON": "", "AMADEUS_DESKTOP": "1"}):
                    self.assertEqual(QwenTTSManager.get_python_executable(), str(dev_py))

                    (data_dir / "venvs" / "qwen3" / ".ready.json").write_text("{}", encoding="utf-8")
                    self.assertEqual(QwenTTSManager.get_python_executable(), str(dev_py))

                    # 3. Once a valid .ready.json (matching SHA-256 + Python minor + weights) exists, managed Model Hub venv beats dev venv
                    weights_dir = data_dir / "weights"
                    qweights = weights_dir / "qwen3"
                    qweights.mkdir(parents=True, exist_ok=True)
                    (qweights / "model.safetensors").write_bytes(b"weights")
                    valid_manifest = {
                        "item_id": model_hub.QWEN_GPU_ITEM_ID,
                        "schema_version": 2,
                        "requirements_sha256": model_hub.get_qwen_requirements_hash(),
                        "python_version": f"{model_hub.get_expected_python_minor()}.0",
                        "python_minor": model_hub.get_expected_python_minor(),
                        "weights_dir": str(qweights),
                    }
                    (data_dir / "venvs" / "qwen3" / ".ready.json").write_text(
                        json.dumps(valid_manifest), encoding="utf-8"
                    )
                    with patch.object(config, "get_weights_search_roots", return_value=[weights_dir]):
                        self.assertEqual(QwenTTSManager.get_python_executable(), str(managed_py))

                # 4. Actionable readiness error when no GPU or no package installed
                with patch.object(system_probe, "probe_nvidia_gpu", return_value={"available": False, "name": None, "vram_total_mb": 0, "vram_free_mb": 0, "driver_version": None}):
                    ok, msg = QwenTTSManager.check_local_readiness()
                    self.assertFalse(ok)
                    self.assertIn("NVIDIA", msg or "")

                with patch.object(system_probe, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                     patch.object(QwenTTSManager, "get_python_executable", return_value=None):
                    ok, msg = QwenTTSManager.check_local_readiness()
                    self.assertFalse(ok)
                    self.assertIn("Model Hub", msg or "")

        # 5. POST /api/voice/unload releases inactive engines
        client = TestClient(server_main.app)
        with patch.object(QwenTTSManager, "shutdown", return_value=True) as mock_qwen_down, \
             patch.object(KokoroTTSManager, "unload", return_value=True) as mock_kokoro_down:
            res = client.post(
                "/api/voice/unload",
                json={"target_engine": "edge_rvc", "qwen_mode": "remote"},
                headers={"X-Amadeus-Request": "1"},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(set(res.json()["unloaded"]), {"qwen3_local", "kokoro"})
            mock_qwen_down.assert_called_once()
            mock_kokoro_down.assert_called_once()

    def test_qwen_ready_manifest_drift_detection_and_one_click_repair(self):
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        item = model_hub.MODEL_HUB_CATALOG[model_hub.QWEN_GPU_ITEM_ID]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            weights_dir = data_dir / "weights"
            qweights = weights_dir / "qwen3"
            qweights.mkdir(parents=True, exist_ok=True)
            (qweights / "model.safetensors").write_bytes(b"intact-weights")

            venv_dir = data_dir / "venvs" / "qwen3"
            py_exe = model_hub.get_qwen_venv_python(venv_dir)
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_bytes(b"py")

            stale_manifest = {
                "item_id": model_hub.QWEN_GPU_ITEM_ID,
                "schema_version": 1,
                "requirements_sha256": "deadbeef" * 8,
                "python_version": "3.10.11",
                "python_minor": "3.10",
                "weights_dir": str(qweights),
            }
            (venv_dir / ".ready.json").write_text(json.dumps(stale_manifest), encoding="utf-8")
            fake_usage = MagicMock(free=8 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)

            with patch.object(config, "DATA_DIR", data_dir), \
                 patch.object(config, "get_weights_dir", return_value=weights_dir), \
                 patch.object(config, "get_weights_search_roots", return_value=[weights_dir]), \
                 patch.object(system_probe, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000, "driver_version": "560.70"}), \
                 patch.object(model_hub, "find_uv_executable", return_value="uv.exe"), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(QwenTTSManager, "shutdown_sync", return_value=False):

                # 1. Drift detection flags both SHA-256 and Python version drift
                state = model_hub.inspect_qwen_ready_state()
                self.assertEqual(state["status"], "drift")
                self.assertFalse(state["installed"])
                self.assertTrue(state["needs_repair"])
                self.assertIn("requirements_changed", state["drift_reasons"])
                if model_hub.get_expected_python_minor() != "3.10":
                    self.assertIn("python_version_changed", state["drift_reasons"])
                self.assertTrue(state["weights_present"])
                self.assertIsNone(model_hub.read_qwen_ready_manifest())

                # 2. Catalog + System Doctor + QwenTTSManager all surface drift consistently
                catalog = model_hub.get_hub_catalog(force_probe=True)
                qwen_entry = next(i for i in catalog["items"] if i["id"] == model_hub.QWEN_GPU_ITEM_ID)
                self.assertFalse(qwen_entry["installed"])
                self.assertTrue(qwen_entry["needs_repair"])
                self.assertIn("requirements_changed", qwen_entry["drift_reasons"])
                self.assertTrue(qwen_entry["drift_details"]["weights_present"])

                probe = system_probe.get_system_probe(force=True)
                self.assertIsNone(probe["runtimes"]["venv_qwen_hub"])
                gpu_check = next(c for c in probe["doctor"] if c["id"] == "gpu_runtime")
                self.assertEqual(gpu_check["code"], "gpu_runtime_drift")

                with patch.object(QwenTTSManager, "get_python_executable", return_value=None):
                    ok, msg = QwenTTSManager.check_local_readiness()
                    self.assertFalse(ok)
                    self.assertIn("Reparar", msg or "")

                # 3. Failed repair rolls back venv WITHOUT deleting pre-existing intact weights
                def _fail_repair(cmd, env, cancel_event=None, on_line=None):
                    if repair_fail_job.stage == "creating_venv":
                        py_exe.parent.mkdir(parents=True, exist_ok=True)
                        py_exe.write_bytes(b"py-new")
                        return 0, []
                    if repair_fail_job.stage == "verifying_cuda":
                        return 1, ["CUDA failed"]
                    return 0, []

                repair_fail_job = model_hub.HubJob(job_id="j_rep_fail", item_id=item.id)
                with patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_fail_repair):
                    with self.assertRaises(RuntimeError):
                        model_hub._run_install_job(repair_fail_job, item, repair=True)
                self.assertFalse(venv_dir.exists())
                self.assertTrue((qweights / "model.safetensors").is_file())

                # 4. Successful 1-click repair rebuilds venv, SKIPS downloading weights, and writes schema v2 manifest
                seen_stages = []

                def _ok_repair(cmd, env, cancel_event=None, on_line=None):
                    seen_stages.append(repair_ok_job.stage)
                    if repair_ok_job.stage == "creating_venv":
                        py_exe.parent.mkdir(parents=True, exist_ok=True)
                        py_exe.write_bytes(b"py-repaired")
                        return 0, []
                    if repair_ok_job.stage == "verifying_cuda":
                        return 0, [json.dumps({
                            "python_version": f"{model_hub.get_expected_python_minor()}.15",
                            "torch_version": "2.6.0+cu124",
                            "cuda_version": "12.4",
                            "gpu_name": "RTX 4070",
                        })]
                    return 0, []

                repair_ok_job = model_hub.HubJob(job_id="j_rep_ok", item_id=item.id)
                with patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_ok_repair):
                    model_hub._run_install_job(repair_ok_job, item, repair=True)

                self.assertEqual(seen_stages, ["creating_venv", "installing_cuda_runtime", "verifying_cuda"])
                self.assertTrue(model_hub.is_item_installed(model_hub.QWEN_GPU_ITEM_ID))
                repaired_state = model_hub.inspect_qwen_ready_state()
                self.assertEqual(repaired_state["status"], "ready")
                self.assertFalse(repaired_state["needs_repair"])
                self.assertEqual(repaired_state["manifest"]["schema_version"], 2)

                # 5. FastAPI endpoint POST /api/voice/hub/repair/{item_id}
                client = TestClient(server_main.app)
                with patch.object(model_hub, "start_repair_job", return_value="rep_job_123") as mock_rep:
                    res = client.post(
                        f"/api/voice/hub/repair/{model_hub.QWEN_GPU_ITEM_ID}",
                        headers={"X-Amadeus-Request": "1"},
                    )
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.json(), {"job_id": "rep_job_123", "item_id": model_hub.QWEN_GPU_ITEM_ID})
                    mock_rep.assert_called_once_with(model_hub.QWEN_GPU_ITEM_ID)

    def test_hub_install_idempotency_active_job_catalog_and_sse_replay(self):
        """POST /install & /repair reuse active job_id; catalog exposes active_job; SSE replays snapshot without cancelling on disconnect."""
        import asyncio
        import threading
        import time
        from fastapi.testclient import TestClient
        import main as server_main

        item_id = model_hub.CAMERA_LOCAL_TELEMETRY_ITEM_ID
        release_evt = threading.Event()
        entered_evt = threading.Event()

        def _slow_install(job, item, repair=False):
            job.stage = "downloading"
            job.percent = 42
            job.downloaded_mb = 40.0
            job.total_mb = 95.0
            job.message = "(1/2) face_detection_yunet_2023mar.onnx"
            job.updated_at = time.monotonic()
            entered_evt.set()
            release_evt.wait(timeout=5.0)
            if job.cancel_event.is_set():
                raise InterruptedError("Download cancelled.")

        with model_hub._jobs_lock:
            model_hub._jobs.clear()

        try:
            with patch.object(model_hub, "_run_install_job", side_effect=_slow_install):
                with TestClient(server_main.app) as client:
                    # 1. Start install & verify idempotency for install + repair on same item_id
                    r1 = client.post(f"/api/voice/hub/install/{item_id}", headers={"X-Amadeus-Request": "1"})
                    self.assertEqual(r1.status_code, 200)
                    job_id = r1.json()["job_id"]
                    self.assertTrue(entered_evt.wait(timeout=3.0))

                    r2 = client.post(f"/api/voice/hub/install/{item_id}", headers={"X-Amadeus-Request": "1"})
                    self.assertEqual(r2.status_code, 200)
                    self.assertEqual(r2.json()["job_id"], job_id)

                    r3 = client.post(f"/api/voice/hub/repair/{item_id}", headers={"X-Amadeus-Request": "1"})
                    self.assertEqual(r3.status_code, 200)
                    self.assertEqual(r3.json()["job_id"], job_id)

                    # 2. Catalog exposes active_job with status/progress/stage/bytes
                    cat = client.get("/api/voice/hub/catalog").json()
                    cam_entry = next(i for i in cat["items"] if i["id"] == item_id)
                    self.assertIsNotNone(cam_entry.get("active_job"))
                    self.assertEqual(cam_entry["active_job"]["job_id"], job_id)
                    self.assertEqual(cam_entry["active_job"]["status"], "running")
                    self.assertEqual(cam_entry["active_job"]["stage"], "downloading")
                    self.assertEqual(cam_entry["active_job"]["progress"], 42)
                    self.assertEqual(cam_entry["active_job"]["downloaded_mb"], 40.0)

                    # 3. Connect to SSE endpoint, read immediate snapshot replay, then disconnect (aclose) — job MUST NOT be cancelled
                    from app.api.v1.endpoints.model_hub import stream_voice_hub_job

                    async def _consume_one_and_disconnect():
                        resp = await stream_voice_hub_job(job_id)
                        it = resp.body_iterator
                        try:
                            chunk = await asyncio.wait_for(it.__anext__(), timeout=2.0)
                            return chunk
                        finally:
                            await it.aclose()

                    first_chunk = asyncio.run(_consume_one_and_disconnect())
                    first_line = next(ln for ln in first_chunk.splitlines() if ln.startswith("data: "))
                    first_data = json.loads(first_line[6:])
                    self.assertEqual(first_data["job_id"], job_id)
                    self.assertEqual(first_data["status"], "running")
                    self.assertEqual(first_data["progress"], 42)
                    self.assertFalse(first_data["done"])

                    # Disconnecting SSE must leave job running and uncancelled
                    job = model_hub.get_job(job_id)
                    self.assertIsNotNone(job)
                    self.assertFalse(job.cancelled)
                    self.assertFalse(job.cancel_event.is_set())
                    self.assertFalse(job.done)

                    # 4. Reconnect to SSE and let job finish -> receives snapshot replay + done event
                    release_evt.set()
                    events = []
                    with client.stream("GET", f"/api/voice/hub/jobs/{job_id}/events") as sse_resp2:
                        self.assertEqual(sse_resp2.status_code, 200)
                        for line in sse_resp2.iter_lines():
                            if line.startswith("data: "):
                                events.append(json.loads(line[6:]))
                    self.assertGreaterEqual(len(events), 1)
                    self.assertTrue(events[-1]["done"])
                    self.assertEqual(events[-1]["status"], "done")
                    self.assertEqual(events[-1]["progress"], 100)

                    # After completion, catalog active_job becomes None
                    cat_after = client.get("/api/voice/hub/catalog").json()
                    cam_after = next(i for i in cat_after["items"] if i["id"] == item_id)
                    self.assertIsNone(cam_after.get("active_job"))
        finally:
            release_evt.set()
            with model_hub._jobs_lock:
                model_hub._jobs.clear()

    def test_runtime_pip_install_invalidates_import_and_vision_caches(self):
        """Installing rapidocr_ppocrv5 / camera_local_telemetry invalidates import caches so availability updates without restart."""
        import importlib

        item = model_hub.MODEL_HUB_CATALOG[model_hub.RAPIDOCR_PPOCRV5_ITEM_ID]
        job = model_hub.HubJob(job_id="j_pip_cache", item_id=item.id)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "get_weights_dir", return_value=Path(tmp)):
                with patch.object(model_hub, "_missing_pip_packages", return_value=("rapidocr",)):
                    with patch.object(model_hub, "_install_packages") as mock_pip:
                        with patch.object(model_hub, "download_file_atomic", side_effect=lambda u, d, **kw: d) as mock_dl:
                            with patch.object(importlib, "invalidate_caches") as mock_inv:
                                model_hub._run_install_job(job, item)
                                mock_pip.assert_called_once()
                                self.assertEqual(mock_dl.call_count, len(item.files))
                                self.assertGreaterEqual(mock_inv.call_count, 1)

        # Verify _install_packages routes vision packs to --require-hashes lockfiles and leaves non-vision packages isolated
        captured_cmds = []

        def _fake_run(cmd, **_kwargs):
            captured_cmds.append(cmd)
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch.object(model_hub, "find_uv_executable", return_value="uv"), \
             patch.object(model_hub.subprocess, "run", side_effect=_fake_run):
            model_hub._install_packages("python", ("rapidocr",))
            model_hub._install_packages("python", ("mediapipe",), no_deps=True)
            model_hub._install_packages("python", ("kokoro-onnx",))
        self.assertEqual(len(captured_cmds), 3)
        # 1. Vision core -> requirements-vision-optin.txt with --require-hashes --no-deps --only-binary :all:
        self.assertIn("--require-hashes", captured_cmds[0])
        self.assertIn("--no-deps", captured_cmds[0])
        self.assertIn("--only-binary", captured_cmds[0])
        self.assertIn(":all:", captured_cmds[0])
        self.assertIn(str(model_hub.get_vision_optin_requirements_path()), captured_cmds[0])
        # 2. MediaPipe -> requirements-vision-mediapipe.txt with --require-hashes --no-deps --only-binary :all:
        self.assertIn("--require-hashes", captured_cmds[1])
        self.assertIn("--no-deps", captured_cmds[1])
        self.assertIn(str(model_hub.get_vision_mediapipe_requirements_path()), captured_cmds[1])
        # 3. Non-vision pack -> untouched binary-only install (never hijacked by vision lockfiles)
        self.assertNotIn("--require-hashes", captured_cmds[2])
        self.assertIn("--only-binary", captured_cmds[2])
        self.assertIn("kokoro-onnx", captured_cmds[2])

    def test_multilingual_e5_repair_unloads_embedder_before_replacing_files(self):
        from app.db.memory_store import memory_store

        item = model_hub.MODEL_HUB_CATALOG[model_hub.MULTILINGUAL_E5_ITEM_ID]
        events = []

        def _fake_unload():
            events.append("unload")
            return True

        def _fake_download(url, dest, cancel_event=None, progress_cb=None, expected_sha256=None, max_bytes=None):
            events.append(f"download:{dest.name}")
            return dest

        fake_usage = MagicMock(free=20 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "get_weights_dir", return_value=Path(tmp)), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(memory_store, "unload_embedder", side_effect=_fake_unload) as mock_unload, \
                 patch.object(model_hub, "download_file_atomic", side_effect=_fake_download):
                job_repair = model_hub.HubJob(job_id="j_e5_repair", item_id=item.id)
                model_hub._run_install_job(job_repair, item, repair=True)
                mock_unload.assert_called_once()
                self.assertEqual(events[0], "unload")
                self.assertEqual(len(events), 1 + len(item.files))

                events.clear()
                mock_unload.reset_mock()
                job_install = model_hub.HubJob(job_id="j_e5_install", item_id=item.id)
                model_hub._run_install_job(job_install, item, repair=False)
                mock_unload.assert_not_called()
                self.assertEqual(len(events), len(item.files))

    def test_stt_sherpa_packs_pinned_sha256_and_non_mit_blocklist(self):
        for item_id in (model_hub.PARAKEET_TDT_V3_ITEM_ID, model_hub.MOONSHINE_BASE_EN_ITEM_ID):
            self.assertIn(item_id, model_hub.MODEL_HUB_CATALOG)
            item = model_hub.MODEL_HUB_CATALOG[item_id]
            self.assertEqual(item.tier, "stt")
            self.assertIn("sherpa-onnx", item.core_pip_packages)
            self.assertGreaterEqual(len(item.files), 4)
            for f in item.files:
                self.assertIsNotNone(f.sha256, f"Missing SHA-256 for {item_id}:{f.rel_dest}")
                self.assertEqual(len(f.sha256 or ""), 64)
                model_hub.validate_weight_filename_safe(f.rel_dest)

        # .txt allowed for sherpa-onnx tokens.txt, pickle extensions still blocked
        model_hub.validate_weight_filename_safe("stt/parakeet-tdt-0.6b-v3-int8/tokens.txt")
        with self.assertRaises(ValueError):
            model_hub.validate_weight_filename_safe("stt/bad/model.pkl")

        # Non-MIT Moonshine legacy checkpoints & FunASR SenseVoice explicitly blocked
        for blocked in (
            "stt/moonshine-tiny-ja/encode.onnx",
            "stt/moonshine-base-zh/encode.onnx",
            "stt/moonshine-community/model.onnx",
            "stt/sense-voice-small/model.onnx",
        ):
            with self.assertRaises(ValueError):
                model_hub.validate_weight_filename_safe(blocked)

    def test_stt_sherpa_repair_and_uninstall_unload_local_stt_before_file_ops(self):
        item = model_hub.MODEL_HUB_CATALOG[model_hub.PARAKEET_TDT_V3_ITEM_ID]
        events = []

        def _fake_unload():
            events.append("unload")
            return True

        def _fake_download(url, dest, cancel_event=None, progress_cb=None, expected_sha256=None, max_bytes=None):
            events.append(f"download:{dest.name}")
            return dest

        fake_usage = MagicMock(free=20 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "get_weights_dir", return_value=Path(tmp)), \
                 patch.object(config, "get_weights_search_roots", return_value=[Path(tmp)]), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(model_hub, "_missing_pip_packages", return_value=()), \
                 patch.object(model_hub.LocalSTTService, "unload", side_effect=_fake_unload) as mock_unload, \
                 patch.object(model_hub, "download_file_atomic", side_effect=_fake_download):
                job_repair = model_hub.HubJob(job_id="j_pk_repair", item_id=item.id)
                model_hub._run_install_job(job_repair, item, repair=True)
                mock_unload.assert_called_once()
                self.assertEqual(events[0], "unload")
                self.assertEqual(len(events), 1 + len(item.files))

                mock_unload.reset_mock()
                model_hub.delete_item_weights(item.id)
                mock_unload.assert_called_once()

    def test_pocket_tts_pack_pinned_sha256_and_unload_on_repair_and_delete(self):
        item = model_hub.MODEL_HUB_CATALOG[model_hub.POCKET_TTS_EN_ITEM_ID]
        self.assertEqual(item.tier, "tts")
        self.assertFalse(item.requires_gpu)
        self.assertEqual(item.languages, ("en",))
        self.assertIn("sherpa-onnx", item.core_pip_packages)
        self.assertEqual(len(item.files), 8)
        for f in item.files:
            self.assertIn(model_hub._POCKET_TTS_EN_COMMIT, f.url)
            self.assertEqual(len(f.sha256 or ""), 64)
            model_hub.validate_hub_download_url(f.url)
            model_hub.validate_weight_filename_safe(f.rel_dest)

        events = []
        fake_usage = MagicMock(free=20 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(config, "get_weights_dir", return_value=Path(tmp)), \
                 patch.object(config, "get_weights_search_roots", return_value=[Path(tmp)]), \
                 patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                 patch.object(model_hub, "_missing_pip_packages", return_value=()), \
                 patch.object(model_hub, "_unload_item_runtime", side_effect=lambda iid: events.append(f"unload:{iid}")), \
                 patch.object(model_hub, "download_file_atomic", side_effect=lambda u, d, **kw: (events.append(f"dl:{d.name}"), d)[1]):
                job = model_hub.HubJob(job_id="j_pocket_repair", item_id=item.id)
                model_hub._run_install_job(job, item, repair=True)
                self.assertEqual(events[0], f"unload:{item.id}")
                self.assertEqual(len(events), 1 + len(item.files))

                events.clear()
                model_hub.delete_item_weights(item.id)
                self.assertEqual(events, [f"unload:{item.id}"])

    def test_kws_archive_fail_closed_sha256_zipslip_symlink_and_bpe_vocab(self):
        import hashlib
        import io
        import struct
        import tarfile

        def _encode_varint(v: int) -> bytes:
            out = bytearray()
            while True:
                b = v & 0x7F
                v >>= 7
                if v:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    return bytes(out)

        def _make_sp_model(pieces):
            out = bytearray()
            for piece, score in pieces:
                pb = piece.encode("utf-8")
                entry = b"\x0a" + _encode_varint(len(pb)) + pb + b"\x15" + struct.pack("<f", score)
                out.extend(b"\x0a" + _encode_varint(len(entry)) + entry)
            return bytes(out)

        bpe_bytes = _make_sp_model([
            ("<blk>", 0.0),
            ("<sos/eos>", 0.0),
            ("<unk>", 0.0),
            ("\u2581A", -3.9),
            ("MA", -4.5),
            ("DE", -4.6),
            ("US", -4.7),
        ])
        bpe_sha = hashlib.sha256(bpe_bytes).hexdigest()

        # Verify deterministic pure-Python protobuf vocab extraction
        vocab_txt = model_hub.extract_bpe_vocab_from_sentencepiece_model(bpe_bytes)
        parsed_vocab = dict(line.split("\t") for line in vocab_txt.splitlines())
        self.assertEqual(len(parsed_vocab), 7)
        self.assertAlmostEqual(float(parsed_vocab["\u2581A"]), -3.9, places=5)
        self.assertAlmostEqual(float(parsed_vocab["US"]), -4.7, places=5)

        prefix = "kws-test"
        files = {
            f"{prefix}/enc.int8.onnx": (b"ENC_DATA", "encoder.int8.onnx"),
            f"{prefix}/dec.int8.onnx": (b"DEC_DATA", "decoder.int8.onnx"),
            f"{prefix}/joi.int8.onnx": (b"JOI_DATA", "joiner.int8.onnx"),
            f"{prefix}/tokens.txt": ("<blk> 0\n\u2581A 3\n".encode("utf-8"), "tokens.txt"),
        }
        allowlist = {
            member_name: (target, hashlib.sha256(content).hexdigest())
            for member_name, (content, target) in files.items()
        }

        def _build_tar(path: Path, extra_members=()):
            with tarfile.open(path, "w:bz2") as tf:
                for member_name, (content, _) in files.items():
                    ti = tarfile.TarInfo(name=member_name)
                    ti.size = len(content)
                    tf.addfile(ti, io.BytesIO(content))
                ti_bpe = tarfile.TarInfo(name=f"{prefix}/bpe.model")
                ti_bpe.size = len(bpe_bytes)
                tf.addfile(ti_bpe, io.BytesIO(bpe_bytes))
                for ti, bio in extra_members:
                    tf.addfile(ti, bio)
            return hashlib.sha256(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            good_tar = tmp_p / "good.tar.bz2"
            good_sha = _build_tar(good_tar)

            # 1. Invalid archive SHA-256 fails BEFORE opening tarfile
            with self.assertRaises(ValueError):
                model_hub.extract_kws_archive_safe(
                    good_tar,
                    tmp_p / "out_bad_sha",
                    expected_archive_sha256="0" * 64,
                    allowlist=allowlist,
                    bpe_model_member=f"{prefix}/bpe.model",
                    bpe_model_sha256=bpe_sha,
                )

            # 2. Zip-slip (../) rejected fail-closed
            bad_slip = tmp_p / "slip.tar.bz2"
            ti_slip = tarfile.TarInfo(name="../evil.txt")
            ti_slip.size = 4
            slip_sha = _build_tar(bad_slip, extra_members=[(ti_slip, io.BytesIO(b"evil"))])
            with self.assertRaises(ValueError):
                model_hub.extract_kws_archive_safe(
                    bad_slip,
                    tmp_p / "out_slip",
                    expected_archive_sha256=slip_sha,
                    allowlist=allowlist,
                    bpe_model_member=f"{prefix}/bpe.model",
                    bpe_model_sha256=bpe_sha,
                )

            # 3. Symlink member rejected fail-closed
            bad_sym = tmp_p / "sym.tar.bz2"
            ti_sym = tarfile.TarInfo(name=f"{prefix}/link.onnx")
            ti_sym.type = tarfile.SYMTYPE
            ti_sym.linkname = "/etc/passwd"
            sym_sha = _build_tar(bad_sym, extra_members=[(ti_sym, None)])
            with self.assertRaises(ValueError):
                model_hub.extract_kws_archive_safe(
                    bad_sym,
                    tmp_p / "out_sym",
                    expected_archive_sha256=sym_sha,
                    allowlist=allowlist,
                    bpe_model_member=f"{prefix}/bpe.model",
                    bpe_model_sha256=bpe_sha,
                )

            # 4. Valid archive extracts allowlist + deterministic bpe.vocab atomically
            out_ok = model_hub.extract_kws_archive_safe(
                good_tar,
                tmp_p / "out_ok",
                expected_archive_sha256=good_sha,
                allowlist=allowlist,
                bpe_model_member=f"{prefix}/bpe.model",
                bpe_model_sha256=bpe_sha,
            )
            for fname in model_hub._KWS_ZIPFORMER_EN_REQUIRED_FILES:
                self.assertTrue((out_ok / fname).is_file(), f"Missing extracted {fname}")
            self.assertEqual((out_ok / "bpe.vocab").read_text(encoding="utf-8"), vocab_txt)

    def test_duplex_turn_nano_catalog_sha256_pinned_and_delete_unloads(self):
        from app.services.turn_detector import smart_turn_detector

        item = model_hub.MODEL_HUB_CATALOG[model_hub.DUPLEX_TURN_NANO_ITEM_ID]
        self.assertEqual(item.tier, "stt")
        self.assertFalse(item.requires_gpu)
        self.assertEqual(item.weight_subdir, "duplex_turn")
        self.assertEqual(len(item.files), 1)
        fspec = item.files[0]
        self.assertIn(model_hub._DUPLEX_TURN_NANO_COMMIT, fspec.url)
        self.assertNotIn("/main/", fspec.url)
        self.assertIsNotNone(fspec.sha256)
        self.assertEqual(len(fspec.sha256), 64)
        model_hub.validate_hub_download_url(fspec.url)
        model_hub.validate_weight_filename_safe(fspec.rel_dest)

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            onnx_file = wdir / fspec.rel_dest
            with patch.object(config, "get_weights_search_roots", return_value=[wdir]):
                self.assertFalse(model_hub.is_duplex_turn_nano_installed())
                self.assertFalse(model_hub.is_item_installed(model_hub.DUPLEX_TURN_NANO_ITEM_ID))

                onnx_file.parent.mkdir(parents=True, exist_ok=True)
                onnx_file.write_bytes(b"fake-duplex-turn-onnx")
                self.assertTrue(model_hub.is_duplex_turn_nano_installed())
                self.assertEqual(model_hub.get_duplex_turn_nano_model_path(), onnx_file.resolve())
                self.assertTrue(model_hub.is_item_installed(model_hub.DUPLEX_TURN_NANO_ITEM_ID))

                with patch.object(smart_turn_detector, "unload", return_value=True) as mock_unload:
                    out = model_hub.delete_item_weights(model_hub.DUPLEX_TURN_NANO_ITEM_ID)
                mock_unload.assert_called_once()
                self.assertTrue(out["removed"])
                self.assertFalse((wdir / "duplex_turn").exists())
                self.assertFalse(model_hub.is_duplex_turn_nano_installed())

                # Repair unloads active DuplexTurn Nano handle before overwriting on Windows
                events = []
                fake_usage = MagicMock(free=20 * 1024 * 1024 * 1024, total=100 * 1024 * 1024 * 1024)
                with patch.object(config, "get_weights_dir", return_value=wdir), \
                     patch.object(model_hub.shutil, "disk_usage", return_value=fake_usage), \
                     patch.object(smart_turn_detector, "unload", side_effect=lambda: (events.append("unload"), True)[1]), \
                     patch.object(model_hub, "download_file_atomic", side_effect=lambda u, d, **kw: (events.append(f"dl:{d.name}"), d)[1]):
                    job_rep = model_hub.HubJob(job_id="j_dt_rep", item_id=item.id)
                    model_hub._run_install_job(job_rep, item, repair=True)
                self.assertEqual(events, ["unload", "dl:duplexturn_nano_eou_int8.onnx"])

    def test_hf_endpoint_three_layer_validation_and_mirror_api(self):
        import os

        url = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
        sha = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "storage_config.json"
            clean_env = {k: v for k, v in os.environ.items() if k != "HF_ENDPOINT"}
            with patch.object(config, "DATA_DIR", tmp_path), \
                 patch.object(config, "STORAGE_CONFIG_PATH", cfg_path), \
                 patch.dict(os.environ, clean_env, clear=True):
                client = TestClient(server_main.app)

                # Default catalog exposes official source + sha256_enforced=True
                cat0 = client.get("/api/voice/hub/catalog").json()
                self.assertIsNone(cat0["hf_endpoint"])
                self.assertEqual(cat0["hf_endpoint_source"], "default")
                self.assertTrue(cat0["sha256_enforced"])

                # Layer 1 (write): reject HTTP, loopback SSRF, and query strings
                for bad in ("http://hf-mirror.com", "https://127.0.0.1:8443", "https://hf-mirror.com?a=1"):
                    res_bad = client.put("/api/voice/hub/mirror", json={"hfEndpoint": bad})
                    self.assertEqual(res_bad.status_code, 400)

                # Valid HTTPS mirror persists to storage_config.json and updates catalog
                res_ok = client.put("/api/voice/hub/mirror", json={"hfEndpoint": "https://hf-mirror.com/"})
                self.assertEqual(res_ok.status_code, 200)
                cat1 = res_ok.json()
                self.assertEqual(cat1["hf_endpoint"], "https://hf-mirror.com")
                self.assertEqual(cat1["hf_endpoint_source"], "config")

                # Layer 3 (download): persisted mirror rewrites HF URLs and still requires SHA-256
                rewritten, mirror_host = model_hub._resolve_hf_mirror_url(url, expected_sha256=sha)
                self.assertTrue(rewritten.startswith("https://hf-mirror.com/"))
                self.assertEqual(mirror_host, "hf-mirror.com")
                with self.assertRaises(ValueError):
                    model_hub._resolve_hf_mirror_url(url, expected_sha256=None)

                # Env precedence: valid env wins over config; invalid env surfaces as env_invalid
                with patch.dict(os.environ, {"HF_ENDPOINT": "https://mirror.example.org"}, clear=False):
                    ep, src = config.get_hf_endpoint_info()
                    self.assertEqual(ep, "https://mirror.example.org")
                    self.assertEqual(src, "env")
                with patch.dict(os.environ, {"HF_ENDPOINT": "http://insecure.example.org"}, clear=False):
                    ep_inv, src_inv = config.get_hf_endpoint_info()
                    self.assertIsNone(ep_inv)
                    self.assertEqual(src_inv, "env_invalid")

                # Layer 2 (read): tampered storage_config.json on disk fails closed to official default
                cfg_path.write_text(json.dumps({"hf_endpoint": "http://127.0.0.1:9000"}), encoding="utf-8")
                ep_tampered, src_tampered = config.get_hf_endpoint_info()
                self.assertIsNone(ep_tampered)
                self.assertEqual(src_tampered, "default")

                # Clearing mirror resets to official default
                res_clear = client.put("/api/voice/hub/mirror", json={"hfEndpoint": None})
                self.assertEqual(res_clear.status_code, 200)
                self.assertIsNone(res_clear.json()["hf_endpoint"])
                self.assertEqual(res_clear.json()["hf_endpoint_source"], "default")

    def test_openani_pack_catalog_lockfile_selection_and_isolated_venv(self):
        item = model_hub.MODEL_HUB_CATALOG.get(model_hub.OPENANI_ITEM_ID)
        self.assertIsNotNone(item)
        assert item is not None
        self.assertEqual(item.tier, "avatar")
        self.assertFalse(item.requires_gpu)
        self.assertEqual(len(item.files), 2)
        for fspec in item.files:
            self.assertTrue(fspec.url.startswith("https://huggingface.co/howdeploy/OpenANI-1/resolve/8e2d10e43d4991cb364c48a1cedb2f8d77518f3b/"))
            self.assertTrue(fspec.rel_dest.endswith(".safetensors"))
            self.assertEqual(len(fspec.sha256 or ""), 64)

        # Dual lockfile selection (cu128 on NVIDIA vs lightweight cpu wheel on E0)
        cu_req = model_hub.select_openani_requirements_path(has_nvidia_gpu=True)
        cpu_req = model_hub.select_openani_requirements_path(has_nvidia_gpu=False)
        self.assertEqual(cu_req.name, "requirements-openani-cu128.txt")
        self.assertEqual(cpu_req.name, "requirements-openani-cpu.txt")
        self.assertTrue(cu_req.is_file())
        self.assertTrue(cpu_req.is_file())

        # Isolated venv decoupled from qwen3
        self.assertNotEqual(model_hub.get_openani_venv_dir(), model_hub.get_qwen_venv_dir())
        self.assertEqual(model_hub.get_openani_venv_dir().name, "openani")

        # Exercise _install_openani_job end-to-end with mocked uv + download_file_atomic
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            weights_dir = Path(tmp) / "weights"
            data_dir.mkdir()
            weights_dir.mkdir()
            job = model_hub.HubJob(job_id="test_openani_job", item_id=model_hub.OPENANI_ITEM_ID)

            def _fake_subproc(cmd, *, env, cancel_event, on_line=None):
                if len(cmd) >= 2 and cmd[1] == "venv":
                    venv_py = model_hub.get_openani_venv_python(Path(cmd[2]))
                    venv_py.parent.mkdir(parents=True, exist_ok=True)
                    venv_py.write_bytes(b"py")
                    return 0, ["Created venv"]
                if len(cmd) >= 2 and cmd[1] == "pip":
                    if on_line:
                        on_line("Installed torch==2.10.0+cu128")
                    return 0, ["Installed"]
                return 0, [json.dumps({"torch_version": "2.10.0+cu128", "cuda_available": True, "cuda_version": "12.8"})]

            def _fake_dl(url, dest, *, cancel_event=None, progress_cb=None, expected_sha256=None, max_bytes=None):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"fake-safetensors")
                if progress_cb:
                    progress_cb(1024, 1024)

            with (
                patch.object(config, "DATA_DIR", data_dir),
                patch.object(config, "get_weights_dir", return_value=weights_dir),
                patch.object(config, "get_weights_search_roots", return_value=[weights_dir]),
                patch.object(model_hub, "find_uv_executable", return_value="uv"),
                patch.object(model_hub, "probe_nvidia_gpu", return_value={"available": True, "name": "RTX 3050", "vram_total_mb": 6144}),
                patch.object(model_hub, "_check_qwen_disk_space", return_value=None),
                patch.object(model_hub, "_run_cancellable_subprocess", side_effect=_fake_subproc),
                patch.object(model_hub, "download_file_atomic", side_effect=_fake_dl),
            ):
                model_hub._install_openani_job(job, item, repair=False)
                self.assertEqual(job.percent, 100)
                self.assertEqual(job.stage, "done")
                self.assertTrue(model_hub.is_openani_installed())
                manifest = model_hub.read_openani_ready_manifest()
                self.assertIsNotNone(manifest)
                assert manifest is not None
                self.assertEqual(manifest["requirements_file"], "requirements-openani-cu128.txt")
                self.assertTrue(manifest["cuda_available"])

    def test_catalog_contextual_ux_tiers_zh_languages_and_bundle(self):
        # 1) All 4 previously missing packs now declare "zh" support
        for iid in (
            model_hub.QWEN_GPU_ITEM_ID,
            model_hub.LIPSYNC_2D_ITEM_ID,
            model_hub.DEPTH_ANYTHING_ITEM_ID,
            model_hub.CALLABLE_LIPSYNC_ITEM_ID,
        ):
            self.assertIn("zh", model_hub.MODEL_HUB_CATALOG[iid].languages, f"{iid} missing zh")

        fake_probe = {
            "recommended_voice_tier": "kokoro_onnx",
            "storage": {"weights_dir": {"free_mb": 50000}},
            "gpu": {"available": True, "name": "RTX 4070", "vram_total_mb": 12288, "vram_free_mb": 11000},
            "uv_available": True,
        }

        with (
            patch.object(model_hub, "get_system_probe", return_value=fake_probe),
            patch.object(model_hub, "is_item_installed", side_effect=lambda iid: iid == "kokoro_onnx"),
            patch.object(model_hub, "inspect_qwen_ready_state", return_value={"installed": False, "needs_repair": False, "drift_reasons": [], "manifest": None}),
            patch.object(model_hub, "inspect_openani_ready_state", return_value={"installed": False, "needs_repair": False, "drift_reasons": [], "manifest": None}),
        ):
            client = TestClient(server_main.app)

            # zh + vrm_3d + auto -> kokoro + whisper_local + duplex_turn_nano + callable_lipsync_tiny + multilingual_e5_small
            res_zh = client.get("/api/voice/hub/catalog?lang=zh&avatar_mode=vrm_3d&tts_route=auto")
            self.assertEqual(res_zh.status_code, 200)
            cat_zh = res_zh.json()
            bundle_zh = cat_zh["recommendation_bundle"]
            self.assertEqual(bundle_zh["lang"], "zh")
            self.assertEqual(bundle_zh["avatar_mode"], "vrm_3d")
            self.assertEqual(bundle_zh["hardware_envelope"], "E2")
            self.assertEqual(
                bundle_zh["item_ids"],
                ["kokoro_onnx", "whisper_local", "duplex_turn_nano", "callable_lipsync_tiny", "multilingual_e5_small"],
            )
            self.assertEqual(bundle_zh["installed_item_ids"], ["kokoro_onnx"])
            self.assertNotIn("kokoro_onnx", bundle_zh["pending_item_ids"])
            self.assertFalse(bundle_zh["all_installed"])

            by_id_zh = {it["id"]: it for it in cat_zh["items"]}
            self.assertEqual(by_id_zh["whisper_local"]["ux_tier"], "essential")
            self.assertEqual(by_id_zh["callable_lipsync_tiny"]["ux_tier"], "essential")
            self.assertEqual(by_id_zh["lipsync_2d"]["ux_tier"], "optional")
            self.assertEqual(by_id_zh["openani_1"]["ux_tier"], "experimental")
            self.assertTrue(by_id_zh["openani_1"]["experimental"])
            self.assertEqual(by_id_zh["qwen3-tts-gpu"]["ux_tier"], "gpu_upgrade")
            self.assertFalse(by_id_zh["kokoro_onnx"]["experimental"])

            # en + 2d + auto -> pocket_tts_en_int8 (mutually exclusive with kokoro_onnx!) + moonshine + duplex + lipsync_2d + e5
            cat_en = client.get("/api/voice/hub/catalog?lang=en&avatar_mode=2d&tts_route=auto").json()
            bundle_en = cat_en["recommendation_bundle"]
            self.assertIn("pocket_tts_en_int8", bundle_en["item_ids"])
            self.assertNotIn("kokoro_onnx", bundle_en["item_ids"])
            self.assertIn("lipsync_2d", bundle_en["item_ids"])
            self.assertNotIn("callable_lipsync_tiny", bundle_en["item_ids"])
            by_id_en = {it["id"]: it for it in cat_en["items"]}
            self.assertEqual(by_id_en["whisper_local"]["ux_tier"], "optional")
            self.assertEqual(by_id_en["lipsync_2d"]["ux_tier"], "essential")
            self.assertEqual(by_id_en["callable_lipsync_tiny"]["ux_tier"], "optional")

            # pt + remote TTS -> 4 packs (no local TTS)
            cat_pt_remote = client.get("/api/voice/hub/catalog?lang=pt&avatar_mode=2.5d&tts_route=remote").json()
            bundle_pt = cat_pt_remote["recommendation_bundle"]
            self.assertEqual(len(bundle_pt["item_ids"]), 4)
            self.assertNotIn("kokoro_onnx", bundle_pt["item_ids"])
            self.assertNotIn("pocket_tts_en_int8", bundle_pt["item_ids"])

    def test_gpu_worker_venv_ref_counting_includes_duplex_turn_small_and_excludes_hs_rerank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            weights_dir = root / "weights"
            unified_venv = data_dir / "venvs" / "gpu_worker"
            unified_venv.mkdir(parents=True, exist_ok=True)
            (unified_venv / "marker").write_text("ok", encoding="utf-8")

            # Install qwen3, duplex_turn_small (GPU), duplex_turn_nano (CPU), and hs_rerank_1 (CPU ONNX)
            (weights_dir / "qwen3").mkdir(parents=True, exist_ok=True)
            (weights_dir / "qwen3" / "model.safetensors").write_bytes(b"q")
            (weights_dir / "duplex_turn_small").mkdir(parents=True, exist_ok=True)
            (weights_dir / "duplex_turn_small" / "duplexturn_small_v21.safetensors").write_bytes(b"s")
            (weights_dir / "face3d_lam").mkdir(parents=True, exist_ok=True)
            (weights_dir / "face3d_lam" / "LAM_audio2exp_streaming.tar").write_bytes(b"f")
            (weights_dir / "duplex_turn").mkdir(parents=True, exist_ok=True)
            (weights_dir / "duplex_turn" / "duplexturn_nano_eou_int8.onnx").write_bytes(b"n")
            (weights_dir / "reranker" / "hs-rerank-1").mkdir(parents=True, exist_ok=True)
            (weights_dir / "reranker" / "hs-rerank-1" / "model.onnx").write_bytes(b"r")
            (weights_dir / "reranker" / "hs-rerank-1" / "tokenizer.json").write_bytes(b"{}")

            with (
                patch.object(config, "DATA_DIR", data_dir),
                patch.object(config, "get_weights_dir", return_value=weights_dir),
                patch.object(config, "get_weights_search_roots", return_value=[weights_dir]),
                patch.object(model_hub, "_unload_item_runtime"),
                patch.object(model_hub, "invalidate_probe_cache"),
            ):
                # 1. Deleting hs_rerank_1 (CPU ONNX) must NEVER touch gpu_worker venv
                model_hub.delete_item_weights(model_hub.HS_RERANK_1_ITEM_ID)
                self.assertTrue(unified_venv.is_dir())
                self.assertFalse((weights_dir / "reranker" / "hs-rerank-1").exists())

                # 2. Deleting qwen3-tts-gpu keeps gpu_worker venv while duplex_turn_small remains
                self.assertTrue(model_hub.has_other_gpu_worker_dependents(model_hub.QWEN_GPU_ITEM_ID))
                model_hub.delete_item_weights(model_hub.QWEN_GPU_ITEM_ID)
                self.assertTrue(unified_venv.is_dir())

                # 3. Deleting duplex_turn_small keeps gpu_worker venv while face3d_lam remains
                self.assertTrue(model_hub.has_other_gpu_worker_dependents(model_hub.DUPLEX_TURN_SMALL_ITEM_ID))
                model_hub.delete_item_weights(model_hub.DUPLEX_TURN_SMALL_ITEM_ID)
                self.assertTrue(unified_venv.is_dir())

                # 4. Deleting face3d_lam (last GPU dependent) removes gpu_worker venv but preserves duplex_turn_nano
                self.assertFalse(model_hub.has_other_gpu_worker_dependents(model_hub.FACE3D_LAM_ITEM_ID))
                model_hub.delete_item_weights(model_hub.FACE3D_LAM_ITEM_ID)
                self.assertFalse(unified_venv.exists())
                self.assertTrue((weights_dir / "duplex_turn" / "duplexturn_nano_eou_int8.onnx").is_file())


if __name__ == "__main__":
    unittest.main()
