import builtins
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.endpoints import vision as vision_ep

_vision_app = FastAPI()
_vision_app.include_router(vision_ep.router, prefix="/api")

REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_vision_http(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return REAL_ASYNC_CLIENT(*args, **kwargs)

    return patch.object(vision_ep.httpx, "AsyncClient", factory)


class TestVisionEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(_vision_app)

    def test_01_vision_status(self):
        res = self.client.get("/api/vision/status")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["limits"]["maxImages"], 4)
        self.assertIn("cloudVisionProviders", data)

    def test_02_local_models_discovery_fallback_and_ssrf(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/v1/models"):
                return httpx.Response(404)
            if request.url.path.endswith("/api/tags"):
                return httpx.Response(
                    200,
                    json={"models": [{"name": "llama3:8b"}, {"name": "qwen2.5vl:7b"}]},
                )
            return httpx.Response(404)

        with _mock_vision_http(handler):
            res = self.client.post(
                "/api/vision/local/models",
                json={"baseUrl": "http://127.0.0.1:11434/v1"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["models"][0]["id"], "qwen2.5vl:7b")
        self.assertTrue(data["models"][0]["visionLikely"])

        res_bad = self.client.post(
            "/api/vision/local/models",
            json={"baseUrl": "http://169.254.169.254/latest"},
        )
        self.assertEqual(res_bad.status_code, 200)
        self.assertFalse(res_bad.json()["ok"])

    def test_03_local_vision_test_probe(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}}]},
            )

        with _mock_vision_http(handler):
            res = self.client.post(
                "/api/vision/local/test",
                json={"baseUrl": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b"},
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["reply"], "OK")

    def test_04_active_window_masks_sensitive_title(self):
        with patch.object(vision_ep, "is_window_sensor_supported", return_value=True), patch.object(
            vision_ep, "get_active_window_title", return_value="Bitwarden - Personal Vault"
        ):
            res = self.client.get("/api/vision/active-window")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["isSensitive"])
        self.assertIsNone(data["title"])

        with patch.object(vision_ep, "is_window_sensor_supported", return_value=True), patch.object(
            vision_ep, "get_active_window_title", return_value="VS Code - App.tsx"
        ):
            res_ok = self.client.get("/api/vision/active-window")
        self.assertFalse(res_ok.json()["isSensitive"])
        self.assertEqual(res_ok.json()["title"], "VS Code - App.tsx")

    def test_05_extract_pdf_validation_and_mocked_pypdf(self):
        # Non-PDF header rejected
        res_bad = self.client.post(
            "/api/vision/extract-pdf?filename=fake.pdf",
            content=b"not a pdf",
            headers={"Content-Type": "application/pdf"},
        )
        self.assertEqual(res_bad.status_code, 400)

        # Mocked pypdf extraction + secret scrubbing
        class _FakePage:
            def __init__(self, text):
                self._t = text

            def extract_text(self):
                return self._t

        class _FakeReader:
            def __init__(self, _stream):
                self.pages = [_FakePage("Paper abstract.\nTOKEN=gsk_1234567890abcdefghij")]

        fake_mod = types.SimpleNamespace(PdfReader=_FakeReader)
        with patch.dict(sys.modules, {"pypdf": fake_mod}):
            res_ok = self.client.post(
                "/api/vision/extract-pdf?filename=paper.pdf",
                content=b"%PDF-1.4\n%%EOF",
                headers={"Content-Type": "application/pdf"},
            )
        self.assertEqual(res_ok.status_code, 200)
        body = res_ok.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["name"], "paper.pdf")
        self.assertEqual(body["redactedCount"], 1)
        self.assertIn("Paper abstract.", body["text"])
        self.assertNotIn("gsk_1234567890abcdefghij", body["text"])

        # Graceful 501 when pypdf is absent
        real_import = builtins.__import__

        def _deny_pypdf(name, *args, **kwargs):
            if name == "pypdf":
                raise ImportError("no pypdf")
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules, {"pypdf": None}), patch("builtins.__import__", side_effect=_deny_pypdf):
            res_missing = self.client.post(
                "/api/vision/extract-pdf?filename=paper.pdf",
                content=b"%PDF-1.4\n%%EOF",
                headers={"Content-Type": "application/pdf"},
            )
        self.assertEqual(res_missing.status_code, 501)


if __name__ == "__main__":
    unittest.main()
