import builtins
import io
import sys
import unittest
import zipfile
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
        self.assertEqual(data["documentExtractor"], "kreuzberg")
        self.assertTrue(data["documentExtractorAvailable"])
        self.assertTrue(data["pypdfAvailable"])
        self.assertIn("docx", data["supportedDocumentExtensions"])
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

    @staticmethod
    def _build_minimal_pdf(lines: list[str]) -> bytes:
        """Builds a valid single-page PDF 1.4 with Type1 Helvetica text."""
        content_ops = ["BT", "/F1 12 Tf", "72 720 Td"]
        for idx, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx > 0:
                content_ops.append("0 -18 Td")
            content_ops.append(f"({escaped}) Tj")
        content_ops.append("ET")
        stream_bytes = "\n".join(content_ops).encode("latin-1")

        objs = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n",
        ]
        buf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objs:
            offsets.append(len(buf))
            buf.extend(obj)
        xref_offset = len(buf)
        buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        buf.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("latin-1")
        )
        return bytes(buf)

    @staticmethod
    def _build_minimal_docx_with_omml() -> bytes:
        """Builds a valid .docx containing a paragraph, table, and Office Math (OMML) equation."""
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>"
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/>'
            "</Relationships>"
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            "<w:body>"
            "<w:p><w:r><w:t>Relativity Study Notes</w:t></w:r></w:p>"
            "<w:p><m:oMath>"
            "<m:r><m:t>E</m:t></m:r><m:r><m:t>=</m:t></m:r>"
            "<m:sSup><m:e><m:r><m:t>mc</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>"
            "</m:oMath></w:p>"
            "<w:tbl><w:tr>"
            "<w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>Divergence</w:t></w:r></w:p></w:tc>"
            "</w:tr><w:tr>"
            "<w:tc><w:p><w:r><w:t>SteinsGate</w:t></w:r></w:p></w:tc>"
            "<w:tc><w:p><w:r><w:t>1.048596</w:t></w:r></w:p></w:tc>"
            "</w:tr></w:tbl>"
            "</w:body></w:document>"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("word/document.xml", document_xml)
        return buf.getvalue()

    def test_05_extract_pdf_and_docx_with_kreuzberg(self):
        # Non-PDF header rejected
        res_bad = self.client.post(
            "/api/vision/extract-pdf?filename=fake.pdf",
            content=b"not a pdf",
            headers={"Content-Type": "application/pdf"},
        )
        self.assertEqual(res_bad.status_code, 400)

        # Bad DOCX header rejected
        res_bad_docx = self.client.post(
            "/api/vision/extract-document?filename=fake.docx",
            content=b"not a zip archive",
            headers={"Content-Type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
        )
        self.assertEqual(res_bad_docx.status_code, 400)

        # Real Kreuzberg PDF extraction + secret scrubbing via both endpoints
        pdf_bytes = self._build_minimal_pdf([
            "Paper abstract on Kerr black holes.",
            "TOKEN=gsk_1234567890abcdefghij",
        ])
        for url in ("/api/vision/extract-pdf?filename=paper.pdf", "/api/vision/extract-document?filename=paper.pdf"):
            res_ok = self.client.post(
                url,
                content=pdf_bytes,
                headers={"Content-Type": "application/pdf"},
            )
            self.assertEqual(res_ok.status_code, 200, res_ok.text)
            body = res_ok.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["name"], "paper.pdf")
            self.assertEqual(body["redactedCount"], 1)
            self.assertIn("Kerr black holes", body["text"])
            self.assertNotIn("gsk_1234567890abcdefghij", body["text"])

        # Real Kreuzberg DOCX extraction (paragraph + table + OMML math)
        docx_bytes = self._build_minimal_docx_with_omml()
        res_docx = self.client.post(
            "/api/vision/extract-document?filename=notes.docx",
            content=docx_bytes,
            headers={"Content-Type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
        )
        self.assertEqual(res_docx.status_code, 200, res_docx.text)
        docx_body = res_docx.json()
        self.assertTrue(docx_body["ok"])
        self.assertEqual(docx_body["format"], "docx")
        self.assertIn("Relativity Study Notes", docx_body["text"])
        self.assertIn("1.048596", docx_body["text"])
        self.assertTrue("mc" in docx_body["text"] and "2" in docx_body["text"])

        # Graceful 501 when kreuzberg is absent
        real_import = builtins.__import__

        def _deny_kreuzberg(name, *args, **kwargs):
            if name == "kreuzberg":
                raise ImportError("no kreuzberg")
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules, {"kreuzberg": None}), patch("builtins.__import__", side_effect=_deny_kreuzberg):
            res_missing = self.client.post(
                "/api/vision/extract-document?filename=paper.pdf",
                content=pdf_bytes,
                headers={"Content-Type": "application/pdf"},
            )
        self.assertEqual(res_missing.status_code, 501)


if __name__ == "__main__":
    unittest.main()
