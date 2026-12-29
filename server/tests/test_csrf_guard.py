"""Unit tests for csrf_origin_guard in server/main.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import allowed_origins, csrf_origin_guard


def _make_request(method: str, path: str, headers: dict[str, str]):
    norm = {k.lower(): v for k, v in headers.items()}
    return SimpleNamespace(
        method=method,
        url=SimpleNamespace(path=path),
        headers=norm,
    )


async def _ok_next(_request):
    return JSONResponse(status_code=200, content={"ok": True})


class TestCsrfOriginGuard(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_cross_site_with_whitelisted_origin_is_allowed(self) -> None:
        self.assertIn("http://127.0.0.1:5173", allowed_origins)
        req = _make_request(
            "POST",
            "/api/llm/vram-profile",
            {
                "Origin": "http://127.0.0.1:5173",
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "application/json",
            },
        )
        res = await csrf_origin_guard(req, _ok_next)
        self.assertEqual(res.status_code, 200)

    async def test_cross_site_without_origin_is_blocked(self) -> None:
        req = _make_request(
            "POST",
            "/api/llm/vram-profile",
            {
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "application/json",
            },
        )
        res = await csrf_origin_guard(req, _ok_next)
        self.assertEqual(res.status_code, 403)
        self.assertIn(b"Cross-site mutation blocked", res.body)

    async def test_external_origin_is_blocked_even_with_json(self) -> None:
        req = _make_request(
            "POST",
            "/api/llm/vram-profile",
            {
                "Origin": "https://evil.example",
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "application/json",
            },
        )
        res = await csrf_origin_guard(req, _ok_next)
        self.assertEqual(res.status_code, 403)
        self.assertIn(b"Untrusted Origin blocked", res.body)

    def test_vrm_motion_ws_rejects_non_loopback_and_untrusted_origin(self) -> None:
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect
        from main import app
        from app.core import ws_guard

        client = TestClient(app)

        # Default TestClient host is "testclient" -> rejected by loopback guard (code 1008)
        with self.assertRaises(WebSocketDisconnect) as ctx_non_loopback:
            with client.websocket_connect("/api/avatars/vrm/motion/ws"):
                pass
        self.assertEqual(ctx_non_loopback.exception.code, 1008)

        # Untrusted Origin rejected even on loopback
        with patch.object(ws_guard, "is_loopback_host", return_value=True):
            with self.assertRaises(WebSocketDisconnect) as ctx_origin:
                with client.websocket_connect(
                    "/api/avatars/vrm/motion/ws",
                    headers={"Origin": "https://evil.example"},
                ):
                    pass
            self.assertEqual(ctx_origin.exception.code, 1008)

            # Allowed loopback + whitelisted Origin succeeds and receives status handshake
            with client.websocket_connect(
                "/api/avatars/vrm/motion/ws",
                headers={"Origin": "http://127.0.0.1:5173"},
            ) as ws:
                hello = ws.receive_json()
                self.assertEqual(hello["type"], "status")
                self.assertIn("installed", hello)


if __name__ == "__main__":
    unittest.main()
