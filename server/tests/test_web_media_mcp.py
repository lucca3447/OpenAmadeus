"""Offline unit and stdio integration tests for safe first-party web_media MCP."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.media_policy import detect_media_source, validate_allowed_media_url
from app.services.mcp.mcp_client import MCPRegistry
from scripts import mcp_web_media_server


class TestMediaPolicy(unittest.TestCase):
    def test_allows_only_expected_https_media_and_wikipedia_hosts(self) -> None:
        valid_urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://music.youtube.com/search?q=Hacking+to+the+Gate",
            "https://open.spotify.com/search/Steins%20Gate",
            "https://music.apple.com/br/album/hacking-to-the-gate/12345",
            "https://pt.wikipedia.org/wiki/M%C3%A9trica_de_Kerr",
            "https://ja.wikipedia.org/wiki/%E7%89%A7%E7%80%AC%E7%B4%85%E8%8E%89%E6%A0%96",
        ]
        for url in valid_urls:
            ok, normalized = validate_allowed_media_url(url)
            self.assertTrue(ok, f"Expected valid URL {url}, got {normalized}")

        self.assertEqual(detect_media_source("https://www.youtube.com/watch?v=abc"), "youtube")
        self.assertEqual(detect_media_source("https://music.youtube.com/search?q=x"), "youtube_music")
        self.assertEqual(detect_media_source("https://open.spotify.com/track/1"), "spotify")
        self.assertEqual(detect_media_source("https://pt.wikipedia.org/wiki/Kerr"), "wikipedia")

    def test_blocks_unsafe_schemes_credentials_ips_and_lookalike_hosts(self) -> None:
        unsafe_urls = [
            "",
            "http://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "file:///C:/Windows/System32/calc.exe",
            "javascript:alert(1)",
            "https://user:pass@www.youtube.com/watch?v=abc",
            "https://youtube.com.evil.com/watch?v=abc",
            "https://evil-wikipedia.org/wiki/Test",
            "https://localhost:8000/test",
            "https://127.0.0.1/watch",
            "https://www.youtube.com:8443/watch?v=abc",
            "https://www.youtube.com/watch?v=abc\ncurl evil",
        ]
        for url in unsafe_urls:
            ok, _ = validate_allowed_media_url(url)
            self.assertFalse(ok, f"Expected blocked URL: {url!r}")


class TestWebMediaServerTools(unittest.IsolatedAsyncioTestCase):
    def test_search_wikipedia_mocked(self) -> None:
        def fake_get(url: str, **_kwargs) -> str:
            if "w/api.php" in url:
                return json.dumps({
                    "query": {"search": [{"title": "Métrica de Kerr", "snippet": "Solução exata"}]}
                })
            return json.dumps({
                "extract": "Na relatividade geral, a métrica de Kerr descreve o espaço-tempo ao redor de um buraco negro em rotação.",
                "content_urls": {"desktop": {"page": "https://pt.wikipedia.org/wiki/M%C3%A9trica_de_Kerr"}},
            })

        with patch.object(mcp_web_media_server, "_http_get_text", side_effect=fake_get):
            out, is_err = mcp_web_media_server.search_wikipedia("metrica de kerr", lang="pt", limit=2)
        self.assertFalse(is_err)
        self.assertIn("Métrica de Kerr", out)
        self.assertIn("https://pt.wikipedia.org/wiki/M%C3%A9trica_de_Kerr", out)

    def test_search_youtube_parses_yt_initial_data_and_falls_back(self) -> None:
        fake_yt = {
            "contents": {
                "twoColumnSearchResultsRenderer": {
                    "primaryContents": {
                        "sectionListRenderer": {
                            "contents": [
                                {
                                    "itemSectionRenderer": {
                                        "contents": [
                                            {
                                                "videoRenderer": {
                                                    "videoId": "dd7BILZcYAY",
                                                    "title": {"runs": [{"text": "Hacking to the Gate"}]},
                                                    "ownerText": {"runs": [{"text": "Kanako Ito"}]},
                                                    "lengthText": {"simpleText": "4:16"},
                                                }
                                            }
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        }
        fake_html = f"<html><script>var ytInitialData = {json.dumps(fake_yt)};</script></html>"
        with patch.object(mcp_web_media_server, "_http_get_text", return_value=fake_html), patch.dict(
            os.environ, {"YOUTUBE_API_KEY": ""}, clear=False
        ):
            out, is_err = mcp_web_media_server.search_youtube("Hacking to the Gate", limit=3)
        self.assertFalse(is_err)
        self.assertIn("Hacking to the Gate (4:16)", out)
        self.assertIn("https://www.youtube.com/watch?v=dd7BILZcYAY", out)

        with patch.object(mcp_web_media_server, "_http_get_text", side_effect=RuntimeError("network down")), patch.dict(
            os.environ, {"YOUTUBE_API_KEY": ""}, clear=False
        ):
            fb_out, fb_err = mcp_web_media_server.search_youtube("Steins Gate", limit=3)
        self.assertFalse(fb_err)
        self.assertIn("https://www.youtube.com/results?search_query=Steins+Gate", fb_out)

    def test_search_music_itunes_and_open_media_dry_run(self) -> None:
        itunes_payload = json.dumps({
            "results": [
                {
                    "trackName": "Hacking to the Gate",
                    "artistName": "Kanako Ito",
                    "collectionName": "Steins;Gate Vocal Best",
                    "releaseDate": "2011-04-27T07:00:00Z",
                    "trackTimeMillis": 256000,
                    "trackViewUrl": "https://music.apple.com/br/album/hacking/123",
                }
            ]
        })
        with patch.object(mcp_web_media_server, "_http_get_text", return_value=itunes_payload):
            out, is_err = mcp_web_media_server.search_music("Hacking to the Gate", limit=3)
        self.assertFalse(is_err)
        self.assertIn("Kanako Ito", out)
        self.assertIn("https://music.youtube.com/search?q=", out)
        self.assertIn("https://open.spotify.com/search/", out)
        self.assertIn("https://music.apple.com/br/album/hacking/123", out)

        with patch.dict(os.environ, {"AMADEUS_MCP_DRY_RUN_OPEN": "1"}, clear=False):
            ok_out, ok_err = mcp_web_media_server.open_media_url(
                "https://www.youtube.com/watch?v=dd7BILZcYAY",
                title="Hacking to the Gate",
            )
            bad_out, bad_err = mcp_web_media_server.open_media_url("http://evil.example/payload")
        self.assertFalse(ok_err)
        self.assertIn("[DRY_RUN]", ok_out)
        self.assertTrue(bad_err)
        self.assertIn("Blocked unsafe media URL", bad_out)

    async def test_stdio_registry_policy_classifies_read_only_and_mutating(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "mcp_servers.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "servers": {
                            "web_media": {
                                "transport": "stdio",
                                "command": "python",
                                "args": ["scripts/mcp_web_media_server.py"],
                                "enabled": True,
                                "read_only_tools": ["search_wikipedia", "search_youtube", "search_music"],
                                "blocked_tools": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            reg = MCPRegistry()
            with patch.dict(os.environ, {"AMADEUS_MCP_DRY_RUN_OPEN": "1"}, clear=False):
                await reg.startup(config_path=cfg_path)
                try:
                    tools = {t.full_name: t for t in reg.list_tools()}
                    self.assertEqual(tools["web_media__search_wikipedia"].risk_level, "read_only")
                    self.assertEqual(tools["web_media__search_youtube"].risk_level, "read_only")
                    self.assertEqual(tools["web_media__search_music"].risk_level, "read_only")
                    self.assertEqual(tools["web_media__open_media_url"].risk_level, "mutating")

                    res_open = await reg.call_tool(
                        "web_media__open_media_url",
                        {"url": "https://open.spotify.com/search/Steins%20Gate", "title": "Steins;Gate"},
                    )
                    self.assertTrue(res_open["ok"])
                    self.assertIn("[DRY_RUN]", res_open["output"])
                finally:
                    await reg.shutdown()


if __name__ == "__main__":
    unittest.main()
