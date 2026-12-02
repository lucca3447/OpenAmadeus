#!/usr/bin/env python3
"""First-party zero-dependency stdio MCP server for safe Wikipedia, YouTube, Music search, and allowlisted URL open."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote, quote_plus
import urllib.error
import urllib.request
import webbrowser

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.media_policy import detect_media_source, validate_allowed_media_url
from app.core.ssrf import validate_ssrf_url

USER_AGENT = "OpenAmadeus/0.4.0 (local-desktop-companion; https://github.com/openamadeus)"
_ALLOWED_WIKI_LANGS = frozenset({"pt", "en", "ja", "es", "fr", "de"})
_YT_VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")
_COUNTRY_RE = re.compile(r"^[A-Z]{2}$")
_MAX_HTTP_BYTES = 2_000_000
_HTTP_TIMEOUT_SEC = 6.0

TOOLS = [
    {
        "name": "search_wikipedia",
        "description": "Search Wikipedia articles and read concise verified summaries (returns https://<lang>.wikipedia.org/wiki/... URLs; chain with open_media_url if the user asked to open the page).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Topic or article keywords to look up on Wikipedia."},
                "lang": {"type": "string", "minLength": 2, "maxLength": 10, "description": "Two-letter Wikipedia edition (pt, en, ja, es, fr, de).", "default": "pt"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Maximum articles to return (1-5).", "default": 3},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "search_youtube",
        "description": "Search YouTube videos and return verified watch links, titles, channels, and durations (chain with open_media_url whenever the user wants to open or play a video).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Video or music search query."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Maximum results (1-5).", "default": 5},
                "lang": {"type": "string", "minLength": 2, "maxLength": 10, "description": "Preferred UI language code (pt, en, ja).", "default": "pt"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "search_music",
        "description": "Search songs and artists via iTunes catalog metadata and provide YouTube Music, Spotify, and Apple Music URLs (chain with open_media_url if asked to play/open).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Track title, artist, or soundtrack query."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Maximum tracks to return (1-5).", "default": 5},
                "country": {"type": "string", "minLength": 2, "maxLength": 2, "description": "Two-letter ISO store country (e.g. BR, US, JP).", "default": "BR"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "open_media_url",
        "description": "ALWAYS use this when the user asks to open, play, watch, or show a page/video/song in the browser (never just paste the link instead). Opens an allowlisted HTTPS YouTube, YouTube Music, Spotify, Apple Music, or Wikipedia URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "minLength": 1, "maxLength": 2048, "description": "Verified https:// URL belonging to the allowed media/Wikipedia domains."},
                "title": {"type": "string", "maxLength": 200, "description": "Human-readable title of the video, track, or article."},
                "source": {"type": "string", "maxLength": 40, "description": "Optional platform hint (youtube, youtube_music, spotify, wikipedia)."},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
]


def _clamp_limit(raw: Any, default: int = 3, max_val: int = 5) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, min(max_val, val))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks redirects to non-HTTPS, loopback, private, or link-local hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok, reason = validate_ssrf_url(newurl, allow_local_bridge=False)
        if not ok:
            raise urllib.error.URLError(f"Unsafe redirect blocked: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _http_get_text(
    url: str,
    *,
    timeout: float = _HTTP_TIMEOUT_SEC,
    max_bytes: int = _MAX_HTTP_BYTES,
    headers: Optional[Dict[str, str]] = None,
) -> str:
    ok, reason = validate_ssrf_url(url, allow_local_bridge=False)
    if not ok:
        raise ValueError(f"Blocked unsafe URL: {reason}")
    req_headers = {"User-Agent": USER_AGENT, "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with _SAFE_OPENER.open(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        data = data[:max_bytes]
    return data.decode("utf-8", errors="replace")


def search_wikipedia(query: str, lang: str = "pt", limit: int = 3) -> Tuple[str, bool]:
    clean_q = (query or "").strip()
    if not clean_q:
        return "Query cannot be empty.", True
    lc = (lang or "pt").strip().lower()[:2]
    if lc not in _ALLOWED_WIKI_LANGS:
        lc = "pt"
    n = _clamp_limit(limit, default=3, max_val=5)

    search_url = (
        f"https://{lc}.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(clean_q)}&srlimit={n}&format=json&utf8=1"
    )
    try:
        raw_search = _http_get_text(search_url, headers={"Accept": "application/json"})
        data = json.loads(raw_search)
        hits = ((data.get("query") or {}).get("search")) or []
    except Exception as exc:
        return f"Wikipedia search failed ({type(exc).__name__}): {exc}", True

    if not hits:
        return f"No Wikipedia articles found in '{lc}' for '{clean_q}'.", False

    deadline = time.monotonic() + 8.5
    lines: List[str] = [f"Wikipedia ({lc}) results for '{clean_q}':"]
    for idx, item in enumerate(hits[:n], start=1):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        slug = quote(title.replace(" ", "_"), safe="_(),-:")
        article_url = f"https://{lc}.wikipedia.org/wiki/{slug}"
        summary = ""
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0.4:
                raise TimeoutError("Wikipedia summary budget exceeded")
            sum_url = f"https://{lc}.wikipedia.org/api/rest_v1/page/summary/{slug}"
            sum_data = json.loads(
                _http_get_text(sum_url, timeout=min(_HTTP_TIMEOUT_SEC, remaining), headers={"Accept": "application/json"})
            )
            summary = str(sum_data.get("extract") or "").strip()
            canonical = (((sum_data.get("content_urls") or {}).get("desktop") or {}).get("page")) or ""
            if canonical and validate_allowed_media_url(canonical)[0]:
                article_url = canonical
        except Exception:
            snippet_raw = str(item.get("snippet") or "")
            summary = re.sub(r"<[^>]+>", "", snippet_raw).strip()

        if len(summary) > 450:
            summary = summary[:447].rstrip() + "..."
        lines.append(f"{idx}. {title}\n   Summary: {summary or '(no extract)'}\n   URL: {article_url}")

    return "\n".join(lines), False


def _extract_runs_text(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    if isinstance(obj.get("simpleText"), str):
        return obj["simpleText"].strip()
    runs = obj.get("runs")
    if isinstance(runs, list):
        return "".join(str(r.get("text") or "") for r in runs if isinstance(r, dict)).strip()
    return ""


def _iter_video_renderers(node: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(node, dict):
        vr = node.get("videoRenderer")
        if isinstance(vr, dict):
            yield vr
        for val in node.values():
            if isinstance(val, (dict, list)):
                yield from _iter_video_renderers(val)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                yield from _iter_video_renderers(item)


def _extract_yt_initial_data(html: str) -> Optional[Dict[str, Any]]:
    for marker in ("var ytInitialData = ", 'window["ytInitialData"] = '):
        pos = html.find(marker)
        if pos == -1:
            continue
        start = html.find("{", pos + len(marker))
        if start == -1:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(html, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def search_youtube(query: str, limit: int = 5, lang: str = "pt") -> Tuple[str, bool]:
    clean_q = (query or "").strip()
    if not clean_q:
        return "Query cannot be empty.", True
    n = _clamp_limit(limit, default=5, max_val=5)
    lc = (lang or "pt").strip().lower()[:2] or "pt"
    fallback_url = f"https://www.youtube.com/results?search_query={quote_plus(clean_q)}"

    api_key = (os.environ.get("YOUTUBE_API_KEY") or "").strip()
    if api_key:
        try:
            api_url = (
                "https://www.googleapis.com/youtube/v3/search"
                f"?part=snippet&type=video&maxResults={n}&q={quote_plus(clean_q)}&key={quote_plus(api_key)}"
            )
            payload = json.loads(_http_get_text(api_url, headers={"Accept": "application/json"}))
            items = payload.get("items") or []
            results: List[str] = []
            for idx, item in enumerate(items[:n], start=1):
                vid = ((item.get("id") or {}).get("videoId")) or ""
                if not _YT_VIDEO_ID_RE.match(str(vid)):
                    continue
                snip = item.get("snippet") or {}
                title = str(snip.get("title") or "Untitled").strip()
                channel = str(snip.get("channelTitle") or "Unknown").strip()
                results.append(
                    f"{idx}. {title} — {channel}\n   URL: https://www.youtube.com/watch?v={vid}"
                )
            if results:
                return "\n".join([f"YouTube results for '{clean_q}':", *results]), False
        except Exception:
            pass

    try:
        html = _http_get_text(f"{fallback_url}&hl={quote_plus(lc)}")
        yt_data = _extract_yt_initial_data(html)
        seen: set[str] = set()
        results = []
        if yt_data is not None:
            for vr in _iter_video_renderers(yt_data):
                vid = str(vr.get("videoId") or "")
                if not _YT_VIDEO_ID_RE.match(vid) or vid in seen:
                    continue
                seen.add(vid)
                title = _extract_runs_text(vr.get("title")) or f"Video {vid}"
                channel = _extract_runs_text(vr.get("ownerText")) or _extract_runs_text(vr.get("longBylineText")) or "YouTube"
                duration = _extract_runs_text(vr.get("lengthText"))
                dur_part = f" ({duration})" if duration else ""
                results.append(
                    f"{len(results) + 1}. {title}{dur_part} — {channel}\n   URL: https://www.youtube.com/watch?v={vid}"
                )
                if len(results) >= n:
                    break
        if results:
            return "\n".join([f"YouTube results for '{clean_q}':", *results]), False
    except Exception:
        pass

    return (
        f"Direct YouTube search link for '{clean_q}' (live metadata unavailable):\nURL: {fallback_url}",
        False,
    )


def search_music(query: str, limit: int = 5, country: str = "BR") -> Tuple[str, bool]:
    clean_q = (query or "").strip()
    if not clean_q:
        return "Query cannot be empty.", True
    n = _clamp_limit(limit, default=5, max_val=5)
    cc = (country or "BR").strip().upper()
    if not _COUNTRY_RE.match(cc):
        cc = "BR"

    yt_music_search = f"https://music.youtube.com/search?q={quote_plus(clean_q)}"
    spotify_search = f"https://open.spotify.com/search/{quote(clean_q, safe='')}"
    itunes_url = (
        f"https://itunes.apple.com/search?term={quote_plus(clean_q)}"
        f"&media=music&entity=song&limit={n}&country={cc}"
    )

    try:
        data = json.loads(_http_get_text(itunes_url, headers={"Accept": "application/json"}))
        tracks = data.get("results") or []
    except Exception as exc:
        return (
            f"Music catalog lookup unavailable ({type(exc).__name__}). Search links:\n"
            f"- YouTube Music: {yt_music_search}\n"
            f"- Spotify Web: {spotify_search}",
            False,
        )

    if not tracks:
        return (
            f"No tracks found in catalog for '{clean_q}'. Search links:\n"
            f"- YouTube Music: {yt_music_search}\n"
            f"- Spotify Web: {spotify_search}",
            False,
        )

    lines: List[str] = [f"Music catalog results for '{clean_q}':"]
    for idx, tr in enumerate(tracks[:n], start=1):
        track_name = str(tr.get("trackName") or "Unknown track").strip()
        artist = str(tr.get("artistName") or "Unknown artist").strip()
        album = str(tr.get("collectionName") or "").strip()
        year = str(tr.get("releaseDate") or "")[:4]
        ms = tr.get("trackTimeMillis")
        dur_str = ""
        if isinstance(ms, int) and ms > 0:
            secs = ms // 1000
            dur_str = f" ({secs // 60}:{secs % 60:02d})"
        q_pair = f"{artist} {track_name}".strip()
        ym_url = f"https://music.youtube.com/search?q={quote_plus(q_pair)}"
        sp_url = f"https://open.spotify.com/search/{quote(q_pair, safe='')}"
        apple_raw = str(tr.get("trackViewUrl") or "").strip()
        apple_ok, apple_url = validate_allowed_media_url(apple_raw)
        album_meta = f" | {album} ({year})" if album and year else (f" | {album}" if album else "")
        entry = (
            f"{idx}. {track_name} — {artist}{dur_str}{album_meta}\n"
            f"   YouTube Music: {ym_url}\n"
            f"   Spotify: {sp_url}"
        )
        if apple_ok:
            entry += f"\n   Apple Music: {apple_url}"
        lines.append(entry)

    return "\n".join(lines), False


def open_media_url(url: str, title: str = "", source: str = "") -> Tuple[str, bool]:
    ok, result = validate_allowed_media_url(url)
    if not ok:
        return f"Blocked unsafe media URL: {result}", True

    clean_url = result
    clean_title = str(title or "").strip()[:120]
    src = str(source or "").strip() or detect_media_source(clean_url)
    label = f"'{clean_title}' " if clean_title else ""

    if os.environ.get("AMADEUS_MCP_DRY_RUN_OPEN") == "1":
        return f"[DRY_RUN] Opened {label}({src}) at {clean_url}", False

    try:
        opened = webbrowser.open_new_tab(clean_url)
    except Exception as exc:
        return f"Failed to launch browser for {clean_url}: {exc}", True

    if not opened:
        return f"Browser refused to open {clean_url}.", True
    return f"Opened {label}({src}) in browser: {clean_url}", False


def _handle_tool_call(name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
    if name == "search_wikipedia":
        return search_wikipedia(
            query=str(args.get("query") or ""),
            lang=str(args.get("lang") or "pt"),
            limit=args.get("limit", 3),
        )
    if name == "search_youtube":
        return search_youtube(
            query=str(args.get("query") or ""),
            limit=args.get("limit", 5),
            lang=str(args.get("lang") or "pt"),
        )
    if name == "search_music":
        return search_music(
            query=str(args.get("query") or ""),
            limit=args.get("limit", 5),
            country=str(args.get("country") or "BR"),
        )
    if name == "open_media_url":
        return open_media_url(
            url=str(args.get("url") or ""),
            title=str(args.get("title") or ""),
            source=str(args.get("source") or ""),
        )
    return f"Unknown tool '{name}'.", True


def _write_json(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _write_json({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue

        if not isinstance(msg, dict):
            continue
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if req_id is None:
            continue

        if method == "initialize":
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "amadeus-web-media", "version": "0.1.0"},
                },
            })
        elif method == "ping":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tool_name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                text, is_error = _handle_tool_call(tool_name, args)
            except Exception as exc:
                text, is_error = f"Web media tool error ({type(exc).__name__}): {exc}", True
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            })
        else:
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
