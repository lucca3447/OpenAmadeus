"""RAM-only per-session visual perception state: dHash suppression, CLOSED window buffer, and continuity summaries."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import io
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SCREEN_DHASH_THRESHOLD = 6
CAMERA_DHASH_THRESHOLD = 11
CLOSED_WINDOW_TTL_TURNS = 2
MAX_SESSIONS = 64

_DATA_URL_PREFIX_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)

_EXPLICIT_VISUAL_RE = re.compile(
    r"(?:\b(?:olha|olhe|olhar|v[eê]|veja|confere|confira|analisa|analise|l[eê]|leia|revisa|revise|mostra)\b.{0,28}"
    r"\b(?:tela|monitor|c[oó]digo|erro|terminal|bug|janela|site|p[aá]gina|print|post|meme|v[ií]deo|imagem|c[aâ]mera|webcam|aqui|isso)\b"
    r"|\b(?:olha isso|t[aá] me vendo|est[aá] me vendo|consegue me ver|o que (?:est[aá]|t[aá]) na tela)\b"
    r"|\b(?:look at|check|see|read|review|inspect)\b.{0,24}"
    r"\b(?:my screen|the screen|this code|this error|my monitor|this window|this page|camera|me|what i'?m holding)\b"
    r"|画面(?:を)?見|スクリーン(?:を)?見|カメラ(?:を)?見|私を見て|見えてる)",
    re.IGNORECASE,
)

_VISUAL_NOTE_CUE_RE = re.compile(
    r"\b(?:erro|error|exception|traceback|stacktrace|linha|line|c[oó]digo|code|aba|tab|janela|window|tela|screen|"
    r"terminal|build|test|diff|pr|commit|arquivo|file|site|p[aá]gina|page|post|v[ií]deo|video|gr[aá]fico|chart|"
    r"c[aâ]mera|camera|segurando|holding|caneca|mug|cansad[oa]|tired)\b|エラー|画面|コード|ファイル|カメラ",
    re.IGNORECASE,
)


def compute_dhash(image_bytes: bytes) -> Optional[int]:
    """Computes a 64-bit difference hash (9x8 grayscale horizontal gradient) using Pillow + NumPy."""
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.int16)
        bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
        h = 0
        for bit in bits:
            h = (h << 1) | int(bool(bit))
        return h
    except Exception:
        return None


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def decode_image_bytes(img: Any) -> Optional[bytes]:
    raw = getattr(img, "data", None) if not isinstance(img, dict) else (img.get("data") or img.get("url"))
    if not raw or not isinstance(raw, str):
        return None
    compact = _DATA_URL_PREFIX_RE.sub("", raw.strip())
    try:
        return base64.b64decode(compact, validate=False)
    except Exception:
        return None


def detect_explicit_visual_request(text: Optional[str]) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_EXPLICIT_VISUAL_RE.search(clean))


def _sanitize_snippet(text: str, max_len: int = 180) -> str:
    clean = re.sub(r"<!--[\s\S]*?-->", " ", text or "")
    clean = re.sub(r"[\x00-\x1f\x7f\s]+", " ", clean).strip()
    return clean[:max_len]


@dataclass
class _SessionPerception:
    last_dhash: Dict[str, int] = field(default_factory=dict)
    last_visual_summary: Dict[str, str] = field(default_factory=dict)
    unchanged_turns: Dict[str, int] = field(default_factory=dict)
    last_window: str = ""
    closed_windows: List[Dict[str, Any]] = field(default_factory=list)
    topic_cooldowns: Dict[Tuple[str, str], float] = field(default_factory=dict)


class SessionPerceptionStore:
    """Thread-safe RAM-only visual perception cache per session (zero disk/image-blob persistence)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max_sessions = max(4, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _SessionPerception]" = OrderedDict()

    def _get_or_create(self, session_id: str) -> _SessionPerception:
        key = (session_id or "_default").strip() or "_default"
        st = self._sessions.get(key)
        if st is None:
            st = _SessionPerception()
            self._sessions[key] = st
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(key)
        return st

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    def evaluate_turn(
        self,
        session_id: str,
        images: Sequence[Any],
        *,
        active_window: str = "",
        force_refresh: bool = False,
        advance_turn: bool = True,
    ) -> Dict[str, Any]:
        """
        Filters unchanged screen/camera frames via dHash and updates CLOSED window transitions.
        - Screen suppression requires BOTH unchanged active_window AND hamming <= SCREEN_DHASH_THRESHOLD.
        - Camera suppression uses CAMERA_DHASH_THRESHOLD (11 bits) to absorb auto-exposure noise.
        - File/clipboard attachments are never suppressed.
        """
        win = _sanitize_snippet(active_window, 120)
        with self._lock:
            st = self._get_or_create(session_id)

            # 1. Advance CLOSED window TTLs and record any window transition
            if advance_turn:
                next_closed: List[Dict[str, Any]] = []
                for item in st.closed_windows:
                    rem = int(item["ttl"]) - 1
                    if rem > 0:
                        next_closed.append(
                            {"name": item["name"], "ttl": rem, "turns_ago": int(item["turns_ago"]) + 1}
                        )
                st.closed_windows = next_closed

            window_changed = bool(st.last_window and st.last_window != win)
            if window_changed:
                st.closed_windows = [c for c in st.closed_windows if c["name"] != st.last_window]
                st.closed_windows.insert(
                    0,
                    {"name": st.last_window, "ttl": CLOSED_WINDOW_TTL_TURNS, "turns_ago": 1},
                )
                st.closed_windows = st.closed_windows[:4]
                # Window changed: invalidate cached screen summary tied to the old window
                st.last_visual_summary.pop("screen", None)
                st.unchanged_turns["screen"] = 0
            if win:
                st.last_window = win
            elif window_changed:
                st.last_window = ""

            # 2. Evaluate incoming images via dHash
            kept_images: List[Any] = []
            suppressed_count = 0
            screen_status = "window_only" if win else "off"
            camera_status = "off"

            for img in images or []:
                src = (
                    getattr(img, "source", None)
                    or (img.get("source") if isinstance(img, dict) else "file")
                    or "file"
                )
                if src not in ("screen", "camera"):
                    kept_images.append(img)
                    continue

                raw_bytes = decode_image_bytes(img)
                cur_hash = compute_dhash(raw_bytes) if raw_bytes else None
                prev_hash = st.last_dhash.get(src)
                threshold = SCREEN_DHASH_THRESHOLD if src == "screen" else CAMERA_DHASH_THRESHOLD

                can_suppress = (
                    not force_refresh
                    and cur_hash is not None
                    and prev_hash is not None
                    and (src != "screen" or not window_changed)
                    and hamming_distance(prev_hash, cur_hash) <= threshold
                )

                if can_suppress:
                    suppressed_count += 1
                    st.unchanged_turns[src] = int(st.unchanged_turns.get(src, 0)) + 1
                    if src == "screen":
                        screen_status = "static_cached"
                    else:
                        camera_status = "static_cached"
                else:
                    if cur_hash is not None:
                        st.last_dhash[src] = cur_hash
                    st.unchanged_turns[src] = 0
                    kept_images.append(img)
                    if src == "screen":
                        screen_status = "fresh"
                    else:
                        camera_status = "fresh"

            if screen_status == "static_cached" and not st.last_visual_summary.get("screen") and win:
                st.last_visual_summary["screen"] = win

            return {
                "kept_images": kept_images,
                "suppressed_count": suppressed_count,
                "screen_status": screen_status,
                "camera_status": camera_status,
                "screen_summary": st.last_visual_summary.get("screen", "") if screen_status in ("static_cached", "window_only") else "",
                "camera_summary": st.last_visual_summary.get("camera", "") if camera_status == "static_cached" else "",
                "screen_unchanged_turns": int(st.unchanged_turns.get("screen", 0)),
                "camera_unchanged_turns": int(st.unchanged_turns.get("camera", 0)),
                "closed_windows": [
                    {"name": c["name"], "turns_ago": c["turns_ago"]} for c in st.closed_windows
                ],
                "window_changed": window_changed,
            }

    def record_visual_observation(
        self,
        session_id: str,
        *,
        had_fresh_screen: bool,
        had_fresh_camera: bool,
        active_window: str = "",
        assistant_reply: str = "",
        explicit_visual_turn: bool = False,
    ) -> None:
        """
        Updates compact RAM-only last_seen summary after a fresh visual turn.
        Avoids polluting last_seen with generic non-visual chitchat: prefers active_window and
        appends a short reply snippet only when the turn involved actual visual discussion.
        """
        if not (had_fresh_screen or had_fresh_camera):
            return
        win = _sanitize_snippet(active_window, 100)
        reply_clean = _sanitize_snippet(assistant_reply, 120)
        has_visual_note = bool(reply_clean) and (explicit_visual_turn or bool(_VISUAL_NOTE_CUE_RE.search(reply_clean)))

        with self._lock:
            st = self._get_or_create(session_id)
            if had_fresh_screen:
                if win and has_visual_note:
                    st.last_visual_summary["screen"] = f"{win} — {reply_clean}"[:180]
                elif win:
                    st.last_visual_summary["screen"] = win[:180]
                elif has_visual_note:
                    st.last_visual_summary["screen"] = reply_clean[:180]
            if had_fresh_camera and has_visual_note:
                st.last_visual_summary["camera"] = reply_clean[:180]

    # --- Proactive 3-state topic cooldowns (used in Commit 3) ---

    @staticmethod
    def _norm_key(value: str) -> str:
        return re.sub(r"[^a-z0-9_-]+", "_", (value or "").strip().lower()).strip("_")[:64] or "general"

    def is_topic_on_cooldown(self, session_id: str, window_title: str, topic_key: str) -> bool:
        wkey = self._norm_key(window_title or "screen")
        tkey = self._norm_key(topic_key)
        now = time.monotonic()
        with self._lock:
            st = self._get_or_create(session_id)
            # Prune expired entries
            st.topic_cooldowns = {k: exp for k, exp in st.topic_cooldowns.items() if exp > now}
            return st.topic_cooldowns.get((wkey, tkey), 0.0) > now

    def mark_topic_cooldown(
        self,
        session_id: str,
        window_title: str,
        topic_key: str,
        cooldown_sec: float,
    ) -> None:
        wkey = self._norm_key(window_title or "screen")
        tkey = self._norm_key(topic_key)
        with self._lock:
            st = self._get_or_create(session_id)
            st.topic_cooldowns[(wkey, tkey)] = time.monotonic() + max(1.0, float(cooldown_sec))


session_perception_store = SessionPerceptionStore()
