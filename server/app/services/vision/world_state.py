"""RAM-only WorldStateBuffer (v0.8.5): revisioned multi-channel perception, AX Diff/dHash gating, CLOSED TTL, and Attention Gate."""

from __future__ import annotations

import base64
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import io
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from PIL import Image

SCREEN_DHASH_THRESHOLD = 6
CAMERA_DHASH_THRESHOLD = 11
CLOSED_WINDOW_TTL_TURNS = 2
CAMERA_SUMMARY_TTL_SEC = 90.0
CAMERA_SUMMARY_MAX_TURNS = 3
MAX_SESSIONS = 64

_DATA_URL_PREFIX_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)

_EXPLICIT_CAMERA_RE = re.compile(
    r"(?:\b(?:olha|olhe|olhar|v[eê]|veja|confere|confira|analisa|analise|mostra)\b.{0,24}"
    r"\b(?:pra mim|para mim|minha cara|meu rosto|c[aâ]mera|webcam|minha m[aã]o|o que (?:eu )?(?:t[oô]|estou) segurando)\b"
    r"|\b(?:t[aá] me vendo|est[aá] me vendo|consegue me ver|t[oô] bonito|estou bonito|como eu t[oô]|o que (?:eu )?(?:t[oô]|estou) segurando)\b"
    r"|\b(?:look at me|can you see me|check the camera|on camera|what am i holding|what i'?m holding|how do i look)\b"
    r"|カメラ(?:を)?見|私を見て|顔を見て|見えてる)",
    re.IGNORECASE,
)

_EXPLICIT_SCREEN_RE = re.compile(
    r"(?:\b(?:olha|olhe|olhar|v[eê]|veja|confere|confira|analisa|analise|l[eê]|leia|revisa|revise)\b.{0,28}"
    r"\b(?:tela|monitor|c[oó]digo|erro|terminal|bug|janela|site|p[aá]gina|print|post|meme|v[ií]deo|imagem)\b"
    r"|\b(?:o que (?:est[aá]|t[aá]) na tela)\b"
    r"|\b(?:look at|check|see|read|review|inspect)\b.{0,24}"
    r"\b(?:my screen|the screen|this code|this error|my monitor|this window|this page)\b"
    r"|画面(?:を)?見|スクリーン(?:を)?見)",
    re.IGNORECASE,
)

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


def compute_ax_hash(text: str) -> str:
    """Stable short hash for causal UIA / OCR diff gating."""
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not normalized:
        return ""
    return hashlib.blake2b(normalized.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()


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


def detect_explicit_camera_request(text: Optional[str]) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_EXPLICIT_CAMERA_RE.search(clean))


def detect_explicit_screen_request(text: Optional[str]) -> bool:
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_EXPLICIT_SCREEN_RE.search(clean))


def _sanitize_snippet(text: str, max_len: int = 180) -> str:
    clean = re.sub(r"<!--[\s\S]*?-->", " ", text or "")
    clean = re.sub(r"[\x00-\x1f\x7f\s]+", " ", clean).strip()
    return clean[:max_len]


@dataclass
class ScreenDigest:
    window_title: str = ""
    ax_hash: str = ""
    ax_summary: str = ""
    ocr_text: str = ""
    vlm_digest: str = ""
    dhash: Optional[int] = None
    source: str = "off"  # "off" | "window_only" | "uia" | "winrt_ocr" | "rapidocr" | "vlm"
    updated_at: float = 0.0
    revision: int = 0


@dataclass
class CameraTelemetry:
    active: bool = False
    presence: bool = False
    gaze_x: float = 0.0  # normalized [-1, 1]
    gaze_y: float = 0.0  # normalized [-1, 1]
    gaze_confidence: float = 0.0
    posture: str = "unknown"  # "upright" | "leaning_close" | "slouched" | "away" | "unknown"
    fatigue_proxy: float = 0.0  # 0..1
    affect_hint: str = "neutral"  # "neutral" | "focused" | "smiling" | "surprised" | "tense" | "tired"
    updated_at: float = 0.0
    revision: int = 0


@dataclass
class AttentionGateState:
    game_mode_active: bool = False
    game_state: str = "normal"
    pomodoro_running: bool = False
    pomodoro_phase: str = "idle"  # "idle" | "focus" | "break"
    sensitive_window: bool = False
    sensitive_rule: Optional[str] = None
    user_paused: bool = False
    updated_at: float = 0.0

    def suppress_reason(self) -> Optional[str]:
        if self.user_paused:
            return "user_paused"
        if self.sensitive_window:
            return f"sensitive_window:{self.sensitive_rule or 'blocked'}"
        if self.game_mode_active:
            return f"game_mode:{self.game_state or 'fullscreen'}"
        if self.pomodoro_running and self.pomodoro_phase == "focus":
            return "pomodoro_focus"
        return None


@dataclass
class _SessionWorldState:
    revision: int = 0
    last_dhash: Dict[str, int] = field(default_factory=dict)
    last_visual_summary: Dict[str, str] = field(default_factory=dict)
    last_camera_summary_at: float = 0.0
    camera_summary_turns: int = 0
    unchanged_turns: Dict[str, int] = field(default_factory=dict)
    last_window: str = ""
    closed_windows: List[Dict[str, Any]] = field(default_factory=list)
    topic_cooldowns: Dict[Tuple[str, str], float] = field(default_factory=dict)
    screen_digest: ScreenDigest = field(default_factory=ScreenDigest)


class WorldStateBuffer:
    """Thread-safe RAM-only visual perception buffer per session (zero disk/image-blob persistence)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self._max_sessions = max(4, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _SessionWorldState]" = OrderedDict()
        # Global hardware/desktop state (shared across active sessions on the same desktop)
        self._camera = CameraTelemetry()
        self._attention = AttentionGateState()
        self._global_revision: int = 0
        # Cooperative voice_busy leases: token -> (reason, expires_at_monotonic)
        self._voice_busy_leases: Dict[str, Tuple[str, float]] = {}

    def _get_or_create(self, session_id: str) -> _SessionWorldState:
        key = (session_id or "_default").strip() or "_default"
        st = self._sessions.get(key)
        if st is None:
            st = _SessionWorldState()
            self._sessions[key] = st
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(key)
        return st

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._camera = CameraTelemetry()
            self._attention = AttentionGateState()
            self._global_revision = 0
            self._voice_busy_leases.clear()

    # --- Cooperative Voice Busy Yield (RAM-only refcounted TTL leases) ---

    def _prune_voice_busy_locked(self, now: Optional[float] = None) -> None:
        if not self._voice_busy_leases:
            return
        ts = time.monotonic() if now is None else now
        expired = [tok for tok, (_reason, exp) in self._voice_busy_leases.items() if exp <= ts]
        for tok in expired:
            self._voice_busy_leases.pop(tok, None)

    def begin_voice_busy(self, reason: str = "voice", ttl_sec: float = 15.0) -> str:
        """Acquires a RAM lease signaling Canal A/B workers to yield CPU during voice bursts."""
        token = uuid.uuid4().hex[:12]
        clean_reason = _sanitize_snippet(reason, 32) or "voice"
        expires_at = time.monotonic() + max(0.5, min(60.0, float(ttl_sec)))
        with self._lock:
            self._prune_voice_busy_locked()
            self._voice_busy_leases[token] = (clean_reason, expires_at)
        return token

    def end_voice_busy(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._lock:
            self._voice_busy_leases.pop(token, None)
            self._prune_voice_busy_locked()

    @contextmanager
    def voice_busy_scope(self, reason: str = "voice", ttl_sec: float = 15.0) -> Iterator[str]:
        token = self.begin_voice_busy(reason=reason, ttl_sec=ttl_sec)
        try:
            yield token
        finally:
            self.end_voice_busy(token)

    def is_voice_busy(self) -> bool:
        with self._lock:
            self._prune_voice_busy_locked()
            return bool(self._voice_busy_leases)

    def get_voice_busy_status(self) -> Dict[str, Any]:
        with self._lock:
            self._prune_voice_busy_locked()
            reasons = sorted({reason for reason, _exp in self._voice_busy_leases.values()})
            return {
                "active": bool(self._voice_busy_leases),
                "count": len(self._voice_busy_leases),
                "reasons": reasons,
            }

    # --- Attention Gate (Zero-Token, reusing v0.6.3 game_sensor + Pomodoro) ---

    def update_attention_gate(
        self,
        *,
        game_mode_active: Optional[bool] = None,
        game_state: Optional[str] = None,
        pomodoro_running: Optional[bool] = None,
        pomodoro_phase: Optional[str] = None,
        sensitive_window: Optional[bool] = None,
        sensitive_rule: Optional[str] = None,
        user_paused: Optional[bool] = None,
    ) -> AttentionGateState:
        with self._lock:
            prev_reason = self._attention.suppress_reason()
            if game_mode_active is not None:
                self._attention.game_mode_active = bool(game_mode_active)
            if game_state is not None:
                self._attention.game_state = _sanitize_snippet(game_state, 40) or "normal"
            if pomodoro_running is not None:
                self._attention.pomodoro_running = bool(pomodoro_running)
            if pomodoro_phase is not None:
                phase = (pomodoro_phase or "idle").strip().lower()
                if phase in ("idle", "focus", "break"):
                    self._attention.pomodoro_phase = phase
            if sensitive_window is not None:
                self._attention.sensitive_window = bool(sensitive_window)
                if not sensitive_window:
                    self._attention.sensitive_rule = None
            if sensitive_rule is not None:
                self._attention.sensitive_rule = _sanitize_snippet(sensitive_rule, 48) or None
            if user_paused is not None:
                self._attention.user_paused = bool(user_paused)
            self._attention.updated_at = time.time()
            if self._attention.suppress_reason() != prev_reason:
                self._global_revision += 1
            return AttentionGateState(**asdict(self._attention))

    def should_suppress_proactive(self) -> Tuple[bool, Optional[str]]:
        with self._lock:
            reason = self._attention.suppress_reason()
            return (reason is not None), reason

    def get_attention_gate(self) -> Dict[str, Any]:
        with self._lock:
            self._prune_voice_busy_locked()
            data = asdict(self._attention)
            data["suppressed"] = self._attention.suppress_reason() is not None
            data["suppressReason"] = self._attention.suppress_reason()
            data["voiceBusy"] = bool(self._voice_busy_leases)
            return data

    # --- Canal A: Asynchronous CPU Screen Digest (UIA / OCR / VLM) ---

    def update_screen_digest(
        self,
        session_id: str,
        *,
        window_title: str = "",
        ax_summary: str = "",
        ax_hash: Optional[str] = None,
        ocr_text: str = "",
        vlm_digest: str = "",
        dhash: Optional[int] = None,
        source: str = "uia",
        force: bool = False,
    ) -> Tuple[bool, int]:
        """
        Admits a background Canal A observation into RAM if causal state changed (window, AX hash, or dHash).
        Returns (changed, current_revision).
        """
        win = _sanitize_snippet(window_title, 120)
        ax_clean = _sanitize_snippet(ax_summary, 320)
        ocr_clean = _sanitize_snippet(ocr_text, 320)
        vlm_clean = _sanitize_snippet(vlm_digest, 240)
        eff_ax_hash = ax_hash if ax_hash is not None else compute_ax_hash(f"{win}|{ax_clean}|{ocr_clean}")

        with self._lock:
            st = self._get_or_create(session_id)
            cur = st.screen_digest

            window_changed = bool(win and st.last_window and st.last_window != win)
            if window_changed:
                st.closed_windows = [c for c in st.closed_windows if c["name"] != st.last_window]
                st.closed_windows.insert(
                    0,
                    {"name": st.last_window, "ttl": CLOSED_WINDOW_TTL_TURNS, "turns_ago": 1},
                )
                st.closed_windows = st.closed_windows[:4]
                st.last_visual_summary.pop("screen", None)
                st.unchanged_turns["screen"] = 0
            if win:
                st.last_window = win

            dhash_changed = (
                dhash is not None
                and (cur.dhash is None or hamming_distance(cur.dhash, dhash) > SCREEN_DHASH_THRESHOLD)
            )
            ax_changed = bool(eff_ax_hash and eff_ax_hash != cur.ax_hash)
            vlm_changed = bool(vlm_clean and vlm_clean != cur.vlm_digest)

            if not (force or window_changed or ax_changed or dhash_changed or vlm_changed):
                return False, st.revision + self._global_revision

            st.revision += 1
            rev = st.revision + self._global_revision
            st.screen_digest = ScreenDigest(
                window_title=win or cur.window_title,
                ax_hash=eff_ax_hash or cur.ax_hash,
                ax_summary=ax_clean if ax_clean else ("" if window_changed else cur.ax_summary),
                ocr_text=ocr_clean if ocr_clean else ("" if window_changed else cur.ocr_text),
                vlm_digest=vlm_clean if vlm_clean else ("" if window_changed else cur.vlm_digest),
                dhash=dhash if dhash is not None else (None if window_changed else cur.dhash),
                source=source or cur.source,
                updated_at=time.time(),
                revision=rev,
            )
            if dhash is not None:
                st.last_dhash["screen"] = dhash
            best_summary = vlm_clean or ax_clean or ocr_clean or win
            if best_summary:
                st.last_visual_summary["screen"] = best_summary[:180]
            return True, rev

    # --- Canal B: Symbolic Local-First Camera Telemetry (Zero Pixels) ---

    def update_camera_telemetry(
        self,
        *,
        active: Optional[bool] = None,
        presence: Optional[bool] = None,
        gaze_x: Optional[float] = None,
        gaze_y: Optional[float] = None,
        gaze_confidence: Optional[float] = None,
        posture: Optional[str] = None,
        fatigue_proxy: Optional[float] = None,
        affect_hint: Optional[str] = None,
    ) -> Tuple[bool, CameraTelemetry]:
        """Updates symbolic Canal B telemetry. Increments revision only on semantic state transitions."""
        with self._lock:
            cam = self._camera
            semantic_changed = False
            if active is not None and bool(active) != cam.active:
                cam.active = bool(active)
                semantic_changed = True
                if not cam.active:
                    cam.presence = False
                    cam.gaze_confidence = 0.0
                    cam.posture = "unknown"
                    cam.fatigue_proxy = 0.0
                    cam.affect_hint = "neutral"
            if presence is not None and bool(presence) != cam.presence:
                cam.presence = bool(presence)
                semantic_changed = True
            if gaze_x is not None:
                cam.gaze_x = max(-1.0, min(1.0, float(gaze_x)))
            if gaze_y is not None:
                cam.gaze_y = max(-1.0, min(1.0, float(gaze_y)))
            if gaze_confidence is not None:
                cam.gaze_confidence = max(0.0, min(1.0, float(gaze_confidence)))
            if posture is not None:
                p_clean = _sanitize_snippet(posture, 24) or "unknown"
                if p_clean != cam.posture:
                    cam.posture = p_clean
                    semantic_changed = True
            if fatigue_proxy is not None:
                f_val = max(0.0, min(1.0, float(fatigue_proxy)))
                if abs(f_val - cam.fatigue_proxy) >= 0.2:
                    semantic_changed = True
                cam.fatigue_proxy = f_val
            if affect_hint is not None:
                a_clean = _sanitize_snippet(affect_hint, 24) or "neutral"
                if a_clean != cam.affect_hint:
                    cam.affect_hint = a_clean
                    semantic_changed = True

            cam.updated_at = time.time()
            if (not cam.active) or (not cam.presence) or cam.posture == "away":
                for st in self._sessions.values():
                    st.last_visual_summary.pop("camera", None)
                    st.last_camera_summary_at = 0.0
                    st.camera_summary_turns = 0
            if semantic_changed:
                self._global_revision += 1
                cam.revision = self._global_revision
            return semantic_changed, CameraTelemetry(**asdict(cam))

    def record_camera_digest(self, session_id: str, digest: str) -> None:
        clean = _sanitize_snippet(digest, 180)
        if not clean:
            return
        with self._lock:
            st = self._get_or_create(session_id)
            st.last_visual_summary["camera"] = clean
            st.last_camera_summary_at = time.time()
            st.camera_summary_turns = 0
            st.revision += 1

    def clear_camera_summary(self, session_id: Optional[str] = None) -> None:
        with self._lock:
            if session_id is not None:
                st = self._sessions.get((session_id or "_default").strip() or "_default")
                if st is not None:
                    st.last_visual_summary.pop("camera", None)
                    st.last_camera_summary_at = 0.0
                    st.camera_summary_turns = 0
                return
            for st in self._sessions.values():
                st.last_visual_summary.pop("camera", None)
                st.last_camera_summary_at = 0.0
                st.camera_summary_turns = 0

    def get_camera_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return asdict(self._camera)

    # --- Turn Evaluation (100% v0.8.1 compatible + enriched with WorldStateBuffer) ---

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
        - Automatically merges any fresh CPU background ScreenDigest / CameraTelemetry in RAM.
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

            effective_win = win or st.screen_digest.window_title
            window_changed = bool(st.last_window and st.last_window != effective_win)
            if window_changed:
                st.closed_windows = [c for c in st.closed_windows if c["name"] != st.last_window]
                st.closed_windows.insert(
                    0,
                    {"name": st.last_window, "ttl": CLOSED_WINDOW_TTL_TURNS, "turns_ago": 1},
                )
                st.closed_windows = st.closed_windows[:4]
                st.last_visual_summary.pop("screen", None)
                st.unchanged_turns["screen"] = 0
                st.revision += 1
            if effective_win:
                st.last_window = effective_win
            elif window_changed:
                st.last_window = ""

            # 2. Evaluate incoming images via dHash
            kept_images: List[Any] = []
            suppressed_count = 0
            has_bg_screen = st.screen_digest.source not in ("off", "") and bool(
                st.screen_digest.ax_summary or st.screen_digest.ocr_text or st.screen_digest.vlm_digest
            )
            screen_status = (
                "cpu_digest"
                if has_bg_screen
                else ("window_only" if effective_win else "off")
            )
            camera_status = "telemetry_local" if self._camera.active else "off"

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
                    st.revision += 1
                    if src == "screen":
                        screen_status = "fresh"
                    else:
                        camera_status = "fresh"

            if screen_status == "static_cached" and not st.last_visual_summary.get("screen") and effective_win:
                st.last_visual_summary["screen"] = effective_win

            screen_summary = ""
            if screen_status in ("static_cached", "window_only", "cpu_digest"):
                screen_summary = (
                    st.screen_digest.vlm_digest
                    or st.screen_digest.ax_summary
                    or st.screen_digest.ocr_text
                    or st.last_visual_summary.get("screen", "")
                )[:240]

            cam_snap = asdict(self._camera) if self._camera.active else None

            # Enforce short TTL / turn cap on cached camera summary
            camera_summary = ""
            if camera_status in ("static_cached", "telemetry_local") and st.last_visual_summary.get("camera"):
                expired_time = (
                    st.last_camera_summary_at > 0.0
                    and (time.time() - st.last_camera_summary_at) > CAMERA_SUMMARY_TTL_SEC
                )
                expired_turns = st.camera_summary_turns >= CAMERA_SUMMARY_MAX_TURNS
                if expired_time or expired_turns:
                    st.last_visual_summary.pop("camera", None)
                    st.last_camera_summary_at = 0.0
                    st.camera_summary_turns = 0
                else:
                    camera_summary = st.last_visual_summary.get("camera", "")
                    if advance_turn:
                        st.camera_summary_turns += 1

            return {
                "revision": st.revision + self._global_revision,
                "kept_images": kept_images,
                "suppressed_count": suppressed_count,
                "screen_status": screen_status,
                "screen_source": st.screen_digest.source if has_bg_screen else "",
                "camera_status": camera_status,
                "screen_summary": screen_summary,
                "camera_summary": camera_summary,
                "camera_telemetry": cam_snap,
                "screen_unchanged_turns": int(st.unchanged_turns.get("screen", 0)),
                "camera_unchanged_turns": int(st.unchanged_turns.get("camera", 0)),
                "closed_windows": [
                    {"name": c["name"], "turns_ago": c["turns_ago"]} for c in st.closed_windows
                ],
                "window_changed": window_changed,
                "active_window": effective_win,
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
                st.last_camera_summary_at = time.time()
                st.camera_summary_turns = 0

    # --- Proactive 3-state topic cooldowns ---

    @staticmethod
    def _norm_key(value: str) -> str:
        return re.sub(r"[^a-z0-9_-]+", "_", (value or "").strip().lower()).strip("_")[:64] or "general"

    def is_topic_on_cooldown(self, session_id: str, window_title: str, topic_key: str) -> bool:
        wkey = self._norm_key(window_title or "screen")
        tkey = self._norm_key(topic_key)
        now = time.monotonic()
        with self._lock:
            st = self._get_or_create(session_id)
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

    # --- Diagnostics Snapshot ---

    def get_snapshot(self, session_id: str = "_default") -> Dict[str, Any]:
        with self._lock:
            self._prune_voice_busy_locked()
            st = self._get_or_create(session_id)
            att = asdict(self._attention)
            att["suppressed"] = self._attention.suppress_reason() is not None
            att["suppressReason"] = self._attention.suppress_reason()
            att["voiceBusy"] = bool(self._voice_busy_leases)
            return {
                "sessionId": session_id or "_default",
                "revision": st.revision + self._global_revision,
                "activeWindow": st.last_window,
                "closedWindows": [
                    {"name": c["name"], "turns_ago": c["turns_ago"]} for c in st.closed_windows
                ],
                "screenDigest": asdict(st.screen_digest),
                "cameraTelemetry": asdict(self._camera),
                "attentionGate": att,
                "voiceBusy": bool(self._voice_busy_leases),
            }


world_state_buffer = WorldStateBuffer()
