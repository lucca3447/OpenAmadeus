"""Pluggable local CPU Wake Word service backed by sherpa-onnx KeywordSpotter.

Design invariants:
- Strictly CPU-only (`WorkloadClass.WAKE_WORD`, 1 intra-op thread, zero PyTorch, 0 GB VRAM).
- Pure-Python SentencePiece Unigram Viterbi tokenizer over `bpe.vocab` + `tokens.txt` (zero extra pip deps).
- Clean session reload on persona/phrase or SMTC media-playing calibration changes without leaking handles.
- Never acquires `voice_busy` during standby; caller controls WS turn lifecycle upon `WakeDetection`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
import gc
import importlib.util
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.execution_policy import WorkloadClass, resolve_execution_budget
from app.services import model_hub
from app.services.persona_service import load_persona

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_WAKE_PHRASES = ("amadeus", "kurisu")
MAX_WAKE_PHRASES = 10
MAX_WAKE_PHRASE_CHARS = 64

# Normal vs SMTC media-playing anti-false-positive calibration
# Tuned empirically against real Zipformer GigaSpeech INT8 weights (EN + PT-BR, 0 FP on 21 control clips)
NORMAL_KEYWORDS_SCORE = 2.0
NORMAL_KEYWORDS_THRESHOLD = 0.20
NORMAL_COOLDOWN_SEC = 1.5
NORMAL_MIN_RMS = 0.004

MEDIA_KEYWORDS_SCORE = 1.5
MEDIA_KEYWORDS_THRESHOLD = 0.35
MEDIA_COOLDOWN_SEC = 2.5
MEDIA_MIN_RMS = 0.012

# Zipformer emits detections ~200-450ms after speech ends (lookahead + trailing blank),
# so RMS gating must inspect recent peak energy over a rolling window rather than the trailing silence frame.
RMS_WINDOW_SAMPLES = SAMPLE_RATE  # 1.0 s @ 16 kHz
KWS_MAX_ACTIVE_PATHS = 8

# Empirically validated English GigaSpeech BPE phonetic aliases for PT-BR / EN / JA pronunciation of default personas.
_PHONETIC_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "AMADEUS": (
        "amades",
        "amadis",
        "amadias",
        "amadose",
        "amadeos",
        "amado so",
        "am adose",
        "a madis",
    ),
    "KURISU": (
        "carissu",
        "carisu",
        "curisu",
        "carrisou",
        "kuriso",
        "curiso",
        "kudisu",
        "good isol",
        "could he zoo",
    ),
}

_SPECIAL_TOKENS = frozenset({"<blk>", "<sos/eos>", "<unk>", "<s>", "</s>", "<pad>"})
_LATIN_KEEP_RE = re.compile(r"[^A-Z0-9'\s]+")


@dataclass(frozen=True)
class WakeDetection:
    keyword: str
    raw_phrase: str
    backend: str
    media_calibrated: bool
    timestamp: float


@dataclass
class WakeStreamSession:
    phrases: Tuple[str, ...]
    active_phrases: Tuple[str, ...]
    media_calibrated: bool
    generation: int
    stream: Any
    last_triggered_at: float = 0.0
    rms_window: deque[Tuple[int, float]] = field(default_factory=deque)
    rms_window_samples: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def normalize_wake_phrase(phrase: str) -> str:
    """Strips diacritics and normalizes a Latin wake phrase to uppercase GigaSpeech BPE form."""
    raw = (phrase or "").strip()
    if not raw:
        return ""
    decomposed = unicodedata.normalize("NFD", raw)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    upper = stripped.upper()
    cleaned = _LATIN_KEEP_RE.sub(" ", upper)
    return re.sub(r"\s+", " ", cleaned).strip()


def load_bpe_vocab(bpe_vocab_path: Path, tokens_path: Path) -> Tuple[Dict[str, float], frozenset[str]]:
    """Loads SentencePiece Unigram log-probs from `bpe.vocab` intersected with valid `tokens.txt` symbols."""
    valid_tokens: set[str] = set()
    with open(tokens_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                valid_tokens.add(parts[0])

    scores: Dict[str, float] = {}
    with open(bpe_vocab_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\r\n")
            if not stripped or "\t" not in stripped:
                continue
            tok, raw_score = stripped.split("\t", 1)
            if tok in _SPECIAL_TOKENS or tok not in valid_tokens:
                continue
            try:
                scores[tok] = float(raw_score)
            except ValueError:
                continue
    return scores, frozenset(valid_tokens)


def tokenize_phrase_to_bpe(
    phrase: str,
    vocab_scores: Dict[str, float],
    valid_tokens: frozenset[str],
) -> Optional[List[str]]:
    """Encodes a wake phrase into exact GigaSpeech SentencePiece Unigram BPE tokens via Viterbi DP."""
    norm = normalize_wake_phrase(phrase)
    if len(norm) < 2 or not vocab_scores:
        return None
    words = norm.split()
    if not words:
        return None

    encoded_input = "\u2581" + "\u2581".join(words)
    n = len(encoded_input)
    max_len = max((len(tok) for tok in vocab_scores), default=1)
    dp: List[Tuple[float, int, str]] = [(-math.inf, -1, "")] * (n + 1)
    dp[0] = (0.0, 0, "")

    for i in range(n):
        base_score = dp[i][0]
        if base_score == -math.inf:
            continue
        limit = min(max_len, n - i)
        for length in range(1, limit + 1):
            piece = encoded_input[i : i + length]
            piece_score = vocab_scores.get(piece)
            if piece_score is None:
                continue
            cand = base_score + piece_score
            if cand > dp[i + length][0]:
                dp[i + length] = (cand, i, piece)

    if dp[n][0] == -math.inf:
        return None

    out: List[str] = []
    cur = n
    while cur > 0:
        _, prev, piece = dp[cur]
        if piece not in valid_tokens:
            return None
        out.append(piece)
        cur = prev
    out.reverse()
    return out if out else None


def build_keywords_file_content(
    phrases: Sequence[str],
    vocab_scores: Dict[str, float],
    valid_tokens: frozenset[str],
    *,
    boost_score: float = NORMAL_KEYWORDS_SCORE,
    trigger_threshold: float = NORMAL_KEYWORDS_THRESHOLD,
) -> Tuple[str, List[str]]:
    """Builds sherpa-onnx `keywords.txt` content and returns `(content, active_raw_phrases)`."""
    lines: List[str] = []
    active_phrases: List[str] = []
    seen_norm: set[str] = set()
    seen_seq: set[Tuple[str, str]] = set()

    for raw in phrases:
        clean_raw = (raw or "").strip()
        if len(clean_raw) < 2:
            continue
        norm = normalize_wake_phrase(clean_raw)
        if not norm or norm in seen_norm:
            continue
        tokens = tokenize_phrase_to_bpe(clean_raw, vocab_scores, valid_tokens)
        if not tokens:
            logger.debug("[WakeWord] Skipping non-encodable wake phrase for GigaSpeech BPE: %r", clean_raw)
            continue
        seen_norm.add(norm)
        active_phrases.append(clean_raw)
        # Attach explicit per-keyword boost, trigger threshold, and canonical label
        label = norm.replace("@", "").strip()
        candidates = (clean_raw, *_PHONETIC_VARIANTS.get(norm, ()))
        for variant in candidates:
            v_tokens = tokens if variant == clean_raw else tokenize_phrase_to_bpe(variant, vocab_scores, valid_tokens)
            if not v_tokens:
                continue
            seq = " ".join(v_tokens)
            if (seq, label) in seen_seq:
                continue
            seen_seq.add((seq, label))
            lines.append(f"{seq} :{boost_score:.2f} #{trigger_threshold:.2f} @{label}")

    return ("\n".join(lines) + "\n" if lines else ""), active_phrases


def parse_wake_phrases(raw_phrases: Optional[str | Sequence[str]], *, persona_id: Optional[str] = None) -> Tuple[str, ...]:
    """Parses user-configured wake phrases and falls back to active persona name + canonical defaults."""
    items: List[str] = []
    if isinstance(raw_phrases, str):
        for chunk in re.split(r"[,;\n]+", raw_phrases[:512]):
            c = chunk.strip()[:MAX_WAKE_PHRASE_CHARS]
            if len(c) >= 2:
                items.append(c)
    elif raw_phrases:
        for chunk in list(raw_phrases)[: MAX_WAKE_PHRASES * 2]:
            c = str(chunk or "").strip()[:MAX_WAKE_PHRASE_CHARS]
            if len(c) >= 2:
                items.append(c)

    if not items and persona_id:
        try:
            persona = load_persona(persona_id)
            for key in ("codeName", "name"):
                val = str(persona.get(key) or "").strip()
                if len(val) >= 2 and val not in items:
                    items.append(val)
        except Exception:
            pass

    if not items:
        items.extend(DEFAULT_WAKE_PHRASES)

    deduped: List[str] = []
    seen_low: set[str] = set()
    for it in items:
        low = it.lower()
        if low not in seen_low:
            seen_low.add(low)
            deduped.append(it)
            if len(deduped) >= MAX_WAKE_PHRASES:
                break
    return tuple(deduped)


def _pcm16le_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32)
    return arr / 32768.0


def _atomic_write_text(dest_path: Path, text: str) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.stem}_", suffix=".tmp", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class WakeWordBackend(ABC):
    """Pluggable interface for local CPU wake-word engines."""

    backend_name: str = "abstract"

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def create_stream_session(
        self,
        phrases: Sequence[str],
        *,
        persona_id: Optional[str] = None,
        media_playing: bool = False,
    ) -> Optional[WakeStreamSession]:
        raise NotImplementedError

    @abstractmethod
    def feed_pcm16(
        self,
        session: WakeStreamSession,
        pcm16_bytes: bytes,
        *,
        media_playing: bool = False,
    ) -> Optional[WakeDetection]:
        raise NotImplementedError

    @abstractmethod
    def close_stream_session(self, session: Optional[WakeStreamSession]) -> None:
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> bool:
        raise NotImplementedError


class SherpaKeywordSpotterBackend(WakeWordBackend):
    """Local CPU wake word spotting via sherpa-onnx KeywordSpotter (Zipformer 3.3M INT8)."""

    backend_name = "sherpa_kws"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spotter: Any = None
        self._spotter_signature: Optional[Tuple[str, Tuple[str, ...], bool]] = None
        self._generation: int = 0
        self._vocab_cache_dir: Optional[str] = None
        self._vocab_scores: Dict[str, float] = {}
        self._valid_tokens: frozenset[str] = frozenset()
        self._keywords_file_path: Optional[Path] = None

    def is_available(self) -> bool:
        return model_hub.get_kws_en_model_dir() is not None and importlib.util.find_spec("sherpa_onnx") is not None

    def _ensure_vocab_locked(self, model_dir: Path) -> Tuple[Dict[str, float], frozenset[str]]:
        key = str(model_dir.resolve())
        if self._vocab_cache_dir == key and self._vocab_scores:
            return self._vocab_scores, self._valid_tokens
        scores, valid = load_bpe_vocab(model_dir / "bpe.vocab", model_dir / "tokens.txt")
        self._vocab_cache_dir = key
        self._vocab_scores = scores
        self._valid_tokens = valid
        return scores, valid

    def _ensure_spotter_locked(
        self,
        phrases: Tuple[str, ...],
        *,
        media_playing: bool,
    ) -> Tuple[Any, Tuple[str, ...], int]:
        model_dir = model_hub.get_kws_en_model_dir()
        if model_dir is None:
            return None, (), self._generation

        scores, valid_tokens = self._ensure_vocab_locked(model_dir)
        boost = MEDIA_KEYWORDS_SCORE if media_playing else NORMAL_KEYWORDS_SCORE
        threshold = MEDIA_KEYWORDS_THRESHOLD if media_playing else NORMAL_KEYWORDS_THRESHOLD
        kw_content, active_phrases = build_keywords_file_content(
            phrases,
            scores,
            valid_tokens,
            boost_score=boost,
            trigger_threshold=threshold,
        )
        if not kw_content or not active_phrases:
            return None, (), self._generation

        sig = (str(model_dir.resolve()), tuple(active_phrases), bool(media_playing))
        if self._spotter is not None and self._spotter_signature == sig:
            return self._spotter, tuple(active_phrases), self._generation

        # Clean reload: release previous spotter before instantiating the new keyword graph
        self._spotter = None
        self._spotter_signature = None

        import sherpa_onnx  # type: ignore[import-not-found]

        budget = resolve_execution_budget(WorkloadClass.WAKE_WORD)
        kw_path = model_dir / ".active_keywords.txt"
        _atomic_write_text(kw_path, kw_content)
        self._keywords_file_path = kw_path

        logger.info(
            "[WakeWord] Loading sherpa-onnx KeywordSpotter (threads=%d, media_calibrated=%s, phrases=%d)",
            budget.intra_op_threads,
            media_playing,
            len(active_phrases),
        )
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            keywords_file=str(kw_path),
            num_threads=int(budget.intra_op_threads),
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            max_active_paths=KWS_MAX_ACTIVE_PATHS,
            keywords_score=boost,
            keywords_threshold=threshold,
            num_trailing_blanks=1,
            provider="cpu",
        )
        self._spotter_signature = sig
        self._generation += 1
        return self._spotter, tuple(active_phrases), self._generation

    def create_stream_session(
        self,
        phrases: Sequence[str],
        *,
        persona_id: Optional[str] = None,
        media_playing: bool = False,
    ) -> Optional[WakeStreamSession]:
        parsed = parse_wake_phrases(phrases, persona_id=persona_id)
        if not self.is_available():
            return None
        with self._lock:
            spotter, active_phrases, generation = self._ensure_spotter_locked(
                parsed,
                media_playing=bool(media_playing),
            )
            if spotter is None or not active_phrases:
                return None
            stream = spotter.create_stream()
            return WakeStreamSession(
                phrases=parsed,
                active_phrases=active_phrases,
                media_calibrated=bool(media_playing),
                generation=generation,
                stream=stream,
            )

    def feed_pcm16(
        self,
        session: WakeStreamSession,
        pcm16_bytes: bytes,
        *,
        media_playing: bool = False,
    ) -> Optional[WakeDetection]:
        if not pcm16_bytes:
            return None
        samples = _pcm16le_bytes_to_float32(pcm16_bytes)
        if samples.size == 0:
            return None

        rms = float(np.sqrt(np.mean(samples * samples)))
        min_rms = MEDIA_MIN_RMS if media_playing else NORMAL_MIN_RMS
        cooldown_sec = MEDIA_COOLDOWN_SEC if media_playing else NORMAL_COOLDOWN_SEC

        with session.lock:
            with self._lock:
                # Re-sync stream cleanly if media_playing calibration flipped or spotter reloaded
                if (
                    self._spotter is None
                    or session.generation != self._generation
                    or session.media_calibrated != bool(media_playing)
                    or session.stream is None
                ):
                    spotter, active_phrases, generation = self._ensure_spotter_locked(
                        session.phrases,
                        media_playing=bool(media_playing),
                    )
                    if spotter is None or not active_phrases:
                        session.stream = None
                        return None
                    session.stream = spotter.create_stream()
                    session.active_phrases = active_phrases
                    session.media_calibrated = bool(media_playing)
                    session.generation = generation
                    session.rms_window.clear()
                    session.rms_window_samples = 0

                spotter = self._spotter
                stream = session.stream

            session.rms_window.append((int(samples.size), rms))
            session.rms_window_samples += int(samples.size)
            while (
                len(session.rms_window) > 1
                and (session.rms_window_samples - session.rms_window[0][0]) >= RMS_WINDOW_SAMPLES
            ):
                dropped_n, _ = session.rms_window.popleft()
                session.rms_window_samples -= dropped_n

            stream.accept_waveform(SAMPLE_RATE, samples)
            detected_label = ""
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
                res = (spotter.get_result(stream) or "").strip()
                if res:
                    detected_label = res
                    spotter.reset_stream(stream)
                    break

            if not detected_label:
                return None

            recent_peak_rms = max((r for _, r in session.rms_window), default=rms)
            session.rms_window.clear()
            session.rms_window_samples = 0

            now = time.monotonic()
            # Reject quiet speaker bleed under SMTC media playback or rapid re-triggers
            if recent_peak_rms < min_rms:
                logger.debug(
                    "[WakeWord] Suppressed low-RMS candidate %r (peak_rms=%.4f < %.4f, media=%s)",
                    detected_label,
                    recent_peak_rms,
                    min_rms,
                    media_playing,
                )
                return None
            if (now - session.last_triggered_at) < cooldown_sec:
                logger.debug(
                    "[WakeWord] Suppressed cooldown candidate %r (dt=%.2fs < %.2fs)",
                    detected_label,
                    now - session.last_triggered_at,
                    cooldown_sec,
                )
                return None

            session.last_triggered_at = now
            raw_match = detected_label.lower()
            norm_det = normalize_wake_phrase(detected_label)
            for candidate in session.active_phrases:
                if normalize_wake_phrase(candidate) == norm_det:
                    raw_match = candidate
                    break

            return WakeDetection(
                keyword=detected_label,
                raw_phrase=raw_match,
                backend=self.backend_name,
                media_calibrated=bool(media_playing),
                timestamp=time.time(),
            )

    def close_stream_session(self, session: Optional[WakeStreamSession]) -> None:
        if session is None:
            return
        with session.lock:
            session.stream = None

    def unload(self) -> bool:
        """Releases in-memory KeywordSpotter handles so Windows allows repair/deletion of weight files."""
        with self._lock:
            was_loaded = self._spotter is not None
            self._spotter = None
            self._spotter_signature = None
            self._vocab_cache_dir = None
            self._vocab_scores = {}
            self._valid_tokens = frozenset()
            self._generation += 1
            kw_path = self._keywords_file_path
            self._keywords_file_path = None
        if kw_path is not None:
            try:
                kw_path.unlink(missing_ok=True)
            except OSError:
                pass
        if was_loaded:
            gc.collect()
        return was_loaded


class WakeWordService:
    """Facade wrapping the active pluggable WakeWordBackend."""

    def __init__(self, backend: Optional[WakeWordBackend] = None) -> None:
        self._backend: WakeWordBackend = backend or SherpaKeywordSpotterBackend()

    @property
    def backend(self) -> WakeWordBackend:
        return self._backend

    def set_backend(self, backend: WakeWordBackend) -> None:
        self._backend.unload()
        self._backend = backend

    def is_available(self) -> bool:
        return self._backend.is_available()

    def get_status(self) -> Dict[str, Any]:
        avail = self.is_available()
        return {
            "available": avail,
            "backend": self._backend.backend_name if avail else "fallback_text",
        }

    def create_stream_session(
        self,
        phrases: Optional[str | Sequence[str]],
        *,
        persona_id: Optional[str] = None,
        media_playing: bool = False,
    ) -> Optional[WakeStreamSession]:
        parsed = parse_wake_phrases(phrases, persona_id=persona_id)
        return self._backend.create_stream_session(
            parsed,
            persona_id=persona_id,
            media_playing=media_playing,
        )

    def feed_pcm16(
        self,
        session: WakeStreamSession,
        pcm16_bytes: bytes,
        *,
        media_playing: bool = False,
    ) -> Optional[WakeDetection]:
        return self._backend.feed_pcm16(session, pcm16_bytes, media_playing=media_playing)

    def close_stream_session(self, session: Optional[WakeStreamSession]) -> None:
        self._backend.close_stream_session(session)

    def unload(self) -> bool:
        return self._backend.unload()


wake_word_service = WakeWordService()
