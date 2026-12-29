"""Disk-cached vocal micro-fillers strictly keyed by active voice timbre profile."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

from app.core.config import DATA_DIR
from app.services.voice_service import synthesize_speech

logger = logging.getLogger(__name__)

FILLER_CACHE_DIR = DATA_DIR / "filler_cache"
MAX_FILLER_CACHE_ENTRIES = 64

ALLOWED_FILLER_REASONS = frozenset({
    "mcp_tool",
    "document_extract",
    "inspect_visual_high",
})


def is_filler_reason_allowed(reason: Optional[str]) -> bool:
    """Fail-closed allowlist: fillers only play for slow MCP, Kreuzberg or HIGH visual inspection."""
    return str(reason or "").strip().lower() in ALLOWED_FILLER_REASONS

_warm_locks: Dict[Tuple[int, str], asyncio.Lock] = {}

FILLER_PHRASES: Dict[str, List[str]] = {
    "pt": [
        "Deixa eu checar...",
        "Hum, um segundo...",
        "Só um instante...",
    ],
    "en": [
        "Let me check...",
        "Hmm, one second...",
        "Hold on a moment...",
    ],
    "ja": [
        "ちょっと待って...",
        "えっと、確認するね...",
        "少し待ってて...",
    ],
    "zh": [
        "让我查一下...",
        "嗯，稍等一下...",
        "等我一秒...",
    ],
}


def normalize_filler_lang(lang: str) -> str:
    low = (lang or "pt").strip().lower()
    if low.startswith("ja"):
        return "ja"
    if low.startswith("zh"):
        return "zh"
    if low.startswith("en"):
        return "en"
    return "pt"


def build_timbre_key(
    *,
    engine: str,
    qwen_mode: str,
    use_rvc: bool,
    rvc_model: str,
    rvc_pitch: int = 0,
    voice: str,
    lang: str,
    variant: int = 0,
) -> str:
    norm_lang = normalize_filler_lang(lang)
    norm_engine = (engine or "qwen3").strip().lower()
    phrases = FILLER_PHRASES[norm_lang]
    idx = variant % len(phrases)
    payload = "|".join(
        [
            norm_engine,
            (qwen_mode or "remote").strip().lower() if norm_engine == "qwen3" else "",
            "rvc1" if use_rvc else "rvc0",
            (rvc_model or "").strip() if use_rvc else "",
            str(int(rvc_pitch)) if use_rvc else "",
            "" if norm_engine == "qwen3" else (voice or "").strip(),
            norm_lang,
            str(idx),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _artifact_paths(cache_dir: Path, key: str) -> Tuple[Path, Path]:
    return cache_dir / f"{key}.bin", cache_dir / f"{key}.meta.json"


def _get_warm_lock(key: str) -> asyncio.Lock:
    loop_id = id(asyncio.get_running_loop())
    lock_key = (loop_id, key)
    lock = _warm_locks.get(lock_key)
    if lock is None:
        if len(_warm_locks) > 256:
            _warm_locks.clear()
        lock = asyncio.Lock()
        _warm_locks[lock_key] = lock
    return lock


def _evict_old_entries(target_dir: Path, max_entries: int = MAX_FILLER_CACHE_ENTRIES) -> None:
    try:
        bins = sorted(
            target_dir.glob("*.bin"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in bins[max_entries:]:
            stem = stale.stem
            stale.unlink(missing_ok=True)
            (target_dir / f"{stem}.meta.json").unlink(missing_ok=True)
    except OSError:
        pass


def _write_cache_atomic(
    target_dir: Path,
    key: str,
    audio_bytes: bytes,
    meta: Dict[str, Any],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    bin_path, meta_path = _artifact_paths(target_dir, key)
    nonce = uuid.uuid4().hex[:12]
    tmp_bin = target_dir / f"{key}.{nonce}.bin.tmp"
    tmp_meta = target_dir / f"{key}.{nonce}.meta.json.tmp"
    try:
        tmp_bin.write_bytes(audio_bytes)
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        tmp_bin.replace(bin_path)
        tmp_meta.replace(meta_path)
        _evict_old_entries(target_dir)
    finally:
        tmp_bin.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)


def get_cached_filler(
    *,
    engine: str,
    qwen_mode: str,
    use_rvc: bool,
    rvc_model: str,
    rvc_pitch: int = 0,
    voice: str,
    lang: str,
    variant: int = 0,
    cache_dir: Optional[Path] = None,
) -> Optional[Tuple[bytes, Dict[str, Any]]]:
    """Returns (audio_bytes, meta) on cache hit for the exact active voice profile, or None."""
    target_dir = cache_dir if cache_dir is not None else FILLER_CACHE_DIR
    key = build_timbre_key(
        engine=engine,
        qwen_mode=qwen_mode,
        use_rvc=use_rvc,
        rvc_model=rvc_model,
        rvc_pitch=rvc_pitch,
        voice=voice,
        lang=lang,
        variant=variant,
    )
    bin_path, meta_path = _artifact_paths(target_dir, key)
    if not bin_path.exists() or not meta_path.exists():
        return None
    try:
        audio_bytes = bin_path.read_bytes()
        if not audio_bytes:
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return audio_bytes, meta
    except Exception as exc:
        logger.warning("Failed to read filler cache %s: %s", key, exc)
        return None


async def warm_filler_cache(
    *,
    engine: str,
    qwen_mode: str,
    qwen_remote_url: Optional[str],
    use_rvc: bool,
    rvc_model: str,
    rvc_pitch: int,
    rvc_index_rate: float,
    rvc_protect: float,
    voice: str,
    rate: str,
    pitch: str,
    lang: str,
    allow_fallback: bool = False,
    allowed_fallbacks: Optional[List[str]] = None,
    variant: int = 0,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Synthesizes and caches one micro-filler in the exact active timbre without cross-engine leakage."""
    target_dir = cache_dir if cache_dir is not None else FILLER_CACHE_DIR
    norm_lang = normalize_filler_lang(lang)
    phrases = FILLER_PHRASES[norm_lang]
    idx = variant % len(phrases)
    phrase = phrases[idx]

    key = build_timbre_key(
        engine=engine,
        qwen_mode=qwen_mode,
        use_rvc=use_rvc,
        rvc_model=rvc_model,
        rvc_pitch=rvc_pitch,
        voice=voice,
        lang=norm_lang,
        variant=idx,
    )

    async with _get_warm_lock(key):
        existing = await asyncio.to_thread(
            get_cached_filler,
            engine=engine,
            qwen_mode=qwen_mode,
            use_rvc=use_rvc,
            rvc_model=rvc_model,
            rvc_pitch=rvc_pitch,
            voice=voice,
            lang=norm_lang,
            variant=idx,
            cache_dir=target_dir,
        )
        if existing is not None:
            return {"ok": True, "cached": True, "key": key, "text": phrase}

        # Strict: warm ONLY using the requested active engine (default allow_fallback=False)
        tts_meta: Dict[str, Any] = {}
        content_type, stream = await synthesize_speech(
            text=phrase,
            voice=voice,
            rate=rate,
            pitch=pitch,
            use_rvc=use_rvc,
            rvc_model=rvc_model,
            rvc_pitch=rvc_pitch,
            rvc_index_rate=rvc_index_rate,
            rvc_protect=rvc_protect,
            engine=engine,
            qwen_mode=qwen_mode,
            qwen_remote_url=qwen_remote_url,
            emotion=None,
            instruct=None,
            stream=False,
            allow_fallback=allow_fallback,
            allowed_fallbacks=allowed_fallbacks,
            lang=norm_lang,
            metrics_out=tts_meta,
        )
        chunks: List[bytes] = []
        async for chunk in stream:
            if chunk:
                chunks.append(chunk)
        audio_bytes = b"".join(chunks)
        if not audio_bytes:
            raise RuntimeError("Empty audio generated while warming micro-filler cache")

        if tts_meta.get("fallback_used"):
            actual_engine = str(tts_meta.get("engine_used") or engine or "unknown").lower()
            raise RuntimeError(f"Aborted filler cache write after fallback to {actual_engine}")

        meta = {
            "key": key,
            "engine": engine,
            "qwen_mode": qwen_mode,
            "use_rvc": bool(use_rvc),
            "rvc_model": rvc_model if use_rvc else "",
            "rvc_pitch": int(rvc_pitch) if use_rvc else 0,
            "voice": voice,
            "lang": norm_lang,
            "variant": idx,
            "text": phrase,
            "content_type": content_type or "audio/wav",
        }
        await asyncio.to_thread(_write_cache_atomic, target_dir, key, audio_bytes, meta)
        return {"ok": True, "cached": False, "key": key, "text": phrase, "bytes": len(audio_bytes)}
