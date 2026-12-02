"""Disk-cached vocal micro-fillers strictly keyed by active voice timbre profile."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import DATA_DIR
from app.services.voice_service import synthesize_speech

logger = logging.getLogger(__name__)

FILLER_CACHE_DIR = DATA_DIR / "filler_cache"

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
}


def normalize_filler_lang(lang: str) -> str:
    low = (lang or "pt").strip().lower()
    if low.startswith("ja"):
        return "ja"
    if low.startswith("en"):
        return "en"
    return "pt"


def build_timbre_key(
    *,
    engine: str,
    qwen_mode: str,
    use_rvc: bool,
    rvc_model: str,
    voice: str,
    lang: str,
    variant: int = 0,
) -> str:
    norm_lang = normalize_filler_lang(lang)
    phrases = FILLER_PHRASES[norm_lang]
    idx = variant % len(phrases)
    payload = "|".join(
        [
            (engine or "qwen3").strip().lower(),
            (qwen_mode or "remote").strip().lower(),
            "rvc1" if use_rvc else "rvc0",
            (rvc_model or "").strip() if use_rvc else "",
            (voice or "").strip(),
            norm_lang,
            str(idx),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _artifact_paths(cache_dir: Path, key: str) -> Tuple[Path, Path]:
    return cache_dir / f"{key}.bin", cache_dir / f"{key}.meta.json"


def get_cached_filler(
    *,
    engine: str,
    qwen_mode: str,
    use_rvc: bool,
    rvc_model: str,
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

    existing = get_cached_filler(
        engine=engine,
        qwen_mode=qwen_mode,
        use_rvc=use_rvc,
        rvc_model=rvc_model,
        voice=voice,
        lang=norm_lang,
        variant=idx,
        cache_dir=target_dir,
    )
    key = build_timbre_key(
        engine=engine,
        qwen_mode=qwen_mode,
        use_rvc=use_rvc,
        rvc_model=rvc_model,
        voice=voice,
        lang=norm_lang,
        variant=idx,
    )
    if existing is not None:
        return {"ok": True, "cached": True, "key": key, "text": phrase}

    # Strict: warm ONLY using the requested active engine (default allow_fallback=False) so generic voices never poison cache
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

    actual_engine = str(tts_meta.get("engine_used") or engine or "unknown").lower()
    if tts_meta.get("fallback_used") and actual_engine != (engine or "").lower():
        raise RuntimeError(f"Aborted filler cache write after fallback to {actual_engine}")

    target_dir.mkdir(parents=True, exist_ok=True)
    bin_path, meta_path = _artifact_paths(target_dir, key)
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    tmp_meta = meta_path.with_suffix(".meta.json.tmp")
    meta = {
        "key": key,
        "engine": engine,
        "qwen_mode": qwen_mode,
        "use_rvc": bool(use_rvc),
        "rvc_model": rvc_model if use_rvc else "",
        "voice": voice,
        "lang": norm_lang,
        "variant": idx,
        "text": phrase,
        "content_type": content_type or "audio/wav",
    }
    tmp_bin.write_bytes(audio_bytes)
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp_bin.replace(bin_path)
    tmp_meta.replace(meta_path)
    return {"ok": True, "cached": False, "key": key, "text": phrase, "bytes": len(audio_bytes)}
