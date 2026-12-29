import asyncio
import io
import math
import os
import re
import time
import wave
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, Tuple, Union, Optional, List
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

# Optional Edge-TTS for 100% Free Neural Speech
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False

from app.services.rvc.rvc_manager import RVCManager
from app.services.qwen_tts.qwen_manager import QwenTTSManager
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.pocket_tts.pocket_manager import PocketTTSManager, is_custom_ref_voice
from app.services.llm.sentence_stream import strip_italic_stage_directions
from app.services.metrics import metrics_registry


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _rate_to_kokoro_speed(rate_str: Optional[str], default: float = 1.05) -> float:
    """Safely converts an Edge-style signed rate string (e.g. '+4%', '-5%') to a bounded Kokoro speed [0.95, 1.12]."""
    if not isinstance(rate_str, str) or not rate_str.strip():
        return default
    m = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*", rate_str)
    if not m:
        return default
    try:
        pct = float(m.group(1))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(pct):
        return default
    speed = 1.0 + (pct / 100.0)
    return round(max(0.95, min(1.12, speed)), 3)


def _estimate_audio_duration_s(content_type: str, total_bytes: int, first_chunk: bytes = b"") -> Optional[float]:
    if total_bytes <= 0:
        return None
    if "L16" in content_type:
        return total_bytes / 48000.0  # 24kHz * 16-bit mono
    if "wav" in content_type:
        try:
            with wave.open(io.BytesIO(first_chunk), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                if sr > 0 and ch > 0 and sw > 0:
                    data_bytes = max(0, total_bytes - 44)
                    return data_bytes / float(sr * ch * sw)
        except Exception:
            pass
        return max(0, total_bytes - 44) / 48000.0
    return None


def _instrument_tts_stream(
    gen: AsyncGenerator[bytes, None],
    content_type: str,
    t0: float,
    meta: Dict[str, Any],
) -> AsyncGenerator[bytes, None]:
    async def _wrapped() -> AsyncGenerator[bytes, None]:
        ttfb_ms: Optional[float] = None
        total_bytes = 0
        first_chunk = b""
        aborted = False
        status = "ok"
        try:
            async for chunk in gen:
                if not chunk:
                    continue
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    first_chunk = chunk[:512]
                total_bytes += len(chunk)
                yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            aborted = True
            raise
        except Exception:
            status = "error"
            raise
        finally:
            total_ms = (time.perf_counter() - t0) * 1000.0
            dur_s = _estimate_audio_duration_s(content_type, total_bytes, first_chunk)
            speed_x = (dur_s / (total_ms / 1000.0)) if (dur_s and total_ms > 0) else None
            metrics_registry.record_tts({
                **meta,
                "status": status,
                "ttfb_ms": ttfb_ms if ttfb_ms is not None else meta.get("handshake_ms"),
                "total_ms": total_ms,
                "bytes_sent": total_bytes,
                "audio_duration_s": dur_s,
                "realtime_speed_x": speed_x,
                "aborted": aborted,
            })

    return _wrapped()


def check_edge_tts_available() -> bool:
    global EDGE_TTS_AVAILABLE
    if not EDGE_TTS_AVAILABLE:
        try:
            import edge_tts
            EDGE_TTS_AVAILABLE = True
        except ImportError:
            EDGE_TTS_AVAILABLE = False
    return EDGE_TTS_AVAILABLE


class EmptySpeakableTextError(ValueError):
    """Raised when non-empty input yields no speakable alphanumeric/CJK content after sanitization."""


_DENSE_CODE_SYNTAX_RE = re.compile(
    r"://|[\\/]\S+[\\/]|[{};]|=>|::|&&|\|\||</|/>|==|!=|<=|>=|[$@\\]"
)


def has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in (text or ""))


def normalize_inline_code_for_speech(inner: str) -> str:
    """Keeps short, readable inline code spans while skipping long or symbol-dense snippets."""
    trimmed = (inner or "").strip()
    if not trimmed or len(trimmed) > 48 or _DENSE_CODE_SYNTAX_RE.search(trimmed):
        return ""
    non_space = re.sub(r"\s+", "", trimmed)
    if not non_space:
        return ""
    speakable = sum(1 for ch in non_space if ch.isalnum())
    if speakable == 0 or (len(non_space) - speakable) / len(non_space) > 0.30:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[_()\[\]:,/\-.]+", " ", trimmed)).strip()


def clean_speech_text(text: str) -> str:
    clean_text = re.sub(r"<!--[\s\S]*?(?:-->|-+>|>+|$)", "", text, flags=re.IGNORECASE)
    clean_text = re.sub(r"<!--\s*remember:[^>]*-->", "", clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r"<!--\s*pose:[^>]*-->", "", clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r"```[\s\S]*?(?:```|$)", " ", clean_text)
    clean_text = re.sub(
        r"`([^`\n]+)`",
        lambda m: f" {spoken} " if (spoken := normalize_inline_code_for_speech(m.group(1))) else " ",
        clean_text,
    )
    clean_text = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean_text)
    clean_text = strip_italic_stage_directions(clean_text, unwrap_other=True)
    clean_text = re.sub(r"[:;]-?[)(DPpOdD]", "", clean_text)
    clean_text = re.sub(r"[*_~`#\"'«»]", "", clean_text)
    # Normalize Unicode horizontal ellipsis (\u2026 '…' and \u2025 '‥')
    clean_text = re.sub(r"[…‥]", "...", clean_text)
    # Normalize excessive dots to clean triple dots
    clean_text = re.sub(r"\.{3,}", "...", clean_text)
    # Ensure proper spacing around ellipses
    clean_text = re.sub(r"\s*\.\.\.\s*", "... ", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not has_speakable_text(clean_text):
        return ""
    return clean_text


def clean_text_for_tts(text: str, lang: str = "pt") -> str:
    """
    Sanitizes text specifically for neural TTS (Qwen3-TTS) without altering the frontend transcript:
    - Normalizes Unicode ellipsis (\u2026 '…' and \u2025 '‥') and replaces mid-sentence '...' with ', '
      to prevent multi-second dead pauses and VN vocal sighs/groans
    - Converts interrobangs ('?!', '!?', '?!!', etc.) to a single clean '?'
    - When lang starts with 'pt', converts exclamation marks ('!', '!!', '!!!') to '.' to prevent Japanese glottal-stop
      clipping of final unstressed Portuguese syllables (e.g. 'relatório!' -> 'relató-')
    - Removes non-lexical anime hesitation vocables ('Hum', 'Hmm', 'U-um', 'Uhm') that trigger moans
    - De-stutters single-letter prefixes ('Q-quem' -> 'Quem', 'L-linda' -> 'Linda', 'N-não' -> 'Não')
    """
    clean_text = clean_speech_text(text)
    lc = (lang or "pt").strip().lower()[:2]
    is_pt = lc == "pt"
    is_cjk = lc in ("ja", "zh")
    # 1. Replace combined punctuation (?!, !?, ？!, ！?) with a single question mark
    clean_text = re.sub(r"[?？]+[!！]+[!?？！]*|[!！]+[?？]+[!?？！]*", "？" if is_cjk else "?", clean_text)
    if is_pt:
        # 2. Replace exclamation marks with '.' to prevent glottal-stop syllable truncation in PT-BR
        clean_text = re.sub(r"!+", ".", clean_text)
        clean_text = re.sub(r"([.,])\s*\.", r"\1", clean_text)

    if lc in ("pt", "en"):
        # 3. Strip non-lexical anime hesitation vocables (U-um, U... um, Uhm, Hmm, Hum, Er)
        # that trigger vocal sighs/moans
        clean_text = re.sub(
            r"(?i)\b(?:[u]+(?:\s*\.{2,}\s*|-|\s+)[u]+m|[u]+h+m*|[u]+(?:\s*\.{2,}\s*|-|\s+)uh|h+u*m+|e+r+)\b\s*[,;:.]*\s*",
            "",
            clean_text,
        )

    # 4. General single-letter stutters: Q-quem -> Quem, D-don't -> Don't
    def _un_stutter(m: re.Match) -> str:
        prefix = m.group(1)
        word = m.group(2)
        if prefix.lower() == word[0].lower():
            return word.capitalize() if prefix.isupper() else word
        return m.group(0)

    clean_text = re.sub(r"\b([A-Za-zÀ-ÿ])(?:\s*\.{2,}\s*|-)([a-zà-ÿ]+)\b", _un_stutter, clean_text)

    if is_cjk:
        # Preserve CJK phrasing for qwen_worker.sanitize_for_qwen (converts ellipses to 。 / 、 / ，)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        return clean_text if has_speakable_text(clean_text) else ""

    # 5. Replace trailing ellipses with '.' and mid-sentence ellipses with ', '
    # to eliminate 2-3s silent gaps and breath hallucinations
    clean_text = re.sub(r"\s*\.{2,}\s*$", ".", clean_text)
    clean_text = re.sub(r"\s*\.{2,}\s*", ", ", clean_text)

    # 6. Clean redundant punctuation and normalize whitespace
    clean_text = re.sub(r",\s*,+", ",", clean_text)
    clean_text = re.sub(r"([.?!])\s*,", r"\1", clean_text)
    clean_text = re.sub(r",\s*([.?!])", r"\1", clean_text)
    clean_text = re.sub(r"^[,;:\s]+", "", clean_text)
    clean_text = re.sub(r"\s+([.,?!])", r"\1", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    if clean_text and clean_text[0].islower():
        clean_text = clean_text[0].upper() + clean_text[1:]

    return clean_text if has_speakable_text(clean_text) else ""


def resolve_tts_lang_code(lang: Optional[str] = "pt", text: str = "") -> str:
    """Resolves effective TTS language (`pt`, `en`, `ja`, `zh`), keeping hybrid zh-CN + JA canonical voice in `ja`."""
    # Hiragana/Katakana unambiguously signals Japanese spoken text (including <!--ja:...--> under zh-CN UI)
    if text and re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    norm = (lang or "pt").strip().lower()
    if norm.startswith("ja"):
        return "ja"
    if norm.startswith("zh"):
        return "zh"
    if text and re.search(r"[\u4e00-\u9faf]", text):
        return "ja"
    if norm.startswith("en"):
        return "en"
    return "pt"


def resolve_qwen_language(lang: Optional[str] = "pt", text: str = "") -> str:
    """Maps ISO/BCP-47 language tag (or CJK text detection) to Qwen3-TTS language name."""
    code = resolve_tts_lang_code(lang, text)
    if code == "ja":
        return "Japanese"
    if code == "zh":
        return "Chinese"
    if code == "en":
        return "English"
    return "Portuguese"


async def generate_edge_tts_stream(
    text: str,
    voice: str = "pt-BR-FranciscaNeural",
    rate: str = "+5%",
    pitch: str = "+15Hz",
) -> AsyncGenerator[bytes, None]:
    if not check_edge_tts_available():
        raise HTTPException(
            status_code=503,
            detail="edge-tts não está instalado. Instale no servidor com: pip install edge-tts",
        )

    clean_text = clean_speech_text(text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Texto não pode ser vazio para síntese de voz.")

    try:
        communicate = edge_tts.Communicate(
            text=clean_text,
            voice=voice or "pt-BR-FranciscaNeural",
            rate=rate or "+5%",
            pitch=pitch or "+15Hz",
        )

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]
    except Exception as e:
        print(f"[OpenAmadeus Core] Erro na síntese Edge-TTS: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na síntese neural: {str(e)}")


async def synthesize_speech(
    text: str,
    voice: str = "pt-BR-FranciscaNeural",
    rate: str = "+5%",
    pitch: str = "+15Hz",
    use_rvc: bool = False,
    rvc_model: Optional[str] = "KurisuRVCv147",
    rvc_pitch: int = 0,
    rvc_index_rate: float = 0.75,
    rvc_protect: float = 0.33,
    engine: str = "qwen3",
    qwen_mode: Optional[str] = "remote",
    qwen_remote_url: Optional[str] = None,
    emotion: Optional[str] = None,
    instruct: Optional[str] = None,
    stream: bool = False,
    allow_fallback: bool = True,
    allowed_fallbacks: Optional[List[str]] = None,
    lang: Optional[str] = "pt",
    vram_profile: Optional[str] = None,
    auto_offload_local_tts: Optional[bool] = None,
    pocket_ref_voice: Optional[str] = None,
    pocket_voice_consent: bool = False,
    metrics_out: Optional[Dict[str, Any]] = None,
) -> Tuple[str, AsyncGenerator[bytes, None]]:
    """
    Modular speech orchestrator with user-controlled strict mode vs. sequential fallback:
    1. Qwen3-TTS (Remote Colab URL if configured / Local if designated)
    2. Qwen3-TTS (Local loopback fallback if remote is offline and 'qwen_local' allowed)
    3. Pocket TTS ONNX INT8 (CPU English via sherpa-onnx; RAM-mutually-exclusive with Kokoro)
    4. Kokoro-TTS (Lightweight 82M offline local CPU synthesis for PT-BR / JA / ZH / EN)
    5. Edge-TTS (Neural cloud fallback if 'edge_rvc' allowed)
    """
    t0 = time.perf_counter()
    if not (text or "").strip():
        raise HTTPException(status_code=400, detail="Texto não pode ser vazio para síntese de voz.")
    clean_text = clean_speech_text(text)
    if not clean_text:
        raise EmptySpeakableTextError("Texto sem conteúdo falável após sanitização.")

    if is_custom_ref_voice(pocket_ref_voice) and not bool(pocket_voice_consent):
        raise HTTPException(
            status_code=400,
            detail="Consentimento explícito do titular da voz (ADR-02) é obrigatório para usar áudio de referência customizado no Pocket TTS.",
        )

    requested_engine = (engine or "qwen3").lower()
    active_engine = requested_engine
    eff_requested_qwen_mode = (qwen_mode or "remote").lower()

    eff_lang_code = resolve_tts_lang_code(lang, clean_text)
    qwen_lang = resolve_qwen_language(lang, clean_text)

    # Release inactive engine memory/VRAM when explicitly switching TTS engines
    if requested_engine == "qwen3":
        KokoroTTSManager.unload()
        PocketTTSManager.unload()
        if eff_requested_qwen_mode == "remote" and QwenTTSManager.is_running_local():
            await QwenTTSManager.shutdown()
    else:
        if QwenTTSManager.is_running_local():
            await QwenTTSManager.shutdown()
        if requested_engine == "pocket":
            if eff_lang_code == "en":
                KokoroTTSManager.unload()
            else:
                PocketTTSManager.unload()
        elif requested_engine == "kokoro":
            PocketTTSManager.unload()
        else:
            KokoroTTSManager.unload()
            PocketTTSManager.unload()

    permitted = set(allowed_fallbacks if allowed_fallbacks is not None else ["qwen_local", "pocket", "kokoro", "edge_rvc"])
    fallback_chain: List[str] = []
    vram_action: Optional[str] = None

    # ADR-05 VRAM Guard: offload local Qwen3-TTS only when there is an active conflict (or cloud_cpu) and user toggle allows it
    from app.services.vram_profile import vram_coordinator

    vram_coordinator.update_tts_endpoint(
        engine=requested_engine,
        qwen_mode=eff_requested_qwen_mode,
        qwen_remote_url=qwen_remote_url or os.environ.get("QWEN_REMOTE_URL", ""),
    )

    should_offload_local_qwen, vram_decision = vram_coordinator.should_offload_local_qwen_tts(
        profile_override=vram_profile,
        auto_offload_local_tts_override=auto_offload_local_tts,
    )
    if should_offload_local_qwen:
        permitted.discard("qwen_local")
        if active_engine == "qwen3" and eff_requested_qwen_mode in ("local", "auto"):
            remote_candidate = (qwen_remote_url or os.environ.get("QWEN_REMOTE_URL", "")).strip()
            if QwenTTSManager.is_running_local():
                await QwenTTSManager.shutdown()
            if remote_candidate and QwenTTSManager.is_remote_url(remote_candidate):
                qwen_mode = "remote"
                eff_requested_qwen_mode = "remote"
                vram_action = f"offloaded_to_qwen_remote:{vram_decision.reason_code}"
                fallback_chain.append("vram_qwen_remote")
            elif eff_lang_code == "en" and PocketTTSManager.is_available():
                active_engine = "pocket"
                use_rvc = False
                vram_action = f"offloaded_to_pocket_cpu:{vram_decision.reason_code}"
                fallback_chain.append("vram_pocket_cpu")
            elif KokoroTTSManager.is_available() and (
                eff_lang_code == "pt" or KokoroTTSManager.supports_language(eff_lang_code)
            ):
                active_engine = "kokoro"
                use_rvc = False
                vram_action = f"offloaded_to_kokoro_cpu:{vram_decision.reason_code}"
                fallback_chain.append("vram_kokoro_cpu")
            else:
                active_engine = "edge_rvc"
                use_rvc = False
                vram_action = f"offloaded_to_edge_cloud:{vram_decision.reason_code}"
                fallback_chain.append("vram_edge_cloud")
            print(
                f"[{_ts()}] [OpenAmadeus VRAM Guard] Local Qwen3-TTS offloaded ({vram_action})."
            )

    def _finish(
        content_type: str,
        gen: AsyncGenerator[bytes, None],
        engine_used: str,
        mode_used: str,
        is_stream: bool,
    ) -> Tuple[str, AsyncGenerator[bytes, None]]:
        handshake_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fallback_used = bool(fallback_chain)
        meta: Dict[str, Any] = {
            "requested_engine": requested_engine,
            "engine_used": engine_used,
            "mode": mode_used,
            "stream": is_stream,
            "fallback_used": fallback_used,
            "fallback_chain": list(fallback_chain),
            "handshake_ms": handshake_ms,
            "chars": len(clean_text),
            "lang": eff_lang_code,
        }
        if vram_action:
            meta["vram_action"] = vram_action
        if metrics_out is not None:
            metrics_out.update(meta)
        return content_type, _instrument_tts_stream(gen, content_type, t0, meta)

    def _fail(status_code: int, detail: str, engine_label: str, mode_label: str) -> None:
        total_ms = (time.perf_counter() - t0) * 1000.0
        metrics_registry.record_tts({
            "status": "error",
            "requested_engine": requested_engine,
            "engine_used": engine_label,
            "mode": mode_label,
            "stream": stream,
            "fallback_used": bool(fallback_chain),
            "fallback_chain": list(fallback_chain),
            "handshake_ms": total_ms,
            "ttfb_ms": None,
            "total_ms": total_ms,
            "bytes_sent": 0,
            "chars": len(clean_text),
            "lang": eff_lang_code,
            "aborted": False,
        })
        raise HTTPException(status_code=status_code, detail=detail)

    # =========================================================================
    # STEP 1: Qwen3-TTS (Primary)
    # =========================================================================
    if active_engine == "qwen3":
        qwen_text = clean_text_for_tts(text, lang=eff_lang_code)
        if not qwen_text:
            raise EmptySpeakableTextError("Texto sem conteúdo falável após sanitização.")
        primary_err = None
        eff_qwen_mode = qwen_mode or "remote"
        print(f"[{_ts()}] [OpenAmadeus Voice] Qwen3 Synthesis (lang: {qwen_lang}, mode: {qwen_mode}, stream: {stream}, strict: {not allow_fallback}) | Emotion: '{emotion or 'neutral'}'")

        # 1.1 Complete WAV delivery
        if not stream:
            try:
                wav_bytes = await QwenTTSManager.synthesize(
                    text=qwen_text,
                    emotion=emotion,
                    custom_instruct=instruct,
                    language=qwen_lang,
                    qwen_mode=eff_qwen_mode,
                    qwen_remote_url=qwen_remote_url,
                )
                if wav_bytes:
                    async def _wav_generator():
                        yield wav_bytes
                    return _finish("audio/wav", _wav_generator(), "qwen3", eff_qwen_mode, False)
            except Exception as e:
                primary_err = e
                print(f"[{_ts()}] [OpenAmadeus Voice] Primary Qwen3 ({qwen_mode}) WAV error: {e}")

            if not allow_fallback:
                _fail(
                    503,
                    f"[MODO ESTRITO DE VOZ] Falha no motor Qwen3-TTS ({qwen_mode}): {primary_err or 'Worker inacessível'}. Cascata de fallback desativada.",
                    "qwen3",
                    eff_qwen_mode,
                )

            # Local fallback for complete WAV (only if permitted)
            if qwen_mode == "remote" and "qwen_local" in permitted:
                local_url = "http://127.0.0.1:8005"
                if await QwenTTSManager.is_worker_healthy(local_url):
                    fallback_chain.append("qwen_local")
                    print(f"[{_ts()}] [OpenAmadeus Voice] Remote Qwen offline, attempting Local Qwen WAV...")
                    try:
                        local_wav = await QwenTTSManager.synthesize(
                            text=qwen_text,
                            emotion=emotion,
                            custom_instruct=instruct,
                            language=qwen_lang,
                            qwen_mode="local",
                        )
                        if local_wav:
                            async def _local_wav_gen():
                                yield local_wav
                            return _finish("audio/wav", _local_wav_gen(), "qwen_local", "local", False)
                    except Exception as local_err:
                        print(f"[{_ts()}] [OpenAmadeus Voice] Local Qwen WAV fallback error: {local_err}")

        # 1.2 Streaming mode
        else:
            try:
                content_type, stream_gen = await QwenTTSManager.synthesize_stream(
                    text=qwen_text,
                    emotion=emotion,
                    custom_instruct=instruct,
                    language=qwen_lang,
                    qwen_mode=eff_qwen_mode,
                    qwen_remote_url=qwen_remote_url,
                )
                return _finish(content_type, stream_gen, "qwen3", eff_qwen_mode, True)
            except Exception as e:
                primary_err = e
                print(f"[{_ts()}] [OpenAmadeus Voice] Primary Qwen3 ({qwen_mode}) streaming error: {e}")

            if not allow_fallback:
                _fail(
                    503,
                    f"[MODO ESTRITO DE VOZ] Falha no streaming Qwen3-TTS ({qwen_mode}): {primary_err or 'Worker inacessível'}. Cascata de fallback desativada.",
                    "qwen3",
                    eff_qwen_mode,
                )

            if qwen_mode == "remote" and "qwen_local" in permitted:
                local_url = "http://127.0.0.1:8005"
                if await QwenTTSManager.is_worker_healthy(local_url):
                    fallback_chain.append("qwen_local")
                    print(f"[{_ts()}] [OpenAmadeus Voice] Remote Qwen offline, attempting Local Qwen stream...")
                    try:
                        content_type, local_stream_gen = await QwenTTSManager.synthesize_stream(
                            text=qwen_text,
                            emotion=emotion,
                            custom_instruct=instruct,
                            language=qwen_lang,
                            qwen_mode="local",
                        )
                        return _finish(content_type, local_stream_gen, "qwen_local", "local", True)
                    except Exception as local_err:
                        print(f"[{_ts()}] [OpenAmadeus Voice] Local Qwen fallback error: {local_err}")

        # Next cascade step from Qwen3
        if eff_lang_code == "en" and "pocket" in permitted and PocketTTSManager.is_available():
            fallback_chain.append("pocket")
            print(f"[{_ts()}] [OpenAmadeus Voice] Qwen3 offline; cascading to Pocket TTS (EN CPU).")
            active_engine = "pocket"
            use_rvc = False
        elif "kokoro" in permitted and (eff_lang_code == "pt" or KokoroTTSManager.supports_language(eff_lang_code)):
            fallback_chain.append("kokoro")
            print(f"[{_ts()}] [OpenAmadeus Voice] Qwen3 offline; cascading to Kokoro-TTS + RVC.")
            active_engine = "kokoro"
            use_rvc = True
        elif "edge_rvc" in permitted:
            fallback_chain.append("edge_rvc")
            print(f"[{_ts()}] [OpenAmadeus Voice] Qwen3 offline; cascading to Edge-TTS + RVC.")
            active_engine = "edge_rvc"
            use_rvc = True
        else:
            _fail(
                503,
                f"Falha no Qwen3-TTS ({primary_err or 'offline'}) e nenhum motor secundário foi autorizado na fila de reserva.",
                "qwen3",
                eff_qwen_mode,
            )

    # =========================================================================
    # STEP 1.5: Pocket TTS ONNX INT8 (CPU English via sherpa-onnx; D1 routing)
    # =========================================================================
    if active_engine == "pocket":
        if eff_lang_code != "en":
            # D1: Pocket TTS is EN-only; PT-BR / JA / ZH (incl. hybrid zh-CN + JA canonical) seamlessly route to Kokoro ONNX
            PocketTTSManager.unload()
            active_engine = "kokoro"
        else:
            pocket_err = None
            print(f"[{_ts()}] [OpenAmadeus Voice] Pocket-TTS Synthesis (en, ref={pocket_ref_voice or 'default'}) | Text: \"{clean_text}\"")
            try:
                pocket_wav = await PocketTTSManager.synthesize(
                    text=clean_text,
                    speed=_rate_to_kokoro_speed(rate),
                    ref_voice=pocket_ref_voice if pocket_voice_consent else None,
                )
                if pocket_wav:
                    if use_rvc:
                        converted_wav = await RVCManager.convert(
                            audio_bytes=pocket_wav,
                            pitch_shift=rvc_pitch,
                            index_rate=rvc_index_rate,
                            protect=rvc_protect,
                            model_name=rvc_model or "KurisuRVCv147",
                        )
                        if converted_wav:
                            async def _pocket_rvc_gen():
                                yield converted_wav
                            return _finish("audio/wav", _pocket_rvc_gen(), "pocket_rvc", "local", False)
                        if not allow_fallback:
                            _fail(
                                503,
                                f"[MODO ESTRITO DE VOZ] Conversão de timbre RVC ({rvc_model}) falhou sobre o áudio Pocket TTS.",
                                "pocket_rvc",
                                "local",
                            )
                        fallback_chain.append("pocket_base")

                    async def _pocket_gen():
                        yield pocket_wav
                    return _finish("audio/wav", _pocket_gen(), "pocket", "local", False)
            except HTTPException:
                raise
            except Exception as e:
                pocket_err = e
                print(f"[{_ts()}] [OpenAmadeus Voice] Pocket-TTS failed ({e}).")

            if not allow_fallback:
                _fail(
                    503,
                    f"[MODO ESTRITO DE VOZ] Falha no motor Pocket TTS: {pocket_err or 'Modelo indisponível'}.",
                    "pocket",
                    "local",
                )
            if "kokoro" in permitted and KokoroTTSManager.supports_language("en"):
                fallback_chain.append("kokoro")
                active_engine = "kokoro"
            elif "edge_rvc" in permitted:
                fallback_chain.append("edge_rvc")
                active_engine = "edge_rvc"
            else:
                _fail(
                    503,
                    f"Falha no Pocket TTS ({pocket_err or 'Modelo não instalado'}) e nenhum fallback autorizado.",
                    "pocket",
                    "local",
                )

    # =========================================================================
    # STEP 2: Kokoro-TTS (Lightweight local 82M — Trilingual ONNX or legacy PT-BR)
    # =========================================================================
    if active_engine == "kokoro" and eff_lang_code != "pt" and not KokoroTTSManager.supports_language(eff_lang_code):
        if allow_fallback and "edge_rvc" in permitted:
            fallback_chain.append("edge_rvc")
            print(f"[{_ts()}] [OpenAmadeus Voice] Kokoro-TTS does not support '{eff_lang_code}' in current backend; skipping to Edge-TTS.")
            active_engine = "edge_rvc"
        else:
            _fail(
                503,
                "Kokoro-TTS local suporta apenas Português (pf_dora) nesta configuração. Instale Kokoro ONNX no Model Hub para PT/EN/JA.",
                "kokoro",
                "local",
            )

    if active_engine == "kokoro":
        kokoro_err = None
        kokoro_voice, _ = KokoroTTSManager.resolve_voice_and_lang(eff_lang_code)
        print(f"[{_ts()}] [OpenAmadeus Voice] Kokoro-TTS Synthesis ({eff_lang_code}/{kokoro_voice}) | Text: \"{clean_text}\"")
        try:
            kokoro_wav = await KokoroTTSManager.synthesize(
                text=clean_text,
                voice=kokoro_voice,
                speed=_rate_to_kokoro_speed(rate),
                lang=eff_lang_code,
            )
            if kokoro_wav:
                if use_rvc:
                    print(f"[{_ts()}] [OpenAmadeus Voice] Applying RVC model '{rvc_model}' on Kokoro audio...")
                    converted_wav = await RVCManager.convert(
                        audio_bytes=kokoro_wav,
                        pitch_shift=rvc_pitch,
                        index_rate=rvc_index_rate,
                        protect=rvc_protect,
                        model_name=rvc_model or "KurisuRVCv147",
                    )
                    if converted_wav:
                        async def _kokoro_rvc_gen():
                            yield converted_wav
                        return _finish("audio/wav", _kokoro_rvc_gen(), "kokoro_rvc", "local", False)
                    if not allow_fallback:
                        _fail(
                            503,
                            f"[MODO ESTRITO DE VOZ] Conversão de timbre RVC ({rvc_model}) falhou sobre o áudio Kokoro.",
                            "kokoro_rvc",
                            "local",
                        )
                    fallback_chain.append("kokoro_base")
                    print(f"[{_ts()}] [OpenAmadeus Voice] RVC conversion failed; serving base Kokoro-TTS audio.")

                async def _kokoro_gen():
                    yield kokoro_wav
                return _finish("audio/wav", _kokoro_gen(), "kokoro", "local", False)
        except HTTPException:
            raise
        except Exception as e:
            kokoro_err = e
            print(f"[{_ts()}] [OpenAmadeus Voice] Kokoro-TTS failed ({e}).")

        if not allow_fallback or "edge_rvc" not in permitted:
            _fail(
                503,
                f"[MODO ESTRITO DE VOZ] Falha no motor Kokoro-TTS: {kokoro_err or 'Modelo indisponível'}.",
                "kokoro",
                "local",
            )

        fallback_chain.append("edge_rvc")
        active_engine = "edge_rvc"

    # =========================================================================
    # STEP 3: Edge-TTS (Cloud Neural)
    # =========================================================================
    if not check_edge_tts_available():
        _fail(
            503,
            "edge-tts não está instalado. Instale no servidor com: pip install edge-tts",
            "edge_rvc" if use_rvc else "edge",
            "cloud",
        )
    if (not voice or voice == "pt-BR-FranciscaNeural") and eff_lang_code != "pt":
        if eff_lang_code == "ja":
            voice = "ja-JP-NanamiNeural"
        elif eff_lang_code == "zh":
            voice = "zh-CN-XiaoxiaoNeural"
        else:
            voice = "en-US-JennyNeural"
    print(f"[{_ts()}] [OpenAmadeus Voice] Edge-TTS Synthesis (RVC: {use_rvc}, voice: {voice}) | Text: \"{clean_text}\"")
    try:
        if not use_rvc:
            return _finish("audio/mpeg", generate_edge_tts_stream(clean_text, voice=voice, rate=rate, pitch=pitch), "edge", "cloud", True)

        edge_chunks = []
        async for chunk in generate_edge_tts_stream(clean_text, voice=voice, rate=rate, pitch=pitch):
            edge_chunks.append(chunk)

        edge_audio_bytes = b"".join(edge_chunks)
        if not edge_audio_bytes:
            _fail(500, "Falha ao gerar áudio base Edge-TTS.", "edge_rvc", "cloud")

        converted_wav = await RVCManager.convert(
            audio_bytes=edge_audio_bytes,
            pitch_shift=rvc_pitch,
            index_rate=rvc_index_rate,
            protect=rvc_protect,
            model_name=rvc_model or "KurisuRVCv147",
        )
        if converted_wav:
            async def _wav_gen():
                yield converted_wav
            return _finish("audio/wav", _wav_gen(), "edge_rvc", "hybrid", False)

        if not allow_fallback:
            _fail(
                503,
                f"[MODO ESTRITO DE VOZ] O worker RVC ({rvc_model}) não respondeu e o fallback para voz sem timbre está bloqueado.",
                "edge_rvc",
                "hybrid",
            )

        fallback_chain.append("edge_base")
        async def _edge_fallback():
            yield edge_audio_bytes
        return _finish("audio/mpeg", _edge_fallback(), "edge", "cloud", False)

    except HTTPException:
        raise
    except Exception as edge_err:
        print(f"[OpenAmadeus Voice] Edge-TTS error: {edge_err}")
        _fail(502, f"Falha na síntese de voz: {str(edge_err)}", "edge_rvc" if use_rvc else "edge", "cloud")
