"""Unified Qwen3-TTS module for server/gpu_worker/ (0.6B/1.7B auto-select + voice clone + streaming)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import ExitStack
import hashlib
import io
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
    default_dtype = torch.float32
except ImportError:
    torch = None
    default_dtype = None

try:
    import soundfile as sf
except ImportError:
    sf = None


QWEN_MODEL_0_6B_BASE = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN_MODEL_1_7B_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN_MODEL_KURISU_SFT = "lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added"

RAMP_LEN = 120  # 5 ms @ 24 kHz for C0 amplitude continuity across chunk seams
ramp_weights = np.linspace(1.0, 0.0, RAMP_LEN, dtype=np.float32)
_DENSE_CODE_SYNTAX_RE = re.compile(r"://|[\\/]\S+[\\/]|[{};]|=>|::|&&|\|\||</|/>|==|!=|<=|>=|[$@\\]")
_SINGLE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_TITLE_PUNCT_OR_DIGIT_RE = re.compile(r"[\d:;/@#&+=()]")
_LOWERCASE_ONLY_STAGE_RE = re.compile(
    r"^(?:pausa|sil[eê]ncio|sorriso|risos|risada|silence|sigh|smile|laugh|blush|"
    r"chuckle|giggle|smirk|grin|frown|pout|scoff|huff|shrug|nod|wink|blink|stare|"
    r"glance|cough|yawn|sip|mutter|whisper|pause)$"
)
_STAGE_ACTION_RE = re.compile(
    r"^(?:"
    r"sorri(?:ndo|r)?|suspir(?:a|ando|o)|cora(?:ndo)?|ri(?:ndo|adinha)?|"
    r"d[aá]\s+(?:uma\s+risad|um\s+sorriso|de\s+ombros)|"
    r"cruz(?:a|ando)\s+os\s+bra[çc]os|desvi(?:a|ando)\s+o\s+olhar|"
    r"revir(?:a|ando)\s+os\s+olhos|balan[çc](?:a|ando)\s+a\s+cabe[çc]a|"
    r"inclin(?:a|ando)\s+a\s+cabe[çc]a|co[çc](?:a|ando)\s+a\s+cabe[çc]a|"
    r"franz(?:e|indo)\s+a\s+testa|"
    r"fic(?:a|ando)\s+(?:pensativ[oa]|quiet[oa]|corad[oa]|envergonhad[oa]|brav[oa]|irritad[oa]|emburrad[oa]|surpres[oa]|triste|confus[oa])|"
    r"olh(?:a|ando)\s+(?:para|pro|pra|de\s+lado|fixamente)|"
    r"acen(?:a|ando)|pisc(?:a|ando)|buf(?:a|ando)|pigarrei(?:a|ando)|bocej(?:a|ando)|"
    r"tom(?:a|ando)\s+um\s+gole|beb(?:e|endo)\s+(?:caf[eé]|um\s+gole|[aá]gua)|"
    r"murmur(?:a|ando)|sussurr(?:a|ando)|encar(?:a|ando)|"
    r"sighs|sighing|smiles|smiling|blushes|blushing|laughs|laughing|"
    r"chuckles|chuckling|giggles|giggling|smirks|smirking|grins|grinning|"
    r"frowns|frowning|pouts|pouting|scoffs|scoffing|huffs|huffing|"
    r"shrugs|shrugging|nods|nodding|winks|winking|blinks|blinking|"
    r"stares|staring|glances|glancing|"
    r"looks?\s+(?:away|up|down|aside)|rolls?\s+(?:her\s+|my\s+)?eyes|"
    r"cross(?:es|ing)\s+(?:her\s+|my\s+)?arms|tilts?\s+(?:her\s+|my\s+)?head|"
    r"shakes?\s+(?:her\s+|my\s+)?head|clears?\s+(?:her\s+|my\s+)?throat|"
    r"coughs|coughing|yawns|yawning|sips|sipping|takes?\s+a\s+sip|"
    r"mutters|muttering|whispers|whispering|pauses|pausing|"
    r"微笑む|笑う|ため息|照れる|うなずく|首をかしげる|視線を逸らす|腕を組む|目をそらす|沈黙"
    r")(?:\b|$)",
    re.IGNORECASE,
)


def _enter_torch_inference():
    stack = ExitStack()
    if torch is not None:
        stack.enter_context(torch.no_grad())
        stack.enter_context(torch.inference_mode())
    return stack


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in (text or ""))


def _strip_italic_stage_directions(text: str) -> str:
    def _replace(match: re.Match) -> str:
        inner = match.group(1)
        trimmed = inner.strip()
        if not trimmed or len(trimmed) > 56 or _TITLE_PUNCT_OR_DIGIT_RE.search(trimmed):
            return inner
        words = trimmed.split()
        if len(words) >= 2 and any(w[0].isupper() for w in words[1:] if w):
            return inner
        if _LOWERCASE_ONLY_STAGE_RE.match(trimmed) or _STAGE_ACTION_RE.match(trimmed):
            return ""
        return inner

    return _SINGLE_ITALIC_RE.sub(_replace, text)


def _normalize_inline_code_for_speech(inner: str) -> str:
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


def estimate_segment_max_tokens(seg_text: str, language: str = "Portuguese") -> int:
    clean = (seg_text or "").strip()
    norm_lang = (language or "Portuguese").strip().lower()
    is_cjk = norm_lang.startswith(("jap", "ja", "chi", "zh")) or bool(re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", clean))
    if is_cjk:
        return min(512, max(96, len(clean) * 6 + 48))
    return min(640, max(96, int(len(clean) * 2.2) + 48))


def sanitize_audio_chunk(chunk: np.ndarray) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(chunk, dtype=np.float32).copy()
    if arr.size == 0:
        return arr, False
    finite_mask = np.isfinite(arr)
    non_finite_ratio = float(1.0 - np.mean(finite_mask))
    if non_finite_ratio > 0.0:
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if non_finite_ratio > 0.01:
            return np.zeros_like(arr), True
    rms = float(np.sqrt(np.mean(arr * arr)))
    clipped_ratio = float(np.mean(np.abs(arr) >= 0.98))
    is_corrupted = (rms >= 0.55 and clipped_ratio >= 0.05) or rms >= 0.72 or clipped_ratio >= 0.20
    if is_corrupted:
        fade_len = min(240, arr.size)
        fade_out = np.clip(arr[:fade_len], -0.4, 0.4) * np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return fade_out, True
    return arr, False


def apply_boundary_continuity(chunk: np.ndarray, prev_sample: Optional[float]) -> np.ndarray:
    if prev_sample is None or not np.isfinite(prev_sample) or abs(prev_sample) > 1.0 or len(chunk) < RAMP_LEN:
        return chunk
    smoothed = chunk.copy()
    delta = prev_sample - smoothed[0]
    smoothed[:RAMP_LEN] += delta * ramp_weights
    return smoothed


def sanitize_for_qwen(text: str, language: str = "Portuguese") -> str:
    s = re.sub(r"<!--[^>]*-->", "", text or "")
    s = re.sub(r"```[\s\S]*?(?:```|$)", " ", s)
    s = re.sub(
        r"`([^`\n]+)`",
        lambda m: f" {spoken} " if (spoken := _normalize_inline_code_for_speech(m.group(1))) else " ",
        s,
    )
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = _strip_italic_stage_directions(s)
    s = re.sub(r'''[*_~`#"'«»]''', "", s)
    s = re.sub(r"[…‥]", "...", s)
    norm_lang = (language or "Portuguese").strip().lower()
    is_pt = norm_lang.startswith("port") or norm_lang.startswith("pt")
    is_cjk = norm_lang.startswith(("jap", "ja", "chi", "zh")) or bool(re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", s))
    is_zh = norm_lang.startswith(("chi", "zh")) and not bool(re.search(r"[\u3040-\u30ff]", s))
    s = re.sub(r"[？?]+[！!]+[？！?!]*|[！!]+[？?]+[？！?!]*", "？" if is_cjk else "?", s)
    if is_pt and not is_cjk:
        s = re.sub(r"!+", ".", s)
        s = re.sub(r"([.,])\s*\.", r"\1", s)
    if not is_cjk:
        s = re.sub(
            r"(?i)\b(?:[u]+(?:\s*\.{2,}\s*|-|\s+)[u]+m|[u]+h+m*|[u]+(?:\s*\.{2,}\s*|-|\s+)uh|h+u*m+|e+r+)\b\s*[,;:.]*\s*",
            "",
            s,
        )

    def _un_stutter(m: re.Match) -> str:
        prefix, word = m.group(1), m.group(2)
        if prefix.lower() == word[0].lower():
            return word.capitalize() if prefix.isupper() else word
        return m.group(0)

    s = re.sub(r"\b([A-Za-zÀ-ÿ])(?:\s*\.{2,}\s*|-)([a-zà-ÿ]+)\b", _un_stutter, s)
    if is_cjk:
        s = re.sub(r"\s*\.{2,}\s*$", "。", s)
        s = re.sub(r"\s*\.{2,}\s*", "，" if is_zh else "、", s)
        s = re.sub(r"(?<=[\u3000-\u30ff\u4e00-\u9faf\uff01-\uff60])\s+(?=[\u3000-\u30ff\u4e00-\u9faf\uff01-\uff60])", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not _has_speakable_text(s):
            return ""
        tail_base = s.rstrip("」』）\"')］]”’》】")
        if tail_base and tail_base[-1] not in ".?!。？！":
            s += "。"
        return s

    s = re.sub(r"\s*\.{2,}\s*$", ".", s)
    s = re.sub(r"\s*\.{2,}\s*", ", ", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"([.?!])\s*,", r"\1", s)
    s = re.sub(r",\s*([.?!])", r"\1", s)
    s = re.sub(r"^[,;:\s]+", "", s)
    s = re.sub(r"\s+([.,?!])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not _has_speakable_text(s):
        return ""
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    term_chars = ".?" if is_pt else ".?!"
    if s and s[-1] not in term_chars:
        s += "."
    return s


def _split_ja_clauses(sentence: str, limit: int) -> list[str]:
    if len(sentence) <= limit or not any(sep in sentence for sep in ("、", "，", "；")):
        return [sentence]
    clauses = [c.strip() for c in re.findall(r"[^、，；]+(?:[、，；]|$)", sentence) if c.strip()]
    packed: list[str] = []
    for clause in clauses:
        if packed and len(packed[-1]) + len(clause) <= limit:
            packed[-1] += clause
        else:
            packed.append(clause)
    return packed


def prepare_worker_segments(
    text: str,
    max_single_pass_chars: Optional[int] = None,
    language: str = "Portuguese",
) -> list[str]:
    cleaned = sanitize_for_qwen(text, language=language)
    if not cleaned:
        return []
    is_cjk = (
        (language or "").strip().lower().startswith(("jap", "ja", "chi", "zh"))
        or bool(re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", cleaned))
    )
    limit = max_single_pass_chars if max_single_pass_chars is not None else (70 if is_cjk else 175)
    if len(cleaned) <= limit:
        return [cleaned]

    if is_cjk:
        sentence_parts = [p.strip() for p in re.findall(r"[^。！？.?!]+(?:[。！？.?!]+[」』）\"')\]”’》】]*|$)", cleaned) if p.strip()]
        raw_parts: list[str] = []
        for sp in sentence_parts:
            raw_parts.extend(_split_ja_clauses(sp, limit))
    else:
        raw_parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+|(?<=[。！？])\s*", cleaned) if p.strip()]

    segments: list[str] = []
    min_fragment = min(12 if is_cjk else 25, max(1, limit // 2))
    sep_len = 0 if is_cjk else 1
    for part in raw_parts:
        if is_cjk:
            if part.endswith(("、", "，", "；")):
                part = part[:-1] + "。"
            else:
                tail_base = part.rstrip("」』）\"')］]”’》】")
                if tail_base and tail_base[-1] not in ".?!。？！":
                    part += "。"
        elif part[-1] not in ".?!":
            part += "."
        if segments and (len(segments[-1]) + sep_len + len(part) <= limit or len(part) < min_fragment):
            segments[-1] = f"{segments[-1]}{part}" if is_cjk else f"{segments[-1]} {part}"
        else:
            segments.append(part)
    return segments or [cleaned]


def _resolve_effective_instruct(instruct: Optional[str]) -> Optional[str]:
    use_instruct = os.environ.get("QWEN_USE_EMOTION_INSTRUCT", "false").lower() in ("1", "true", "yes")
    if not use_instruct:
        return None
    return (instruct or "").strip() or None


def _to_pcm16(chunk: np.ndarray) -> bytes:
    safe = np.nan_to_num(np.asarray(chunk, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.clip(safe, -0.98, 0.98) * 32767).astype(np.int16).tobytes()


def select_default_qwen_model(
    gpu_name: str = "",
    vram_total_mb: float = 0.0,
    requested_model: Optional[str] = None,
    use_base_model: bool = False,
) -> Tuple[str, Optional[str]]:
    """Selects default Qwen3-TTS model while preserving Kurisu SFT CustomVoice as default.

    - CustomVoice default (`use_base_model=False`): always `QWEN_MODEL_KURISU_SFT` (1.7B CustomVoice SFT),
      emitting an informational warning on T4/low-VRAM GPUs without silently downgrading to a Base model
      that cannot serve `generate_custom_voice`.
    - Opt-in Base voice-clone mode (`use_base_model=True`): 0.6B-Base on T4/low-VRAM vs 1.7B-Base on L4/A100/12GB+.
    """
    is_t4 = "t4" in (gpu_name or "").lower()
    is_low_vram = vram_total_mb > 0 and vram_total_mb < 10000

    req = (requested_model or "").strip()
    if req and req.lower() != "auto":
        warning = None
        if (is_t4 or is_low_vram) and ("1.7b" in req.lower() or "kurisu" in req.lower()):
            warning = (
                f"GPU '{gpu_name or 'low-VRAM'}' runs Qwen3-TTS 1.7B below real-time (~0.925 RTF on T4); "
                f"consider L4/A100 for headroom or '{QWEN_MODEL_0_6B_BASE}' for voice-clone mode."
            )
        return req, warning

    if use_base_model:
        if is_t4 or is_low_vram:
            return QWEN_MODEL_0_6B_BASE, None
        return QWEN_MODEL_1_7B_BASE, None

    warning = None
    if is_t4 or is_low_vram:
        warning = (
            f"GPU '{gpu_name or 'low-VRAM'}' running default Kurisu 1.7B SFT; "
            "L4/A100 offers higher real-time headroom."
        )
    return QWEN_MODEL_KURISU_SFT, warning


class VoiceClonePromptCache:
    """Bounded LRU cache for official `create_voice_clone_prompt` results with ADR-02 consent check."""

    def __init__(self, max_entries: int = 8) -> None:
        self._max_entries = max(1, int(max_entries))
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _make_key(ref_audio_bytes: bytes, ref_text: str, x_vector_only_mode: bool) -> str:
        h = hashlib.sha256()
        h.update(ref_audio_bytes)
        h.update(b"|")
        h.update((ref_text or "").encode("utf-8"))
        h.update(b"|xvec=" + (b"1" if x_vector_only_mode else b"0"))
        return h.hexdigest()

    def get_or_build(
        self,
        model_obj: Any,
        *,
        ref_audio_bytes: bytes,
        ref_text: str = "",
        x_vector_only_mode: bool = True,
        voice_consent: bool = False,
    ) -> Any:
        if not voice_consent:
            raise PermissionError(
                "Explicit voice owner consent (ADR-02) is required to build a voice clone prompt."
            )
        if not ref_audio_bytes:
            raise ValueError("Reference audio bytes cannot be empty for voice cloning.")
        if not hasattr(model_obj, "create_voice_clone_prompt"):
            raise RuntimeError("Loaded Qwen3-TTS model does not expose create_voice_clone_prompt().")

        key = self._make_key(ref_audio_bytes, ref_text, bool(x_vector_only_mode))
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        if sf is None:
            raise RuntimeError("soundfile is required to decode reference audio for voice cloning.")
        wav, sr = sf.read(io.BytesIO(ref_audio_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1).astype(np.float32)

        prompt = model_obj.create_voice_clone_prompt(
            ref_audio=(wav, int(sr)),
            ref_text=(ref_text or None) if not x_vector_only_mode else None,
            x_vector_only_mode=bool(x_vector_only_mode),
        )
        with self._lock:
            self._cache[key] = prompt
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return prompt

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class TTSModule:
    """Lazy-loaded Qwen3-TTS module managed by server/gpu_worker/main.py."""

    def __init__(self, gpu_lock: threading.Lock, gpu_executor: ThreadPoolExecutor) -> None:
        self._gpu_lock = gpu_lock
        self._gpu_executor = gpu_executor
        self._state_lock = threading.Lock()
        self.model: Any = None
        self.status: str = "idle"  # idle | loading | ready | error
        self.load_error: Optional[str] = None
        self.warning: Optional[str] = None
        self.active_backend: str = "unknown"
        self.active_model_id: str = ""
        self.device_name: str = "cpu"
        self.dtype_used: Any = default_dtype
        self._active_gen_id: int = 0
        self.clone_cache = VoiceClonePromptCache(max_entries=8)

    def _detect_gpu(self) -> Tuple[str, float, str, Any]:
        if torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_mb = float(props.total_memory) / (1024**2)
            dtype = torch.bfloat16 if props.major >= 8 else torch.float16
            return props.name, vram_mb, "cuda:0", dtype
        return "cpu", 0.0, "cpu", default_dtype

    def _resolve_model_source(self, gpu_name: str, vram_total_mb: float) -> str:
        env_model_id = (os.environ.get("QWEN_MODEL_ID") or "").strip() or None
        use_base = os.environ.get("QWEN_USE_BASE_MODEL", "false").lower() in ("1", "true", "yes")
        selected_id, warning = select_default_qwen_model(
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            requested_model=env_model_id,
            use_base_model=use_base,
        )
        self.warning = warning
        self.active_model_id = selected_id
        if warning:
            print(f"[GPU Worker/TTS] WARNING: {warning}")

        server_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        local_candidates = []
        env_weights = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip()
        if env_weights:
            local_candidates.extend([os.path.join(env_weights, "qwen3"), os.path.join(env_weights, "kurisu_qwen3")])
        env_data = (os.environ.get("AMADEUS_DATA_DIR") or "").strip()
        if env_data:
            local_candidates.extend([
                os.path.join(env_data, "weights", "qwen3"),
                os.path.join(env_data, "weights", "kurisu_qwen3"),
            ])
        local_candidates.extend([
            os.path.join(server_root, "weights", "qwen3"),
            os.path.join(server_root, "weights", "kurisu_qwen3"),
            os.path.join(server_root, "Kurisu_Qwen3_TTS"),
        ])

        if not env_model_id or env_model_id == QWEN_MODEL_KURISU_SFT:
            for local_dir in local_candidates:
                if os.path.isdir(local_dir) and any(f.endswith(".safetensors") for f in os.listdir(local_dir)):
                    print(f"[GPU Worker/TTS] Found local weights: {local_dir}")
                    return local_dir

        offline = any(
            (os.environ.get(k) or "").strip().lower() in ("1", "true", "yes")
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "AMADEUS_OFFLINE", "AMADEUS_DESKTOP")
        )
        if not offline:
            try:
                from huggingface_hub import snapshot_download
                return snapshot_download(
                    selected_id,
                    ignore_patterns=["training_*", "eval/*", "*.pkl", "*.pickle", "*.pt", "*.pth", "*.ckpt"],
                )
            except Exception as e:
                print(f"[GPU Worker/TTS] HF sync skipped ({e}), trying local cache...")

        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(selected_id, local_files_only=True)
        except Exception:
            return selected_id

    def trigger_load_async(self) -> None:
        with self._state_lock:
            if self.status in ("loading", "ready"):
                return
            self.status = "loading"
            self.load_error = None
        self._gpu_executor.submit(self._load_sync)

    def _load_sync(self) -> None:
        requested_backend = os.environ.get("QWEN_BACKEND", "auto").lower()
        gpu_name, vram_mb, dev_name, dtype = self._detect_gpu()
        self.device_name = dev_name
        self.dtype_used = dtype
        model_source = self._resolve_model_source(gpu_name, vram_mb)

        loaded_model = None
        backend_selected = "stock"
        err_msg: Optional[str] = None

        if requested_backend in ("auto", "faster") and torch is not None and torch.cuda.is_available():
            try:
                from faster_qwen3_tts import FasterQwen3TTS
                loaded_model = FasterQwen3TTS.from_pretrained(
                    model_source,
                    device=dev_name,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    max_seq_len=1024,
                )
                if hasattr(loaded_model, "predictor_graph") and loaded_model.predictor_graph is not None:
                    loaded_model.predictor_graph.temperature = 0.6
                    loaded_model.predictor_graph.top_p = 0.9

                weights_root = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip() or os.path.join(
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")),
                    "weights",
                )
                lora_dir = os.environ.get("QWEN_LORA_PATH") or os.path.join(weights_root, "kurisu_qwen3_ptbr_lora")
                if os.path.isdir(lora_dir) and hasattr(loaded_model, "talker"):
                    try:
                        from peft import PeftModel
                        loaded_model.talker = PeftModel.from_pretrained(loaded_model.talker, lora_dir).merge_and_unload()
                    except Exception as lora_err:
                        print(f"[GPU Worker/TTS] Optional LoRA merge skipped ({lora_err}).")

                loaded_model.warmup(prefill_len=100)
                backend_selected = "faster"
            except Exception as fast_err:
                print(f"[GPU Worker/TTS] FasterQwen3TTS init failed ({fast_err}).")
                if requested_backend == "faster":
                    err_msg = f"FasterQwen3TTS requested but failed: {fast_err}"

        if loaded_model is None and not err_msg:
            try:
                from qwen_tts import Qwen3TTSModel
                loaded_model = Qwen3TTSModel.from_pretrained(
                    model_source,
                    device_map=dev_name,
                    dtype=dtype,
                )
                backend_selected = "stock"
            except Exception as e:
                err_msg = str(e)

        with self._state_lock:
            if loaded_model is not None and not err_msg:
                self.model = loaded_model
                self.active_backend = backend_selected
                self.status = "ready"
                self.load_error = None
            else:
                self.model = None
                self.load_error = err_msg or "Unknown TTS load error"
                self.status = "error"

    def unload(self) -> None:
        with self._state_lock:
            self.model = None
            self.status = "idle"
            self.load_error = None
            self.active_backend = "unknown"
            self.clone_cache.clear()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def abort(self) -> int:
        self._active_gen_id += 1
        return self._active_gen_id

    def iter_audio(self, segments: list[str], req: Any, is_cancelled, voice_clone_prompt: Any = None):
        effective_instruct = _resolve_effective_instruct(getattr(req, "instruct", None))
        req_temp = getattr(req, "temperature", 0.75)
        eff_temp = 0.75 if (req_temp is None or req_temp <= 0.65) else float(req_temp)
        req_top_p = getattr(req, "top_p", 0.85)
        eff_top_p = min(req_top_p if req_top_p is not None else 0.85, 0.95)
        req_rep = getattr(req, "repetition_penalty", 1.05)
        eff_rep = max(req_rep if req_rep is not None else 1.05, 1.05)
        req_max = getattr(req, "max_new_tokens", 1024)
        req_max_tokens = min(req_max if req_max is not None else 1024, 1024)
        eff_lang = getattr(req, "language", None) or "Portuguese"
        speaker = getattr(req, "speaker", None) or "kurisu"

        prev_sample = None
        for seg_idx, seg_text in enumerate(segments):
            if is_cancelled():
                return
            if seg_idx > 0:
                pause_chunk = apply_boundary_continuity(np.zeros(int(24000 * 0.05), dtype=np.float32), prev_sample)
                prev_sample = float(pause_chunk[-1])
                yield pause_chunk, 24000

            seg_max_tokens = min(req_max_tokens, estimate_segment_max_tokens(seg_text, eff_lang))
            emitted_in_seg = False

            if voice_clone_prompt is not None and hasattr(self.model, "generate_voice_clone"):
                wavs, sr = self.model.generate_voice_clone(
                    text=seg_text,
                    language=eff_lang,
                    voice_clone_prompt=voice_clone_prompt,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    max_new_tokens=seg_max_tokens,
                )
                full_audio = np.asarray(wavs[0], dtype=np.float32)
                chunk_len = int(sr * 0.64)
                for i in range(0, len(full_audio), chunk_len):
                    if is_cancelled():
                        break
                    chunk, corrupted = sanitize_audio_chunk(full_audio[i : i + chunk_len])
                    if corrupted:
                        if emitted_in_seg and len(chunk) > 0:
                            chunk = apply_boundary_continuity(chunk, prev_sample)
                            prev_sample = float(chunk[-1])
                            yield chunk, sr
                        break
                    chunk = apply_boundary_continuity(chunk, prev_sample)
                    if len(chunk) > 0:
                        prev_sample = float(chunk[-1])
                        emitted_in_seg = True
                    yield chunk, sr
            elif self.active_backend == "faster" and hasattr(self.model, "generate_custom_voice_streaming"):
                stream_gen = self.model.generate_custom_voice_streaming(
                    text=seg_text,
                    speaker=speaker,
                    language=eff_lang,
                    instruct=effective_instruct,
                    chunk_size=8,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    max_new_tokens=seg_max_tokens,
                )
                try:
                    for audio_chunk, sr, _ in stream_gen:
                        if is_cancelled():
                            break
                        chunk, corrupted = sanitize_audio_chunk(audio_chunk)
                        if corrupted:
                            if emitted_in_seg and len(chunk) > 0:
                                chunk = apply_boundary_continuity(chunk, prev_sample)
                                prev_sample = float(chunk[-1])
                                yield chunk, sr
                            break
                        chunk = apply_boundary_continuity(chunk, prev_sample)
                        if len(chunk) > 0:
                            prev_sample = float(chunk[-1])
                            emitted_in_seg = True
                        yield chunk, sr
                finally:
                    try:
                        stream_gen.close()
                    except Exception:
                        pass
            else:
                wavs, sr = self.model.generate_custom_voice(
                    text=seg_text,
                    speaker=speaker,
                    language=eff_lang,
                    instruct=effective_instruct,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    max_new_tokens=seg_max_tokens,
                )
                full_audio = np.asarray(wavs[0], dtype=np.float32)
                chunk_len = int(sr * 0.64)
                for i in range(0, len(full_audio), chunk_len):
                    if is_cancelled():
                        break
                    chunk, corrupted = sanitize_audio_chunk(full_audio[i : i + chunk_len])
                    if corrupted:
                        if emitted_in_seg and len(chunk) > 0:
                            chunk = apply_boundary_continuity(chunk, prev_sample)
                            prev_sample = float(chunk[-1])
                            yield chunk, sr
                        break
                    chunk = apply_boundary_continuity(chunk, prev_sample)
                    if len(chunk) > 0:
                        prev_sample = float(chunk[-1])
                        emitted_in_seg = True
                    yield chunk, sr
