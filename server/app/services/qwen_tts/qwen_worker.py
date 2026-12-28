import io
import os
import sys
import re
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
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

from contextlib import asynccontextmanager, ExitStack
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from typing import Optional

model = None
load_error = None
device_name = "cpu"
dtype_used = default_dtype
active_backend = "unknown"
_gpu_lock = threading.Lock()
_gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen_cuda")
_active_gen_id = 0


def _enter_torch_inference():
    """Returns a context manager for torch no_grad + inference_mode when torch is installed."""
    stack = ExitStack()
    if torch is not None:
        stack.enter_context(torch.no_grad())
        stack.enter_context(torch.inference_mode())
    return stack


RAMP_LEN = 120  # 5 ms @ 24 kHz for C0 amplitude continuity across chunk seams
ramp_weights = np.linspace(1.0, 0.0, RAMP_LEN, dtype=np.float32)
_DENSE_CODE_SYNTAX_RE = re.compile(r"://|[\\/]\S+[\\/]|[{};]|=>|::|&&|\|\||</|/>|==|!=|<=|>=|[$@\\]")


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in (text or ""))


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
    """Per-segment 12Hz codec token budget to stop missed-EOS hallucinations quickly."""
    clean = (seg_text or "").strip()
    norm_lang = (language or "Portuguese").strip().lower()
    is_cjk = norm_lang.startswith(("jap", "ja", "chi", "zh")) or bool(re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", clean))
    if is_cjk:
        return min(512, max(96, len(clean) * 6 + 48))
    return min(640, max(96, int(len(clean) * 2.2) + 48))


def sanitize_audio_chunk(chunk: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Sanitizes NaN/Inf and detects neural codec explosions (sustained clipping / extreme RMS).
    Returns (safe_chunk, is_corrupted). Normal Kurisu speech RMS is 0.033-0.215.
    """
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
        fade_len = min(240, arr.size)  # 10 ms fade-out at 24 kHz
        fade_out = np.clip(arr[:fade_len], -0.4, 0.4) * np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        return fade_out, True
    return arr, False


def apply_boundary_continuity(chunk: np.ndarray, prev_sample: Optional[float]) -> np.ndarray:
    """
    Applies a smooth C0 continuity ramp to the first 120 samples of the current chunk
    based on the last sample of the previous chunk, eliminating amplitude jumps without
    attenuating volume to zero.
    """
    if prev_sample is None or not np.isfinite(prev_sample) or abs(prev_sample) > 1.0 or len(chunk) < RAMP_LEN:
        return chunk
    smoothed = chunk.copy()
    delta = prev_sample - smoothed[0]
    smoothed[:RAMP_LEN] += delta * ramp_weights
    return smoothed


def sanitize_for_qwen(text: str, language: str = "Portuguese") -> str:
    """
    Worker-level safety sanitizer for starrydark/Makise_Kurisu_Qwen3_TTS:
    - Strips HTML comments, markdown, fenced code blocks, and emotes
    - Preserves short readable inline code spans while skipping long/symbol-dense code
    - Converts interrobangs ('?!', '!?') to '?'
    - When language is Portuguese, converts exclamation marks ('!') to '.' to prevent Japanese glottal-stop clipping
    - Strips non-lexical hesitation vocables ('Hum', 'Hmm', 'U-um', 'Uhm') in Portuguese
    - De-stutters single-letter prefixes ('Q-quem' -> 'Quem')
    - Replaces mid-sentence ellipses ('...', '…') with ', ' to prevent 2-3s silent gaps
    - Returns '' if no speakable alphanumeric/CJK character remains (never sends bare '.')
    - Ensures terminal punctuation ('.', '?', '!', '。', '？', '！') for clean EOS
    """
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
        # Drop ASCII spaces inserted when multiple CJK tags are joined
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
    """
    Sanitizes text and splits long multi-sentence paragraphs into stable sentence segments
    to prevent attention drift, volume collapse, and premature codec EOS on long texts.
    Short utterances (<= limit) remain a single segment for fluid prosody.
    """
    cleaned = sanitize_for_qwen(text, language=language)
    if not cleaned:
        return []
    is_cjk = (
        (language or "").strip().lower().startswith(("jap", "ja", "chi", "zh"))
        or bool(re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", cleaned))
    )
    # CJK carries ~2-3x more speech duration per character than PT/EN; cap CJK passes at 70 chars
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
    """
    starrydark/Makise_Kurisu_Qwen3_TTS is a 12Hz Base SFT model (spk_id=3000) not trained with
    CustomVoice instruct system prompts. Ignore instruct unless QWEN_USE_EMOTION_INSTRUCT=true.
    """
    use_instruct = os.environ.get("QWEN_USE_EMOTION_INSTRUCT", "false").lower() in ("1", "true", "yes")
    if not use_instruct:
        return None
    return (instruct or "").strip() or None


def _resolve_model_source() -> str:
    """
    Resolves the model directory with automatic upstream sync:
    1. Local override in weights/kurisu_qwen3 or Kurisu_Qwen3_TTS
    2. Hugging Face Hub latest snapshot for lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added (auto-syncs on startup)
    3. Offline fallback to local cached snapshots in ~/.cache/huggingface/hub/
    """
    model_id = os.environ.get("QWEN_MODEL_ID", "lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added")
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    server_root = os.path.abspath(os.path.join(current_file_dir, "..", "..", ".."))

    local_candidates = []
    env_weights = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip()
    if env_weights:
        local_candidates.append(os.path.join(env_weights, "qwen3"))
        local_candidates.append(os.path.join(env_weights, "kurisu_qwen3"))
    env_data = (os.environ.get("AMADEUS_DATA_DIR") or "").strip()
    if env_data:
        local_candidates.append(os.path.join(env_data, "weights", "qwen3"))
        local_candidates.append(os.path.join(env_data, "weights", "kurisu_qwen3"))
    local_candidates.extend([
        os.path.join(server_root, "weights", "qwen3"),
        os.path.join(server_root, "weights", "kurisu_qwen3"),
        os.path.join(server_root, "Kurisu_Qwen3_TTS"),
    ])

    for local_dir in local_candidates:
        if os.path.isdir(local_dir) and any(fname.endswith(".safetensors") for fname in os.listdir(local_dir)):
            print(f"[Qwen3 Worker] Found local model override: {local_dir}")
            return local_dir

    offline_or_desktop = any(
        (os.environ.get(k) or "").strip().lower() in ("1", "true", "yes")
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "AMADEUS_OFFLINE", "AMADEUS_DESKTOP")
    )
    if not offline_or_desktop:
        try:
            from huggingface_hub import snapshot_download
            cached = snapshot_download(
                model_id,
                ignore_patterns=["training_*", "eval/*", "*.pkl", "*.pickle", "*.pt", "*.pth", "*.ckpt"],
            )
            print(f"[Qwen3 Worker] Synced model snapshot from HF Hub: {cached}")
            return cached
        except Exception as e:
            print(f"[Qwen3 Worker] Online HF sync skipped ({e}), falling back to local cache...")

    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        pass

    for hub_dir in [
        os.path.expanduser(r"~/.cache/huggingface/hub/models--starrydark--Makise_Kurisu_Qwen3_TTS/snapshots"),
        os.path.expanduser(r"~/.cache/huggingface/hub/models--starrydark--Kurisu_Qwen3_TTS/snapshots"),
    ]:
        if os.path.isdir(hub_dir):
            for snap in sorted(os.listdir(hub_dir), reverse=True):
                candidate = os.path.join(hub_dir, snap)
                if any(fname.endswith(".safetensors") for fname in os.listdir(candidate)):
                    print(f"[Qwen3 Worker] Found cached snapshot fallback: {candidate}")
                    return candidate

    return model_id


def _load_model_worker():
    global model, device_name, dtype_used, load_error, active_backend
    requested_backend = os.environ.get("QWEN_BACKEND", "auto").lower()
    print(f"[Qwen3 Worker] Background thread starting model load (requested backend: '{requested_backend}')...")

    device_name = "cuda:0" if (torch is not None and torch.cuda.is_available()) else "cpu"
    if torch is not None and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        dtype_used = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype_used = default_dtype

    print(f"[Qwen3 Worker] Target device: {device_name} ({dtype_used})...")
    model_source = _resolve_model_source()
    loaded_model = None
    backend_selected = "stock"

    # 1. Attempt FasterQwen3TTS (CUDA Graphs + native streaming) if permitted
    if requested_backend in ("auto", "faster") and torch is not None and torch.cuda.is_available():
        try:
            print(f"[Qwen3 Worker] Attempting FasterQwen3TTS runtime with CUDA Graphs on '{model_source}'...")
            from faster_qwen3_tts import FasterQwen3TTS
            loaded_model = FasterQwen3TTS.from_pretrained(
                model_source,
                device=device_name,
                dtype=dtype_used,
                attn_implementation="sdpa",
                max_seq_len=1024,
            )
            if hasattr(loaded_model, "predictor_graph") and loaded_model.predictor_graph is not None:
                loaded_model.predictor_graph.temperature = 0.6
                loaded_model.predictor_graph.top_p = 0.9
                print("[Qwen3 Worker] Calibrated PredictorGraph (temperature=0.6, top_p=0.9) before warmup.")

            weights_root = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip() or os.path.join(
                os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")),
                "weights",
            )
            lora_dir = os.environ.get("QWEN_LORA_PATH") or os.path.join(
                weights_root,
                "kurisu_qwen3_ptbr_lora",
            )
            if os.path.isdir(lora_dir) and hasattr(loaded_model, "talker"):
                try:
                    from peft import PeftModel
                    print(f"[Qwen3 Worker] Merging PT-BR LoRA adapter from '{lora_dir}' before CUDA Graph capture...")
                    loaded_model.talker = PeftModel.from_pretrained(loaded_model.talker, lora_dir).merge_and_unload()
                except Exception as lora_err:
                    print(f"[Qwen3 Worker] Optional LoRA merge skipped ({lora_err}).")

            print("[Qwen3 Worker] Warming up Talker & Predictor CUDA Graphs...")
            loaded_model.warmup(prefill_len=100)

            print("[Qwen3 Worker] Priming Mimi audio decoder with disposable initial utterance...")
            try:
                with _gpu_lock, _enter_torch_inference():
                    warmup_gen = loaded_model.generate_custom_voice_streaming(
                        text="Oi.",
                        speaker="kurisu",
                        language="Portuguese",
                        instruct=None,
                        chunk_size=8,
                    )
                    for _ in warmup_gen:
                        pass
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("[Qwen3 Worker] Mimi audio decoder primed and warm! First call will achieve sub-400ms TTFA.")
            except Exception as dec_err:
                print(f"[Qwen3 Worker] Mimi audio decoder priming note: {dec_err}")

            backend_selected = "faster"
            print("[Qwen3 Worker] FasterQwen3TTS runtime successfully initialized with CUDA Graphs!")
        except Exception as fast_err:
            print(f"[Qwen3 Worker] FasterQwen3TTS init failed ({fast_err}).")
            if requested_backend == "faster":
                load_error = f"FasterQwen3TTS requested but failed: {fast_err}"
                return
            print("[Qwen3 Worker] Falling back to stock Qwen3TTSModel...")

    # 2. Stock Qwen3TTSModel fallback
    if loaded_model is None and not load_error:
        try:
            from qwen_tts import Qwen3TTSModel
            print(f"[Qwen3 Worker] Loading stock Qwen3TTSModel from '{model_source}'...")
            loaded_model = Qwen3TTSModel.from_pretrained(
                model_source,
                device_map=device_name,
                dtype=dtype_used,
            )
            backend_selected = "stock"
            print("[Qwen3 Worker] Stock Qwen3TTSModel successfully loaded and resident in GPU memory!")
        except Exception as e:
            print(f"[Qwen3 Worker] Failed to load stock model: {e}")
            import traceback
            traceback.print_exc()
            load_error = str(e)
            return

    model = loaded_model
    active_backend = backend_selected


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    # Load and capture CUDA Graphs on the dedicated _gpu_executor thread
    _gpu_executor.submit(_load_model_worker)
    yield
    print("[Qwen3 Worker] Worker shutting down cleanly; releasing VRAM.")
    model = None
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


app = FastAPI(title="Amadeus Kurisu Qwen3-TTS Worker", version="0.3.3", lifespan=lifespan)


class SynthesizeRequest(BaseModel):
    text: str
    language: Optional[str] = "Portuguese"
    speaker: Optional[str] = "kurisu"
    instruct: Optional[str] = None
    temperature: Optional[float] = 0.75
    top_p: Optional[float] = 0.85
    repetition_penalty: Optional[float] = 1.05
    max_new_tokens: Optional[int] = 2048


@app.get("/health")
async def health_check():
    vram = (
        torch.cuda.memory_allocated() / (1024**2)
        if (torch is not None and torch.cuda.is_available())
        else 0
    )
    if load_error:
        status = f"error: {load_error}"
    elif model is not None:
        status = "ready"
    else:
        status = "initializing"

    return {
        "status": status,
        "device": device_name,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "vram_allocated_mb": round(vram, 2),
        "backend": active_backend,
    }


@app.post("/abort")
async def abort_active_generation():
    """Explicitly preempts any in-flight GPU synthesis so _gpu_lock is freed immediately."""
    global _active_gen_id
    _active_gen_id += 1
    return {"status": "aborted", "active_gen_id": _active_gen_id}


def _to_pcm16(chunk: np.ndarray) -> bytes:
    safe = np.nan_to_num(np.asarray(chunk, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.clip(safe, -0.98, 0.98) * 32767).astype(np.int16).tobytes()


def _iter_audio(segments: list[str], req: SynthesizeRequest, is_cancelled):
    """Continuous audio chunk generator running inside _gpu_executor under _gpu_lock."""
    effective_instruct = _resolve_effective_instruct(req.instruct)
    eff_temp = 0.75 if (req.temperature is None or req.temperature <= 0.65) else float(req.temperature)
    eff_top_p = min(req.top_p if req.top_p is not None else 0.85, 0.95)
    eff_rep = max(req.repetition_penalty if req.repetition_penalty is not None else 1.05, 1.05)
    req_max_tokens = min(req.max_new_tokens if req.max_new_tokens is not None else 1024, 1024)
    eff_lang = req.language or "Portuguese"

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
        if active_backend == "faster" and hasattr(model, "generate_custom_voice_streaming"):
            stream_gen = model.generate_custom_voice_streaming(
                text=seg_text,
                speaker=req.speaker or "kurisu",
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
                        print(f"[Qwen3 Worker] Acoustic blast/NaN guard tripped on segment {seg_idx}; aborting segment.")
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
            wavs, sr = model.generate_custom_voice(
                text=seg_text,
                speaker=req.speaker or "kurisu",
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
                chunk, corrupted = sanitize_audio_chunk(full_audio[i:i + chunk_len])
                if corrupted:
                    print(f"[Qwen3 Worker] Acoustic blast/NaN guard tripped on segment {seg_idx}; aborting segment.")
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


@app.post("/synthesize_stream")
async def synthesize_stream(req: SynthesizeRequest):
    """
    Streams raw PCM16 mono 24kHz audio chunks in real-time using a continuous push queue on _gpu_executor.
    Overlaps GPU chunk generation with HTTP socket delivery so the GPU never stalls between chunks.
    """
    global model, _active_gen_id
    if model is None:
        raise HTTPException(status_code=503, detail="Qwen3-TTS Worker is still initializing.")

    segments = prepare_worker_segments(req.text or "", language=req.language or "Portuguese")
    if not segments:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    _active_gen_id += 1
    my_id = _active_gen_id
    cancel_ev = threading.Event()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue()

    def is_cancelled() -> bool:
        return cancel_ev.is_set() or _active_gen_id != my_id

    def produce():
        try:
            with _gpu_lock, _enter_torch_inference():
                for chunk, _ in _iter_audio(segments, req, is_cancelled):
                    loop.call_soon_threadsafe(queue.put_nowait, _to_pcm16(chunk))
        except Exception as e:
            print(f"[Qwen3 Worker] Streaming generation error: {e}")
        finally:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass

    _gpu_executor.submit(produce)

    async def pcm_body():
        try:
            while (pcm := await queue.get()) is not None:
                yield pcm
        finally:
            cancel_ev.set()

    return StreamingResponse(
        pcm_body(),
        media_type="audio/L16;rate=24000",
        headers={
            "X-Audio-Format": "pcm_s16le",
            "X-Sample-Rate": "24000",
            "X-Backend": active_backend,
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    """
    Non-streaming backwards-compatible endpoint delivering complete WAV PCM16 bytes.
    Automatically segments multi-sentence paragraphs to prevent EOS truncation and volume decay.
    """
    global model, _active_gen_id
    if model is None:
        raise HTTPException(status_code=503, detail="Qwen3-TTS Worker is still initializing.")

    segments = prepare_worker_segments(req.text or "", language=req.language or "Portuguese")
    if not segments:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    my_id = _active_gen_id

    def _run_sync():
        with _gpu_lock, _enter_torch_inference():
            pieces = []
            sr = 24000
            for chunk, chunk_sr in _iter_audio(segments, req, lambda: _active_gen_id != my_id):
                sr = chunk_sr
                pieces.append(chunk)
            if not pieces:
                return None
            full_audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            buffer = io.BytesIO()
            sf.write(buffer, full_audio, sr, format="WAV", subtype="PCM_16")
            return buffer.getvalue()

    try:
        loop = asyncio.get_running_loop()
        wav_bytes = await loop.run_in_executor(_gpu_executor, _run_sync)
        if wav_bytes is None:
            raise HTTPException(status_code=499, detail="Synthesis preempted by newer utterance.")
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"X-Backend": active_backend},
        )
    except HTTPException:
        raise
    except Exception as e:
        if torch is not None and hasattr(torch.cuda, "OutOfMemoryError") and isinstance(e, torch.cuda.OutOfMemoryError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Qwen3 Worker] CUDA Out Of Memory: {e}")
            raise HTTPException(status_code=507, detail="GPU memory insufficient for this utterance.")
        print(f"[Qwen3 Worker] Synthesis error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("QWEN_WORKER_PORT", "8005"))
    uvicorn.run(app, host="127.0.0.1", port=port)