"""1-Click Model Hub for Kokoro ONNX (trilingual CPU) and faster-whisper (local CPU STT).

Security & Windows invariants:
- Immutable hardcoded catalog (anti-SSRF: client selects only by item_id).
- Every download URL and redirect target is validated via validate_ssrf_url + host allowlist.
- Atomic .part downloads with HTTP Range resume and closed file handles before os.replace.
- In-memory ONNX / CTranslate2 handles are explicitly unloaded before deleting weights on Windows.
- Subprocess pip/uv installs strip API secret keys and pass CREATE_NO_WINDOW on Windows.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import datetime
import gc
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse
import uuid

import httpx

from app.core import config
from app.core.ssrf import validate_ssrf_url
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.local_stt import LocalSTTService
from app.services.system_probe import (
    find_uv_executable,
    get_system_probe,
    invalidate_probe_cache,
    probe_nvidia_gpu,
)

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_SECRET_ENV_KEYS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "OPENAI_COMPAT_API_KEY",
    "YOUTUBE_API_KEY",
    "HF_TOKEN",
)
_SECRET_ENV_KEY_RE = re.compile(r"(?:_API_KEYS?|_SECRET|_TOKEN|PASSWORD|PASSWD)$", re.IGNORECASE)
_MAX_RETAINED_JOBS = 24
_KWS_ZIPFORMER_EN_MAX_DOWNLOAD_BYTES = 35 * 1024 * 1024
_DEFAULT_MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB hard fallback cap for direct Model Hub files

QWEN_GPU_ITEM_ID = "qwen3-tts-gpu"
LIPSYNC_2D_ITEM_ID = "lipsync_2d"
DEPTH_ANYTHING_ITEM_ID = "depth_anything_v2_small"
CALLABLE_LIPSYNC_ITEM_ID = "callable_lipsync_tiny"
WAV2ARKIT_CPU_ITEM_ID = "wav2arkit_cpu"
FACE3D_LAM_ITEM_ID = "face3d_lam"
OPENANI_ITEM_ID = "openani_1"
RAPIDOCR_PPOCRV5_ITEM_ID = "rapidocr_ppocrv5"
CAMERA_LOCAL_TELEMETRY_ITEM_ID = "camera_local_telemetry"
MULTILINGUAL_E5_ITEM_ID = "multilingual_e5_small"
HS_RERANK_1_ITEM_ID = "hs_rerank_1"
PARAKEET_TDT_V3_ITEM_ID = "parakeet_tdt_v3_int8"
MOONSHINE_BASE_EN_ITEM_ID = "moonshine_base_en_int8"
KWS_ZIPFORMER_EN_ITEM_ID = "kws_zipformer_en_int8"
POCKET_TTS_EN_ITEM_ID = "pocket_tts_en_int8"
DUPLEX_TURN_NANO_ITEM_ID = "duplex_turn_nano"
DUPLEX_TURN_SMALL_ITEM_ID = "duplex_turn_small"
_E5_SMALL_COMMIT = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
_E5_SMALL_HF_BASE = f"https://huggingface.co/Xenova/multilingual-e5-small/resolve/{_E5_SMALL_COMMIT}"
_HS_RERANK_1_COMMIT = "6bc7caf42bfcd5873ed76309cd0785cb1f550f51"
_HS_RERANK_1_HF_BASE = f"https://huggingface.co/hindsight-ai/hs-rerank-1/resolve/{_HS_RERANK_1_COMMIT}"
_PARAKEET_TDT_V3_COMMIT = "1b9656b62082e659d631466eedad15e7fa75b2e0"
_PARAKEET_TDT_V3_HF_BASE = (
    f"https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/{_PARAKEET_TDT_V3_COMMIT}"
)
_MOONSHINE_BASE_EN_COMMIT = "052b0798ad1bf046a140fdd4efcd9426530fa3f5"
_MOONSHINE_BASE_EN_HF_BASE = (
    f"https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8/resolve/{_MOONSHINE_BASE_EN_COMMIT}"
)
_POCKET_TTS_EN_COMMIT = "4145e1e8ec6c81dc73a28641c6ab031ab57ea5b3"
_POCKET_TTS_EN_HF_BASE = (
    f"https://huggingface.co/csukuangfj2/sherpa-onnx-pocket-tts-int8-2026-01-26/resolve/{_POCKET_TTS_EN_COMMIT}"
)
_DUPLEX_TURN_NANO_COMMIT = "9083f0c1e10cd5409970276155f318883be490cc"
_DUPLEX_TURN_NANO_HF_BASE = (
    f"https://huggingface.co/neilonix88/DuplexTurn/resolve/{_DUPLEX_TURN_NANO_COMMIT}"
)
_WHISPER_SMALL_COMMIT = "536b0662742c02347bc0e980a01041f333bce120"
_WHISPER_SMALL_HF_BASE = f"https://huggingface.co/Systran/faster-whisper-small/resolve/{_WHISPER_SMALL_COMMIT}"
_RAPIDOCR_COMMIT = "1cfba2e90fc938db55889873735088de210cc173"
_RAPIDOCR_HF_BASE = f"https://huggingface.co/SWHL/RapidOCR/resolve/{_RAPIDOCR_COMMIT}"
_LIPSYNC_2D_COMMIT = "ab2160dd6fbb0886c6adee1d1fae6ef0d524ca8f"
_DEPTH_ANYTHING_COMMIT = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
_YUNET_COMMIT = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
_OPENANI_COMMIT = "8e2d10e43d4991cb364c48a1cedb2f8d77518f3b"
_OPENANI_HF_BASE = f"https://huggingface.co/howdeploy/OpenANI-1/resolve/{_OPENANI_COMMIT}"
_WAV2ARKIT_CPU_COMMIT = "48b7d27a147d4dfcce4c8225b11209ce4cd76e05"
_WAV2ARKIT_CPU_HF_BASE = f"https://huggingface.co/myned-ai/wav2arkit_cpu/resolve/{_WAV2ARKIT_CPU_COMMIT}"
_FACE3D_LAM_COMMIT = "0fe5f4dbb283ec7d9c01688681e6e4b6ac314858"
_FACE3D_LAM_HF_BASE = f"https://huggingface.co/3DAIGC/LAM_audio2exp/resolve/{_FACE3D_LAM_COMMIT}"
_FACE3D_LAM_ARCHIVE_SHA256 = "0877f419b1b7b6856479b743b71625ad478f97434404e91288f9f0d6d516b97a"
_OPENANI_SELFTEST_SCRIPT = (
    "import json, numpy, scipy, torch; "
    "print(json.dumps({"
    "'torch_version': getattr(torch, '__version__', ''), "
    "'cuda_available': bool(torch.cuda.is_available()), "
    "'cuda_version': str(getattr(torch.version, 'cuda', None) or ''), "
    "'numpy_version': getattr(numpy, '__version__', ''), "
    "'scipy_version': getattr(scipy, '__version__', '')"
    "}))"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_KWS_ZIPFORMER_EN_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)
_KWS_ZIPFORMER_EN_ARCHIVE_SHA256 = "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"
_KWS_ZIPFORMER_EN_MAX_EXTRACTED_BYTES = 25 * 1024 * 1024
_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
_KWS_ZIPFORMER_EN_EXTRACT_ALLOWLIST: Dict[str, Tuple[str, str]] = {
    f"{_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX}/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": (
        "encoder.int8.onnx",
        "1e721676515bcd42a186979733981213c66c80db680e1cc582dfedf3be76e678",
    ),
    f"{_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX}/decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": (
        "decoder.int8.onnx",
        "e40ff43297abe815e8898494c17e71bba2152d9d40fa3eb803f75d0f7533329a",
    ),
    f"{_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX}/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx": (
        "joiner.int8.onnx",
        "eae9da0c7e1e6c6a3f4cc42d167899c388f6c6701b94cb96320e4f55df79624c",
    ),
    f"{_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX}/tokens.txt": (
        "tokens.txt",
        "fd2ded4050a55d2b1578870ba8697d02371980217806b7558bd0a5cc60f3ba53",
    ),
}
_KWS_ZIPFORMER_EN_BPE_MODEL_MEMBER = f"{_KWS_ZIPFORMER_EN_ARCHIVE_PREFIX}/bpe.model"
_KWS_ZIPFORMER_EN_BPE_MODEL_SHA256 = "c8a2a0129c4ab8e463164c142f82d25649661b122c8cd0b7aab5c9e80b90ad24"
_KWS_ZIPFORMER_EN_REQUIRED_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
    "bpe.vocab",
)
_CALLABLE_LIPSYNC_COMMIT = "08a9b3c6e31ee67f2362f2c4afc4666133f44c82"
_CALLABLE_LIPSYNC_RAW_BASE = (
    f"https://raw.githubusercontent.com/callabledev/callable-lipsync/{_CALLABLE_LIPSYNC_COMMIT}/models"
)
_SAFE_ASSET_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
DEFAULT_QWEN_MODEL_ID = "lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added"
DEFAULT_QWEN_MODEL_COMMIT = "cbeb449291d54f2b6b7cf90836e33869449baa5e"
QWEN_MIN_FREE_MB = 10240
QWEN_REPAIR_MIN_FREE_MB = 6144
QWEN_MIN_VRAM_MB = 4000
QWEN_RECOMMENDED_VRAM_MB = 6000
_SAFE_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

# ADR-08 Zero-pickle allowlist & explicit non-OSI / non-commercial blocklist
ALLOWED_WEIGHT_EXTENSIONS = frozenset({".onnx", ".safetensors", ".gguf", ".tflite", ".task", ".qvoice", ".bin", ".json", ".txt", ".vocab", ".wav"})
_PINNED_SAFE_TAR_FILENAMES = frozenset({"lam_audio2exp_streaming.tar"})
BLOCKED_PICKLE_EXTENSIONS = frozenset({".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib"})
BLOCKED_SUPPLY_CHAIN_TOKENS = (
    "rapidocrlite",
    "rapidocr_lite",
    "kittentts",
    "soulx-flashhead",
    "ten-framework",
    "ten_vad",
    "livekit-turn",
    "qwen2.5-vl-3b",
    "gemma-3",
    "gemma3",
    "fastvlm",
    "hsemotion",
    "emotiefflib",
    "insightface",
    "buffalo_l",
    "antelopev2",
    "moonshine-tiny-ja",
    "moonshine-base-ja",
    "moonshine-tiny-zh",
    "moonshine-base-zh",
    "moonshine-tiny-ko",
    "moonshine-community",
    "sensevoice",
    "sense-voice",
)

_ALLOWED_EXACT_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "hf.co",
    "storage.googleapis.com",
})
_ALLOWED_HOST_SUFFIXES = (
    ".githubusercontent.com",
    ".huggingface.co",
    ".hf.co",
)
_STORAGE_GOOGLEAPIS_ALLOWED_PREFIXES = ("/mediapipe-models/",)


@dataclass(frozen=True)
class HubDownloadFile:
    url: str
    rel_dest: str  # relative to WEIGHTS_DIR
    sha256: Optional[str] = None


@dataclass(frozen=True)
class HubCatalogItem:
    id: str
    tier: str  # "tts" | "stt" | "avatar" | "vision"
    size_mb: int
    languages: Tuple[str, ...]
    weight_subdir: str
    files: Tuple[HubDownloadFile, ...] = ()
    core_pip_packages: Tuple[str, ...] = ()
    no_deps_pip_packages: Tuple[str, ...] = ()
    whisper_model_size: Optional[str] = None
    requires_gpu: bool = False
    min_free_mb: Optional[int] = None
    min_vram_mb: Optional[int] = None
    recommended_vram_mb: Optional[int] = None


# Immutable hardcoded catalog (anti-SSRF: client can only select by item_id)
MODEL_HUB_CATALOG: Dict[str, HubCatalogItem] = {
    "kokoro_onnx": HubCatalogItem(
        id="kokoro_onnx",
        tier="tts",
        size_mb=310,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="kokoro_onnx",
        files=(
            HubDownloadFile(
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
                rel_dest="kokoro_onnx/kokoro-v1.0.onnx",
                sha256="7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
            ),
            HubDownloadFile(
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
                rel_dest="kokoro_onnx/voices-v1.0.bin",
                sha256="bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
            ),
        ),
        core_pip_packages=("kokoro-onnx", "espeakng-loader"),
    ),
    POCKET_TTS_EN_ITEM_ID: HubCatalogItem(
        id=POCKET_TTS_EN_ITEM_ID,
        tier="tts",
        size_mb=191,
        languages=("en",),
        weight_subdir="tts/pocket-tts-en-int8",
        requires_gpu=False,
        core_pip_packages=("sherpa-onnx",),
        files=(
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/lm_flow.int8.onnx",
                rel_dest="tts/pocket-tts-en-int8/lm_flow.int8.onnx",
                sha256="8d627d235c44a597da908e1085ebe241cbbe358964c502c5a5063d18851a5529",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/lm_main.int8.onnx",
                rel_dest="tts/pocket-tts-en-int8/lm_main.int8.onnx",
                sha256="bfc0c7e7e3d72864fa3bb2ee499f62f21ddc1474b885f5f3ca570f8be73e787e",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/encoder.onnx",
                rel_dest="tts/pocket-tts-en-int8/encoder.onnx",
                sha256="e8f2f6d301ffb96e398b138a7dc6d3038622d236044636b73d920bab85890260",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/decoder.int8.onnx",
                rel_dest="tts/pocket-tts-en-int8/decoder.int8.onnx",
                sha256="12b0857402d31aead94df19d6783b4350d1f740e811f3a3202c70ad89ae11eea",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/text_conditioner.onnx",
                rel_dest="tts/pocket-tts-en-int8/text_conditioner.onnx",
                sha256="0b84e837d7bfaf2c896627b03e3f080320309f37f4fc7df7698c644f7ba5e6b1",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/vocab.json",
                rel_dest="tts/pocket-tts-en-int8/vocab.json",
                sha256="6fb646346cf931016f70c4921aab0900ce7a304b893cb02135c74e294abfea01",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/token_scores.json",
                rel_dest="tts/pocket-tts-en-int8/token_scores.json",
                sha256="5be2f278caf9b9800741f0fd82bff677f4943ec764c356f907213434b622d958",
            ),
            HubDownloadFile(
                url=f"{_POCKET_TTS_EN_HF_BASE}/test_wavs/bria.wav",
                rel_dest="tts/pocket-tts-en-int8/default_voice_bria.wav",
                sha256="4ff24b228cd0e44e9174689ce5c4aa8c00a570554aed39044cb76d9640e6896d",
            ),
        ),
    ),
    QWEN_GPU_ITEM_ID: HubCatalogItem(
        id=QWEN_GPU_ITEM_ID,
        tier="tts",
        size_mb=9500,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="qwen3",
        requires_gpu=True,
        min_free_mb=QWEN_MIN_FREE_MB,
        min_vram_mb=QWEN_MIN_VRAM_MB,
        recommended_vram_mb=QWEN_RECOMMENDED_VRAM_MB,
    ),
    PARAKEET_TDT_V3_ITEM_ID: HubCatalogItem(
        id=PARAKEET_TDT_V3_ITEM_ID,
        tier="stt",
        size_mb=642,
        languages=("pt", "en"),
        weight_subdir="stt/parakeet-tdt-0.6b-v3-int8",
        requires_gpu=False,
        core_pip_packages=("sherpa-onnx",),
        files=(
            HubDownloadFile(
                url=f"{_PARAKEET_TDT_V3_HF_BASE}/encoder.int8.onnx",
                rel_dest="stt/parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx",
                sha256="75746d7d8c3c386eb12e4a853f97bc821c577f2635aba078777ed3466c5dfd2f",
            ),
            HubDownloadFile(
                url=f"{_PARAKEET_TDT_V3_HF_BASE}/decoder.int8.onnx",
                rel_dest="stt/parakeet-tdt-0.6b-v3-int8/decoder.int8.onnx",
                sha256="0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
            ),
            HubDownloadFile(
                url=f"{_PARAKEET_TDT_V3_HF_BASE}/joiner.int8.onnx",
                rel_dest="stt/parakeet-tdt-0.6b-v3-int8/joiner.int8.onnx",
                sha256="cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
            ),
            HubDownloadFile(
                url=f"{_PARAKEET_TDT_V3_HF_BASE}/tokens.txt",
                rel_dest="stt/parakeet-tdt-0.6b-v3-int8/tokens.txt",
                sha256="d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            ),
        ),
    ),
    MOONSHINE_BASE_EN_ITEM_ID: HubCatalogItem(
        id=MOONSHINE_BASE_EN_ITEM_ID,
        tier="stt",
        size_mb=274,
        languages=("en",),
        weight_subdir="stt/moonshine-base-en-int8",
        requires_gpu=False,
        core_pip_packages=("sherpa-onnx",),
        files=(
            HubDownloadFile(
                url=f"{_MOONSHINE_BASE_EN_HF_BASE}/preprocess.onnx",
                rel_dest="stt/moonshine-base-en-int8/preprocess.onnx",
                sha256="ffa630d395c5ccf76f5d4954be5b882df76aaf6491519ec01fd82ea7a3819fb2",
            ),
            HubDownloadFile(
                url=f"{_MOONSHINE_BASE_EN_HF_BASE}/encode.int8.onnx",
                rel_dest="stt/moonshine-base-en-int8/encode.int8.onnx",
                sha256="7e38770f776f2e5583a53b052936005df2ba5c833d7e09c2a5fd796b94bf73e2",
            ),
            HubDownloadFile(
                url=f"{_MOONSHINE_BASE_EN_HF_BASE}/uncached_decode.int8.onnx",
                rel_dest="stt/moonshine-base-en-int8/uncached_decode.int8.onnx",
                sha256="c01f4b35093bcac20d352d23a75a539e772964579f9d024a90e5e6f09cae9987",
            ),
            HubDownloadFile(
                url=f"{_MOONSHINE_BASE_EN_HF_BASE}/cached_decode.int8.onnx",
                rel_dest="stt/moonshine-base-en-int8/cached_decode.int8.onnx",
                sha256="2db74e51cedf64a8b1be3c8192e0bb5e4923af0e90bd9e87f8e8771873f8ea03",
            ),
            HubDownloadFile(
                url=f"{_MOONSHINE_BASE_EN_HF_BASE}/tokens.txt",
                rel_dest="stt/moonshine-base-en-int8/tokens.txt",
                sha256="1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea",
            ),
        ),
    ),
    KWS_ZIPFORMER_EN_ITEM_ID: HubCatalogItem(
        id=KWS_ZIPFORMER_EN_ITEM_ID,
        tier="stt",
        size_mb=18,
        languages=("en", "pt"),
        weight_subdir="kws/zipformer-gigaspeech-en-int8",
        requires_gpu=False,
        core_pip_packages=("sherpa-onnx",),
    ),
    DUPLEX_TURN_NANO_ITEM_ID: HubCatalogItem(
        id=DUPLEX_TURN_NANO_ITEM_ID,
        tier="stt",
        size_mb=21,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="duplex_turn",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"{_DUPLEX_TURN_NANO_HF_BASE}/weights/duplexturn-nano/onnx/duplexturn_nano_eou_int8.onnx",
                rel_dest="duplex_turn/duplexturn_nano_eou_int8.onnx",
                sha256="79acaf5c7fce52cdb8250d1b03824da8ede0d08c3f0e35a65383a8eea9bacefd",
            ),
        ),
    ),
    DUPLEX_TURN_SMALL_ITEM_ID: HubCatalogItem(
        id=DUPLEX_TURN_SMALL_ITEM_ID,
        tier="stt",
        size_mb=1530,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="duplex_turn_small",
        requires_gpu=True,
        min_vram_mb=16000,
        recommended_vram_mb=16000,
        min_free_mb=2000,
        files=(
            HubDownloadFile(
                url=f"{_DUPLEX_TURN_NANO_HF_BASE}/weights/duplexturn-small-v2.1/model.safetensors",
                rel_dest="duplex_turn_small/duplexturn_small_v21.safetensors",
                sha256="698581a3fe415fc7b476a1d051e0495f29d194dc90c55316ca2e163c2cc63b4b",
            ),
        ),
    ),
    "whisper_local": HubCatalogItem(
        id="whisper_local",
        tier="stt",
        size_mb=465,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="faster_whisper",
        core_pip_packages=("faster-whisper",),
        files=(
            HubDownloadFile(
                url=f"{_WHISPER_SMALL_HF_BASE}/config.json",
                rel_dest="faster_whisper/small/config.json",
                sha256="b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
            ),
            HubDownloadFile(
                url=f"{_WHISPER_SMALL_HF_BASE}/model.bin",
                rel_dest="faster_whisper/small/model.bin",
                sha256="3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
            ),
            HubDownloadFile(
                url=f"{_WHISPER_SMALL_HF_BASE}/tokenizer.json",
                rel_dest="faster_whisper/small/tokenizer.json",
                sha256="fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
            ),
            HubDownloadFile(
                url=f"{_WHISPER_SMALL_HF_BASE}/vocabulary.txt",
                rel_dest="faster_whisper/small/vocabulary.txt",
                sha256="34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
            ),
        ),
    ),
    LIPSYNC_2D_ITEM_ID: HubCatalogItem(
        id=LIPSYNC_2D_ITEM_ID,
        tier="avatar",
        size_mb=7,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="lipsync_2d",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"https://huggingface.co/Lumonopolis/lipsync-2d/resolve/{_LIPSYNC_2D_COMMIT}/onnx/lipsync_student_streaming_fp16.onnx",
                rel_dest="lipsync_2d/lipsync_student_streaming_fp16.onnx",
                sha256="75335eb2742a322f89c31a4c7e3a12b18b53b288bd31a9afdb3909c08d01ed28",
            ),
        ),
    ),
    DEPTH_ANYTHING_ITEM_ID: HubCatalogItem(
        id=DEPTH_ANYTHING_ITEM_ID,
        tier="avatar",
        size_mb=26,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="depth_anything_v2_small",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/{_DEPTH_ANYTHING_COMMIT}/onnx/model_quantized.onnx",
                rel_dest="depth_anything_v2_small/model_quantized.onnx",
                sha256="fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
            ),
        ),
    ),
    CALLABLE_LIPSYNC_ITEM_ID: HubCatalogItem(
        id=CALLABLE_LIPSYNC_ITEM_ID,
        tier="avatar",
        size_mb=18,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="callable_lipsync",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/arkit/arkit.bin",
                rel_dest="callable_lipsync/arkit/arkit.bin",
                sha256="0ee5604ae982349cef02995946d87f9fa4f88adc8344980003255d5c0cba4745",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/arkit/arkit.json",
                rel_dest="callable_lipsync/arkit/arkit.json",
                sha256="c12ef8d4ffd529045bc9c5e2be4a2a14e39dfe41ba45bec220d97138c6a0c211",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/aud.onnx",
                rel_dest="callable_lipsync/tiny/aud.onnx",
                sha256="eeac98ab92be9b3ee81e1f388d1729ccf8ea12641c812e58948f5280ee59519e",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/ctx.onnx",
                rel_dest="callable_lipsync/tiny/ctx.onnx",
                sha256="1dc07db3736feb4c90d31bd05b32e484b486004e31212190d482601dfd6b57b4",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/digit.onnx",
                rel_dest="callable_lipsync/tiny/digit.onnx",
                sha256="ec88800e03c5b8796f1b5f2520c69b2a6fc236154a4f739b33c3f94c28e67a81",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/face.onnx",
                rel_dest="callable_lipsync/tiny/face.onnx",
                sha256="0c587f823ba99485386acc8616594fea0a9e23bc70510d80238ddb6a06dfe9fc",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/fe.onnx",
                rel_dest="callable_lipsync/tiny/fe.onnx",
                sha256="173c9991b2fa6c4c6391849885df2fe20ae74ec66333d7640d27dffef4eab824",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/gru.onnx",
                rel_dest="callable_lipsync/tiny/gru.onnx",
                sha256="eaf463ca3a7bab7cdaf7ff2da0aaf906c1f8bf6f4462748db1fceba7368bf6af",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/head.onnx",
                rel_dest="callable_lipsync/tiny/head.onnx",
                sha256="b6b269d9b23808fbf02c2ad81ce343478273fed5f281d16bb88c4c5ba74287cf",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/meta.json",
                rel_dest="callable_lipsync/tiny/meta.json",
                sha256="05467b304975d3e515ab08d15dd4a64b4c8b5cc3f71eb3eed281d2dd0d223027",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/open.onnx",
                rel_dest="callable_lipsync/tiny/open.onnx",
                sha256="c995545a4183a16f8050c0b76fb525a277ce25716e33394db85186a27768c2bf",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/s0.onnx",
                rel_dest="callable_lipsync/tiny/s0.onnx",
                sha256="9e4b9f10797699b9d8716d723b9b8c0782b7f3274a08372d2e18ee91269c102e",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/s1.onnx",
                rel_dest="callable_lipsync/tiny/s1.onnx",
                sha256="a36d1801ac9c97698a214b8e1d51c093621e1d0ff3a1967dac956368c9cbed5b",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t0.onnx",
                rel_dest="callable_lipsync/tiny/t0.onnx",
                sha256="8a43ff199b5f4a1c74e3669e8f0bd753d5d9f95b5333f374cfb7730ad36df5d2",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t1.onnx",
                rel_dest="callable_lipsync/tiny/t1.onnx",
                sha256="187ad3f4635efb4dbb9fd6c5f4c0536a979ae13b51f6ff85d359eeec06fcbc2d",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t2.onnx",
                rel_dest="callable_lipsync/tiny/t2.onnx",
                sha256="97c71740b26a0e4f1b9b633855a9fbf620448f73c65d9d14ba5e0262f711da36",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t3.onnx",
                rel_dest="callable_lipsync/tiny/t3.onnx",
                sha256="2ed682599f486a446404d9102f25ed5eff17235560cbe066e9cbfd42faa0abbf",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t4.onnx",
                rel_dest="callable_lipsync/tiny/t4.onnx",
                sha256="08aec1891a4c268bcab1e408c8ce333a29e5903b482f9bef4f4eec9dbaddc170",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/t5.onnx",
                rel_dest="callable_lipsync/tiny/t5.onnx",
                sha256="2724ca4ef09db798df2e59a2f67d7edd26c2216a08acd7cf4199038c3969a5b6",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/tables.bin",
                rel_dest="callable_lipsync/tiny/tables.bin",
                sha256="ebe246c3052bb1ae78dc6032db0933d374b6daa3aef1aec903b3198ebe68f94b",
            ),
            HubDownloadFile(
                url=f"{_CALLABLE_LIPSYNC_RAW_BASE}/tiny/vqdec.onnx",
                rel_dest="callable_lipsync/tiny/vqdec.onnx",
                sha256="71cc57546afe0e906adf23ac254b236a1a469445a377cf5624ba9df9bacc9527",
            ),
        ),
    ),
    WAV2ARKIT_CPU_ITEM_ID: HubCatalogItem(
        id=WAV2ARKIT_CPU_ITEM_ID,
        tier="avatar",
        size_mb=404,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="wav2arkit_cpu",
        requires_gpu=False,
        min_free_mb=600,
        files=(
            HubDownloadFile(
                url=f"{_WAV2ARKIT_CPU_HF_BASE}/wav2arkit_cpu.onnx",
                rel_dest="wav2arkit_cpu/wav2arkit_cpu.onnx",
                sha256="cdecbfad3915dd20b2f0718942d0b8894b2ee11edcc5a9a9da45d29a46af2ed9",
            ),
            HubDownloadFile(
                url=f"{_WAV2ARKIT_CPU_HF_BASE}/wav2arkit_cpu.onnx.data",
                rel_dest="wav2arkit_cpu/wav2arkit_cpu.onnx.data",
                sha256="c0f0364673c6e50be126b193e2b56809c16ac6bee4805aea9b8251ce53429bf8",
            ),
            HubDownloadFile(
                url=f"{_WAV2ARKIT_CPU_HF_BASE}/config.json",
                rel_dest="wav2arkit_cpu/config.json",
                sha256="281cdabf83258d3bbb4954452e55e9c68abe579e130de107d2b16b10a6320151",
            ),
        ),
    ),
    FACE3D_LAM_ITEM_ID: HubCatalogItem(
        id=FACE3D_LAM_ITEM_ID,
        tier="avatar",
        size_mb=390,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="face3d_lam",
        requires_gpu=True,
        min_free_mb=900,
        files=(
            HubDownloadFile(
                url=f"{_FACE3D_LAM_HF_BASE}/LAM_audio2exp_streaming.tar",
                rel_dest="face3d_lam/LAM_audio2exp_streaming.tar",
                sha256=_FACE3D_LAM_ARCHIVE_SHA256,
            ),
        ),
    ),
    OPENANI_ITEM_ID: HubCatalogItem(
        id=OPENANI_ITEM_ID,
        tier="avatar",
        size_mb=140,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="openani_1",
        requires_gpu=False,
        min_free_mb=600,
        files=(
            HubDownloadFile(
                url=f"{_OPENANI_HF_BASE}/openani-1-body.safetensors",
                rel_dest="openani_1/openani-1-body.safetensors",
                sha256="9a330733a98e15427b430688c38ff455b664f8596bc8fffde66400d9f8a0cb9d",
            ),
            HubDownloadFile(
                url=f"{_OPENANI_HF_BASE}/openani-1-face.safetensors",
                rel_dest="openani_1/openani-1-face.safetensors",
                sha256="39acb93f580b53bbc3a4aee5ab0da9f5581f546c28b16de183697d751866b43c",
            ),
        ),
    ),
    RAPIDOCR_PPOCRV5_ITEM_ID: HubCatalogItem(
        id=RAPIDOCR_PPOCRV5_ITEM_ID,
        tier="vision",
        size_mb=20,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="rapidocr_ppocrv5",
        requires_gpu=False,
        core_pip_packages=("rapidocr",),
        files=(
            HubDownloadFile(
                url=f"{_RAPIDOCR_HF_BASE}/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
                rel_dest="rapidocr_ppocrv5/ch_PP-OCRv4_det_infer.onnx",
                sha256="d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
            ),
            HubDownloadFile(
                url=f"{_RAPIDOCR_HF_BASE}/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
                rel_dest="rapidocr_ppocrv5/ch_PP-OCRv4_rec_infer.onnx",
                sha256="48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
            ),
            HubDownloadFile(
                url=f"{_RAPIDOCR_HF_BASE}/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
                rel_dest="rapidocr_ppocrv5/ch_ppocr_mobile_v2.0_cls_infer.onnx",
                sha256="e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
            ),
        ),
    ),
    CAMERA_LOCAL_TELEMETRY_ITEM_ID: HubCatalogItem(
        id=CAMERA_LOCAL_TELEMETRY_ITEM_ID,
        tier="vision",
        size_mb=95,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="camera_local_telemetry",
        requires_gpu=False,
        core_pip_packages=("opencv-python-headless", "absl-py", "flatbuffers", "certifi", "matplotlib"),
        no_deps_pip_packages=("mediapipe",),
        files=(
            HubDownloadFile(
                url=f"https://huggingface.co/opencv/face_detection_yunet/resolve/{_YUNET_COMMIT}/face_detection_yunet_2023mar.onnx",
                rel_dest="camera_local_telemetry/face_detection_yunet_2023mar.onnx",
                sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            ),
            HubDownloadFile(
                url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                rel_dest="camera_local_telemetry/face_landmarker.task",
                sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            ),
        ),
    ),
    MULTILINGUAL_E5_ITEM_ID: HubCatalogItem(
        id=MULTILINGUAL_E5_ITEM_ID,
        tier="memory",
        size_mb=135,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="embeddings/multilingual-e5-small",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"{_E5_SMALL_HF_BASE}/onnx/model_quantized.onnx",
                rel_dest="embeddings/multilingual-e5-small/model_quantized.onnx",
                sha256="f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
            ),
            HubDownloadFile(
                url=f"{_E5_SMALL_HF_BASE}/tokenizer.json",
                rel_dest="embeddings/multilingual-e5-small/tokenizer.json",
                sha256="0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            ),
        ),
    ),
    HS_RERANK_1_ITEM_ID: HubCatalogItem(
        id=HS_RERANK_1_ITEM_ID,
        tier="memory",
        size_mb=186,
        languages=("pt", "en", "ja", "zh"),
        weight_subdir="reranker/hs-rerank-1",
        requires_gpu=False,
        files=(
            HubDownloadFile(
                url=f"{_HS_RERANK_1_HF_BASE}/onnx/model.onnx",
                rel_dest="reranker/hs-rerank-1/model.onnx",
                sha256="c866580692c6bf274b11ca622db4329f4cbfd6f08f96af964badc31d748ef243",
            ),
            HubDownloadFile(
                url=f"{_HS_RERANK_1_HF_BASE}/tokenizer.json",
                rel_dest="reranker/hs-rerank-1/tokenizer.json",
                sha256="609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
            ),
        ),
    ),
}


@dataclass
class HubJob:
    job_id: str
    item_id: str
    stage: str = "queued"
    percent: int = 0
    downloaded_mb: float = 0.0
    total_mb: float = 0.0
    eta_s: Optional[int] = None
    message: str = ""
    done: bool = False
    cancelled: bool = False
    error: Optional[str] = None
    updated_at: float = field(default_factory=time.monotonic)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)


_jobs: Dict[str, HubJob] = {}
_jobs_lock = threading.Lock()


def serialize_hub_job(job: HubJob) -> Dict[str, Any]:
    """Serializes a HubJob for catalog snapshots and SSE progress replay."""
    if job.cancelled:
        status = "cancelled"
    elif job.error:
        status = "error"
    elif job.done:
        status = "done"
    elif job.stage == "queued":
        status = "queued"
    else:
        status = "running"

    return {
        "job_id": job.job_id,
        "item_id": job.item_id,
        "status": status,
        "stage": job.stage,
        "progress": job.percent,
        "percent": job.percent,
        "downloaded_mb": job.downloaded_mb,
        "total_mb": job.total_mb,
        "eta_s": job.eta_s,
        "message": job.message,
        "done": job.done,
        "cancelled": job.cancelled,
        "error": job.error,
    }


def get_active_jobs_by_item() -> Dict[str, Dict[str, Any]]:
    """Returns serialized snapshots of all non-finished Model Hub jobs keyed by item_id."""
    with _jobs_lock:
        return {
            job.item_id: serialize_hub_job(job)
            for job in _jobs.values()
            if not job.done
        }


def _invalidate_runtime_import_caches() -> None:
    """Refreshes Python import finders and vision runtime availability caches after pip install."""
    importlib.invalidate_caches()
    for path_key, finder in list(sys.path_importer_cache.items()):
        if finder is None:
            sys.path_importer_cache.pop(path_key, None)
        elif hasattr(finder, "invalidate_caches"):
            try:
                finder.invalidate_caches()
            except Exception:
                pass
    try:
        from app.services.vision.ocr_service import ocr_service
        ocr_service.reset_availability_cache()
    except Exception:
        pass
    try:
        from app.services.vision.camera_worker import reset_camera_availability_cache
        reset_camera_availability_cache()
    except Exception:
        pass
    invalidate_probe_cache()


def sanitize_subprocess_env(
    base_env: Optional[Dict[str, str]] = None,
    *,
    keep_hf_token: bool = False,
) -> Dict[str, str]:
    """Strips API keys, secrets, tokens, and passwords before spawning pip/uv/worker subprocesses."""
    src = base_env if base_env is not None else os.environ
    env = dict(src)
    for key in list(env.keys()):
        upper = key.upper()
        if keep_hf_token and upper == "HF_TOKEN":
            continue
        if upper in _SECRET_ENV_KEYS or _SECRET_ENV_KEY_RE.search(upper):
            env.pop(key, None)
    return env


def _sanitized_subprocess_env(*, keep_hf_token: bool = False) -> Dict[str, str]:
    return sanitize_subprocess_env(keep_hf_token=keep_hf_token)


def _is_allowed_hub_host(host: str) -> bool:
    norm = (host or "").strip().lower().rstrip(".")
    if not norm:
        return False
    if norm in _ALLOWED_EXACT_HOSTS:
        return True
    return any(norm.endswith(sfx) for sfx in _ALLOWED_HOST_SUFFIXES)


def validate_weight_filename_safe(dest_or_name: str) -> None:
    """Enforces ADR-08 zero-pickle extension policy and non-OSI supply-chain blocklist."""
    low = str(dest_or_name or "").strip().lower()
    for tok in BLOCKED_SUPPLY_CHAIN_TOKENS:
        if tok in low:
            raise ValueError(f"Blocked non-OSI / restricted artifact '{dest_or_name}' (matched '{tok}').")
    if low.endswith(".onnx.data") or Path(low).name in _PINNED_SAFE_TAR_FILENAMES:
        return
    ext = Path(low).suffix
    if ext in BLOCKED_PICKLE_EXTENSIONS or (ext and ext not in ALLOWED_WEIGHT_EXTENSIONS):
        raise ValueError(f"Unsafe or disallowed model file extension '{ext}' (zero-pickle policy).")


def _resolve_hf_mirror_url(url: str, *, expected_sha256: Optional[str]) -> Tuple[str, Optional[str]]:
    """Rewrites huggingface.co URLs to optional HF_ENDPOINT mirror ONLY with HTTPS + SSRF + mandatory SHA-256."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    env_mirror = (os.environ.get("HF_ENDPOINT") or "").strip()
    mirror_raw = env_mirror if env_mirror else (config.get_hf_endpoint() or "")
    if not mirror_raw or host not in ("huggingface.co", "hf.co"):
        return url, None

    if not (expected_sha256 or "").strip():
        raise ValueError("HF_ENDPOINT mirror requires a pinned SHA-256 hash (fail-closed ADR-08 policy).")
    safe_mirror = config.validate_hf_mirror_endpoint(mirror_raw)
    mirror_host = (urlparse(safe_mirror).hostname or "").lower().rstrip(".")
    rewritten = f"{safe_mirror}{parsed.path}"
    if parsed.query:
        rewritten = f"{rewritten}?{parsed.query}"
    return rewritten, mirror_host


def validate_hub_download_url(url: str, *, extra_allowed_host: Optional[str] = None) -> str:
    """Validates HTTPS, non-private SSRF safety, and strict model-hosting allowlist."""
    ok, result = validate_ssrf_url(url, allow_http_local=False, allow_local_bridge=False)
    if not ok:
        raise ValueError(f"Download URL blocked by SSRF policy: {result}")
    parsed = urlparse(result)
    host = (parsed.hostname or "").lower().rstrip(".")
    if extra_allowed_host and host == extra_allowed_host.lower().rstrip("."):
        return result
    if not _is_allowed_hub_host(host):
        raise ValueError(f"Download host '{host}' is not in the Model Hub allowlist.")
    if host == "storage.googleapis.com" and not any(
        parsed.path.startswith(pref) for pref in _STORAGE_GOOGLEAPIS_ALLOWED_PREFIXES
    ):
        raise ValueError("storage.googleapis.com downloads are restricted to pinned MediaPipe model paths.")
    return result


def get_gpu_worker_venv_dir() -> Path:
    return config.DATA_DIR / "venvs" / "gpu_worker"


def get_gpu_worker_venv_python(venv_dir: Optional[Path] = None) -> Path:
    base = venv_dir or get_gpu_worker_venv_dir()
    if sys.platform == "win32":
        return base / "Scripts" / "python.exe"
    return base / "bin" / "python"


def get_gpu_worker_ready_manifest_path(venv_dir: Optional[Path] = None) -> Path:
    return (venv_dir or get_gpu_worker_venv_dir()) / ".ready.json"


def get_gpu_worker_requirements_path() -> Path:
    return config.SERVER_DIR / "gpu_worker" / "requirements-cu128.txt"


def get_gpu_worker_requirements_hash() -> str:
    h = hashlib.sha256()
    found = False
    for rel in (
        config.SERVER_DIR / "gpu_worker" / "requirements-cu128.txt",
        config.SERVER_DIR / "gpu_worker" / "requirements-base.txt",
    ):
        if rel.is_file():
            h.update(rel.read_bytes())
            found = True
    return h.hexdigest() if found else ""


def inspect_gpu_worker_ready_state() -> Dict[str, Any]:
    """Checks readiness of unified DATA_DIR/venvs/gpu_worker (requirements hash + Python minor)."""
    venv_dir = get_gpu_worker_venv_dir()
    manifest_path = get_gpu_worker_ready_manifest_path(venv_dir)
    py_exe = get_gpu_worker_venv_python(venv_dir)
    expected_hash = get_gpu_worker_requirements_hash()
    expected_py_minor = get_expected_python_minor()

    if not venv_dir.exists() and not manifest_path.exists():
        return {"installed": False, "needs_repair": False, "drift_reasons": [], "manifest": None}

    manifest: Optional[Dict[str, Any]] = None
    drift_reasons: List[str] = []
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("venv_kind") in ("gpu_worker", QWEN_GPU_ITEM_ID):
                manifest = parsed
            else:
                drift_reasons.append("manifest_corrupt")
        except Exception:
            drift_reasons.append("manifest_corrupt")
    else:
        drift_reasons.append("manifest_missing")

    if manifest is not None:
        saved_hash = str(manifest.get("requirements_sha256") or "")
        if expected_hash and saved_hash and saved_hash != expected_hash:
            drift_reasons.append("requirements_changed")
        saved_py = _extract_python_minor(manifest.get("python_minor") or manifest.get("python_version"))
        if saved_py and saved_py != expected_py_minor:
            drift_reasons.append("python_version_changed")

    if not py_exe.is_file():
        drift_reasons.append("venv_missing")

    installed = not drift_reasons and manifest is not None
    return {
        "installed": installed,
        "needs_repair": bool(drift_reasons),
        "drift_reasons": drift_reasons,
        "manifest": manifest if installed else None,
    }


def read_gpu_worker_ready_manifest() -> Optional[Dict[str, Any]]:
    state = inspect_gpu_worker_ready_state()
    return state["manifest"] if state["installed"] else None


def has_other_gpu_worker_dependents(excluding_item_id: str) -> bool:
    """Ref-counting guard: returns True if any other GPU pack still has weights installed."""
    for item_id in (QWEN_GPU_ITEM_ID, OPENANI_ITEM_ID, DUPLEX_TURN_SMALL_ITEM_ID, FACE3D_LAM_ITEM_ID):
        if item_id == excluding_item_id:
            continue
        if item_id == QWEN_GPU_ITEM_ID:
            if any(_dir_has_safetensors(root / "qwen3") for root in config.get_weights_search_roots()):
                return True
        elif item_id == OPENANI_ITEM_ID:
            if get_openani_weight_paths() is not None:
                return True
        elif item_id == DUPLEX_TURN_SMALL_ITEM_ID:
            if is_duplex_turn_small_installed():
                return True
        elif item_id == FACE3D_LAM_ITEM_ID:
            if is_face3d_lam_installed():
                return True
    return False


def get_qwen_venv_dir() -> Path:
    return config.DATA_DIR / "venvs" / "qwen3"


def get_qwen_venv_python(venv_dir: Optional[Path] = None) -> Path:
    base = venv_dir or get_qwen_venv_dir()
    if sys.platform == "win32":
        return base / "Scripts" / "python.exe"
    return base / "bin" / "python"


def get_qwen_ready_manifest_path(venv_dir: Optional[Path] = None) -> Path:
    return (venv_dir or get_qwen_venv_dir()) / ".ready.json"


def get_qwen_requirements_path() -> Path:
    return config.SERVER_DIR / "requirements-qwen-gpu.txt"


def get_qwen_requirements_hash() -> str:
    req_path = get_qwen_requirements_path()
    if not req_path.is_file():
        return ""
    return hashlib.sha256(req_path.read_bytes()).hexdigest()


def get_qwen_weights_dir() -> Path:
    return config.get_weights_dir() / "qwen3"


def get_openani_venv_dir() -> Path:
    return config.DATA_DIR / "venvs" / "openani"


def get_openani_venv_python(venv_dir: Optional[Path] = None) -> Path:
    base = venv_dir or get_openani_venv_dir()
    if sys.platform == "win32":
        return base / "Scripts" / "python.exe"
    return base / "bin" / "python"


def get_openani_ready_manifest_path(venv_dir: Optional[Path] = None) -> Path:
    return (venv_dir or get_openani_venv_dir()) / ".ready.json"


def select_openani_requirements_path(has_nvidia_gpu: Optional[bool] = None) -> Path:
    """Selects CUDA 12.8 lockfile on NVIDIA systems (supports GPU + CPU fallback) or lightweight CPU wheel (~180 MB) on E0."""
    if has_nvidia_gpu is None:
        try:
            gpu = probe_nvidia_gpu()
            has_nvidia_gpu = bool(gpu.get("available"))
        except Exception:
            has_nvidia_gpu = False
    name = "requirements-openani-cu128.txt" if has_nvidia_gpu else "requirements-openani-cpu.txt"
    return config.SERVER_DIR / name


def get_openani_requirements_hash(req_path: Optional[Path] = None) -> str:
    target = req_path or select_openani_requirements_path()
    if not target.is_file():
        return ""
    return hashlib.sha256(target.read_bytes()).hexdigest()


def get_openani_weights_dir() -> Path:
    return config.get_weights_dir() / "openani_1"


def get_openani_weight_paths() -> Optional[Tuple[Path, Path]]:
    body = resolve_hub_item_file(OPENANI_ITEM_ID, 0)
    face = resolve_hub_item_file(OPENANI_ITEM_ID, 1)
    if body is not None and face is not None:
        return body, face
    return None


def inspect_openani_ready_state() -> Dict[str, Any]:
    weights = get_openani_weight_paths()
    weights_ok = weights is not None

    # Prefer unified DATA_DIR/venvs/gpu_worker when installed + weights intact
    unified = inspect_gpu_worker_ready_state()
    if unified["installed"] and weights_ok:
        return {
            "installed": True,
            "needs_repair": False,
            "drift_reasons": [],
            "manifest": unified["manifest"],
            "using_legacy_venv": False,
        }

    venv_dir = get_openani_venv_dir()
    manifest_path = get_openani_ready_manifest_path(venv_dir)
    venv_py = get_openani_venv_python(venv_dir)

    manifest: Optional[Dict[str, Any]] = None
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("item_id") == OPENANI_ITEM_ID:
                manifest = parsed
        except Exception:
            manifest = None

    drift_reasons: List[str] = []
    if manifest is None:
        if venv_dir.is_dir() or weights_ok:
            drift_reasons.append("manifest_missing")
        return {
            "installed": False,
            "needs_repair": bool(venv_dir.is_dir() or weights_ok),
            "drift_reasons": drift_reasons,
            "manifest": None,
        }

    if not venv_py.is_file():
        drift_reasons.append("venv_python_missing")
    if not weights_ok:
        drift_reasons.append("weights_missing")
    req_file = str(manifest.get("requirements_file") or "")
    saved_hash = str(manifest.get("requirements_sha256") or "")
    if req_file:
        cur_req = config.SERVER_DIR / Path(req_file).name
        cur_hash = get_openani_requirements_hash(cur_req) if cur_req.is_file() else ""
        if cur_hash and saved_hash and saved_hash != cur_hash:
            drift_reasons.append("requirements_changed")

    installed = not drift_reasons
    return {
        "installed": installed,
        "needs_repair": bool(drift_reasons),
        "drift_reasons": drift_reasons,
        "manifest": manifest if installed else None,
    }


def read_openani_ready_manifest() -> Optional[Dict[str, Any]]:
    state = inspect_openani_ready_state()
    return state["manifest"] if state["installed"] else None


def is_openani_installed() -> bool:
    return read_openani_ready_manifest() is not None


def _dir_has_safetensors(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return any(p.is_file() and p.name.endswith(".safetensors") for p in path.iterdir())
    except OSError:
        return False


def _extract_python_minor(version_str: Any) -> str:
    raw = str(version_str or "").strip()
    match = re.match(r"^(\d+)\.(\d+)", raw)
    return f"{match.group(1)}.{match.group(2)}" if match else ""


def get_expected_python_minor() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def inspect_qwen_ready_state() -> Dict[str, Any]:
    """Single source of truth for Qwen3 GPU venv readiness and SHA-256 / Python drift."""
    expected_py_minor = get_expected_python_minor()
    weights_present_default = any(_dir_has_safetensors(root / "qwen3") for root in config.get_weights_search_roots())
    unified = inspect_gpu_worker_ready_state()
    if unified["installed"] and weights_present_default:
        u_man = unified["manifest"] or {}
        return {
            "status": "ready",
            "installed": True,
            "needs_repair": False,
            "drift_reasons": [],
            "weights_present": True,
            "manifest": u_man,
            "using_legacy_venv": False,
            "saved_requirements_sha256": str(u_man.get("requirements_sha256") or ""),
            "expected_requirements_sha256": get_gpu_worker_requirements_hash(),
            "saved_python_version": str(u_man.get("python_version") or u_man.get("python_minor") or ""),
            "expected_python_version": expected_py_minor,
        }

    venv_dir = get_qwen_venv_dir()
    manifest_path = get_qwen_ready_manifest_path(venv_dir)
    py_exe = get_qwen_venv_python(venv_dir)
    expected_hash = get_qwen_requirements_hash()

    manifest_data: Optional[Dict[str, Any]] = None
    manifest_corrupt = False
    manifest_exists = manifest_path.is_file()
    if manifest_exists:
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("item_id") == QWEN_GPU_ITEM_ID:
                manifest_data = parsed
            else:
                manifest_corrupt = True
        except Exception:
            manifest_corrupt = True

    weights_candidates = []
    if manifest_data and manifest_data.get("weights_dir"):
        weights_candidates.append(Path(str(manifest_data["weights_dir"])))
    weights_candidates.extend(root / "qwen3" for root in config.get_weights_search_roots())
    weights_present = any(_dir_has_safetensors(c) for c in weights_candidates)

    if not venv_dir.exists() and not manifest_exists and not weights_present:
        return {
            "status": "not_installed",
            "installed": False,
            "needs_repair": False,
            "drift_reasons": [],
            "weights_present": False,
            "manifest": None,
            "saved_requirements_sha256": "",
            "expected_requirements_sha256": expected_hash,
            "saved_python_version": "",
            "expected_python_version": expected_py_minor,
        }

    drift_reasons: List[str] = []
    saved_hash = ""
    saved_py_raw = ""

    if not manifest_exists:
        drift_reasons.append("manifest_missing")
    elif manifest_corrupt or manifest_data is None:
        drift_reasons.append("manifest_corrupt")
    else:
        saved_hash = str(manifest_data.get("requirements_sha256") or "")
        if expected_hash and saved_hash != expected_hash:
            drift_reasons.append("requirements_changed")
        saved_py_raw = str(manifest_data.get("python_version") or manifest_data.get("python_minor") or "")
        saved_py_minor = _extract_python_minor(manifest_data.get("python_minor") or manifest_data.get("python_version"))
        if not saved_py_minor or saved_py_minor != expected_py_minor:
            drift_reasons.append("python_version_changed")

    if not py_exe.is_file():
        drift_reasons.append("venv_missing")
    if not weights_present:
        drift_reasons.append("weights_missing")

    if not drift_reasons and manifest_data is not None:
        return {
            "status": "ready",
            "installed": True,
            "needs_repair": False,
            "drift_reasons": [],
            "weights_present": True,
            "manifest": manifest_data,
            "saved_requirements_sha256": saved_hash,
            "expected_requirements_sha256": expected_hash,
            "saved_python_version": saved_py_raw,
            "expected_python_version": expected_py_minor,
        }

    return {
        "status": "drift",
        "installed": False,
        "needs_repair": True,
        "drift_reasons": drift_reasons,
        "weights_present": weights_present,
        "manifest": manifest_data,
        "saved_requirements_sha256": saved_hash,
        "expected_requirements_sha256": expected_hash,
        "saved_python_version": saved_py_raw,
        "expected_python_version": expected_py_minor,
    }


def read_qwen_ready_manifest() -> Optional[Dict[str, Any]]:
    """Returns parsed .ready.json only when venv python, requirements hash, Python minor, and weights are intact."""
    state = inspect_qwen_ready_state()
    return state["manifest"] if state["installed"] else None


def resolve_hub_item_file(item_id: str, file_index: int = 0) -> Optional[Path]:
    """Resolves a downloaded Model Hub file inside WEIGHTS_DIR search roots (traversal-safe)."""
    item = MODEL_HUB_CATALOG.get(item_id)
    if not item or file_index < 0 or file_index >= len(item.files):
        return None
    rel_dest = item.files[file_index].rel_dest
    for root in config.get_weights_search_roots():
        root_resolved = root.resolve()
        cand = (root_resolved / rel_dest).resolve()
        if cand.is_relative_to(root_resolved) and cand.is_file():
            return cand
    return None


def get_lipsync_2d_model_path() -> Optional[Path]:
    return resolve_hub_item_file(LIPSYNC_2D_ITEM_ID, 0)


def get_depth_anything_model_path() -> Optional[Path]:
    return resolve_hub_item_file(DEPTH_ANYTHING_ITEM_ID, 0)


def is_callable_lipsync_installed() -> bool:
    item = MODEL_HUB_CATALOG.get(CALLABLE_LIPSYNC_ITEM_ID)
    if not item or not item.files:
        return False
    return all(resolve_hub_item_file(CALLABLE_LIPSYNC_ITEM_ID, i) is not None for i in range(len(item.files)))


def is_multilingual_e5_installed() -> bool:
    item = MODEL_HUB_CATALOG.get(MULTILINGUAL_E5_ITEM_ID)
    if not item or not item.files:
        return False
    return all(resolve_hub_item_file(MULTILINGUAL_E5_ITEM_ID, i) is not None for i in range(len(item.files)))


def _resolve_complete_item_dir(item_id: str) -> Optional[Path]:
    item = MODEL_HUB_CATALOG.get(item_id)
    if not item or not item.files:
        return None
    resolved = [resolve_hub_item_file(item_id, i) for i in range(len(item.files))]
    if any(p is None for p in resolved):
        return None
    return resolved[0].parent if resolved[0] is not None else None


def get_parakeet_model_dir() -> Optional[Path]:
    return _resolve_complete_item_dir(PARAKEET_TDT_V3_ITEM_ID)


def get_moonshine_model_dir() -> Optional[Path]:
    return _resolve_complete_item_dir(MOONSHINE_BASE_EN_ITEM_ID)


def get_pocket_tts_model_dir() -> Optional[Path]:
    return _resolve_complete_item_dir(POCKET_TTS_EN_ITEM_ID)


def get_duplex_turn_nano_model_path() -> Optional[Path]:
    return resolve_hub_item_file(DUPLEX_TURN_NANO_ITEM_ID, 0)


def get_rapidocr_model_paths() -> Optional[Tuple[Path, Path, Path]]:
    """Resolves verified local (det, rec, cls) ONNX weights for RapidOCR (never triggers ad-hoc downloads)."""
    item = MODEL_HUB_CATALOG.get(RAPIDOCR_PPOCRV5_ITEM_ID)
    if not item or len(item.files) < 3:
        return None
    det = resolve_hub_item_file(RAPIDOCR_PPOCRV5_ITEM_ID, 0)
    rec = resolve_hub_item_file(RAPIDOCR_PPOCRV5_ITEM_ID, 1)
    cls = resolve_hub_item_file(RAPIDOCR_PPOCRV5_ITEM_ID, 2)
    if det is None or rec is None or cls is None:
        return None
    return det, rec, cls


def is_duplex_turn_nano_installed() -> bool:
    return get_duplex_turn_nano_model_path() is not None


def get_duplex_turn_small_model_path() -> Optional[Path]:
    return resolve_hub_item_file(DUPLEX_TURN_SMALL_ITEM_ID, 0)


def is_duplex_turn_small_installed() -> bool:
    return get_duplex_turn_small_model_path() is not None


def is_hs_rerank_1_installed() -> bool:
    item = MODEL_HUB_CATALOG.get(HS_RERANK_1_ITEM_ID)
    if not item:
        return False
    return all(resolve_hub_item_file(HS_RERANK_1_ITEM_ID, i) is not None for i in range(len(item.files)))


def get_kws_en_model_dir() -> Optional[Path]:
    item = MODEL_HUB_CATALOG.get(KWS_ZIPFORMER_EN_ITEM_ID)
    if not item:
        return None
    for root in config.get_weights_search_roots():
        root_resolved = root.resolve()
        cand_dir = (root_resolved / item.weight_subdir).resolve()
        if not cand_dir.is_relative_to(root_resolved) or not cand_dir.is_dir():
            continue
        if all((cand_dir / fname).is_file() for fname in _KWS_ZIPFORMER_EN_REQUIRED_FILES):
            return cand_dir
    return None


def is_parakeet_installed() -> bool:
    return get_parakeet_model_dir() is not None and importlib.util.find_spec("sherpa_onnx") is not None


def is_moonshine_en_installed() -> bool:
    return get_moonshine_model_dir() is not None and importlib.util.find_spec("sherpa_onnx") is not None


def is_pocket_tts_en_installed() -> bool:
    return get_pocket_tts_model_dir() is not None and importlib.util.find_spec("sherpa_onnx") is not None


def is_kws_en_installed() -> bool:
    return get_kws_en_model_dir() is not None and importlib.util.find_spec("sherpa_onnx") is not None


def get_callable_lipsync_asset_path(subdir: str, filename: str) -> Optional[Path]:
    """Resolves a callable-lipsync model file strictly inside WEIGHTS_DIR/callable_lipsync/{tiny,arkit}."""
    if subdir not in ("tiny", "arkit") or not _SAFE_ASSET_FILENAME_RE.match(filename or ""):
        return None
    item = MODEL_HUB_CATALOG.get(CALLABLE_LIPSYNC_ITEM_ID)
    if not item:
        return None
    expected_rel = f"callable_lipsync/{subdir}/{filename}"
    for idx, f in enumerate(item.files):
        if f.rel_dest == expected_rel:
            return resolve_hub_item_file(CALLABLE_LIPSYNC_ITEM_ID, idx)
    return None


def get_wav2arkit_model_path() -> Optional[Path]:
    """Resolves wav2arkit_cpu.onnx only when both graph and external .data weights exist."""
    onnx_path = resolve_hub_item_file(WAV2ARKIT_CPU_ITEM_ID, 0)
    data_path = resolve_hub_item_file(WAV2ARKIT_CPU_ITEM_ID, 1)
    if onnx_path is None or data_path is None:
        return None
    return onnx_path


def is_wav2arkit_installed() -> bool:
    return get_wav2arkit_model_path() is not None


def get_face3d_lam_weight_path() -> Optional[Path]:
    """Resolves SHA-256 verified LAM_audio2exp_streaming.tar (or converted safetensors cache)."""
    for root in config.get_weights_search_roots():
        for fname in ("lam_audio2exp_streaming.safetensors", "LAM_audio2exp_streaming.tar", "lam_audio2exp_streaming.tar"):
            cand = root / "face3d_lam" / fname
            if cand.is_file():
                return cand
    return resolve_hub_item_file(FACE3D_LAM_ITEM_ID, 0)


def is_face3d_lam_installed() -> bool:
    return get_face3d_lam_weight_path() is not None


def is_item_installed(item_id: str) -> bool:
    if item_id == "kokoro_onnx":
        return KokoroTTSManager.is_onnx_available()
    if item_id == QWEN_GPU_ITEM_ID:
        return read_qwen_ready_manifest() is not None
    if item_id == "whisper_local":
        return LocalSTTService.is_whisper_available()
    if item_id == PARAKEET_TDT_V3_ITEM_ID:
        return is_parakeet_installed()
    if item_id == MOONSHINE_BASE_EN_ITEM_ID:
        return is_moonshine_en_installed()
    if item_id == KWS_ZIPFORMER_EN_ITEM_ID:
        return is_kws_en_installed()
    if item_id == DUPLEX_TURN_NANO_ITEM_ID:
        return is_duplex_turn_nano_installed()
    if item_id == DUPLEX_TURN_SMALL_ITEM_ID:
        return is_duplex_turn_small_installed()
    if item_id == POCKET_TTS_EN_ITEM_ID:
        return is_pocket_tts_en_installed()
    if item_id == LIPSYNC_2D_ITEM_ID:
        return get_lipsync_2d_model_path() is not None
    if item_id == DEPTH_ANYTHING_ITEM_ID:
        return get_depth_anything_model_path() is not None
    if item_id == CALLABLE_LIPSYNC_ITEM_ID:
        return is_callable_lipsync_installed()
    if item_id == WAV2ARKIT_CPU_ITEM_ID:
        return is_wav2arkit_installed()
    if item_id == FACE3D_LAM_ITEM_ID:
        return is_face3d_lam_installed()
    if item_id == OPENANI_ITEM_ID:
        return is_openani_installed()
    if item_id == RAPIDOCR_PPOCRV5_ITEM_ID:
        return importlib.util.find_spec("rapidocr") is not None and get_rapidocr_model_paths() is not None
    if item_id == CAMERA_LOCAL_TELEMETRY_ITEM_ID:
        item = MODEL_HUB_CATALOG.get(CAMERA_LOCAL_TELEMETRY_ITEM_ID)
        if not item:
            return False
        weights_ok = all(resolve_hub_item_file(CAMERA_LOCAL_TELEMETRY_ITEM_ID, i) is not None for i in range(len(item.files)))
        return weights_ok and importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("mediapipe") is not None
    if item_id == MULTILINGUAL_E5_ITEM_ID:
        return is_multilingual_e5_installed()
    if item_id == HS_RERANK_1_ITEM_ID:
        return is_hs_rerank_1_installed()
    return False


def _normalize_catalog_lang(lang: Optional[str]) -> str:
    clean = (lang or "pt").strip().lower()
    if clean.startswith("zh"):
        return "zh"
    if clean.startswith("ja"):
        return "ja"
    if clean.startswith("en"):
        return "en"
    return "pt"


def _normalize_catalog_avatar_mode(avatar_mode: Optional[str]) -> str:
    clean = (avatar_mode or "2d").strip().lower().replace("-", "_")
    if clean in ("2.5d", "2_5d", "2d_parallax", "parallax"):
        return "2.5d"
    if clean in ("live2d", "live_2d"):
        return "live2d"
    if clean in ("vrm_3d", "vrm", "3d"):
        return "vrm_3d"
    return "2d"


def _normalize_catalog_tts_route(tts_route: Optional[str]) -> str:
    clean = (tts_route or "auto").strip().lower().replace("-", "_")
    if clean in ("kokoro", "kokoro_onnx"):
        return "kokoro"
    if clean in ("pocket", "pocket_tts", "pocket_tts_en_int8"):
        return "pocket"
    if clean in ("qwen_local", "qwen3_local", "qwen3_tts_gpu"):
        return "qwen_local"
    if clean in ("remote", "cloud", "edge", "edge_rvc", "web_speech", "browser"):
        return "remote"
    return "auto"


def _build_recommendation_bundle_ids(
    *,
    lang: str,
    hardware_envelope: str,
    avatar_mode: str,
    tts_route: str,
    gpu_compatible_qwen: bool,
) -> List[str]:
    """Selects 3-5 exact packs for (lang, hardware_envelope, avatar_mode, tts_route).

    Enforces RAM mutual exclusion between Kokoro ONNX and Pocket TTS EN.
    """
    bundle: List[str] = []

    # 1) TTS (strictly at most one local CPU TTS engine to avoid double RAM residency)
    if tts_route == "kokoro":
        bundle.append("kokoro_onnx")
    elif tts_route == "pocket":
        bundle.append(POCKET_TTS_EN_ITEM_ID if lang == "en" else "kokoro_onnx")
    elif tts_route == "qwen_local":
        bundle.append(QWEN_GPU_ITEM_ID if gpu_compatible_qwen else "kokoro_onnx")
    elif tts_route == "remote":
        pass  # Cloud/remote TTS selected; no local TTS weight needed in bundle
    else:  # auto
        if lang == "en":
            bundle.append(POCKET_TTS_EN_ITEM_ID)
        else:
            bundle.append("kokoro_onnx")

    # 2) STT
    if lang in ("ja", "zh"):
        bundle.append("whisper_local")
    elif lang == "en":
        bundle.append(MOONSHINE_BASE_EN_ITEM_ID)
    else:
        bundle.append(PARAKEET_TDT_V3_ITEM_ID)

    # 3) Turn detection (always essential)
    bundle.append(DUPLEX_TURN_NANO_ITEM_ID)

    # 4) Avatar lip-sync matched to avatar_mode
    if avatar_mode in ("live2d", "vrm_3d"):
        bundle.append(CALLABLE_LIPSYNC_ITEM_ID)
    else:
        bundle.append(LIPSYNC_2D_ITEM_ID)

    # 5) Multilingual memory embeddings (Mind v2 core, always essential)
    bundle.append(MULTILINGUAL_E5_ITEM_ID)

    return bundle


def get_hub_catalog(
    force_probe: bool = False,
    *,
    lang: Optional[str] = None,
    avatar_mode: Optional[str] = None,
    tts_route: Optional[str] = None,
) -> Dict[str, Any]:
    from app.services.vram_profile import classify_hardware_envelope

    probe = get_system_probe(force=force_probe)
    recommended_tier = probe.get("recommended_voice_tier", "kokoro_onnx")
    weights_disk = (probe.get("storage") or {}).get("weights_dir") or {}
    gpu = probe.get("gpu") or {
        "available": False,
        "name": None,
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "driver_version": None,
    }
    gpu_ok = bool(gpu.get("available"))
    gpu_vram = int(gpu.get("vram_total_mb") or 0)
    norm_lang = _normalize_catalog_lang(lang)
    norm_avatar_mode = _normalize_catalog_avatar_mode(avatar_mode)
    norm_tts_route = _normalize_catalog_tts_route(tts_route)
    hardware_envelope = classify_hardware_envelope(gpu_vram, gpu_ok, "auto")

    qwen_item = MODEL_HUB_CATALOG[QWEN_GPU_ITEM_ID]
    gpu_compatible_qwen = gpu_ok and gpu_vram >= (qwen_item.min_vram_mb or 0)
    bundle_ids = _build_recommendation_bundle_ids(
        lang=norm_lang,
        hardware_envelope=hardware_envelope,
        avatar_mode=norm_avatar_mode,
        tts_route=norm_tts_route,
        gpu_compatible_qwen=gpu_compatible_qwen,
    )
    bundle_id_set = set(bundle_ids)

    qwen_state = inspect_qwen_ready_state()
    qwen_manifest = qwen_state["manifest"] if qwen_state["installed"] else None
    openani_state = inspect_openani_ready_state()
    openani_manifest = openani_state["manifest"] if openani_state["installed"] else None
    active_jobs = get_active_jobs_by_item()

    items: List[Dict[str, Any]] = []
    item_by_id: Dict[str, Dict[str, Any]] = {}
    for item in MODEL_HUB_CATALOG.values():
        if item.id == QWEN_GPU_ITEM_ID:
            installed = bool(qwen_state["installed"])
        elif item.id == OPENANI_ITEM_ID:
            installed = bool(openani_state["installed"])
        else:
            installed = is_item_installed(item.id)
        if item.id == OPENANI_ITEM_ID:
            size_mb_eff = 2900 if gpu_ok else 420
            min_free = 3400 if gpu_ok else 700
        else:
            size_mb_eff = item.size_mb
            min_free = item.min_free_mb if item.min_free_mb is not None else (item.size_mb + 150)
        gpu_compatible = (not item.requires_gpu) or (gpu_ok and gpu_vram >= (item.min_vram_mb or 0))
        is_experimental = item.id == OPENANI_ITEM_ID
        if is_experimental:
            ux_tier = "experimental"
        elif item.requires_gpu:
            ux_tier = "gpu_upgrade"
        elif item.id in bundle_id_set or item.id in (DUPLEX_TURN_NANO_ITEM_ID, MULTILINGUAL_E5_ITEM_ID):
            ux_tier = "essential"
        else:
            ux_tier = "optional"

        recommended = (item.id in bundle_id_set) or (
            recommended_tier == "qwen3_local" and item.id == QWEN_GPU_ITEM_ID and gpu_compatible
        )
        entry: Dict[str, Any] = {
            "id": item.id,
            "tier": item.tier,
            "ux_tier": ux_tier,
            "experimental": is_experimental,
            "size_mb": size_mb_eff,
            "languages": list(item.languages),
            "installed": installed,
            "recommended": recommended,
            "requires_gpu": item.requires_gpu,
            "min_free_mb": min_free,
            "min_vram_mb": item.min_vram_mb,
            "recommended_vram_mb": item.recommended_vram_mb,
            "gpu_compatible": gpu_compatible,
            "active_job": active_jobs.get(item.id),
        }
        if item.id == OPENANI_ITEM_ID:
            entry["needs_repair"] = bool(openani_state["needs_repair"])
            entry["drift_reasons"] = list(openani_state["drift_reasons"])
            if openani_manifest:
                entry["ready_manifest"] = {
                    "torch_version": openani_manifest.get("torch_version"),
                    "cuda_version": openani_manifest.get("cuda_version"),
                    "python_version": openani_manifest.get("python_version"),
                    "installed_at": openani_manifest.get("installed_at"),
                }
        if item.id == QWEN_GPU_ITEM_ID:
            entry["needs_repair"] = bool(qwen_state["needs_repair"])
            entry["drift_reasons"] = list(qwen_state["drift_reasons"])
            if qwen_manifest:
                entry["ready_manifest"] = {
                    "torch_version": qwen_manifest.get("torch_version"),
                    "cuda_version": qwen_manifest.get("cuda_version"),
                    "gpu_name": qwen_manifest.get("gpu_name"),
                    "python_version": qwen_manifest.get("python_version") or qwen_manifest.get("python_minor"),
                    "installed_at": qwen_manifest.get("installed_at"),
                }
            elif qwen_state["needs_repair"]:
                entry["drift_details"] = {
                    "saved_requirements_sha256": qwen_state["saved_requirements_sha256"],
                    "expected_requirements_sha256": qwen_state["expected_requirements_sha256"],
                    "saved_python_version": qwen_state["saved_python_version"],
                    "expected_python_version": qwen_state["expected_python_version"],
                    "weights_present": bool(qwen_state["weights_present"]),
                }
        items.append(entry)
        item_by_id[item.id] = entry

    pending_bundle_ids = [iid for iid in bundle_ids if not item_by_id[iid]["installed"]]
    installed_bundle_ids = [iid for iid in bundle_ids if item_by_id[iid]["installed"]]
    total_bundle_mb = sum(int(item_by_id[iid]["size_mb"]) for iid in bundle_ids)
    pending_bundle_mb = sum(int(item_by_id[iid]["size_mb"]) for iid in pending_bundle_ids)

    recommendation_bundle = {
        "lang": norm_lang,
        "hardware_envelope": hardware_envelope,
        "avatar_mode": norm_avatar_mode,
        "tts_route": norm_tts_route,
        "item_ids": bundle_ids,
        "pending_item_ids": pending_bundle_ids,
        "installed_item_ids": installed_bundle_ids,
        "total_size_mb": total_bundle_mb,
        "pending_size_mb": pending_bundle_mb,
        "all_installed": len(pending_bundle_ids) == 0,
    }

    hf_endpoint, hf_endpoint_source = config.get_hf_endpoint_info()

    return {
        "items": items,
        "recommended_voice_tier": recommended_tier,
        "recommendation_bundle": recommendation_bundle,
        "weights_dir": weights_disk,
        "gpu": gpu,
        "uv_available": bool(probe.get("uv_available")),
        "hf_endpoint": hf_endpoint,
        "hf_endpoint_source": hf_endpoint_source,
        "sha256_enforced": True,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(128 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_part_sha256(part_path: Path, expected_sha256: Optional[str], label: str) -> None:
    expected = (expected_sha256 or "").strip().lower()
    if not _SHA256_HEX_RE.fullmatch(expected):
        part_path.unlink(missing_ok=True)
        raise ValueError(f"Pinned 64-char SHA-256 hash is required for {label} (fail-closed policy).")
    actual = _sha256_file(part_path)
    if actual != expected:
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 verification failed for {label}: expected {expected[:12]}..., got {actual[:12]}..."
        )


def download_file_atomic(
    url: str,
    dest_path: Path,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    expected_sha256: Optional[str] = None,
    max_bytes: Optional[int] = None,
) -> Path:
    """Downloads a file via streaming HTTP to <dest>.part with Range resume, byte cap, fail-closed SHA-256 check, and atomic rename."""
    validate_weight_filename_safe(dest_path.name)
    if not _SHA256_HEX_RE.fullmatch((expected_sha256 or "").strip().lower()):
        raise ValueError(f"Pinned 64-char SHA-256 hash is required for {dest_path.name} (fail-closed policy).")
    byte_limit = int(max_bytes) if (max_bytes is not None and max_bytes > 0) else _DEFAULT_MAX_DOWNLOAD_BYTES
    effective_url, mirror_host = _resolve_hf_mirror_url(url, expected_sha256=expected_sha256)
    safe_url = validate_hub_download_url(effective_url, extra_allowed_host=mirror_host)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    if existing_bytes > byte_limit:
        part_path.unlink(missing_ok=True)
        existing_bytes = 0
    headers: Dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    host = (urlparse(safe_url).hostname or "").lower()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {hf_token}"

    def _validate_redirect(response: httpx.Response) -> None:
        if response.is_redirect:
            location = response.headers.get("location")
            if location:
                target = urljoin(str(response.url), location)
                validate_hub_download_url(target, extra_allowed_host=mirror_host)

    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(60.0, connect=15.0),
        event_hooks={"response": [_validate_redirect]},
    ) as client:
        with client.stream("GET", safe_url, headers=headers) as res:
            if res.status_code == 416 and existing_bytes > 0:
                _verify_part_sha256(part_path, expected_sha256, dest_path.name)
                os.replace(part_path, dest_path)
                return dest_path
            res.raise_for_status()

            is_partial = res.status_code == 206
            mode = "ab" if (is_partial and existing_bytes > 0) else "wb"
            downloaded = existing_bytes if mode == "ab" else 0
            content_len = int(res.headers.get("content-length") or 0)
            total = (downloaded + content_len) if content_len > 0 else 0
            if total > byte_limit:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"Download for {dest_path.name} exceeds safety byte cap ({total} > {byte_limit} bytes)."
                )

            with open(part_path, mode) as f:
                for chunk in res.iter_bytes(chunk_size=128 * 1024):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Download cancelled.")
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > byte_limit:
                        f.close()
                        part_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"Download stream for {dest_path.name} exceeded safety byte cap ({byte_limit} bytes)."
                        )
                    f.write(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)

    _verify_part_sha256(part_path, expected_sha256, dest_path.name)
    os.replace(part_path, dest_path)
    return dest_path


def _read_pb_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while True:
        if pos >= n or shift > 63:
            raise ValueError("Truncated or malformed protobuf varint in bpe.model.")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_sp_sentencepiece_entry(msg: bytes) -> Tuple[str, float]:
    pos = 0
    n = len(msg)
    piece = ""
    score = 0.0
    while pos < n:
        tag, pos = _read_pb_varint(msg, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 2:
            length, pos = _read_pb_varint(msg, pos)
            if pos + length > n:
                raise ValueError("Truncated length-delimited field in SentencePiece entry.")
            raw = msg[pos : pos + length]
            pos += length
            if field_num == 1:
                piece = raw.decode("utf-8")
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32 score in SentencePiece entry.")
            if field_num == 2:
                score = float(struct.unpack_from("<f", msg, pos)[0])
            pos += 4
        elif wire_type == 0:
            _, pos = _read_pb_varint(msg, pos)
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64 field in SentencePiece entry.")
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} in SentencePiece entry.")
    return piece, score


def extract_bpe_vocab_from_sentencepiece_model(bpe_model_bytes: bytes) -> str:
    """Extracts `<piece>\\t<score>` lines from a SentencePiece ModelProto without requiring `sentencepiece`."""
    pos = 0
    n = len(bpe_model_bytes)
    pieces: List[Tuple[str, float]] = []
    while pos < n:
        tag, pos = _read_pb_varint(bpe_model_bytes, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 2:
            length, pos = _read_pb_varint(bpe_model_bytes, pos)
            if pos + length > n:
                raise ValueError("Truncated length-delimited field in SentencePiece ModelProto.")
            raw = bpe_model_bytes[pos : pos + length]
            pos += length
            if field_num == 1:
                piece, score = _parse_sp_sentencepiece_entry(raw)
                if piece:
                    pieces.append((piece, score))
        elif wire_type == 0:
            _, pos = _read_pb_varint(bpe_model_bytes, pos)
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64 field in SentencePiece ModelProto.")
            pos += 8
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32 field in SentencePiece ModelProto.")
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} in SentencePiece ModelProto.")

    if not pieces:
        raise ValueError("No SentencePiece tokens extracted from bpe.model.")
    return "".join(f"{piece}\t{score}\n" for piece, score in pieces)


def _atomic_write_bytes(dest_path: Path, payload: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.stem}_", suffix=".tmp", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_tar_member_safe(member: tarfile.TarInfo) -> None:
    raw_name = member.name or ""
    norm = raw_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/") or (parts and ":" in parts[0]) or ".." in parts:
        raise ValueError(f"Unsafe archive member path blocked (zip-slip): {raw_name!r}")
    if member.issym() or member.islnk():
        raise ValueError(f"Archive link member blocked (symlink/hardlink): {raw_name!r}")
    if not member.isdir() and not member.isfile():
        raise ValueError(f"Special archive member blocked: {raw_name!r}")


def extract_kws_archive_safe(
    archive_path: Path,
    dest_dir: Path,
    *,
    expected_archive_sha256: str = _KWS_ZIPFORMER_EN_ARCHIVE_SHA256,
    allowlist: Optional[Dict[str, Tuple[str, str]]] = None,
    bpe_model_member: str = _KWS_ZIPFORMER_EN_BPE_MODEL_MEMBER,
    bpe_model_sha256: str = _KWS_ZIPFORMER_EN_BPE_MODEL_SHA256,
    max_extracted_bytes: int = _KWS_ZIPFORMER_EN_MAX_EXTRACTED_BYTES,
) -> Path:
    """Fail-closed SHA-256 verification and allowlist-only extraction for official k2-fsa KWS .tar.bz2."""
    if not expected_archive_sha256 or len(expected_archive_sha256.strip()) != 64:
        raise ValueError("Archive extraction requires a pinned 64-char SHA-256 hash.")

    # Verify archive digest BEFORE opening tarfile
    h_arch = hashlib.sha256()
    with open(archive_path, "rb") as f:
        while True:
            chunk = f.read(256 * 1024)
            if not chunk:
                break
            h_arch.update(chunk)
    actual_arch = h_arch.hexdigest().lower()
    if actual_arch != expected_archive_sha256.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for KWS archive {archive_path.name}: "
            f"expected {expected_archive_sha256.lower()}, got {actual_arch}"
        )

    eff_allow = allowlist if allowlist is not None else _KWS_ZIPFORMER_EN_EXTRACT_ALLOWLIST
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    extracted_payloads: Dict[str, bytes] = {}
    bpe_model_bytes: Optional[bytes] = None
    total_extracted = 0

    with tarfile.open(archive_path, mode="r:bz2") as tf:
        for member in tf.getmembers():
            _validate_tar_member_safe(member)
            norm_name = member.name.replace("\\", "/").lstrip("./")
            is_allow_file = norm_name in eff_allow
            is_bpe_file = norm_name == bpe_model_member
            if not is_allow_file and not is_bpe_file:
                continue
            if not member.isfile():
                raise ValueError(f"Expected regular file for allowlisted archive entry: {member.name!r}")
            if member.size < 0 or total_extracted + member.size > max_extracted_bytes:
                raise ValueError(f"Archive extraction exceeds max uncompressed limit ({max_extracted_bytes} bytes).")

            extracted_f = tf.extractfile(member)
            if extracted_f is None:
                raise ValueError(f"Could not read archive member: {member.name!r}")
            buf = bytearray()
            with extracted_f:
                while True:
                    chunk = extracted_f.read(64 * 1024)
                    if not chunk:
                        break
                    total_extracted += len(chunk)
                    if total_extracted > max_extracted_bytes:
                        raise ValueError(
                            f"Archive extraction stream exceeded max uncompressed limit ({max_extracted_bytes} bytes)."
                        )
                    buf.extend(chunk)
            payload = bytes(buf)

            if is_allow_file:
                target_name, expected_sha = eff_allow[norm_name]
                validate_weight_filename_safe(target_name)
                actual_sha = hashlib.sha256(payload).hexdigest().lower()
                if actual_sha != expected_sha.strip().lower():
                    raise ValueError(
                        f"SHA-256 mismatch for extracted file {target_name}: "
                        f"expected {expected_sha.lower()}, got {actual_sha}"
                    )
                extracted_payloads[target_name] = payload
            else:
                actual_sha = hashlib.sha256(payload).hexdigest().lower()
                if actual_sha != bpe_model_sha256.strip().lower():
                    raise ValueError(
                        f"SHA-256 mismatch for extracted bpe.model: "
                        f"expected {bpe_model_sha256.lower()}, got {actual_sha}"
                    )
                bpe_model_bytes = payload

    missing = [target for _, (target, _) in eff_allow.items() if target not in extracted_payloads]
    if missing or bpe_model_bytes is None:
        raise ValueError(
            f"KWS archive missing required allowlisted files: missing={missing}, has_bpe={bpe_model_bytes is not None}"
        )

    bpe_vocab_text = extract_bpe_vocab_from_sentencepiece_model(bpe_model_bytes)
    validate_weight_filename_safe("bpe.vocab")
    extracted_payloads["bpe.vocab"] = bpe_vocab_text.encode("utf-8")

    for target_name, payload in extracted_payloads.items():
        target_path = (dest_resolved / target_name).resolve()
        if not target_path.is_relative_to(dest_resolved):
            raise ValueError(f"Extracted destination outside KWS directory blocked: {target_name!r}")
        _atomic_write_bytes(target_path, payload)

    return dest_resolved


def _download_kws_archive_atomic(
    dest_dir: Path,
    *,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Downloads official k2-fsa KWS .tar.bz2 to a temp file, verifies SHA-256, extracts allowlist, and deletes archive."""
    safe_url = validate_hub_download_url(_KWS_ZIPFORMER_EN_ARCHIVE_URL)
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kws_archive_", suffix=".tar.bz2.part", dir=str(dest_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)

    def _validate_redirect(response: httpx.Response) -> None:
        if response.is_redirect:
            location = response.headers.get("location")
            if location:
                target = urljoin(str(response.url), location)
                validate_hub_download_url(target)

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=15.0),
            event_hooks={"response": [_validate_redirect]},
        ) as client:
            with client.stream("GET", safe_url) as res:
                res.raise_for_status()
                total = int(res.headers.get("content-length") or 0)
                if total > _KWS_ZIPFORMER_EN_MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"KWS archive exceeds safety download cap ({total} > {_KWS_ZIPFORMER_EN_MAX_DOWNLOAD_BYTES} bytes)."
                    )
                downloaded = 0
                with open(tmp_path, "wb") as f:
                    for chunk in res.iter_bytes(chunk_size=128 * 1024):
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Download cancelled.")
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > _KWS_ZIPFORMER_EN_MAX_DOWNLOAD_BYTES:
                            raise ValueError(
                                f"KWS archive download stream exceeded safety cap ({_KWS_ZIPFORMER_EN_MAX_DOWNLOAD_BYTES} bytes)."
                            )
                        f.write(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total)
        return extract_kws_archive_safe(tmp_path, dest_dir)
    finally:
        tmp_path.unlink(missing_ok=True)


_PKG_IMPORT_MAP: Dict[str, str] = {
    "kokoro-onnx": "kokoro_onnx",
    "espeakng-loader": "espeakng_loader",
    "faster-whisper": "faster_whisper",
    "opencv-python-headless": "cv2",
    "absl-py": "absl",
    "rapidocr": "rapidocr",
    "mediapipe": "mediapipe",
    "flatbuffers": "flatbuffers",
    "certifi": "certifi",
    "matplotlib": "matplotlib",
}


def get_vision_optin_requirements_path() -> Path:
    return config.SERVER_DIR / "requirements-vision-optin.txt"


def get_vision_mediapipe_requirements_path() -> Path:
    return config.SERVER_DIR / "requirements-vision-mediapipe.txt"


def _parse_hash_lockfile_pins(path: Path) -> Dict[str, str]:
    """Parses exact pkg==ver entries from a --require-hashes lockfile (ignores comments, options, and --hash lines)."""
    pins: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip().rstrip("\\").strip()
        if not line or line.startswith("-"):
            continue
        spec = line.split(";", 1)[0].strip()
        if "==" not in spec:
            raise ValueError(f"Unpinned entry in {path.name}: {line!r}")
        pkg_name = spec.split("==", 1)[0].strip().lower()
        pins[pkg_name] = spec
    return pins


def _load_pinned_optin_packages(manifest_path: Optional[Path] = None) -> Dict[str, str]:
    """Loads exact opt-in vision package pins from the hash-pinned vision lockfiles (single source of truth for Trivy/Dependabot)."""
    if manifest_path is not None:
        return _parse_hash_lockfile_pins(manifest_path)
    pins = _parse_hash_lockfile_pins(get_vision_optin_requirements_path())
    pins.update(_parse_hash_lockfile_pins(get_vision_mediapipe_requirements_path()))
    return pins


# Hash-pinned opt-in vision lockfiles (multi-arch Python 3.12 SHA-256 wheels; installed with --require-hashes --no-deps --only-binary :all:).
_VISION_CORE_PINNED_NAMES: frozenset[str] = frozenset(
    _parse_hash_lockfile_pins(get_vision_optin_requirements_path()).keys()
)
_VISION_MEDIAPIPE_PINNED_NAMES: frozenset[str] = frozenset(
    _parse_hash_lockfile_pins(get_vision_mediapipe_requirements_path()).keys()
)
_PINNED_OPTIN_PACKAGES: Dict[str, str] = _load_pinned_optin_packages()


def _missing_pip_packages(packages: Tuple[str, ...]) -> Tuple[str, ...]:
    """Returns only packages not yet importable in the active runtime (avoids pip writes when pre-bundled)."""
    missing: List[str] = []
    for pkg in packages:
        base_pkg = re.split(r"[=<>!~]", pkg, maxsplit=1)[0].strip().lower()
        mod_name = _PKG_IMPORT_MAP.get(base_pkg, base_pkg.replace("-", "_"))
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pkg)
    return tuple(missing)


def _install_packages(python_exe: str, packages: Tuple[str, ...], *, no_deps: bool = False) -> None:
    if not packages:
        return
    uv_bin = find_uv_executable()
    env = _sanitized_subprocess_env()

    def _run_install(extra_flags: List[str], label: str) -> None:
        if uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", python_exe, *extra_flags]
        else:
            cmd = [python_exe, "-m", "pip", "install", *extra_flags]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, creationflags=_CREATE_NO_WINDOW)
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout or "").strip()[-400:]
            raise RuntimeError(f"Failed to install dependencies ({label}): {err_tail}")

    vision_core_pkgs: List[str] = []
    vision_mediapipe_pkgs: List[str] = []
    other_pkgs: List[str] = []
    for pkg in packages:
        base = re.split(r"[=<>!~]", pkg, maxsplit=1)[0].strip().lower()
        if base in _VISION_MEDIAPIPE_PINNED_NAMES:
            vision_mediapipe_pkgs.append(pkg)
        elif base in _VISION_CORE_PINNED_NAMES:
            vision_core_pkgs.append(pkg)
        else:
            other_pkgs.append(pkg)

    if vision_core_pkgs:
        req_path = get_vision_optin_requirements_path()
        _run_install(
            ["--require-hashes", "--no-deps", "--only-binary", ":all:", "-r", str(req_path)],
            ", ".join(vision_core_pkgs),
        )
    if vision_mediapipe_pkgs:
        mp_path = get_vision_mediapipe_requirements_path()
        _run_install(
            ["--require-hashes", "--no-deps", "--only-binary", ":all:", "-r", str(mp_path)],
            ", ".join(vision_mediapipe_pkgs),
        )
    if other_pkgs:
        extra_flags = ["--only-binary", ":all:"]
        if no_deps:
            extra_flags.append("--no-deps")
        extra_flags.extend(other_pkgs)
        _run_install(extra_flags, ", ".join(other_pkgs))


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=8,
                creationflags=_CREATE_NO_WINDOW,
            )
            return
        except Exception:
            pass
    try:
        proc.kill()
        proc.wait(timeout=3)
    except Exception:
        pass


def _run_cancellable_subprocess(
    cmd: List[str],
    env: Dict[str, str],
    cancel_event: Optional[threading.Event] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> Tuple[int, List[str]]:
    """Runs a subprocess with non-blocking stdout draining and instant tree kill on cancellation."""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Installation cancelled.")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=_CREATE_NO_WINDOW,
    )
    tail: List[str] = []

    def _drain() -> None:
        if proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                tail.append(line)
                if len(tail) > 40:
                    tail.pop(0)
                if on_line:
                    on_line(line)
        except Exception:
            pass

    reader = threading.Thread(target=_drain, name="hub-proc-reader", daemon=True)
    reader.start()

    try:
        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                _kill_process_tree(proc)
                reader.join(timeout=2.0)
                raise InterruptedError("Installation cancelled.")
            time.sleep(0.15)
        reader.join(timeout=3.0)
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Installation cancelled.")
        return int(proc.returncode or 0), tail
    finally:
        if proc.poll() is None:
            _kill_process_tree(proc)


def _rollback_qwen_gpu(venv_dir: Path, weights_dir: Path, preserve_weights: bool = False) -> None:
    """Removes partial venv and .ready.json (and partial weights unless preserving pre-existing weights)."""
    targets = (venv_dir,) if preserve_weights else (venv_dir, weights_dir)
    for target in targets:
        try:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
        except Exception as exc:
            logger.debug("Qwen GPU rollback cleanup note for %s: %s", target, exc)


def _resolve_base_python_for_venv() -> str:
    override = (os.environ.get("AMADEUS_BASE_PYTHON") or "").strip()
    if override and os.path.isfile(override):
        return override
    return sys.executable


def _resolve_qwen_model_id() -> str:
    raw = (os.environ.get("QWEN_MODEL_ID") or DEFAULT_QWEN_MODEL_ID).strip()
    if not _SAFE_HF_REPO_RE.fullmatch(raw):
        raise ValueError(f"Invalid Hugging Face repository id: '{raw}'.")
    return raw


def _check_qwen_disk_space(data_dir: Path, weights_dir: Path, min_total_mb: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    data_free_mb = int(shutil.disk_usage(data_dir).free // (1024 * 1024))
    weights_free_mb = int(shutil.disk_usage(weights_dir).free // (1024 * 1024))

    same_volume = False
    try:
        same_volume = (
            os.path.splitdrive(str(data_dir.resolve()))[0].lower()
            == os.path.splitdrive(str(weights_dir.resolve()))[0].lower()
            and os.stat(data_dir).st_dev == os.stat(weights_dir).st_dev
        )
    except OSError:
        same_volume = data_dir.resolve() == weights_dir.resolve()

    if same_volume:
        if weights_free_mb < min_total_mb:
            raise RuntimeError(
                f"Insufficient free disk space ({weights_free_mb} MB free; at least {min_total_mb} MB / ~10 GB required)."
            )
    else:
        venv_needed = 6144
        weights_needed = max(4096, min_total_mb - venv_needed)
        if data_free_mb < venv_needed:
            raise RuntimeError(
                f"Insufficient free space in {data_dir} for GPU venv ({data_free_mb} MB free; ~{venv_needed} MB required)."
            )
        if weights_free_mb < weights_needed:
            raise RuntimeError(
                f"Insufficient free space in {weights_dir} for Qwen3 weights ({weights_free_mb} MB free; ~{weights_needed} MB required)."
            )


_QWEN_DOWNLOAD_SCRIPT = f"""
import hashlib, os, pathlib, sys
from huggingface_hub import HfApi, hf_hub_download

ALLOWED_EXTS = {sorted(ALLOWED_WEIGHT_EXTENSIONS | {".model"})!r}
BLOCKED_EXTS = {sorted(BLOCKED_PICKLE_EXTENSIONS)!r}
BLOCKED_TOKENS = {tuple(BLOCKED_SUPPLY_CHAIN_TOKENS)!r}

def validate_weight_filename_safe(dest_or_name):
    norm = str(dest_or_name or "").strip().replace("\\\\", "/")
    if norm.startswith("/") or ".." in norm.split("/"):
        raise ValueError(f"Unsafe HF filename blocked: {{dest_or_name!r}}")
    low = norm.lower()
    for tok in BLOCKED_TOKENS:
        if tok in low:
            raise ValueError(f"Blocked non-OSI / restricted artifact '{{dest_or_name}}' (matched '{{tok}}').")
    ext = pathlib.Path(low).suffix
    if ext in BLOCKED_EXTS or (ext and ext not in ALLOWED_EXTS):
        return False
    return True

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()

repo_id = sys.argv[1]
dest_dir = sys.argv[2]
revision = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
os.makedirs(dest_dir, exist_ok=True)
dest_root = pathlib.Path(dest_dir).resolve()
api = HfApi()
info = api.model_info(repo_id=repo_id, revision=revision, files_metadata=True)
files = []
for sibling in info.siblings or []:
    name = getattr(sibling, "rfilename", "") or ""
    if not name or name.startswith("training_") or name.startswith("eval/") or name.endswith(".md") or name == ".gitattributes":
        continue
    if not validate_weight_filename_safe(name):
        continue
    lfs = getattr(sibling, "lfs", None)
    lfs_sha = ""
    if isinstance(lfs, dict):
        lfs_sha = str(lfs.get("sha256") or "").strip().lower()
    elif lfs is not None:
        lfs_sha = str(getattr(lfs, "sha256", "") or "").strip().lower()
    size = int(getattr(sibling, "size", 0) or 0)
    files.append((name, size, lfs_sha))
total_bytes = sum(s for _, s, _ in files)
done_bytes = 0
for name, size, lfs_sha in files:
    out_path = pathlib.Path(
        hf_hub_download(repo_id=repo_id, filename=name, revision=revision, local_dir=dest_dir)
    ).resolve()
    if not out_path.is_relative_to(dest_root):
        raise ValueError(f"Downloaded path escaped dest_dir: {{out_path}}")
    if lfs_sha:
        actual_sha = sha256_file(out_path)
        if actual_sha != lfs_sha:
            out_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {{name}}: expected {{lfs_sha[:12]}}..., got {{actual_sha[:12]}}...")
    done_bytes += size
    print(f"PROGRESS:{{done_bytes}}:{{total_bytes}}:{{name}}", flush=True)
print("DOWNLOAD_OK", flush=True)
""".strip()

_QWEN_SELFTEST_SCRIPT = """
import json, platform, torch, faster_qwen3_tts, peft, soundfile, fastapi, uvicorn
assert torch.cuda.is_available(), "torch.cuda.is_available() returned False (check NVIDIA driver >= 550)"
print(json.dumps({
    "python_version": platform.python_version(),
    "torch_version": getattr(torch, "__version__", ""),
    "cuda_version": getattr(torch.version, "cuda", "") or "",
    "gpu_name": torch.cuda.get_device_name(0),
}))
""".strip()


def _install_qwen_gpu_job(job: HubJob, item: HubCatalogItem, repair: bool = False) -> None:
    from app.services.qwen_tts.qwen_manager import QwenTTSManager

    t_start = time.monotonic()
    job.stage = "validating_hardware"
    job.percent = 5
    job.message = "NVIDIA GPU & disk check"
    job.updated_at = time.monotonic()

    gpu = probe_nvidia_gpu()
    if not gpu.get("available"):
        raise RuntimeError(
            "No NVIDIA GPU detected via nvidia-smi. Qwen3-TTS local GPU requires an NVIDIA GPU; "
            "use Kokoro ONNX (CPU), Edge-TTS, or a remote Qwen3 Colab worker instead."
        )
    vram_total = int(gpu.get("vram_total_mb") or 0)
    if vram_total < (item.min_vram_mb or QWEN_MIN_VRAM_MB):
        raise RuntimeError(
            f"Detected GPU '{gpu.get('name')}' has {vram_total} MB VRAM; "
            f"at least {item.min_vram_mb or QWEN_MIN_VRAM_MB} MB is required for Qwen3-TTS 1.7B."
        )

    uv_bin = find_uv_executable()
    if not uv_bin:
        raise RuntimeError(
            "Bundled 'uv' executable not found. Reinstall OpenAmadeus or install uv on PATH."
        )

    req_path = get_qwen_requirements_path()
    if not req_path.is_file():
        raise RuntimeError(f"Missing GPU requirements manifest: {req_path}")
    req_hash = get_qwen_requirements_hash()
    model_id = _resolve_qwen_model_id()

    venv_dir = get_qwen_venv_dir().resolve()
    weights_dir = get_qwen_weights_dir().resolve()
    data_root = config.DATA_DIR.resolve()
    weights_root = config.get_weights_dir().resolve()
    if not venv_dir.is_relative_to(data_root) or not weights_dir.is_relative_to(weights_root):
        raise ValueError("Invalid Qwen3 installation path.")

    # Preserve already-intact local weights during 1-click repair (skips multi-GB re-download and shields rollback)
    weights_already_present = _dir_has_safetensors(weights_dir)
    preserve_existing_weights = bool(repair and weights_already_present)
    required_disk_mb = QWEN_REPAIR_MIN_FREE_MB if preserve_existing_weights else (item.min_free_mb or QWEN_MIN_FREE_MB)
    _check_qwen_disk_space(data_root, weights_root, required_disk_mb)

    # Stop any active local Qwen worker before touching venv/weights
    QwenTTSManager.shutdown_sync()
    manifest_path = get_qwen_ready_manifest_path(venv_dir)
    if manifest_path.exists():
        manifest_path.unlink(missing_ok=True)

    env = _sanitized_subprocess_env()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["HF_HOME"] = str(weights_dir / ".hf_cache")
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)

    base_py = _resolve_base_python_for_venv()
    venv_py = get_qwen_venv_python(venv_dir)

    try:
        # Phase 2: Create isolated venv
        job.stage = "creating_venv"
        job.percent = 15
        job.message = f"uv venv ({Path(base_py).name})"
        job.updated_at = time.monotonic()
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        rc, tail = _run_cancellable_subprocess(
            [uv_bin, "venv", str(venv_dir), "--python", base_py, "--clear"],
            env=env,
            cancel_event=job.cancel_event,
        )
        if rc != 0 or not venv_py.is_file():
            raise RuntimeError(f"Failed to create isolated Qwen3 venv: {' | '.join(tail[-5:])}")

        # Phase 3: Install PyTorch CUDA + Qwen3 dependencies
        job.stage = "installing_cuda_runtime"
        job.percent = 20
        job.message = "PyTorch CUDA 12.8 + faster-qwen3-tts"
        job.updated_at = time.monotonic()

        pkg_steps = {"count": 0}

        def _on_uv_line(line: str) -> None:
            pkg_steps["count"] += 1
            if any(tok in line for tok in ("Resolved", "Prepared", "Installed", "Downloading", "Using")):
                job.message = line[:96]
                job.percent = min(64, max(job.percent, 20 + min(44, pkg_steps["count"] // 2)))
                job.updated_at = time.monotonic()

        rc, tail = _run_cancellable_subprocess(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(venv_py),
                "--only-binary",
                ":all:",
                "--index-strategy",
                "first-index",
                "--no-cache",
                "-r",
                str(req_path),
            ],
            env=env,
            cancel_event=job.cancel_event,
            on_line=_on_uv_line,
        )
        if rc != 0:
            raise RuntimeError(f"PyTorch CUDA / Qwen3 dependency install failed: {' | '.join(tail[-6:])}")

        # Phase 4: Reuse intact local weights during repair, or download into WEIGHTS_DIR/qwen3
        if preserve_existing_weights:
            job.stage = "verifying_weights"
            job.percent = 85
            job.message = "Reusing local Qwen3-TTS weights"
            job.updated_at = time.monotonic()
        else:
            job.stage = "downloading_weights"
            job.percent = 65
            job.message = model_id
            job.updated_at = time.monotonic()
            weights_dir.mkdir(parents=True, exist_ok=True)

            dl_start = time.monotonic()

            def _on_dl_line(line: str) -> None:
                if line.startswith("PROGRESS:"):
                    parts = line.split(":", 3)
                    if len(parts) == 4:
                        try:
                            done_b = int(parts[1])
                            tot_b = int(parts[2])
                            fname = parts[3]
                            job.downloaded_mb = round(done_b / (1024 * 1024), 1)
                            if tot_b > 0:
                                job.total_mb = round(tot_b / (1024 * 1024), 1)
                                frac = min(1.0, done_b / tot_b)
                                job.percent = min(91, max(65, 65 + int(frac * 26)))
                                elapsed = max(0.5, time.monotonic() - dl_start)
                                rate = done_b / elapsed
                                if rate > 0:
                                    job.eta_s = max(1, int((tot_b - done_b) / rate))
                            job.message = fname[:80]
                            job.updated_at = time.monotonic()
                        except ValueError:
                            pass

            qwen_revision = DEFAULT_QWEN_MODEL_COMMIT if model_id == DEFAULT_QWEN_MODEL_ID else ""
            dl_env = _sanitized_subprocess_env(keep_hf_token=True)
            dl_env.pop("PYTHONPATH", None)
            dl_env.pop("PYTHONHOME", None)
            dl_env["PYTHONNOUSERSITE"] = "1"
            dl_env["PYTHONUTF8"] = "1"
            dl_env["HF_HOME"] = str(weights_dir / ".hf_cache")
            dl_env.pop("HF_HUB_OFFLINE", None)
            dl_env.pop("TRANSFORMERS_OFFLINE", None)
            # ADR-08: Qwen HF Hub download relies on remote LFS metadata (not locally pinned SHA-256), so disallow custom mirrors here.
            dl_env.pop("HF_ENDPOINT", None)
            rc, tail = _run_cancellable_subprocess(
                [str(venv_py), "-u", "-c", _QWEN_DOWNLOAD_SCRIPT, model_id, str(weights_dir), qwen_revision],
                env=dl_env,
                cancel_event=job.cancel_event,
                on_line=_on_dl_line,
            )
            if rc != 0 or not _dir_has_safetensors(weights_dir):
                raise RuntimeError(f"Failed to download Qwen3-TTS weights ({model_id}): {' | '.join(tail[-5:])}")

        # Phase 5: CUDA self-test inside the newly provisioned venv
        job.stage = "verifying_cuda"
        job.percent = 94
        job.message = "torch.cuda.is_available()"
        job.updated_at = time.monotonic()

        rc, tail = _run_cancellable_subprocess(
            [str(venv_py), "-I", "-c", _QWEN_SELFTEST_SCRIPT],
            env=env,
            cancel_event=job.cancel_event,
        )
        if rc != 0:
            raise RuntimeError(f"CUDA self-test failed: {' | '.join(tail[-5:])}")

        probe_meta: Dict[str, Any] = {}
        for line in reversed(tail):
            if line.startswith("{") and line.endswith("}"):
                try:
                    probe_meta = json.loads(line)
                    break
                except Exception:
                    pass

        py_version = str(probe_meta.get("python_version") or platform.python_version())
        py_minor = _extract_python_minor(py_version) or get_expected_python_minor()
        manifest = {
            "item_id": QWEN_GPU_ITEM_ID,
            "schema_version": 2,
            "requirements_sha256": req_hash,
            "python_version": py_version,
            "python_minor": py_minor,
            "model_id": model_id,
            "weights_dir": str(weights_dir),
            "python_exe": str(venv_py),
            "torch_version": probe_meta.get("torch_version", ""),
            "cuda_version": probe_meta.get("cuda_version", ""),
            "gpu_name": probe_meta.get("gpu_name") or gpu.get("name") or "",
            "driver_version": gpu.get("driver_version") or "",
            "installed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "elapsed_sec": round(time.monotonic() - t_start, 1),
        }
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
        invalidate_probe_cache()
    except BaseException:
        _rollback_qwen_gpu(venv_dir, weights_dir, preserve_weights=preserve_existing_weights)
        invalidate_probe_cache()
        raise


def _unload_item_runtime(item_id: str) -> None:
    """Releases open OS/mmap handles for a Model Hub pack before repair or deletion on Windows."""
    if item_id == "kokoro_onnx":
        KokoroTTSManager.unload()
    elif item_id == POCKET_TTS_EN_ITEM_ID:
        try:
            from app.services.pocket_tts.pocket_manager import PocketTTSManager
            PocketTTSManager.unload()
        except Exception:
            pass
    elif item_id in ("whisper_local", PARAKEET_TDT_V3_ITEM_ID, MOONSHINE_BASE_EN_ITEM_ID):
        LocalSTTService.unload()
        gc.collect()
    elif item_id == KWS_ZIPFORMER_EN_ITEM_ID:
        try:
            from app.services.wake_word_service import wake_word_service
            wake_word_service.unload()
        except Exception:
            pass
    elif item_id == DUPLEX_TURN_NANO_ITEM_ID:
        try:
            from app.services.turn_detector import smart_turn_detector
            smart_turn_detector.unload()
        except Exception:
            pass
    elif item_id == QWEN_GPU_ITEM_ID:
        from app.services.qwen_tts.qwen_manager import QwenTTSManager
        QwenTTSManager.shutdown_sync()
    elif item_id == OPENANI_ITEM_ID:
        try:
            from app.services.openani_manager import openani_manager
            openani_manager.shutdown_sync()
        except Exception:
            pass
    elif item_id == WAV2ARKIT_CPU_ITEM_ID:
        try:
            from app.services.wav2arkit_service import wav2arkit_service
            wav2arkit_service.unload()
        except Exception:
            pass
    elif item_id == DEPTH_ANYTHING_ITEM_ID:
        try:
            from app.services.sprites import depth_generator
            depth_generator.unload_session()
        except Exception:
            pass
    elif item_id == MULTILINGUAL_E5_ITEM_ID:
        try:
            from app.db.memory_store import memory_store
            memory_store.unload_embedder()
        except Exception:
            pass
    elif item_id == HS_RERANK_1_ITEM_ID:
        try:
            from app.services.reranker_service import reranker_service
            reranker_service.unload()
        except Exception:
            pass


def _install_openani_job(job: HubJob, item: HubCatalogItem, repair: bool = False) -> None:
    """Provisions isolated DATA_DIR/venvs/openani (cu128 on NVIDIA GPU, cpu-only on E0) + SHA-256 verified weights."""
    t_start = time.monotonic()
    job.stage = "validating_hardware"
    job.percent = 2
    job.message = "Checking GPU, disk space, and uv..."
    job.updated_at = time.monotonic()

    uv_bin = find_uv_executable()
    if not uv_bin:
        raise RuntimeError(
            "Bundled 'uv' executable not found. Reinstall OpenAmadeus or install uv on PATH."
        )

    gpu = probe_nvidia_gpu()
    has_gpu = bool(gpu.get("available"))
    req_path = select_openani_requirements_path(has_nvidia_gpu=has_gpu)
    if not req_path.is_file():
        raise RuntimeError(f"Missing OpenANI-1 requirements manifest: {req_path}")
    req_hash = get_openani_requirements_hash(req_path)

    data_root = config.DATA_DIR.resolve()
    weights_root = config.get_weights_dir().resolve()
    venv_dir = get_openani_venv_dir().resolve()
    weights_dir = get_openani_weights_dir().resolve()
    if not venv_dir.is_relative_to(data_root) or not weights_dir.is_relative_to(weights_root):
        raise ValueError("Refusing OpenANI-1 install outside DATA_DIR/WEIGHTS_DIR.")

    min_free_mb = 3400 if has_gpu else 700
    _check_qwen_disk_space(data_root, weights_root, min_free_mb)

    weights_already_present = get_openani_weight_paths() is not None
    preserve_existing_weights = bool(repair and weights_already_present)
    _unload_item_runtime(OPENANI_ITEM_ID)

    manifest_path = get_openani_ready_manifest_path(venv_dir)
    if manifest_path.is_file():
        manifest_path.unlink(missing_ok=True)

    env = _sanitized_subprocess_env()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"

    base_py = _resolve_base_python_for_venv()
    venv_py = get_openani_venv_python(venv_dir)

    try:
        job.stage = "creating_venv"
        job.percent = 8
        job.message = f"uv venv ({Path(base_py).name})"
        job.updated_at = time.monotonic()
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        rc, tail = _run_cancellable_subprocess(
            [uv_bin, "venv", str(venv_dir), "--python", base_py, "--clear"],
            env=env,
            cancel_event=job.cancel_event,
        )
        if rc != 0 or not venv_py.is_file():
            raise RuntimeError(f"Failed to create isolated OpenANI-1 venv: {' | '.join(tail[-5:])}")

        job.stage = "installing_cuda_runtime" if has_gpu else "installing_deps"
        job.percent = 15
        job.message = f"Installing {req_path.name}..."
        job.updated_at = time.monotonic()

        def _on_uv_line(line: str) -> None:
            if line:
                job.message = line[:140]
                if job.percent < 62:
                    job.percent = min(62, job.percent + 1)
                job.updated_at = time.monotonic()

        rc, tail = _run_cancellable_subprocess(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(venv_py),
                "--only-binary",
                ":all:",
                "--index-strategy",
                "first-index",
                "-r",
                str(req_path),
            ],
            env=env,
            cancel_event=job.cancel_event,
            on_line=_on_uv_line,
        )
        if rc != 0:
            raise RuntimeError(f"Failed to install OpenANI-1 runtime: {' | '.join(tail[-5:])}")

        if not preserve_existing_weights:
            job.stage = "downloading_weights"
            job.percent = 65
            job.total_mb = float(item.size_mb)
            job.message = "Downloading OpenANI-1 .safetensors weights..."
            job.updated_at = time.monotonic()
            wdir = config.get_weights_dir().resolve()
            wdir.mkdir(parents=True, exist_ok=True)
            total_files = len(item.files)
            for idx, fspec in enumerate(item.files):
                if job.cancel_event.is_set():
                    raise InterruptedError("Download cancelled.")
                dest = (wdir / fspec.rel_dest).resolve()
                if not dest.is_relative_to(wdir):
                    raise ValueError(f"Refusing unsafe destination path: {fspec.rel_dest}")
                job.message = f"({idx + 1}/{total_files}) {dest.name}"
                job.updated_at = time.monotonic()
                base_pct = 65 + idx * 14

                def _dl_cb(done_b: int, tot_b: int, _base: int = base_pct) -> None:
                    job.downloaded_mb = round(done_b / (1024 * 1024), 1)
                    if tot_b > 0:
                        frac = done_b / tot_b
                        job.percent = min(92, max(_base, _base + int(frac * 14)))
                        elapsed = max(0.5, time.monotonic() - t_start)
                        rate = done_b / elapsed
                        if rate > 0:
                            job.eta_s = max(1, int((tot_b - done_b) / rate))
                    job.updated_at = time.monotonic()

                download_file_atomic(
                    fspec.url,
                    dest,
                    cancel_event=job.cancel_event,
                    progress_cb=_dl_cb,
                    expected_sha256=fspec.sha256,
                    max_bytes=256 * 1024 * 1024,
                )
        else:
            job.percent = 90
            job.message = "Preserving intact OpenANI-1 weights..."
            job.updated_at = time.monotonic()

        job.stage = "verifying_cuda" if has_gpu else "verifying"
        job.percent = 94
        job.message = "Verifying OpenANI-1 runtime (torch/numpy/scipy)..."
        job.updated_at = time.monotonic()
        rc, tail = _run_cancellable_subprocess(
            [str(venv_py), "-I", "-c", _OPENANI_SELFTEST_SCRIPT],
            env=env,
            cancel_event=job.cancel_event,
        )
        if rc != 0:
            raise RuntimeError(f"OpenANI-1 self-test failed: {' | '.join(tail[-5:])}")
        probe_meta: Dict[str, Any] = {}
        for line in reversed(tail):
            if line.strip().startswith("{"):
                try:
                    probe_meta = json.loads(line.strip())
                    break
                except Exception:
                    pass

        manifest = {
            "item_id": OPENANI_ITEM_ID,
            "requirements_file": req_path.name,
            "requirements_sha256": req_hash,
            "python_exe": str(venv_py),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "torch_version": probe_meta.get("torch_version", ""),
            "cuda_available": bool(probe_meta.get("cuda_available", False)),
            "cuda_version": probe_meta.get("cuda_version", ""),
            "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        invalidate_probe_cache()
        job.percent = 100
        job.stage = "done"
        job.message = "OpenANI-1 ready"
        job.updated_at = time.monotonic()
    except Exception:
        if venv_dir.is_dir() and venv_dir.is_relative_to(data_root) and venv_dir != data_root:
            shutil.rmtree(venv_dir, ignore_errors=True)
        if (
            not preserve_existing_weights
            and weights_dir.is_dir()
            and weights_dir.is_relative_to(weights_root)
            and weights_dir != weights_root
        ):
            shutil.rmtree(weights_dir, ignore_errors=True)
        raise


def _run_install_job(job: HubJob, item: HubCatalogItem, repair: bool = False) -> None:
    if item.id == QWEN_GPU_ITEM_ID:
        _install_qwen_gpu_job(job, item, repair=repair)
        return
    if item.id == OPENANI_ITEM_ID:
        _install_openani_job(job, item, repair=repair)
        return

    wdir = config.get_weights_dir().resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(wdir)
    free_mb = int(usage.free // (1024 * 1024))
    needed_mb = item.size_mb + 150
    if free_mb < needed_mb:
        raise RuntimeError(
            f"Insufficient free space in {wdir} ({free_mb} MB free; ~{needed_mb} MB required)."
        )

    job.total_mb = float(item.size_mb)
    t_start = time.monotonic()

    installed_runtime_pkgs = False
    missing_pkgs = _missing_pip_packages(item.core_pip_packages) if item.core_pip_packages else ()
    if missing_pkgs:
        if job.cancel_event.is_set():
            raise InterruptedError("Download cancelled.")
        job.stage = "installing_deps"
        job.percent = 10
        job.message = ", ".join(missing_pkgs)
        job.updated_at = time.monotonic()
        _install_packages(sys.executable, missing_pkgs)
        installed_runtime_pkgs = True

    missing_no_deps = _missing_pip_packages(item.no_deps_pip_packages) if item.no_deps_pip_packages else ()
    if missing_no_deps:
        if job.cancel_event.is_set():
            raise InterruptedError("Download cancelled.")
        job.stage = "installing_deps"
        job.percent = 20
        job.message = ", ".join(missing_no_deps)
        job.updated_at = time.monotonic()
        _install_packages(sys.executable, missing_no_deps, no_deps=True)
        installed_runtime_pkgs = True

    if installed_runtime_pkgs:
        _invalidate_runtime_import_caches()

    if repair and item.id in (
        MULTILINGUAL_E5_ITEM_ID,
        "whisper_local",
        PARAKEET_TDT_V3_ITEM_ID,
        MOONSHINE_BASE_EN_ITEM_ID,
        KWS_ZIPFORMER_EN_ITEM_ID,
        DUPLEX_TURN_NANO_ITEM_ID,
        DEPTH_ANYTHING_ITEM_ID,
        POCKET_TTS_EN_ITEM_ID,
        "kokoro_onnx",
    ):
        # Release active ONNX / CTranslate2 file handles before overwriting on Windows.
        try:
            _unload_item_runtime(item.id)
        except Exception:
            pass

    if item.id == KWS_ZIPFORMER_EN_ITEM_ID:
        job.stage = "downloading"
        job.message = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M"
        job.updated_at = time.monotonic()
        kws_dir = (wdir / item.weight_subdir).resolve()
        if not kws_dir.is_relative_to(wdir):
            raise ValueError("Download destination outside WEIGHTS_DIR blocked.")

        def _kws_cb(done_b: int, tot_b: int) -> None:
            job.downloaded_mb = round(done_b / (1024 * 1024), 1)
            if tot_b > 0:
                job.percent = min(95, max(10, int((done_b / tot_b) * 95)))
                elapsed = max(0.5, time.monotonic() - t_start)
                rate = done_b / elapsed
                if rate > 0:
                    job.eta_s = max(1, int((tot_b - done_b) / rate))
            job.updated_at = time.monotonic()

        _download_kws_archive_atomic(kws_dir, cancel_event=job.cancel_event, progress_cb=_kws_cb)
        job.downloaded_mb = float(item.size_mb)
        job.percent = 100
        job.updated_at = time.monotonic()

    if item.files:
        job.stage = "downloading"
        total_files = len(item.files)
        for idx, fspec in enumerate(item.files, 1):
            if job.cancel_event.is_set():
                raise InterruptedError("Download cancelled.")
            dest = (wdir / fspec.rel_dest).resolve()
            if not dest.is_relative_to(wdir):
                raise ValueError("Download destination outside WEIGHTS_DIR blocked.")
            job.message = f"({idx}/{total_files}) {dest.name}"
            job.updated_at = time.monotonic()

            def _dl_cb(done_b: int, tot_b: int) -> None:
                job.downloaded_mb = round(done_b / (1024 * 1024), 1)
                if tot_b > 0:
                    frac = done_b / tot_b
                    base_pct = int(((idx - 1) / total_files) * 100)
                    span = int((1 / total_files) * 100)
                    job.percent = min(99, max(10, base_pct + int(frac * span)))
                    elapsed = max(0.5, time.monotonic() - t_start)
                    rate = done_b / elapsed
                    if rate > 0:
                        job.eta_s = max(1, int((tot_b - done_b) / rate))
                job.updated_at = time.monotonic()

            pack_max_bytes = max(64 * 1024 * 1024, int(item.size_mb) * 2 * 1024 * 1024)
            download_file_atomic(
                fspec.url,
                dest,
                cancel_event=job.cancel_event,
                progress_cb=_dl_cb,
                expected_sha256=fspec.sha256,
                max_bytes=pack_max_bytes,
            )

    if installed_runtime_pkgs or item.tier == "vision":
        _invalidate_runtime_import_caches()
    else:
        invalidate_probe_cache()


def _prune_finished_jobs_locked() -> None:
    if len(_jobs) <= _MAX_RETAINED_JOBS:
        return
    finished = sorted(
        ((jid, j.updated_at) for jid, j in _jobs.items() if j.done),
        key=lambda pair: pair[1],
    )
    excess = len(_jobs) - _MAX_RETAINED_JOBS
    for jid, _ in finished[:excess]:
        _jobs.pop(jid, None)


def _start_job(item_id: str, repair: bool = False) -> str:
    if item_id not in MODEL_HUB_CATALOG:
        raise ValueError(f"Unknown Model Hub item: {item_id}")
    item = MODEL_HUB_CATALOG[item_id]

    with _jobs_lock:
        for existing in _jobs.values():
            if existing.item_id == item_id and not existing.done:
                return existing.job_id
        _prune_finished_jobs_locked()
        job_id = uuid.uuid4().hex[:12]
        job = HubJob(job_id=job_id, item_id=item_id, total_mb=float(item.size_mb))
        _jobs[job_id] = job

    async def _runner() -> None:
        try:
            if repair:
                await asyncio.to_thread(_run_install_job, job, item, True)
            else:
                await asyncio.to_thread(_run_install_job, job, item)
            if item_id == MULTILINGUAL_E5_ITEM_ID:
                try:
                    from app.db.embeddings import build_default_embedder
                    from app.db.memory_store import memory_store

                    await asyncio.to_thread(memory_store.switch_embedder, build_default_embedder(), create_backup=True)
                except Exception as exc:
                    logger.warning("Post-install E5 re-index skipped: %s", exc)
            elif item_id == DUPLEX_TURN_NANO_ITEM_ID:
                _unload_item_runtime(DUPLEX_TURN_NANO_ITEM_ID)
            elif item_id == HS_RERANK_1_ITEM_ID:
                _unload_item_runtime(HS_RERANK_1_ITEM_ID)
            job.stage = "done"
            job.percent = 100
            job.eta_s = 0
            job.done = True
            job.updated_at = time.monotonic()
        except InterruptedError as exc:
            job.stage = "cancelled"
            job.cancelled = True
            job.error = str(exc)
            job.message = str(exc)
            job.done = True
            job.updated_at = time.monotonic()
        except Exception as exc:
            logger.warning("Model Hub install job %s (%s) failed: %s", job_id, item_id, exc)
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.done = True
            job.updated_at = time.monotonic()

    asyncio.create_task(_runner())
    return job_id


def start_install_job(item_id: str) -> str:
    return _start_job(item_id, repair=False)


def start_repair_job(item_id: str) -> str:
    return _start_job(item_id, repair=True)


def cancel_install_job(job_id: str) -> bool:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return False
    job.cancel_event.set()
    job.cancelled = True
    return True


def get_job(job_id: str) -> Optional[HubJob]:
    with _jobs_lock:
        return _jobs.get(job_id)


def delete_item_weights(item_id: str) -> Dict[str, Any]:
    if item_id not in MODEL_HUB_CATALOG:
        raise ValueError(f"Unknown Model Hub item: {item_id}")
    item = MODEL_HUB_CATALOG[item_id]

    # Release open OS/mmap file handles before rmtree on Windows.
    _unload_item_runtime(item_id)

    removed = False
    if item_id == QWEN_GPU_ITEM_ID:
        data_root = config.DATA_DIR.resolve()
        venv_dir = get_qwen_venv_dir().resolve()
        if not venv_dir.is_relative_to(data_root) or venv_dir == data_root:
            raise ValueError("Invalid Qwen3 venv removal path.")
        if venv_dir.is_dir():
            shutil.rmtree(venv_dir)
            removed = True
        if not has_other_gpu_worker_dependents(QWEN_GPU_ITEM_ID):
            unified_dir = get_gpu_worker_venv_dir().resolve()
            if unified_dir.is_relative_to(data_root) and unified_dir != data_root and unified_dir.is_dir():
                shutil.rmtree(unified_dir)
                removed = True
    elif item_id == OPENANI_ITEM_ID:
        data_root = config.DATA_DIR.resolve()
        venv_dir = get_openani_venv_dir().resolve()
        if not venv_dir.is_relative_to(data_root) or venv_dir == data_root:
            raise ValueError("Invalid OpenANI-1 venv removal path.")
        if venv_dir.is_dir():
            shutil.rmtree(venv_dir)
            removed = True
        if not has_other_gpu_worker_dependents(OPENANI_ITEM_ID):
            unified_dir = get_gpu_worker_venv_dir().resolve()
            if unified_dir.is_relative_to(data_root) and unified_dir != data_root and unified_dir.is_dir():
                shutil.rmtree(unified_dir)
                removed = True
    elif item_id == DUPLEX_TURN_SMALL_ITEM_ID:
        data_root = config.DATA_DIR.resolve()
        if not has_other_gpu_worker_dependents(DUPLEX_TURN_SMALL_ITEM_ID):
            unified_dir = get_gpu_worker_venv_dir().resolve()
            if unified_dir.is_relative_to(data_root) and unified_dir != data_root and unified_dir.is_dir():
                shutil.rmtree(unified_dir)
                removed = True
    elif item_id == FACE3D_LAM_ITEM_ID:
        data_root = config.DATA_DIR.resolve()
        if not has_other_gpu_worker_dependents(FACE3D_LAM_ITEM_ID):
            unified_dir = get_gpu_worker_venv_dir().resolve()
            if unified_dir.is_relative_to(data_root) and unified_dir != data_root and unified_dir.is_dir():
                shutil.rmtree(unified_dir)
                removed = True

    for root in config.get_weights_search_roots():
        root_resolved = root.resolve()
        target = (root_resolved / item.weight_subdir).resolve()
        if not target.is_relative_to(root_resolved) or target == root_resolved:
            raise ValueError("Invalid weight removal path.")
        if target.is_dir():
            shutil.rmtree(target)
            removed = True

    if item_id == MULTILINGUAL_E5_ITEM_ID and removed:
        try:
            from app.db.embeddings import build_default_embedder
            from app.db.memory_store import memory_store

            memory_store.switch_embedder(build_default_embedder(), create_backup=True)
        except Exception as exc:
            logger.warning("Post-uninstall fallback re-index skipped: %s", exc)

    if item.tier == "vision":
        _invalidate_runtime_import_caches()
    else:
        invalidate_probe_cache()
    return {"status": "ok", "item_id": item_id, "removed": removed}
