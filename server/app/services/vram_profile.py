"""Lightweight VRAM Profile Coordinator (ADR-05) with user-configurable TTS & Vision offload toggles.

Zero PyTorch / zero extra dependencies. Uses nvidia-smi probe (system_probe.py)
and desktop fullscreen game-mode telemetry (sensors.py) to prevent GPU OOM
when local LLMs / VLMs compete with local Qwen3-TTS (~4.6 GB VRAM).
"""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from app.services.llm.catalog import estimate_model_vram_mb
from app.services.system_probe import probe_nvidia_gpu

logger = logging.getLogger(__name__)

VALID_VRAM_PROFILES = (
    "auto",
    "tier_6gb",
    "tier_8gb",
    "tier_12gb",
    "tier_16gb",
    "tier_24gb",
    "balanced_8gb",
    "gpu_abundant",
    "cloud_cpu",
    "manual",
    "e0",
    "e1_a",
    "e1_b",
    "e1_c",
    "e1_d",
)

QWEN_LOCAL_VRAM_MB = 4600
QWEN_06B_VRAM_MB = 2200
LOCAL_VLM_VRAM_MB = 3500
RAG_GPU_06B_VRAM_MB = 1400  # Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B fp16/bf16 on local GPU
RAG_GPU_4B_VRAM_MB = 4200  # Qwen3-Embedding-4B + Qwen3-Reranker-0.6B on 24 GB+ local GPU
DUPLEX_TURN_SMALL_VRAM_MB = 1650  # DuplexTurn Small v2.1 (~1.6 GB weights) on 16 GB/24 GB+ local GPU
FACE3D_LAM_VRAM_MB = 425  # LAM_Audio2Expression measured peak VRAM (408.1 MB loaded / 425.1 MB peak)
OPENANI_GPU_VRAM_MB = 154  # 153.2 MB measured peak VRAM (Body + Face ARKit)
OPENANI_GPU_ENTER_HEADROOM_MB = 256  # Hysteresis entry threshold above ANTI_SYSMEM_MARGIN_MB
OPENANI_GPU_EXIT_HEADROOM_MB = 154  # Hysteresis exit threshold above ANTI_SYSMEM_MARGIN_MB
VALID_OPENANI_MODES = ("auto", "cpu", "off")
DESKTOP_VRM_RESERVE_MB = 973  # 0.95 GB: Win11 DWM + Electron 45 + VRM MToon stage
ANTI_SYSMEM_MARGIN_MB = 666  # 0.65 GB minimum margin anti-Sysmem Fallback
VRAM_SAFETY_MARGIN_MB = 1024
COEXIST_MIN_TOTAL_VRAM_MB = 12000
GPU_PROBE_TTL_SEC = 5.0
LOCAL_LLM_IDLE_TTL_SEC = 300.0

RECOMMENDED_KV_CACHE_FLAGS: Tuple[str, ...] = (
    "--jinja",
    "--kv-unified",
    "--cache-prompt",
    "--cache-reuse",
    "256",
    "--flash-attn",
    "on",
    "-ctk",
    "q8_0",
    "-ctv",
    "q8_0",
)

ENVELOPE_SUBPROFILES: Dict[str, Dict[str, Any]] = {
    "E0": {
        "id": "e0",
        "envelope": "E0",
        "vram_ceiling_mb": 0,
        "desktop_reserve_mb": 0,
        "anti_sysmem_margin_mb": 0,
        "neural_vram_budget_mb": 0,
        "expected_free_margin_mb": 0,
        "ram_budget_mb": 4096,
        "active_stack": [
            "Cloud LLM / CPU fallback",
            "CPU Vision (0 GB VRAM)",
            "Pocket/Kokoro CPU TTS",
            "Parakeet/Moonshine CPU STT",
        ],
    },
    "E1-A": {
        "id": "e1_a",
        "envelope": "E1",
        "vram_ceiling_mb": 6144,
        "desktop_reserve_mb": DESKTOP_VRM_RESERVE_MB,
        "anti_sysmem_margin_mb": ANTI_SYSMEM_MARGIN_MB,
        "neural_vram_budget_mb": 4400,
        "expected_free_margin_mb": 6144 - DESKTOP_VRM_RESERVE_MB - 4400,
        "ram_budget_mb": 6144,
        "active_stack": [
            "Qwen3.5-4B Q4 (--no-mmproj, KV q8_0)",
            "CPU Vision (0 GB VRAM)",
            "Pocket/Kokoro CPU TTS",
            "CPU STT + Turn Detector",
        ],
    },
    "E1-B": {
        "id": "e1_b",
        "envelope": "E1",
        "vram_ceiling_mb": 6144,
        "desktop_reserve_mb": DESKTOP_VRM_RESERVE_MB,
        "anti_sysmem_margin_mb": ANTI_SYSMEM_MARGIN_MB,
        "neural_vram_budget_mb": 4500,
        "expected_free_margin_mb": 6144 - DESKTOP_VRM_RESERVE_MB - 4500,
        "ram_budget_mb": 6144,
        "active_stack": [
            "Cloud LLM",
            "Local Qwen3-TTS GPU",
            "CPU Vision (0 GB VRAM)",
            "CPU STT + Turn Detector",
        ],
    },
    "E1-C": {
        "id": "e1_c",
        "envelope": "E1",
        "vram_ceiling_mb": 6144,
        "desktop_reserve_mb": DESKTOP_VRM_RESERVE_MB,
        "anti_sysmem_margin_mb": ANTI_SYSMEM_MARGIN_MB,
        "neural_vram_budget_mb": 4400,
        "expected_free_margin_mb": 6144 - DESKTOP_VRM_RESERVE_MB - 4400,
        "ram_budget_mb": 6144,
        "active_stack": [
            "Cloud LLM",
            "On-demand Local VLM",
            "Pocket/Kokoro CPU TTS",
            "CPU STT + Turn Detector",
        ],
    },
    "E1-D": {
        "id": "e1_d",
        "envelope": "E1",
        "vram_ceiling_mb": 6144,
        "desktop_reserve_mb": DESKTOP_VRM_RESERVE_MB,
        "anti_sysmem_margin_mb": ANTI_SYSMEM_MARGIN_MB,
        "neural_vram_budget_mb": 0,
        "expected_free_margin_mb": 6144 - DESKTOP_VRM_RESERVE_MB,
        "ram_budget_mb": 4096,
        "active_stack": [
            "Cloud LLM",
            "CPU Vision (0 GB VRAM)",
            "Pocket/Kokoro CPU TTS",
            "Fullscreen Game / Low-VRAM Safe Mode",
        ],
    },
}

_SUBPROFILE_KEY_BY_PROFILE = {
    "e0": "E0",
    "e1_a": "E1-A",
    "e1_b": "E1-B",
    "e1_c": "E1-C",
    "e1_d": "E1-D",
}

_QWEN35_MODEL_RE = re.compile(r"qwen[-_\s]*3[._]5", re.I)
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "on", "yes"})
_KV_REPROCESS_TOKEN = "forcing full prompt re-processing"


def is_qwen35_model(model_name: str) -> bool:
    return bool(_QWEN35_MODEL_RE.search((model_name or "").strip()))


def sanitize_llamacpp_env(
    env: Optional[Mapping[str, str]],
    model_name: str,
) -> Tuple[Dict[str, str], List[str]]:
    """Forces GGML_CUDA_GRAPH_OPT=0 for Qwen3.5 models without mutating the caller's mapping."""
    out: Dict[str, str] = dict(env) if env is not None else {}
    warnings: List[str] = []
    raw_val = out.get("GGML_CUDA_GRAPH_OPT")
    if (
        raw_val is not None
        and str(raw_val).strip().lower() in _TRUTHY_ENV_VALUES
        and is_qwen35_model(model_name)
    ):
        out["GGML_CUDA_GRAPH_OPT"] = "0"
        warnings.append(
            f"GGML_CUDA_GRAPH_OPT=1 blocked for Qwen3.5 model '{model_name.strip()}'; forced to 0 to prevent llama.cpp CUDA graph instability."
        )
    return out, warnings


def build_llamacpp_server_flags(
    model_name: str = "",
    *,
    cpu_vision_active: bool = True,
    vram_tier: str = "6gb",
) -> Tuple[str, ...]:
    """Builds hardened llama-server flags with KV cache quantization and --no-mmproj under CPU vision."""
    kv_quant = "f16" if vram_tier in ("16gb", "16gb_plus", "24gb_plus") else "q8_0"
    flags: List[str] = [
        "--jinja",
        "--kv-unified",
        "--cache-prompt",
        "--cache-reuse",
        "256",
        "--flash-attn",
        "on",
        "-ctk",
        kv_quant,
        "-ctv",
        kv_quant,
    ]
    if vram_tier in ("6gb", "8gb"):
        flags.extend(["-np", "1"])
    if cpu_vision_active:
        flags.append("--no-mmproj")
    return tuple(flags)


def detect_llamacpp_kv_reprocess(log_text: str) -> bool:
    return _KV_REPROCESS_TOKEN in (log_text or "").lower()

VRAM_TIER_RECOMMENDATIONS: Dict[str, Dict[str, Any]] = {
    "cpu_only": {
        "llm": ["VisionPsy2-850M (CPU)", "Cloud LLM (Groq/Gemini/OpenAI)"],
        "tts": "kokoro_cpu",
        "continuous_perception": "cpu_0gb_vram",
        "coexistence": False,
        "kv_cache_quant": "q8_0",
    },
    "6gb": {
        "llm": ["Qwen3.5-4B (~4.1 GB Q4)"],
        "tts": "kokoro_cpu_or_remote",
        "continuous_perception": "cpu_0gb_vram",
        "coexistence": False,
        "kv_cache_quant": "q8_0",
    },
    "8gb": {
        "llm": ["Qwen3.5-4B (~4.1 GB Q4)", "Qwen3-VL-4B-Instruct (~5.4 GB Q4)"],
        "tts": "kokoro_cpu_or_qwen_0.6b",
        "continuous_perception": "cpu_0gb_vram",
        "coexistence": False,
        "kv_cache_quant": "q8_0",
    },
    "12gb": {
        "llm": ["Qwen3.5-4B (~4.1 GB Q4) + Qwen3-TTS 1.7B", "Qwen3.5-9B (~7.7 GB Q4) + Qwen3-TTS 0.6B"],
        "tts": "qwen3_local_coexist",
        "continuous_perception": "cpu_0gb_vram",
        "rag_gpu": "qwen3_0.6b_optional",
        "turn_detector": "duplex_turn_nano_cpu",
        "coexistence": True,
        "kv_cache_quant": "q8_0",
    },
    "16gb": {
        "llm": ["Qwen3.5-9B (~7.7 GB Q4) + Qwen3-TTS 1.7B", "MiniCPM-V 4.5 8B (~7.3 GB Q4)"],
        "tts": "qwen3_local_coexist",
        "continuous_perception": "cpu_0gb_vram",
        "rag_gpu": "qwen3_0.6b_local",
        "turn_detector": "duplex_turn_small_gpu_optional",
        "coexistence": True,
        "kv_cache_quant": "f16",
    },
    "16gb_plus": {
        "llm": ["Qwen3.5-9B (~7.7 GB Q4) + Qwen3-TTS 1.7B", "MiniCPM-V 4.5 8B (~7.3 GB Q4)"],
        "tts": "qwen3_local_coexist",
        "continuous_perception": "cpu_0gb_vram",
        "rag_gpu": "qwen3_0.6b_local",
        "turn_detector": "duplex_turn_small_gpu_optional",
        "coexistence": True,
        "kv_cache_quant": "f16",
    },
    "24gb_plus": {
        "llm": ["Qwen3.5-14B / 27B (Q4) + Qwen3-TTS 1.7B", "Full local LLM + VLM + TTS coexistence"],
        "tts": "qwen3_local_coexist",
        "continuous_perception": "cpu_0gb_vram",
        "rag_gpu": "qwen3_4b_or_0.6b_local",
        "turn_detector": "duplex_turn_small_gpu",
        "coexistence": True,
        "kv_cache_quant": "f16",
    },
}


def estimate_optional_gpu_modules_vram_mb(
    vram_tier: str,
    *,
    rag_gpu_active: bool = False,
    duplex_turn_small_active: bool = False,
    face3d_lam_active: bool = False,
    rag_model_size: str = "0.6b",
) -> int:
    """Accounts for optional local GPU worker RAG, DuplexTurn Small, and face3d_lam budgets."""
    tier = (vram_tier or "cpu_only").strip().lower()
    if tier == "cpu_only":
        return 0
    total = FACE3D_LAM_VRAM_MB if face3d_lam_active else 0
    if tier in ("6gb", "8gb"):
        return total
    if rag_gpu_active:
        if tier == "24gb_plus" and (rag_model_size or "").strip().lower() == "4b":
            total += RAG_GPU_4B_VRAM_MB
        else:
            total += RAG_GPU_06B_VRAM_MB
    if duplex_turn_small_active and tier in ("16gb", "16gb_plus", "24gb_plus"):
        total += DUPLEX_TURN_SMALL_VRAM_MB
    return total


def classify_vram_tier(vram_total_mb: int, has_gpu: bool, requested_profile: str = "auto") -> str:
    if requested_profile in ("cloud_cpu", "e0"):
        return "cpu_only"
    if requested_profile in ("tier_6gb", "e1_a", "e1_b", "e1_c", "e1_d"):
        return "6gb"
    if requested_profile in ("tier_8gb", "balanced_8gb"):
        return "8gb"
    if requested_profile == "tier_12gb":
        return "12gb"
    if requested_profile in ("tier_16gb", "16gb_plus"):
        return "16gb"
    if requested_profile in ("tier_24gb", "24gb_plus", "gpu_abundant"):
        return "24gb_plus"
    if not has_gpu or vram_total_mb <= 0:
        return "cpu_only"
    if vram_total_mb < 7500:
        return "6gb"
    if vram_total_mb < 11500:
        return "8gb"
    if vram_total_mb < 15500:
        return "12gb"
    if vram_total_mb < 22000:
        return "16gb"
    return "24gb_plus"


def classify_hardware_envelope(vram_total_mb: int, has_gpu: bool, requested_profile: str = "auto") -> str:
    tier = classify_vram_tier(vram_total_mb, has_gpu, requested_profile)
    if tier == "cpu_only":
        return "E0"
    if tier in ("6gb", "8gb"):
        return "E1"
    if tier == "12gb":
        return "E2"
    return "E3"


def _resolve_active_subprofile(
    *,
    req_profile: str,
    envelope: str,
    local_llm_active: bool,
    game_mode_active: bool,
    qwen_local_running: bool,
) -> str:
    if req_profile in _SUBPROFILE_KEY_BY_PROFILE:
        return _SUBPROFILE_KEY_BY_PROFILE[req_profile]
    if envelope == "E0":
        return "E0"
    if envelope == "E1":
        if game_mode_active:
            return "E1-D"
        if local_llm_active:
            return "E1-A"
        if qwen_local_running:
            return "E1-B"
        return "E1-A"
    return envelope


@dataclass(frozen=True)
class VramPolicyDecision:
    profile_requested: str
    effective_profile: str
    allow_local_qwen_tts: bool
    allow_local_vision: bool
    recommended_tts_route: str  # "local_qwen" | "offload_remote_or_cpu" | "manual_keep"
    recommended_vision_route: str  # "local_vlm" | "offload_cloud_or_pause" | "manual_keep"
    reason_code: str
    gpu: Dict[str, Any]
    local_llm_active: bool
    local_llm_model: str
    estimated_local_llm_mb: int
    game_mode_active: bool
    qwen_local_running: bool
    auto_offload_local_tts: bool
    auto_offload_local_vision: bool
    vram_tier: str = "cpu_only"
    continuous_perception_vram_mb: int = 0
    coexistence_plan: Dict[str, Any] = None  # type: ignore[assignment]
    kv_cache_flags: Tuple[str, ...] = RECOMMENDED_KV_CACHE_FLAGS
    envelope: str = "E0"
    active_subprofile: str = "E0"
    available_subprofiles: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(ENVELOPE_SUBPROFILES)
    )
    desktop_reserve_mb: int = DESKTOP_VRM_RESERVE_MB
    anti_sysmem_margin_mb: int = ANTI_SYSMEM_MARGIN_MB
    llamacpp_flags: Tuple[str, ...] = RECOMMENDED_KV_CACHE_FLAGS
    llamacpp_warnings: Tuple[str, ...] = ()
    openani_mode: str = "off"  # "off" | "auto" | "cpu" (experimental, off by default in v0.9.5)
    openani_device: str = "disabled"  # "disabled" | "gpu" | "cpu"
    openani_locked_device: Optional[str] = None  # latched per session/worker start
    openani_reason_code: str = "user_disabled"
    effective_free_vram_mb: int = 0
    local_neural_committed_mb: int = 0
    tts_is_remote: bool = True
    motion_profile_alias: Optional[str] = None
    remote_gpu_worker: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_PROFILE_ALIASES: Dict[str, str] = {
    "16gb_plus": "tier_16gb",
    "24gb_plus": "tier_24gb",
}


def _normalize_profile(profile: Optional[str]) -> str:
    clean = (profile or "").strip().lower().replace("-", "_")
    clean = _PROFILE_ALIASES.get(clean, clean)
    if clean in VALID_VRAM_PROFILES:
        return clean
    return "auto"


def _normalize_openani_mode(mode: Optional[str]) -> str:
    clean = (mode or "").strip().lower()
    if clean in VALID_OPENANI_MODES:
        return clean
    return "off"


def _is_tts_endpoint_remote(
    tts_engine: str,
    qwen_mode: str,
    qwen_remote_url: str,
    qwen_local_running: bool,
) -> bool:
    eng = (tts_engine or "qwen3").strip().lower()
    if eng in ("kokoro", "pocket", "edge", "browser", "none"):
        return True
    if eng == "qwen3":
        mode = (qwen_mode or "remote").strip().lower()
        if mode == "local":
            return False
        if mode == "remote":
            return not qwen_local_running
        if qwen_remote_url.strip():
            return not qwen_local_running
    return not qwen_local_running


def _evaluate_openani_allocation(
    *,
    openani_mode: str,
    req_profile: str,
    active_subprofile: str,
    has_gpu: bool,
    vram_total: int,
    vram_free: int,
    local_llm_active: bool,
    llm_mb: int,
    qwen_local_running: bool,
    qwen_tts_vram_mb: int,
    tts_is_remote: bool,
    local_vlm_active: bool,
    game_mode_active: bool,
    current_openani_device: Optional[str],
) -> Tuple[str, str, int, int, Optional[str]]:
    """Computes OpenANI-1 device ('gpu' | 'cpu' | 'disabled') using local-only VRAM accounting + hysteresis."""
    norm_mode = _normalize_openani_mode(openani_mode)

    # Only workloads actually occupying local GPU VRAM count against local headroom.
    local_llm_committed = max(0, int(llm_mb)) if local_llm_active else 0
    local_tts_committed = 0
    if qwen_local_running:
        local_tts_committed = max(1200, int(qwen_tts_vram_mb))
    elif not tts_is_remote and active_subprofile != "E1-A":
        local_tts_committed = max(1200, int(qwen_tts_vram_mb))
    elif active_subprofile == "E1-B" and not tts_is_remote:
        local_tts_committed = max(1200, int(qwen_tts_vram_mb))
    local_vlm_committed = LOCAL_VLM_VRAM_MB if local_vlm_active else 0

    local_neural_committed_mb = local_llm_committed + local_tts_committed + local_vlm_committed

    if has_gpu and vram_total > 0:
        static_headroom = (
            vram_total
            - DESKTOP_VRM_RESERVE_MB
            - ANTI_SYSMEM_MARGIN_MB
            - local_neural_committed_mb
        )
        runtime_headroom = (
            (vram_free - ANTI_SYSMEM_MARGIN_MB) if vram_free > 0 else static_headroom
        )
        effective_free_vram_mb = int(min(static_headroom, runtime_headroom))
    else:
        effective_free_vram_mb = 0

    motion_alias: Optional[str] = None
    if active_subprofile == "E1-A":
        motion_alias = "E1-Local4B+Motion"
    elif active_subprofile == "E1-B":
        motion_alias = "E1-Voice+Motion"

    if norm_mode == "off":
        return "disabled", "user_disabled", effective_free_vram_mb, local_neural_committed_mb, motion_alias
    if norm_mode == "cpu":
        return "cpu", "user_forced_cpu", effective_free_vram_mb, local_neural_committed_mb, motion_alias

    if not has_gpu or vram_total <= 0:
        return "cpu", "no_gpu", effective_free_vram_mb, local_neural_committed_mb, motion_alias
    if game_mode_active:
        return "cpu", "fullscreen_game_mode", effective_free_vram_mb, local_neural_committed_mb, motion_alias
    if req_profile in ("e0", "cloud_cpu", "e1_d") or active_subprofile in ("E0", "E1-D"):
        return "cpu", "low_vram_profile", effective_free_vram_mb, local_neural_committed_mb, motion_alias

    # Hysteresis: require >= 256 MB headroom to enter GPU, stay on GPU while >= 154 MB
    is_currently_gpu = current_openani_device == "gpu"
    threshold = OPENANI_GPU_EXIT_HEADROOM_MB if is_currently_gpu else OPENANI_GPU_ENTER_HEADROOM_MB
    if effective_free_vram_mb >= threshold:
        return "gpu", "gpu_headroom_ok", effective_free_vram_mb, local_neural_committed_mb, motion_alias
    return "cpu", "tight_local_vram_fallback", effective_free_vram_mb, local_neural_committed_mb, motion_alias


def evaluate_vram_policy(
    *,
    profile: str,
    gpu: Dict[str, Any],
    local_llm_active: bool,
    local_llm_model: str = "",
    estimated_local_llm_mb: int = 0,
    game_mode_active: bool = False,
    qwen_local_running: bool = False,
    auto_offload_local_tts: bool = True,
    auto_offload_local_vision: bool = True,
    qwen_tts_vram_mb: int = QWEN_LOCAL_VRAM_MB,
    tts_engine: str = "qwen3",
    qwen_mode: str = "remote",
    qwen_remote_url: str = "",
    local_vlm_active: bool = False,
    openani_mode: str = "off",
    current_openani_device: Optional[str] = None,
    openani_locked_device: Optional[str] = None,
    remote_gpu_worker: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> VramPolicyDecision:
    """Pure deterministic policy evaluation for local TTS & Vision VRAM safety (6/8/12/16 GB co-residency)."""
    req_profile = _normalize_profile(profile)
    vram_total = int(gpu.get("vram_total_mb") or 0)
    vram_free = int(gpu.get("vram_free_mb") or 0)
    has_gpu = bool(gpu.get("available")) and vram_total > 0
    vram_tier = classify_vram_tier(vram_total, has_gpu, req_profile)
    envelope = classify_hardware_envelope(vram_total, has_gpu, req_profile)
    active_subprofile = _resolve_active_subprofile(
        req_profile=req_profile,
        envelope=envelope,
        local_llm_active=local_llm_active,
        game_mode_active=game_mode_active,
        qwen_local_running=qwen_local_running,
    )
    plan = dict(VRAM_TIER_RECOMMENDATIONS.get(vram_tier, VRAM_TIER_RECOMMENDATIONS["cpu_only"]))
    if req_profile == "cloud_cpu" or active_subprofile in ("E0", "E1-B", "E1-C", "E1-D"):
        llamacpp_flags: Tuple[str, ...] = ()
        kv_cache_flags: Tuple[str, ...] = ()
        if active_subprofile == "E1-D":
            plan = {
                "llm": ["Cloud LLM (Groq/Gemini/OpenAI)"],
                "tts": "kokoro_cpu",
                "continuous_perception": "cpu_0gb_vram",
                "coexistence": False,
                "kv_cache_quant": None,
            }
        elif active_subprofile == "E1-B":
            plan = {
                "llm": ["Cloud LLM (Groq/Gemini/OpenAI)"],
                "tts": "qwen3_local_gpu",
                "continuous_perception": "cpu_0gb_vram",
                "coexistence": False,
                "kv_cache_quant": None,
            }
        elif active_subprofile == "E1-C":
            plan = {
                "llm": ["Cloud LLM (Groq/Gemini/OpenAI)", "Local VLM (on-demand)"],
                "tts": "kokoro_cpu",
                "continuous_perception": "cpu_0gb_vram",
                "coexistence": False,
                "kv_cache_quant": None,
            }
        else:
            plan = {
                "llm": ["Cloud LLM (Groq/Gemini/OpenAI)", "VisionPsy2-850M (CPU)"],
                "tts": "kokoro_cpu",
                "continuous_perception": "cpu_0gb_vram",
                "coexistence": False,
                "kv_cache_quant": None,
            }
    else:
        llamacpp_flags = build_llamacpp_server_flags(
            local_llm_model,
            cpu_vision_active=True,
            vram_tier=vram_tier,
        )
        kv_cache_flags = RECOMMENDED_KV_CACHE_FLAGS
    check_env = os.environ if env is None else env
    _, raw_warnings = sanitize_llamacpp_env(check_env, local_llm_model)
    llamacpp_warnings = tuple(raw_warnings)
    subprofiles_copy = copy.deepcopy(ENVELOPE_SUBPROFILES)
    llm_mb_resolved = (
        estimated_local_llm_mb or estimate_model_vram_mb(local_llm_model)
        if local_llm_active
        else 0
    )
    norm_openani_mode = _normalize_openani_mode(openani_mode)
    tts_is_remote = _is_tts_endpoint_remote(
        tts_engine, qwen_mode, qwen_remote_url, qwen_local_running
    )
    (
        openani_device,
        openani_reason,
        effective_free_vram_mb,
        local_neural_committed_mb,
        motion_profile_alias,
    ) = _evaluate_openani_allocation(
        openani_mode=norm_openani_mode,
        req_profile=req_profile,
        active_subprofile=active_subprofile,
        has_gpu=has_gpu,
        vram_total=vram_total,
        vram_free=vram_free,
        local_llm_active=local_llm_active,
        llm_mb=llm_mb_resolved,
        qwen_local_running=qwen_local_running,
        qwen_tts_vram_mb=qwen_tts_vram_mb,
        tts_is_remote=tts_is_remote,
        local_vlm_active=local_vlm_active,
        game_mode_active=game_mode_active,
        current_openani_device=current_openani_device,
    )

    if req_profile == "auto":
        if not has_gpu:
            effective = "cloud_cpu"
        elif vram_total < COEXIST_MIN_TOTAL_VRAM_MB:
            effective = "balanced_8gb"
        else:
            effective = "gpu_abundant"
    elif req_profile == "e0":
        effective = "cloud_cpu"
    elif req_profile in ("tier_6gb", "tier_8gb", "e1_a", "e1_b", "e1_c", "e1_d"):
        effective = "balanced_8gb"
    elif req_profile in ("tier_12gb", "tier_16gb", "tier_24gb"):
        effective = "gpu_abundant"
    else:
        effective = req_profile

    if req_profile == "manual":
        return VramPolicyDecision(
            profile_requested=req_profile,
            effective_profile="manual",
            allow_local_qwen_tts=True,
            allow_local_vision=True,
            recommended_tts_route="manual_keep",
            recommended_vision_route="manual_keep",
            reason_code="manual_override",
            gpu=gpu,
            local_llm_active=local_llm_active,
            local_llm_model=local_llm_model,
            estimated_local_llm_mb=estimated_local_llm_mb,
            game_mode_active=game_mode_active,
            qwen_local_running=qwen_local_running,
            auto_offload_local_tts=auto_offload_local_tts,
            auto_offload_local_vision=auto_offload_local_vision,
            vram_tier=vram_tier,
            continuous_perception_vram_mb=0,
            coexistence_plan=plan,
            kv_cache_flags=kv_cache_flags,
            envelope=envelope,
            active_subprofile=active_subprofile,
            available_subprofiles=subprofiles_copy,
            desktop_reserve_mb=DESKTOP_VRM_RESERVE_MB,
            anti_sysmem_margin_mb=ANTI_SYSMEM_MARGIN_MB,
            llamacpp_flags=llamacpp_flags,
            llamacpp_warnings=llamacpp_warnings,
            openani_mode=norm_openani_mode,
            openani_device=openani_device,
            openani_locked_device=openani_locked_device,
            openani_reason_code=openani_reason,
            effective_free_vram_mb=effective_free_vram_mb,
            local_neural_committed_mb=local_neural_committed_mb,
            tts_is_remote=tts_is_remote,
            motion_profile_alias=motion_profile_alias,
            remote_gpu_worker=bool(remote_gpu_worker),
        )

    tts_pressure = False
    vision_pressure = False
    reason = "ok"
    eff_tts_mb = max(1200, int(qwen_tts_vram_mb))
    reserve_plus_margin_mb = max(VRAM_SAFETY_MARGIN_MB, DESKTOP_VRM_RESERVE_MB + ANTI_SYSMEM_MARGIN_MB)

    if req_profile == "cloud_cpu":
        tts_pressure = True
        vision_pressure = True
        reason = "cloud_cpu_profile"
    elif req_profile == "e0":
        tts_pressure = True
        vision_pressure = True
        reason = "envelope_e0_cpu_only"
    elif game_mode_active:
        tts_pressure = True
        vision_pressure = True
        reason = "fullscreen_game_mode"
    elif req_profile == "e1_d":
        tts_pressure = True
        vision_pressure = True
        reason = "subprofile_e1_d_game_safe"
    elif req_profile == "e1_a":
        tts_pressure = True
        vision_pressure = True
        reason = "subprofile_e1_a_talker_priority"
    elif local_llm_active:
        llm_mb = estimated_local_llm_mb or estimate_model_vram_mb(local_llm_model)
        if effective == "balanced_8gb" or (has_gpu and vram_total < COEXIST_MIN_TOTAL_VRAM_MB):
            tts_pressure = True
            vision_pressure = True
            reason = "local_llm_on_6gb_gpu" if vram_tier == "6gb" else "local_llm_on_8gb_gpu"
        elif has_gpu:
            needed_tts = llm_mb + eff_tts_mb + reserve_plus_margin_mb
            needed_vlm = llm_mb + LOCAL_VLM_VRAM_MB + reserve_plus_margin_mb
            free_budget_low = (
                vram_free > 0
                and vram_free < (eff_tts_mb + ANTI_SYSMEM_MARGIN_MB)
                and not qwen_local_running
            )
            if needed_tts > vram_total or free_budget_low:
                tts_pressure = True
                reason = "vram_budget_exceeded"
            if needed_vlm > vram_total or (vram_free > 0 and vram_free < LOCAL_VLM_VRAM_MB):
                vision_pressure = True
                if reason == "ok":
                    reason = "vram_budget_exceeded"
        else:
            tts_pressure = True
            vision_pressure = True
            reason = "no_gpu_detected"
    elif req_profile == "e1_b":
        vision_pressure = True
        reason = "subprofile_e1_b_voice_priority"
    elif req_profile == "e1_c":
        tts_pressure = True
        reason = "subprofile_e1_c_vlm_priority"
    else:
        # No active conflict (cloud LLM & no fullscreen game; CPU perception uses 0 GB VRAM)
        reason = "no_active_conflict"

    allow_tts = not (tts_pressure and auto_offload_local_tts)
    allow_vision = not (vision_pressure and auto_offload_local_vision)

    return VramPolicyDecision(
        profile_requested=req_profile,
        effective_profile=effective,
        allow_local_qwen_tts=allow_tts,
        allow_local_vision=allow_vision,
        recommended_tts_route="local_qwen" if allow_tts else "offload_remote_or_cpu",
        recommended_vision_route="local_vlm" if allow_vision else "offload_cloud_or_pause",
        reason_code=reason,
        gpu=gpu,
        local_llm_active=local_llm_active,
        local_llm_model=local_llm_model,
        estimated_local_llm_mb=estimated_local_llm_mb,
        game_mode_active=game_mode_active,
        qwen_local_running=qwen_local_running,
        auto_offload_local_tts=auto_offload_local_tts,
        auto_offload_local_vision=auto_offload_local_vision,
        vram_tier=vram_tier,
        continuous_perception_vram_mb=0,
        coexistence_plan=plan,
        kv_cache_flags=kv_cache_flags,
        envelope=envelope,
        active_subprofile=active_subprofile,
        available_subprofiles=subprofiles_copy,
        desktop_reserve_mb=DESKTOP_VRM_RESERVE_MB,
        anti_sysmem_margin_mb=ANTI_SYSMEM_MARGIN_MB,
        llamacpp_flags=llamacpp_flags,
        llamacpp_warnings=llamacpp_warnings,
        openani_mode=norm_openani_mode,
        openani_device=openani_device,
        openani_locked_device=openani_locked_device,
        openani_reason_code=openani_reason,
        effective_free_vram_mb=effective_free_vram_mb,
        local_neural_committed_mb=local_neural_committed_mb,
        tts_is_remote=tts_is_remote,
        motion_profile_alias=motion_profile_alias,
        remote_gpu_worker=bool(remote_gpu_worker),
    )


class VramProfileCoordinator:
    def __init__(self) -> None:
        self._profile: str = _normalize_profile(os.environ.get("AMADEUS_VRAM_PROFILE", "auto"))
        self._auto_offload_local_tts: bool = True
        self._auto_offload_local_vision: bool = True
        self._game_mode_active: bool = False
        self._local_llm_active: bool = False
        self._local_llm_model: str = ""
        self._local_llm_base_url: str = ""
        self._local_llm_vram_mb: int = 0
        self._local_llm_touched_at: float = 0.0
        self._tts_engine: str = "qwen3"
        self._qwen_mode: str = "remote"
        self._qwen_remote_url: str = (os.environ.get("QWEN_REMOTE_URL") or "").strip()
        self._local_vlm_active: bool = False
        self._openani_mode: str = _normalize_openani_mode(os.environ.get("AMADEUS_OPENANI_MODE", "off"))
        self._openani_last_device: Optional[str] = None
        self._openani_locked_device: Optional[str] = None
        self._gpu_cache: Optional[Dict[str, Any]] = None
        self._gpu_cache_at: float = 0.0

    def reset_for_tests(self) -> None:
        self._profile = "auto"
        self._auto_offload_local_tts = True
        self._auto_offload_local_vision = True
        self._game_mode_active = False
        self._local_llm_active = False
        self._local_llm_model = ""
        self._local_llm_base_url = ""
        self._local_llm_vram_mb = 0
        self._local_llm_touched_at = 0.0
        self._tts_engine = "qwen3"
        self._qwen_mode = "remote"
        self._qwen_remote_url = ""
        self._local_vlm_active = False
        self._openani_mode = "off"
        self._openani_last_device = None
        self._openani_locked_device = None
        self._gpu_cache = None
        self._gpu_cache_at = 0.0

    def _get_gpu(self, force: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if not force and self._gpu_cache is not None and (now - self._gpu_cache_at) < GPU_PROBE_TTL_SEC:
            return self._gpu_cache
        try:
            gpu = probe_nvidia_gpu()
        except Exception:
            gpu = {"available": False, "name": None, "vram_total_mb": None, "vram_free_mb": None}
        self._gpu_cache = gpu
        self._gpu_cache_at = now
        return gpu

    def _is_qwen_local_running(self) -> bool:
        try:
            from app.services.qwen_tts.qwen_manager import QwenTTSManager

            if hasattr(QwenTTSManager, "is_running_local"):
                return bool(QwenTTSManager.is_running_local())
            proc = getattr(QwenTTSManager, "_process", None)
            return bool(proc is not None and proc.poll() is None)
        except Exception:
            return False

    def _expire_stale_local_llm(self) -> None:
        if self._local_llm_active and self._local_llm_touched_at > 0:
            if (time.monotonic() - self._local_llm_touched_at) > LOCAL_LLM_IDLE_TTL_SEC:
                self._local_llm_active = False
                self._local_llm_model = ""
                self._local_llm_vram_mb = 0

    def update_settings(
        self,
        *,
        profile: Optional[str] = None,
        auto_offload_local_tts: Optional[bool] = None,
        auto_offload_local_vision: Optional[bool] = None,
        openani_mode: Optional[str] = None,
        tts_engine: Optional[str] = None,
        qwen_mode: Optional[str] = None,
        qwen_remote_url: Optional[str] = None,
    ) -> VramPolicyDecision:
        if profile is not None:
            self._profile = _normalize_profile(profile)
        if auto_offload_local_tts is not None:
            self._auto_offload_local_tts = bool(auto_offload_local_tts)
        if auto_offload_local_vision is not None:
            self._auto_offload_local_vision = bool(auto_offload_local_vision)
        if openani_mode is not None:
            self._openani_mode = _normalize_openani_mode(openani_mode)
        if tts_engine is not None:
            self._tts_engine = (tts_engine or "qwen3").strip().lower()
        if qwen_mode is not None:
            self._qwen_mode = (qwen_mode or "remote").strip().lower()
        if qwen_remote_url is not None:
            self._qwen_remote_url = (qwen_remote_url or "").strip()
        return self.evaluate()

    def update_tts_endpoint(
        self,
        *,
        engine: Optional[str] = None,
        qwen_mode: Optional[str] = None,
        qwen_remote_url: Optional[str] = None,
    ) -> None:
        if engine is not None:
            self._tts_engine = (engine or "qwen3").strip().lower()
        if qwen_mode is not None:
            self._qwen_mode = (qwen_mode or "remote").strip().lower()
        if qwen_remote_url is not None:
            self._qwen_remote_url = (qwen_remote_url or "").strip()

    def set_openani_locked_device(self, device: Optional[str]) -> None:
        clean = (device or "").strip().lower()
        if clean in ("gpu", "cuda"):
            self._openani_locked_device = "gpu"
            self._openani_last_device = "gpu"
        elif clean == "cpu":
            self._openani_locked_device = "cpu"
            self._openani_last_device = "cpu"
        else:
            self._openani_locked_device = None

    def set_profile(self, profile: str) -> VramPolicyDecision:
        return self.update_settings(profile=profile)

    def set_game_mode(self, active: bool) -> None:
        self._game_mode_active = bool(active)

    def mark_local_llm_active(
        self,
        model: str = "",
        base_url: str = "",
        vram_mb: Optional[int] = None,
    ) -> None:
        self._local_llm_active = True
        self._local_llm_model = (model or "").strip()
        self._local_llm_base_url = (base_url or "").strip()
        self._local_llm_vram_mb = estimate_model_vram_mb(self._local_llm_model, vram_mb=vram_mb)
        self._local_llm_touched_at = time.monotonic()

    def clear_local_llm_active(self) -> None:
        self._local_llm_active = False
        self._local_llm_model = ""
        self._local_llm_base_url = ""
        self._local_llm_vram_mb = 0
        self._local_llm_touched_at = 0.0

    def evaluate(
        self,
        *,
        profile_override: Optional[str] = None,
        auto_offload_local_tts_override: Optional[bool] = None,
        auto_offload_local_vision_override: Optional[bool] = None,
        force_gpu_probe: bool = False,
    ) -> VramPolicyDecision:
        self._expire_stale_local_llm()
        eff_profile = _normalize_profile(profile_override) if profile_override else self._profile
        eff_tts_toggle = (
            bool(auto_offload_local_tts_override)
            if auto_offload_local_tts_override is not None
            else self._auto_offload_local_tts
        )
        eff_vis_toggle = (
            bool(auto_offload_local_vision_override)
            if auto_offload_local_vision_override is not None
            else self._auto_offload_local_vision
        )
        decision = evaluate_vram_policy(
            profile=eff_profile,
            gpu=self._get_gpu(force=force_gpu_probe),
            local_llm_active=self._local_llm_active,
            local_llm_model=self._local_llm_model,
            estimated_local_llm_mb=self._local_llm_vram_mb,
            game_mode_active=self._game_mode_active,
            qwen_local_running=self._is_qwen_local_running(),
            auto_offload_local_tts=eff_tts_toggle,
            auto_offload_local_vision=eff_vis_toggle,
            tts_engine=self._tts_engine,
            qwen_mode=self._qwen_mode,
            qwen_remote_url=self._qwen_remote_url,
            local_vlm_active=self._local_vlm_active,
            openani_mode=self._openani_mode,
            current_openani_device=self._openani_locked_device or self._openani_last_device,
            openani_locked_device=self._openani_locked_device,
        )
        if decision.openani_device in ("gpu", "cpu"):
            self._openani_last_device = decision.openani_device
        return decision

    def should_offload_local_qwen_tts(
        self,
        *,
        profile_override: Optional[str] = None,
        auto_offload_local_tts_override: Optional[bool] = None,
    ) -> Tuple[bool, VramPolicyDecision]:
        decision = self.evaluate(
            profile_override=profile_override,
            auto_offload_local_tts_override=auto_offload_local_tts_override,
        )
        return (not decision.allow_local_qwen_tts), decision

    def should_offload_local_vision(
        self,
        *,
        profile_override: Optional[str] = None,
        auto_offload_local_vision_override: Optional[bool] = None,
        local_vlm_requested: bool = True,
    ) -> Tuple[bool, VramPolicyDecision]:
        """Only triggers local-vision offload when an actual GPU local VLM call is requested (never for CPU perception)."""
        decision = self.evaluate(
            profile_override=profile_override,
            auto_offload_local_vision_override=auto_offload_local_vision_override,
        )
        if not local_vlm_requested:
            return False, decision
        return (not decision.allow_local_vision), decision

    async def unload_local_qwen_if_running(self) -> bool:
        try:
            from app.services.qwen_tts.qwen_manager import QwenTTSManager

            if self._is_qwen_local_running():
                await QwenTTSManager.shutdown()
                self._gpu_cache = None
                return True
        except Exception as exc:
            logger.warning("Failed to unload local Qwen3-TTS worker: %s", exc)
        return False

    async def prepare_for_local_llm(
        self,
        *,
        model: str = "",
        base_url: str = "",
        vram_mb: Optional[int] = None,
        profile_override: Optional[str] = None,
        auto_offload_local_tts_override: Optional[bool] = None,
    ) -> VramPolicyDecision:
        self.mark_local_llm_active(model=model, base_url=base_url, vram_mb=vram_mb)
        decision = self.evaluate(
            profile_override=profile_override,
            auto_offload_local_tts_override=auto_offload_local_tts_override,
        )
        if not decision.allow_local_qwen_tts and decision.qwen_local_running:
            unloaded = await self.unload_local_qwen_if_running()
            if unloaded:
                logger.info(
                    "[VRAM Guard] Unloaded local Qwen3-TTS before local LLM '%s' (reason=%s)",
                    model or "local",
                    decision.reason_code,
                )
        return decision

    def snapshot(self, force_gpu_probe: bool = False) -> Dict[str, Any]:
        return self.evaluate(force_gpu_probe=force_gpu_probe).to_dict()


vram_coordinator = VramProfileCoordinator()
