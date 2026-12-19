"""Lightweight VRAM Profile Coordinator (ADR-05) with user-configurable TTS & Vision offload toggles.

Zero PyTorch / zero extra dependencies. Uses nvidia-smi probe (system_probe.py)
and desktop fullscreen game-mode telemetry (sensors.py) to prevent GPU OOM
when local LLMs / VLMs compete with local Qwen3-TTS (~4.6 GB VRAM).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

from app.services.llm.targets import estimate_model_vram_mb
from app.services.system_probe import probe_nvidia_gpu

logger = logging.getLogger(__name__)

VALID_VRAM_PROFILES = ("auto", "balanced_8gb", "gpu_abundant", "cloud_cpu", "manual")

QWEN_LOCAL_VRAM_MB = 4600
LOCAL_VLM_VRAM_MB = 3500
VRAM_SAFETY_MARGIN_MB = 1024
COEXIST_MIN_TOTAL_VRAM_MB = 12000
GPU_PROBE_TTL_SEC = 5.0
LOCAL_LLM_IDLE_TTL_SEC = 300.0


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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_profile(profile: Optional[str]) -> str:
    clean = (profile or "").strip().lower()
    if clean in VALID_VRAM_PROFILES:
        return clean
    return "auto"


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
) -> VramPolicyDecision:
    """Pure deterministic policy evaluation for local TTS & Vision VRAM safety."""
    req_profile = _normalize_profile(profile)
    vram_total = int(gpu.get("vram_total_mb") or 0)
    vram_free = int(gpu.get("vram_free_mb") or 0)
    has_gpu = bool(gpu.get("available")) and vram_total > 0

    if req_profile == "auto":
        if not has_gpu:
            effective = "cloud_cpu"
        elif vram_total < COEXIST_MIN_TOTAL_VRAM_MB:
            effective = "balanced_8gb"
        else:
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
        )

    tts_pressure = False
    vision_pressure = False
    reason = "ok"

    if req_profile == "cloud_cpu":
        tts_pressure = True
        vision_pressure = True
        reason = "cloud_cpu_profile"
    elif game_mode_active:
        tts_pressure = True
        vision_pressure = True
        reason = "fullscreen_game_mode"
    elif local_llm_active:
        llm_mb = estimated_local_llm_mb or estimate_model_vram_mb(local_llm_model)
        if effective == "balanced_8gb" or (has_gpu and vram_total < COEXIST_MIN_TOTAL_VRAM_MB):
            tts_pressure = True
            vision_pressure = True
            reason = "local_llm_on_8gb_gpu"
        elif has_gpu:
            needed_tts = llm_mb + QWEN_LOCAL_VRAM_MB + VRAM_SAFETY_MARGIN_MB
            needed_vlm = llm_mb + LOCAL_VLM_VRAM_MB + VRAM_SAFETY_MARGIN_MB
            free_budget_low = vram_free > 0 and vram_free < (QWEN_LOCAL_VRAM_MB + 200) and not qwen_local_running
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
    else:
        # No active conflict (cloud LLM & no fullscreen game) -> never interfere with local TTS/Vision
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
    ) -> VramPolicyDecision:
        if profile is not None:
            self._profile = _normalize_profile(profile)
        if auto_offload_local_tts is not None:
            self._auto_offload_local_tts = bool(auto_offload_local_tts)
        if auto_offload_local_vision is not None:
            self._auto_offload_local_vision = bool(auto_offload_local_vision)
        return self.evaluate()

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
        return evaluate_vram_policy(
            profile=eff_profile,
            gpu=self._get_gpu(force=force_gpu_probe),
            local_llm_active=self._local_llm_active,
            local_llm_model=self._local_llm_model,
            estimated_local_llm_mb=self._local_llm_vram_mb,
            game_mode_active=self._game_mode_active,
            qwen_local_running=self._is_qwen_local_running(),
            auto_offload_local_tts=eff_tts_toggle,
            auto_offload_local_vision=eff_vis_toggle,
        )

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
    ) -> Tuple[bool, VramPolicyDecision]:
        decision = self.evaluate(
            profile_override=profile_override,
            auto_offload_local_vision_override=auto_offload_local_vision_override,
        )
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
