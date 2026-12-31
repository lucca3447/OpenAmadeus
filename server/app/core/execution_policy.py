"""Extensible ONNX Runtime execution policy with zero spin-wait and adaptive CPU budgeting.

Centralizes `(providers, SessionOptions)` creation across embeddings, Smart Turn, depth maps,
and upcoming v0.9.0 CPU audio engines so background ONNX inference never starves the 60 FPS
Avatar WebGL2 loop or AudioWorklet threads.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple


class WorkloadClass(str, Enum):
    """Logical latency/concurrency classes for local ONNX Runtime sessions."""

    STT_BURST = "stt_burst"
    TTS_BURST = "tts_burst"
    EMBEDDINGS = "embeddings"
    TURN_DETECTOR = "turn_detector"
    WAKE_WORD = "wake_word"
    VISION_OCR = "vision_ocr"
    DEPTH_MAP = "depth_map"
    FACE_3D = "face_3d"
    BACKGROUND = "background"


@dataclass(frozen=True)
class OrtExecutionBudget:
    """Resolved provider list and thread configuration for one ORT session."""

    workload: WorkloadClass
    providers: Tuple[str, ...]
    intra_op_threads: int
    inter_op_threads: int = 1
    allow_spinning: bool = False
    log_severity_level: int = 3


def detect_physical_cores() -> int:
    """Returns conservative physical CPU core count (overrideable via AMADEUS_ORT_PHYSICAL_CORES)."""
    env_override = (os.environ.get("AMADEUS_ORT_PHYSICAL_CORES") or "").strip()
    if env_override:
        try:
            parsed = int(env_override)
            if parsed >= 1:
                return min(64, parsed)
        except ValueError:
            pass

    try:
        import psutil  # type: ignore[import-not-found]

        phys = psutil.cpu_count(logical=False)
        if isinstance(phys, int) and phys >= 1:
            return phys
    except Exception:
        pass

    logical = os.cpu_count() or 4
    if logical <= 2:
        return max(1, logical)
    # Assume 2-way SMT conservatively so we never oversubscribe physical cores
    return max(2, logical // 2)


def _compute_intra_threads(workload: WorkloadClass, physical_cores: int) -> int:
    cores = max(1, int(physical_cores))
    if workload == WorkloadClass.STT_BURST:
        # Leave at least 2 physical cores free for Electron WebGL2 (60 FPS Avatar) + AudioWorklet
        return max(2, min(7, cores - 2)) if cores >= 4 else max(1, cores - 1)
    if workload in (WorkloadClass.TTS_BURST, WorkloadClass.DEPTH_MAP):
        return max(2, min(4, cores // 2)) if cores >= 4 else max(1, cores - 1)
    if workload == WorkloadClass.WAKE_WORD:
        return 1
    # EMBEDDINGS, TURN_DETECTOR, VISION_OCR, FACE_3D, BACKGROUND (strictly <= 2 threads)
    return max(1, min(2, cores // 4 or 1))


def select_ort_providers(
    workload: WorkloadClass,
    *,
    allow_gpu: bool = False,
    available_providers: Optional[Sequence[str]] = None,
) -> List[str]:
    """Selects ordered ORT execution providers.

    Today always returns CPUExecutionProvider to preserve the 0 GB neural VRAM invariant;
    `allow_gpu` is kept as the stable extension hook for future opportunistic GPU offload.
    """
    _ = (workload, allow_gpu)
    preferred = ["CPUExecutionProvider"]
    if available_providers is None:
        return preferred
    avail_set = set(available_providers)
    filtered = [p for p in preferred if p in avail_set]
    return filtered or list(available_providers)[:1] or preferred


def resolve_execution_budget(
    workload: WorkloadClass | str,
    *,
    allow_gpu: bool = False,
    physical_cores: Optional[int] = None,
    available_providers: Optional[Sequence[str]] = None,
) -> OrtExecutionBudget:
    """Computes the deterministic execution budget for a workload class."""
    wl = workload if isinstance(workload, WorkloadClass) else WorkloadClass(str(workload))
    cores = detect_physical_cores() if physical_cores is None else max(1, int(physical_cores))
    providers = tuple(
        select_ort_providers(wl, allow_gpu=allow_gpu, available_providers=available_providers)
    )
    return OrtExecutionBudget(
        workload=wl,
        providers=providers,
        intra_op_threads=_compute_intra_threads(wl, cores),
        inter_op_threads=1,
        allow_spinning=False,
        log_severity_level=3,
    )


def build_ort_session_config(
    workload: WorkloadClass | str,
    *,
    allow_gpu: bool = False,
    physical_cores: Optional[int] = None,
    graph_opt_all: bool = False,
    ort_module: Any = None,
) -> Tuple[List[str], Any]:
    """Builds `(providers, ort.SessionOptions)` with spin-wait disabled and bounded threads."""
    ort = ort_module
    if ort is None:
        import onnxruntime as ort  # type: ignore[no-redef]

    avail: Optional[Sequence[str]] = None
    if hasattr(ort, "get_available_providers"):
        try:
            avail = ort.get_available_providers()
        except Exception:
            avail = None

    budget = resolve_execution_budget(
        workload,
        allow_gpu=allow_gpu,
        physical_cores=physical_cores,
        available_providers=avail,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = budget.intra_op_threads
    so.inter_op_num_threads = budget.inter_op_threads
    so.log_severity_level = budget.log_severity_level

    if hasattr(so, "add_session_config_entry"):
        spin_val = "1" if budget.allow_spinning else "0"
        so.add_session_config_entry("session.intra_op.allow_spinning", spin_val)
        so.add_session_config_entry("session.inter_op.allow_spinning", spin_val)

    if graph_opt_all and hasattr(ort, "GraphOptimizationLevel"):
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    return list(budget.providers), so
