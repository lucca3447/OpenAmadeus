import ctypes
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core import config

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_CACHE_TTL_SEC = 15.0
_probe_cache: Optional[Dict[str, Any]] = None
_probe_cache_ts: float = 0.0


def _get_ram_mb() -> Dict[str, Optional[int]]:
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {
                    "total_mb": int(stat.ullTotalPhys // (1024 * 1024)),
                    "available_mb": int(stat.ullAvailPhys // (1024 * 1024)),
                }
        except Exception as exc:
            logger.debug("RAM probe failed on win32: %s", exc)
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            return {
                "total_mb": int((page_size * total_pages) // (1024 * 1024)),
                "available_mb": int((page_size * avail_pages) // (1024 * 1024)),
            }
        except Exception as exc:
            logger.debug("RAM probe failed on POSIX: %s", exc)
    return {"total_mb": None, "available_mb": None}


def _get_disk_info(path: Path) -> Dict[str, Any]:
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
        return {
            "path": str(path),
            "free_mb": int(usage.free // (1024 * 1024)),
            "total_mb": int(usage.total // (1024 * 1024)),
            "writable": os.access(target, os.W_OK),
        }
    except Exception as exc:
        logger.debug("Disk usage probe failed for %s: %s", path, exc)
        return {"path": str(path), "free_mb": None, "total_mb": None, "writable": False}


def probe_nvidia_gpu() -> Dict[str, Any]:
    """Probes NVIDIA GPU via nvidia-smi without flashing a console window."""
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "name": None,
            "vram_total_mb": 0,
            "vram_free_mb": 0,
            "driver_version": None,
        }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 4:
                return {
                    "available": True,
                    "name": parts[0],
                    "vram_total_mb": int(float(parts[1])),
                    "vram_free_mb": int(float(parts[2])),
                    "driver_version": parts[3],
                }
    except Exception as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
    return {
        "available": False,
        "name": None,
        "vram_total_mb": 0,
        "vram_free_mb": 0,
        "driver_version": None,
    }


def find_uv_executable() -> Optional[str]:
    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    for candidate in (
        os.environ.get("AMADEUS_UV_BIN", ""),
        str(config.RUNTIME_DIR.parent / "sidecar" / "bin" / uv_name),
        str(config.RUNTIME_DIR / "uv.exe"),
        str(config.RUNTIME_DIR / "uv"),
        shutil.which("uv") or "",
    ):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def probe_python_runtimes() -> Dict[str, Optional[str]]:
    bases = [config.RUNTIME_DIR, config.SERVER_DIR]
    names = {
        "venv_gpu": ".venv-gpu",
        "venv_qwen": ".venv-qwen",
        "venv_rvc": ".venv-rvc",
        "rvc_env": "rvc_env",
        "venv_core": ".venv",
    }
    found: Dict[str, Optional[str]] = {}
    qwen_hub_py_str: Optional[str] = None
    try:
        from app.services.model_hub import get_qwen_venv_python, inspect_qwen_ready_state

        qwen_state = inspect_qwen_ready_state()
        if qwen_state.get("installed"):
            py_candidate = get_qwen_venv_python()
            if py_candidate.is_file():
                qwen_hub_py_str = str(py_candidate)
    except Exception:
        qwen_hub_py_str = None
    found["venv_qwen_hub"] = qwen_hub_py_str
    for key, folder in names.items():
        match: Optional[str] = None
        for base in bases:
            for rel in (Path(folder) / "Scripts" / "python.exe", Path(folder) / "bin" / "python"):
                cand = base / rel
                if cand.is_file():
                    match = str(cand)
                    break
            if match:
                break
        found[key] = match
    return found


def probe_weights_inventory() -> Dict[str, bool]:
    roots = config.get_weights_search_roots()

    def _has_file(*rel_parts: str) -> bool:
        return any((root.joinpath(*rel_parts)).is_file() for root in roots)

    def _has_rvc_pth() -> bool:
        for root in roots:
            if not root.is_dir():
                continue
            for _, _, files in os.walk(root):
                for fname in files:
                    if fname.endswith(".pth") and not fname.startswith(("hubert", "rmvpe")):
                        return True
        return False

    def _has_qwen_safetensors() -> bool:
        candidates = (
            [root / "qwen3" for root in roots]
            + [root / "kurisu_qwen3" for root in roots]
            + [config.SERVER_DIR / "Kurisu_Qwen3_TTS"]
        )
        for cand in candidates:
            if cand.is_dir() and any(f.endswith(".safetensors") for f in os.listdir(cand)):
                return True
        return False

    def _has_whisper_model() -> bool:
        for root in roots:
            base = root / "faster_whisper"
            if not base.is_dir():
                continue
            if (base / "model.bin").is_file():
                return True
            for sub in base.iterdir():
                if sub.is_dir() and not sub.name.endswith(".part") and (sub / "model.bin").is_file():
                    return True
        return False

    return {
        "kokoro_onnx": _has_file("kokoro_onnx", "kokoro-v1.0.onnx") and _has_file("kokoro_onnx", "voices-v1.0.bin"),
        "whisper_local": _has_whisper_model(),
        "smart_turn": _has_file("smart_turn", "smart-turn-v3.2-cpu.onnx") or _has_file("smart-turn-v3.2-cpu.onnx"),
        "kurisu_rvc": _has_rvc_pth(),
        "kurisu_qwen3": _has_qwen_safetensors(),
        "lipsync_2d": _has_file("lipsync_2d", "lipsync_student_streaming_fp16.onnx"),
        "depth_anything_v2_small": _has_file("depth_anything_v2_small", "model_quantized.onnx"),
    }


def recommend_voice_tier(gpu: Dict[str, Any], ram_total_mb: Optional[int]) -> str:
    if gpu.get("available"):
        vram = int(gpu.get("vram_total_mb") or 0)
        if vram >= 6000:
            return "qwen3_local"
        if vram >= 2500:
            return "rvc_local"
    if ram_total_mb is None or ram_total_mb >= 4000:
        return "kokoro_onnx"
    return "edge_cloud"


def _build_doctor_checks(
    gpu: Dict[str, Any],
    data_disk: Dict[str, Any],
    weights_disk: Dict[str, Any],
    weights: Dict[str, bool],
    runtimes: Dict[str, Optional[str]],
    qwen_drift_reasons: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    if data_disk.get("writable"):
        free_d = int(data_disk.get("free_mb") or 0)
        checks.append({
            "id": "data_storage",
            "status": "ok",
            "code": "storage_writable",
            "params": {"free_mb": free_d},
            "detail": f"{free_d} MB free",
        })
    else:
        checks.append({
            "id": "data_storage",
            "status": "error",
            "code": "storage_not_writable",
            "params": {},
            "detail": "Data directory is not writable",
        })

    free_w = weights_disk.get("free_mb")
    if not weights_disk.get("writable"):
        checks.append({
            "id": "weights_storage",
            "status": "error",
            "code": "storage_not_writable",
            "params": {},
            "detail": "Weights directory is not writable",
        })
    elif free_w is not None and free_w < 1024:
        checks.append({
            "id": "weights_storage",
            "status": "warn",
            "code": "storage_low_space",
            "params": {"free_mb": int(free_w)},
            "detail": f"Low free space ({free_w} MB)",
        })
    else:
        free_w_int = int(free_w or 0)
        checks.append({
            "id": "weights_storage",
            "status": "ok",
            "code": "storage_writable",
            "params": {"free_mb": free_w_int},
            "detail": f"{free_w_int} MB free",
        })

    if gpu.get("available"):
        checks.append({
            "id": "gpu",
            "status": "ok",
            "code": "gpu_detected",
            "params": {
                "name": gpu.get("name") or "NVIDIA GPU",
                "vram_total_mb": int(gpu.get("vram_total_mb") or 0),
            },
            "detail": f"{gpu['name']} ({gpu['vram_total_mb']} MB VRAM)",
        })
    else:
        checks.append({
            "id": "gpu",
            "status": "warn",
            "code": "gpu_missing",
            "params": {},
            "detail": "No NVIDIA GPU detected (CPU/Cloud mode recommended)",
        })

    if weights.get("kokoro_onnx") or weights.get("kurisu_qwen3") or weights.get("kurisu_rvc"):
        checks.append({
            "id": "offline_voice",
            "status": "ok",
            "code": "offline_voice_ready",
            "params": {},
            "detail": "Local voice engine available",
        })
    else:
        checks.append({
            "id": "offline_voice",
            "status": "warn",
            "code": "offline_voice_missing",
            "params": {},
            "detail": "No local voice weights found (using Edge-TTS)",
        })

    has_gpu_venv = bool(
        runtimes.get("venv_qwen_hub")
        or runtimes.get("venv_gpu")
        or runtimes.get("venv_qwen")
        or runtimes.get("venv_rvc")
        or runtimes.get("rvc_env")
    )
    if qwen_drift_reasons:
        reasons_text = ", ".join(qwen_drift_reasons)
        checks.append({
            "id": "gpu_runtime",
            "status": "warn",
            "code": "gpu_runtime_drift",
            "params": {"reasons": reasons_text},
            "detail": f"GPU runtime drift detected ({reasons_text})",
        })
    elif gpu.get("available") and not has_gpu_venv:
        checks.append({
            "id": "gpu_runtime",
            "status": "warn",
            "code": "gpu_runtime_missing",
            "params": {},
            "detail": "GPU Python runtime not provisioned yet",
        })
    elif has_gpu_venv:
        checks.append({
            "id": "gpu_runtime",
            "status": "ok",
            "code": "gpu_runtime_ready",
            "params": {},
            "detail": "GPU runtime ready",
        })

    return checks


def get_system_probe(force: bool = False) -> Dict[str, Any]:
    global _probe_cache, _probe_cache_ts
    now = time.monotonic()
    if not force and _probe_cache is not None and (now - _probe_cache_ts) < _CACHE_TTL_SEC:
        return _probe_cache

    ram = _get_ram_mb()
    gpu = probe_nvidia_gpu()
    data_disk = _get_disk_info(config.DATA_DIR)
    weights_disk = _get_disk_info(config.get_weights_dir())
    runtimes = probe_python_runtimes()
    weights = probe_weights_inventory()
    uv_path = find_uv_executable()
    recommended = recommend_voice_tier(gpu, ram.get("total_mb"))
    qwen_drift_reasons: List[str] = []
    try:
        from app.services.model_hub import inspect_qwen_ready_state

        qwen_state = inspect_qwen_ready_state()
        if qwen_state.get("needs_repair"):
            qwen_drift_reasons = list(qwen_state.get("drift_reasons") or [])
    except Exception:
        qwen_drift_reasons = []
    doctor = _build_doctor_checks(gpu, data_disk, weights_disk, weights, runtimes, qwen_drift_reasons=qwen_drift_reasons)

    result: Dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "ram": ram,
        "gpu": gpu,
        "storage": {
            "data_dir": data_disk,
            "weights_dir": weights_disk,
            "runtime_dir": str(config.RUNTIME_DIR),
        },
        "uv_available": bool(uv_path),
        "uv_path": uv_path,
        "runtimes": runtimes,
        "weights": weights,
        "recommended_voice_tier": recommended,
        "doctor": doctor,
        "desktop_mode": os.environ.get("AMADEUS_DESKTOP", "0").strip().lower() in ("1", "true", "yes"),
    }
    _probe_cache = result
    _probe_cache_ts = now
    return result


def invalidate_probe_cache() -> None:
    global _probe_cache, _probe_cache_ts
    _probe_cache = None
    _probe_cache_ts = 0.0
