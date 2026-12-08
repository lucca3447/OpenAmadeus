"""1-Click Voice & STT Model Hub with immutable anti-SSRF catalog, atomic .part downloads,
unified .venv-gpu provisioning via uv, and mutual VRAM unload management."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import uuid

import httpx

from app.core import config
from app.services.kokoro_tts.kokoro_manager import KokoroTTSManager
from app.services.local_stt import LocalSTTService
from app.services.qwen_tts.qwen_manager import QwenTTSManager
from app.services.rvc.rvc_manager import RVCManager
from app.services.system_probe import find_uv_executable, get_system_probe, invalidate_probe_cache

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_SECRET_ENV_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "YOUTUBE_API_KEY")

COLAB_NOTEBOOK_URL = (
    "https://colab.research.google.com/github/Lucca3447/OpenAmadeus-Companion/blob/main/colab/Amadeus_Qwen3_TTS.ipynb"
)


@dataclass(frozen=True)
class HubDownloadFile:
    url: str
    rel_dest: str  # relative to WEIGHTS_DIR


@dataclass(frozen=True)
class HubCatalogItem:
    id: str
    tier: str  # "cpu_offline" | "stt_offline" | "gpu_rvc" | "gpu_qwen3" | "turn_detection"
    name: str
    size_mb: int
    requires_nvidia_gpu: bool
    min_vram_mb: int
    weight_subdir: str
    files: Tuple[HubDownloadFile, ...] = ()
    core_pip_packages: Tuple[str, ...] = ()
    needs_gpu_venv: bool = False
    hf_snapshot_repo: Optional[str] = None
    hf_ignore_patterns: Tuple[str, ...] = ()
    whisper_model_size: Optional[str] = None


# Immutable hardcoded catalog (anti-SSRF: client can only select by item_id)
VOICE_HUB_CATALOG: Dict[str, HubCatalogItem] = {
    "kokoro_onnx": HubCatalogItem(
        id="kokoro_onnx",
        tier="cpu_offline",
        name="Kokoro ONNX v1.0 (PT / EN / JA CPU Offline)",
        size_mb=310,
        requires_nvidia_gpu=False,
        min_vram_mb=0,
        weight_subdir="kokoro_onnx",
        files=(
            HubDownloadFile(
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
                rel_dest="kokoro_onnx/kokoro-v1.0.onnx",
            ),
            HubDownloadFile(
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
                rel_dest="kokoro_onnx/voices-v1.0.bin",
            ),
        ),
        core_pip_packages=("kokoro-onnx", "espeakng-loader", "soundfile"),
    ),
    "whisper_local": HubCatalogItem(
        id="whisper_local",
        tier="stt_offline",
        name="Whisper Local Offline (faster-whisper INT8 CPU)",
        size_mb=145,
        requires_nvidia_gpu=False,
        min_vram_mb=0,
        weight_subdir="faster_whisper",
        core_pip_packages=("faster-whisper",),
        whisper_model_size="base",
    ),
    "smart_turn": HubCatalogItem(
        id="smart_turn",
        tier="turn_detection",
        name="Smart Turn v3.2 (Deteccao Semantica de Fim de Fala)",
        size_mb=9,
        requires_nvidia_gpu=False,
        min_vram_mb=0,
        weight_subdir="smart_turn",
        files=(
            HubDownloadFile(
                url="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
                rel_dest="smart_turn/smart-turn-v3.2-cpu.onnx",
            ),
        ),
    ),
    "kurisu_rvc": HubCatalogItem(
        id="kurisu_rvc",
        tier="gpu_rvc",
        name="Kurisu RVC v2 (Timbre Makise Kurisu · 4 GB+ VRAM)",
        size_mb=730,
        requires_nvidia_gpu=True,
        min_vram_mb=2500,
        weight_subdir="kurisu_rvc",
        files=(
            HubDownloadFile(
                url="https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC/resolve/main/KurisuRVCv147.pth",
                rel_dest="kurisu_rvc/KurisuRVCv147.pth",
            ),
            HubDownloadFile(
                url="https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC/resolve/main/added_IVF1254_Flat_nprobe_1_KurisuRVCv147_v2.index",
                rel_dest="kurisu_rvc/KurisuRVCv147.index",
            ),
            HubDownloadFile(
                url="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
                rel_dest="hubert_base.pt",
            ),
            HubDownloadFile(
                url="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
                rel_dest="rmvpe.pt",
            ),
        ),
        needs_gpu_venv=True,
    ),
    "kurisu_qwen3": HubCatalogItem(
        id="kurisu_qwen3",
        tier="gpu_qwen3",
        name="Kurisu Qwen3-TTS PT/EN/JA (Voz Neural Completa · 6 GB+ VRAM)",
        size_mb=3800,
        requires_nvidia_gpu=True,
        min_vram_mb=6000,
        weight_subdir="kurisu_qwen3",
        needs_gpu_venv=True,
        hf_snapshot_repo="lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added",
        hf_ignore_patterns=("training_*", "eval/*"),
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
    message: str = "Iniciando..."
    done: bool = False
    error: Optional[str] = None
    cancelled: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    updated_at: float = field(default_factory=time.monotonic)


_jobs: Dict[str, HubJob] = {}


def _sanitized_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in _SECRET_ENV_KEYS:
        env.pop(key, None)
    return env


def get_idle_unload_minutes() -> int:
    try:
        if config.STORAGE_CONFIG_PATH.is_file():
            data = json.loads(config.STORAGE_CONFIG_PATH.read_text(encoding="utf-8"))
            val = int(data.get("idle_unload_minutes", 0))
            return max(0, min(240, val))
    except Exception:
        pass
    return 0


def set_idle_unload_minutes(minutes: int) -> int:
    clamped = max(0, min(240, int(minutes)))
    cfg: Dict[str, Any] = {}
    try:
        if config.STORAGE_CONFIG_PATH.is_file():
            loaded = json.loads(config.STORAGE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
    except Exception:
        pass
    cfg["idle_unload_minutes"] = clamped
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.STORAGE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return clamped


async def unload_vram_workers() -> Dict[str, Any]:
    """Immediately stops resident GPU workers (Qwen3 local + RVC) and unloads local STT."""
    qwen_freed = await QwenTTSManager.unload()
    rvc_freed = RVCManager.unload()
    stt_freed = LocalSTTService.unload()
    invalidate_probe_cache()
    return {
        "status": "ok",
        "qwen_unloaded": qwen_freed,
        "rvc_unloaded": rvc_freed,
        "stt_unloaded": stt_freed,
    }


def is_item_installed(item_id: str) -> bool:
    wdir = config.get_weights_dir()
    legacy = config.SERVER_DIR / "weights"
    roots = [wdir] if wdir == legacy else [wdir, legacy]

    if item_id == "kokoro_onnx":
        return KokoroTTSManager.is_onnx_available()
    if item_id == "whisper_local":
        return LocalSTTService.is_available()
    if item_id == "smart_turn":
        return any(
            (r / "smart_turn" / "smart-turn-v3.2-cpu.onnx").is_file() or (r / "smart-turn-v3.2-cpu.onnx").is_file()
            for r in roots
        )
    if item_id == "kurisu_rvc":
        return len(RVCManager.list_available_models()) > 0 and any(
            (r / "hubert_base.pt").is_file() and (r / "rmvpe.pt").is_file() for r in roots
        )
    if item_id == "kurisu_qwen3":
        return QwenTTSManager.has_local_weights() and QwenTTSManager.has_local_runtime()
    return False


def get_hub_catalog(force_probe: bool = False) -> Dict[str, Any]:
    probe = get_system_probe(force=force_probe)
    gpu = probe.get("gpu") or {}
    vram_mb = int(gpu.get("vram_total_mb") or 0) if gpu.get("available") else 0
    recommended_tier = probe.get("recommended_voice_tier", "kokoro_onnx")
    weights_disk = (probe.get("storage") or {}).get("weights_dir") or {}

    items: List[Dict[str, Any]] = []
    for item in VOICE_HUB_CATALOG.values():
        installed = is_item_installed(item.id)
        is_recommended = (
            (recommended_tier == "qwen3_local" and item.id == "kurisu_qwen3")
            or (recommended_tier == "rvc_local" and item.id == "kurisu_rvc")
            or (recommended_tier == "kokoro_onnx" and item.id == "kokoro_onnx")
        )
        items.append({
            "id": item.id,
            "tier": item.tier,
            "name": item.name,
            "size_mb": item.size_mb,
            "installed": installed,
            "recommended": is_recommended,
            "requires_nvidia_gpu": item.requires_nvidia_gpu,
            "min_vram_mb": item.min_vram_mb,
            "gpu_compatible": (not item.requires_nvidia_gpu) or (bool(gpu.get("available")) and vram_mb >= item.min_vram_mb),
        })

    return {
        "items": items,
        "recommended_voice_tier": recommended_tier,
        "gpu": gpu,
        "weights_dir": weights_disk,
        "colab_url": COLAB_NOTEBOOK_URL,
        "vram": {
            "qwen_running": QwenTTSManager.is_running(),
            "rvc_running": RVCManager.is_running(),
            "stt_loaded": LocalSTTService.is_loaded(),
            "idle_unload_minutes": get_idle_unload_minutes(),
        },
    }


def download_file_atomic(
    url: str,
    dest_path: Path,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Downloads a file via streaming HTTP to <dest>.part with Range resume and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    headers: Dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    host = (urlparse(url).hostname or "").lower()
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {hf_token}"

    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=15.0)) as client:
        with client.stream("GET", url, headers=headers) as res:
            if res.status_code == 416 and existing_bytes > 0:
                # Already completely downloaded in .part
                os.replace(part_path, dest_path)
                return dest_path
            res.raise_for_status()

            is_partial = res.status_code == 206
            mode = "ab" if (is_partial and existing_bytes > 0) else "wb"
            downloaded = existing_bytes if mode == "ab" else 0
            content_len = int(res.headers.get("content-length") or 0)
            total = (downloaded + content_len) if content_len > 0 else 0

            with open(part_path, mode) as f:
                for chunk in res.iter_bytes(chunk_size=128 * 1024):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Download cancelado pelo usuario.")
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)

    os.replace(part_path, dest_path)
    return dest_path


def _install_packages(python_exe: str, packages: Tuple[str, ...], extra_index_url: Optional[str] = None) -> None:
    if not packages:
        return
    uv_bin = find_uv_executable()
    env = _sanitized_subprocess_env()
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", python_exe, *packages]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
    else:
        cmd = [python_exe, "-m", "pip", "install", *packages]
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])

    res = subprocess.run(cmd, capture_output=True, text=True, env=env, creationflags=_CREATE_NO_WINDOW)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-400:]
        raise RuntimeError(f"Falha ao instalar dependencias ({', '.join(packages)}): {err_tail}")


def ensure_unified_gpu_venv(progress_cb: Optional[Callable[[str, int], None]] = None) -> str:
    """Provisions the shared .venv-gpu runtime via uv (or venv+pip fallback) for Qwen3-TTS + RVC v2."""
    venv_dir = config.RUNTIME_DIR / ".venv-gpu"
    py_exe = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    env = _sanitized_subprocess_env()
    uv_bin = find_uv_executable()

    if not py_exe.is_file():
        if progress_cb:
            progress_cb("Criando ambiente GPU unificado (.venv-gpu)...", 10)
        if uv_bin:
            cmd = [uv_bin, "venv", str(venv_dir), "--python", "3.11"]
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, creationflags=_CREATE_NO_WINDOW)
            if res.returncode != 0:
                # Fallback to current Python version if 3.11 download is blocked
                res = subprocess.run(
                    [uv_bin, "venv", str(venv_dir)],
                    capture_output=True,
                    text=True,
                    env=env,
                    creationflags=_CREATE_NO_WINDOW,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"Falha ao criar .venv-gpu via uv: {(res.stderr or '')[-300:]}")
        else:
            res = subprocess.run(
                [sys.executable, "-m", "venv", str(venv_dir)],
                capture_output=True,
                text=True,
                env=env,
                creationflags=_CREATE_NO_WINDOW,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Falha ao criar .venv-gpu: {(res.stderr or '')[-300:]}")

    if progress_cb:
        progress_cb("Instalando PyTorch CUDA + transformers==5.15.1 no .venv-gpu...", 30)

    _install_packages(
        str(py_exe),
        ("torch", "torchaudio"),
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    if progress_cb:
        progress_cb("Instalando pacotes de voz GPU (Qwen3 + RVC)...", 55)

    _install_packages(
        str(py_exe),
        ("transformers==5.15.1", "faster-qwen3-tts", "scipy", "soundfile", "fastapi", "uvicorn", "huggingface-hub"),
    )
    invalidate_probe_cache()
    return str(py_exe)


def _run_install_job(job: HubJob, item: HubCatalogItem) -> None:
    wdir = config.get_weights_dir()
    wdir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(wdir)
    free_mb = int(usage.free // (1024 * 1024))
    needed_mb = item.size_mb + (3200 if item.needs_gpu_venv else 150)
    if free_mb < needed_mb:
        raise RuntimeError(
            f"Espaco livre insuficiente em {wdir} ({free_mb} MB livres; necessario ~{needed_mb} MB). "
            "Altere a pasta de modelos para outro disco."
        )

    job.total_mb = float(item.size_mb)
    t_start = time.monotonic()

    if item.core_pip_packages:
        job.stage = "installing_deps"
        job.message = f"Instalando pacotes Python ({', '.join(item.core_pip_packages)})..."
        job.percent = 10
        _install_packages(sys.executable, item.core_pip_packages)

    if item.needs_gpu_venv:
        if job.cancel_event.is_set():
            raise InterruptedError("Instalacao cancelada.")
        job.stage = "provisioning_gpu"

        def _venv_cb(msg: str, pct: int) -> None:
            job.message = msg
            job.percent = min(55, pct)
            job.updated_at = time.monotonic()

        ensure_unified_gpu_venv(_venv_cb)

    if item.whisper_model_size:
        job.stage = "downloading"
        job.percent = 40
        job.message = f"Baixando Whisper Local ({item.whisper_model_size} INT8 CPU)..."
        from faster_whisper import download_model
        out_dir = wdir / item.weight_subdir / item.whisper_model_size
        out_dir.mkdir(parents=True, exist_ok=True)
        download_model(item.whisper_model_size, output_dir=str(out_dir))
        job.downloaded_mb = float(item.size_mb)
        job.percent = 100

    if item.files:
        job.stage = "downloading"
        total_files = len(item.files)
        for idx, fspec in enumerate(item.files, 1):
            if job.cancel_event.is_set():
                raise InterruptedError("Download cancelado pelo usuario.")
            dest = (wdir / fspec.rel_dest).resolve()
            if not dest.is_relative_to(wdir.resolve()):
                raise ValueError("Destino de download fora de WEIGHTS_DIR bloqueado.")
            job.message = f"Baixando ({idx}/{total_files}): {dest.name}"

            def _dl_cb(done_b: int, tot_b: int) -> None:
                job.downloaded_mb = round(done_b / (1024 * 1024), 1)
                if tot_b > 0:
                    frac = done_b / tot_b
                    base_pct = int(((idx - 1) / total_files) * 100)
                    span = int((1 / total_files) * 100)
                    job.percent = min(99, base_pct + int(frac * span))
                    elapsed = max(0.5, time.monotonic() - t_start)
                    rate = done_b / elapsed
                    if rate > 0:
                        job.eta_s = max(1, int((tot_b - done_b) / rate))
                job.updated_at = time.monotonic()

            download_file_atomic(fspec.url, dest, cancel_event=job.cancel_event, progress_cb=_dl_cb)

    if item.hf_snapshot_repo:
        if job.cancel_event.is_set():
            raise InterruptedError("Download cancelado pelo usuario.")
        job.stage = "downloading"
        job.percent = 60
        job.message = f"Sincronizando pesos HF ({item.hf_snapshot_repo})..."
        target_dir = wdir / item.weight_subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        py_gpu = QwenTTSManager.get_python_executable() or sys.executable
        dl_code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download({item.hf_snapshot_repo!r}, local_dir={str(target_dir)!r}, "
            f"ignore_patterns={list(item.hf_ignore_patterns)!r})"
        )
        res = subprocess.run(
            [py_gpu, "-c", dl_code],
            capture_output=True,
            text=True,
            env=_sanitized_subprocess_env(),
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Falha ao baixar pesos Qwen3-TTS: {(res.stderr or '')[-300:]}")
        job.downloaded_mb = float(item.size_mb)
        job.percent = 100

    invalidate_probe_cache()


def start_install_job(item_id: str) -> str:
    if item_id not in VOICE_HUB_CATALOG:
        raise ValueError(f"Item de voz desconhecido: {item_id}")
    item = VOICE_HUB_CATALOG[item_id]
    job_id = uuid.uuid4().hex[:12]
    job = HubJob(job_id=job_id, item_id=item_id, total_mb=float(item.size_mb))
    _jobs[job_id] = job

    async def _runner() -> None:
        try:
            await asyncio.to_thread(_run_install_job, job, item)
            job.stage = "done"
            job.percent = 100
            job.message = f"{item.name} instalado com sucesso."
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
            logger.warning("Voice Hub install job %s (%s) failed: %s", job_id, item_id, exc)
            job.stage = "error"
            job.error = str(exc)
            job.message = str(exc)
            job.done = True
            job.updated_at = time.monotonic()

    asyncio.create_task(_runner())
    return job_id


def cancel_install_job(job_id: str) -> bool:
    job = _jobs.get(job_id)
    if not job:
        return False
    job.cancel_event.set()
    job.cancelled = True
    return True


def get_job(job_id: str) -> Optional[HubJob]:
    return _jobs.get(job_id)


def delete_item_weights(item_id: str) -> Dict[str, Any]:
    if item_id not in VOICE_HUB_CATALOG:
        raise ValueError(f"Item de voz desconhecido: {item_id}")
    item = VOICE_HUB_CATALOG[item_id]
    wdir = config.get_weights_dir().resolve()
    target = (wdir / item.weight_subdir).resolve()
    if not target.is_relative_to(wdir):
        raise ValueError("Caminho de remocao invalido.")

    removed = False
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        removed = True
    invalidate_probe_cache()
    return {"status": "ok", "item_id": item_id, "removed": removed}
