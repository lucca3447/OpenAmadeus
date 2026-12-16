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
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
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
from app.services.system_probe import find_uv_executable, get_system_probe, invalidate_probe_cache

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_SECRET_ENV_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "YOUTUBE_API_KEY")
_MAX_RETAINED_JOBS = 24

_ALLOWED_EXACT_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "huggingface.co",
    "hf.co",
})
_ALLOWED_HOST_SUFFIXES = (
    ".githubusercontent.com",
    ".huggingface.co",
    ".hf.co",
)


@dataclass(frozen=True)
class HubDownloadFile:
    url: str
    rel_dest: str  # relative to WEIGHTS_DIR


@dataclass(frozen=True)
class HubCatalogItem:
    id: str
    tier: str  # "tts" | "stt"
    size_mb: int
    languages: Tuple[str, ...]
    weight_subdir: str
    files: Tuple[HubDownloadFile, ...] = ()
    core_pip_packages: Tuple[str, ...] = ()
    whisper_model_size: Optional[str] = None


# Immutable hardcoded catalog (anti-SSRF: client can only select by item_id)
MODEL_HUB_CATALOG: Dict[str, HubCatalogItem] = {
    "kokoro_onnx": HubCatalogItem(
        id="kokoro_onnx",
        tier="tts",
        size_mb=310,
        languages=("pt", "en", "ja"),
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
        core_pip_packages=("kokoro-onnx", "espeakng-loader"),
    ),
    "whisper_local": HubCatalogItem(
        id="whisper_local",
        tier="stt",
        size_mb=465,
        languages=("pt", "en", "ja"),
        weight_subdir="faster_whisper",
        core_pip_packages=("faster-whisper",),
        whisper_model_size="small",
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


def _sanitized_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in _SECRET_ENV_KEYS:
        env.pop(key, None)
    return env


def _is_allowed_hub_host(host: str) -> bool:
    norm = (host or "").strip().lower().rstrip(".")
    if not norm:
        return False
    if norm in _ALLOWED_EXACT_HOSTS:
        return True
    return any(norm.endswith(sfx) for sfx in _ALLOWED_HOST_SUFFIXES)


def validate_hub_download_url(url: str) -> str:
    """Validates HTTPS, non-private SSRF safety, and strict model-hosting allowlist."""
    ok, result = validate_ssrf_url(url, allow_http_local=False, allow_local_bridge=False)
    if not ok:
        raise ValueError(f"Download URL blocked by SSRF policy: {result}")
    host = (urlparse(result).hostname or "").lower().rstrip(".")
    if not _is_allowed_hub_host(host):
        raise ValueError(f"Download host '{host}' is not in the Model Hub allowlist.")
    return result


def is_item_installed(item_id: str) -> bool:
    if item_id == "kokoro_onnx":
        return KokoroTTSManager.is_onnx_available()
    if item_id == "whisper_local":
        return LocalSTTService.is_available()
    return False


def get_hub_catalog(force_probe: bool = False) -> Dict[str, Any]:
    probe = get_system_probe(force=force_probe)
    recommended_tier = probe.get("recommended_voice_tier", "kokoro_onnx")
    weights_disk = (probe.get("storage") or {}).get("weights_dir") or {}

    items: List[Dict[str, Any]] = []
    for item in MODEL_HUB_CATALOG.values():
        items.append({
            "id": item.id,
            "tier": item.tier,
            "size_mb": item.size_mb,
            "languages": list(item.languages),
            "installed": is_item_installed(item.id),
            "recommended": (recommended_tier == "kokoro_onnx" and item.id == "kokoro_onnx")
            or item.id == "whisper_local",
        })

    return {
        "items": items,
        "recommended_voice_tier": recommended_tier,
        "weights_dir": weights_disk,
        "uv_available": bool(probe.get("uv_available")),
    }


def download_file_atomic(
    url: str,
    dest_path: Path,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Downloads a file via streaming HTTP to <dest>.part with Range resume and atomic rename."""
    safe_url = validate_hub_download_url(url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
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
                validate_hub_download_url(target)

    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(60.0, connect=15.0),
        event_hooks={"response": [_validate_redirect]},
    ) as client:
        with client.stream("GET", safe_url, headers=headers) as res:
            if res.status_code == 416 and existing_bytes > 0:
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
                        raise InterruptedError("Download cancelled.")
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)

    os.replace(part_path, dest_path)
    return dest_path


_PKG_IMPORT_MAP: Dict[str, str] = {
    "kokoro-onnx": "kokoro_onnx",
    "espeakng-loader": "espeakng_loader",
    "faster-whisper": "faster_whisper",
}


def _missing_pip_packages(packages: Tuple[str, ...]) -> Tuple[str, ...]:
    """Returns only packages not yet importable in the active runtime (avoids pip writes when pre-bundled)."""
    missing: List[str] = []
    for pkg in packages:
        mod_name = _PKG_IMPORT_MAP.get(pkg, pkg.replace("-", "_"))
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pkg)
    return tuple(missing)


def _install_packages(python_exe: str, packages: Tuple[str, ...]) -> None:
    if not packages:
        return
    uv_bin = find_uv_executable()
    env = _sanitized_subprocess_env()
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", python_exe, *packages]
    else:
        cmd = [python_exe, "-m", "pip", "install", *packages]

    res = subprocess.run(cmd, capture_output=True, text=True, env=env, creationflags=_CREATE_NO_WINDOW)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-400:]
        raise RuntimeError(f"Failed to install dependencies ({', '.join(packages)}): {err_tail}")


def _download_whisper_atomic(
    model_size: str,
    out_dir: Path,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Download cancelled.")
    from faster_whisper import download_model

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    part_dir = out_dir.with_name(out_dir.name + ".part")
    if part_dir.exists():
        shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    try:
        download_model(model_size, output_dir=str(part_dir))
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Download cancelled.")
        if out_dir.exists():
            LocalSTTService.unload()
            shutil.rmtree(out_dir)
        os.replace(str(part_dir), str(out_dir))
        return out_dir
    except Exception:
        shutil.rmtree(part_dir, ignore_errors=True)
        raise


def _run_install_job(job: HubJob, item: HubCatalogItem) -> None:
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

    missing_pkgs = _missing_pip_packages(item.core_pip_packages) if item.core_pip_packages else ()
    if missing_pkgs:
        if job.cancel_event.is_set():
            raise InterruptedError("Download cancelled.")
        job.stage = "installing_deps"
        job.percent = 10
        job.message = ", ".join(missing_pkgs)
        job.updated_at = time.monotonic()
        _install_packages(sys.executable, missing_pkgs)

    if item.whisper_model_size:
        job.stage = "downloading"
        job.percent = 40
        job.message = f"faster-whisper ({item.whisper_model_size})"
        job.updated_at = time.monotonic()
        out_dir = (wdir / item.weight_subdir / item.whisper_model_size).resolve()
        if not out_dir.is_relative_to(wdir):
            raise ValueError("Download destination outside WEIGHTS_DIR blocked.")
        _download_whisper_atomic(item.whisper_model_size, out_dir, cancel_event=job.cancel_event)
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

            download_file_atomic(fspec.url, dest, cancel_event=job.cancel_event, progress_cb=_dl_cb)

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


def start_install_job(item_id: str) -> str:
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
            await asyncio.to_thread(_run_install_job, job, item)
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
    if item_id == "kokoro_onnx":
        KokoroTTSManager.unload()
    elif item_id == "whisper_local":
        LocalSTTService.unload()

    removed = False
    for root in config.get_weights_search_roots():
        root_resolved = root.resolve()
        target = (root_resolved / item.weight_subdir).resolve()
        if not target.is_relative_to(root_resolved) or target == root_resolved:
            raise ValueError("Invalid weight removal path.")
        if target.is_dir():
            shutil.rmtree(target)
            removed = True

    invalidate_probe_cache()
    return {"status": "ok", "item_id": item_id, "removed": removed}
