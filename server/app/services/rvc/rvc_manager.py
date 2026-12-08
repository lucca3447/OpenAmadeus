import asyncio
import logging
import os
import subprocess
import sys
import time
from typing import Optional
import httpx

from app.core import config

logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
CANDIDATE_RVC_PYTHONS = [
    os.environ.get("RVC_PYTHON", ""),
    os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "Scripts", "python.exe"),
    os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv-gpu", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv-gpu", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv-rvc", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv-rvc", "bin", "python"),
    os.path.join(SERVER_DIR, "rvc_env", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "rvc_env", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv", "bin", "python"),
    os.path.join(SERVER_DIR, "venv", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "venv", "bin", "python"),
    sys.executable,
]
WORKER_SCRIPT = os.path.join(CURRENT_DIR, "rvc_worker.py")
WORKER_URL = "http://127.0.0.1:8001"

_worker_process: Optional[subprocess.Popen] = None
_spawn_lock: Optional[asyncio.Lock] = None
_last_used_at: Optional[float] = None


def _get_spawn_lock() -> asyncio.Lock:
    global _spawn_lock
    if _spawn_lock is None:
        _spawn_lock = asyncio.Lock()
    return _spawn_lock


def _weight_search_roots() -> list[str]:
    primary = str(config.get_weights_dir())
    legacy = os.path.join(SERVER_DIR, "weights")
    return [primary] if os.path.abspath(primary) == os.path.abspath(legacy) else [primary, legacy]


class RVCManager:
    @classmethod
    def is_running(cls) -> bool:
        return _worker_process is not None and _worker_process.poll() is None

    @classmethod
    def get_last_used_at(cls) -> Optional[float]:
        return _last_used_at

    @classmethod
    async def is_worker_healthy(cls) -> bool:
        try:
            async with httpx.AsyncClient(timeout=0.8) as client:
                res = await client.get(f"{WORKER_URL}/health")
                if res.status_code == 200:
                    data = res.json()
                    return data.get("status") == "ready"
        except Exception:
            pass
        return False

    @classmethod
    def get_python_executable(cls) -> Optional[str]:
        dynamic_first = [
            os.environ.get("RVC_PYTHON", ""),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "Scripts", "python.exe"),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "bin", "python"),
        ]
        for candidate in dynamic_first + CANDIDATE_RVC_PYTHONS:
            if candidate and os.path.exists(candidate):
                return candidate
        return None

    @classmethod
    def is_ready_to_spawn(cls) -> bool:
        """Fast (<1ms) capability check so voice_service skips RVC without a 10s timeout when weights are absent."""
        if cls.is_running():
            return True
        if not cls.list_available_models():
            return False
        return bool(cls.get_python_executable() and os.path.exists(WORKER_SCRIPT))

    @classmethod
    def start_worker_process(cls) -> bool:
        global _worker_process
        if _worker_process is not None and _worker_process.poll() is None:
            return True
        py_exe = cls.get_python_executable()
        if not py_exe or not os.path.exists(WORKER_SCRIPT):
            logger.warning("[RVC Manager] Cannot start worker: python or script missing (%s)", py_exe)
            return False

        try:
            logger.info("[RVC Manager] Launching background RVC worker via %s on port 8001...", py_exe)
            creationflags = 0
            if sys.platform == "win32":
                if os.environ.get("AMADEUS_DESKTOP", "0").strip() in ("1", "true", "yes"):
                    creationflags = subprocess.CREATE_NO_WINDOW
                else:
                    creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

            env = os.environ.copy()
            for secret_key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "YOUTUBE_API_KEY"):
                env.pop(secret_key, None)
            env["AMADEUS_WEIGHTS_DIR"] = str(config.get_weights_dir())

            _worker_process = subprocess.Popen(
                [py_exe, WORKER_SCRIPT],
                cwd=CURRENT_DIR,
                creationflags=creationflags,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            return True
        except Exception as e:
            logger.error("[RVC Manager] Error spawning worker process: %s", e)
            return False

    @classmethod
    def shutdown(cls) -> None:
        global _worker_process, _last_used_at
        if _worker_process is not None and _worker_process.poll() is None:
            try:
                _worker_process.terminate()
                _worker_process.wait(timeout=3.0)
            except Exception:
                try:
                    _worker_process.kill()
                    _worker_process.wait(timeout=2.0)
                except Exception:
                    pass
        _worker_process = None
        _last_used_at = None

    @classmethod
    def unload(cls) -> bool:
        """Releases RVC worker and its VRAM immediately."""
        was_running = cls.is_running()
        cls.shutdown()
        return was_running

    @classmethod
    async def ensure_worker(cls, max_wait_sec: float = 8.0) -> bool:
        if await cls.is_worker_healthy():
            return True

        async with _get_spawn_lock():
            if await cls.is_worker_healthy():
                return True

            if not cls.start_worker_process():
                return False

            start_time = asyncio.get_event_loop().time()
            while asyncio.get_event_loop().time() - start_time < max_wait_sec:
                await asyncio.sleep(0.5)
                if await cls.is_worker_healthy():
                    logger.info("[RVC Manager] RVC Worker is online and healthy!")
                    return True

            logger.warning("[RVC Manager] Worker did not report ready within timeout.")
            return False

    @classmethod
    def list_available_models(cls) -> list[str]:
        models = []
        for weights_dir in _weight_search_roots():
            if os.path.isdir(weights_dir):
                for _, _, files in os.walk(weights_dir):
                    for f in files:
                        if f.endswith(".pth") and not f.startswith("hubert") and not f.startswith("rmvpe"):
                            models.append(os.path.splitext(f)[0])
        return sorted(list(set(models)))

    @classmethod
    async def convert(
        cls,
        audio_bytes: bytes,
        pitch_shift: int = 0,
        index_rate: float = 0.75,
        protect: float = 0.33,
        model_name: Optional[str] = None,
    ) -> Optional[bytes]:
        global _last_used_at
        is_healthy = await cls.is_worker_healthy()
        if not is_healthy:
            if not cls.is_ready_to_spawn():
                return None
            is_healthy = await cls.ensure_worker(max_wait_sec=10.0)

        if not is_healthy:
            logger.warning("[RVC Manager] Worker is offline; falling back to base TTS audio.")
            return None

        params = {
            "pitch_shift": pitch_shift,
            "index_rate": index_rate,
            "protect": protect,
        }
        if model_name:
            params["model_name"] = model_name

        try:
            async with httpx.AsyncClient(timeout=35.0) as client:
                res = await client.post(
                    f"{WORKER_URL}/convert",
                    content=audio_bytes,
                    params=params,
                    headers={"Content-Type": "application/octet-stream"},
                )
                if res.status_code == 200:
                    _last_used_at = time.monotonic()
                    return res.content
                logger.warning("[RVC Manager] Worker conversion error (%s): %s", res.status_code, res.text)
                return None
        except Exception as e:
            logger.warning("[RVC Manager] Exception during voice conversion request: %s", e)
            return None

