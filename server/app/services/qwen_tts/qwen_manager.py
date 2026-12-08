import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
from typing import AsyncGenerator, Dict, Optional, Tuple
from urllib.parse import urlparse
import httpx

from app.core import config
from app.core.ssrf import validate_ssrf_url
from .emotion_mapper import resolve_acoustic_instruct

logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))

# Candidate virtual environments with faster-qwen3-tts / qwen-tts and torch+cuda installed
CANDIDATE_PYTHONS = [
    os.environ.get("QWEN_PYTHON", ""),
    os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "Scripts", "python.exe"),
    os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv-gpu", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv-gpu", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv-qwen", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv-qwen", "bin", "python"),
    os.path.join(SERVER_DIR, "qwen_env", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "qwen_env", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv", "bin", "python"),
    os.path.join(SERVER_DIR, "rvc_env", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "rvc_env", "bin", "python"),
    sys.executable,
]

DEFAULT_WORKER_PORT = 8005
WORKER_PORT = int(os.environ.get("QWEN_WORKER_PORT", str(DEFAULT_WORKER_PORT)))
WORKER_SCRIPT = os.path.join(CURRENT_DIR, "qwen_worker.py")
WORKER_URL = f"http://127.0.0.1:{WORKER_PORT}"

_worker_process: Optional[subprocess.Popen] = None
_spawn_lock: Optional[asyncio.Lock] = None
_client: Optional[httpx.AsyncClient] = None
_last_used_at: Optional[float] = None
_remote_breaker: Dict[str, float] = {}
REMOTE_BREAKER_COOLDOWN_SEC: float = 60.0


def _get_spawn_lock() -> asyncio.Lock:
    global _spawn_lock
    if _spawn_lock is None:
        _spawn_lock = asyncio.Lock()
    return _spawn_lock


def is_port_in_use(port: Optional[int] = None) -> bool:
    target_port = port if port is not None else WORKER_PORT
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            return s.connect_ex(('127.0.0.1', target_port)) == 0
    except Exception:
        return False


def kill_process_on_port(port: Optional[int] = None):
    """Kills any stale/orphaned process binding the exact target port to prevent EADDRINUSE collisions."""
    target_port = port if port is not None else WORKER_PORT
    if sys.platform != "win32":
        return
    try:
        res = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return
        port_suffix = f":{target_port}"
        killed_pids = set()
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[3] == "LISTENING" and parts[1].endswith(port_suffix):
                pid = parts[4]
                if pid.isdigit() and pid != "0" and pid not in killed_pids:
                    killed_pids.add(pid)
                    subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, timeout=5)
                    print(f"[Qwen3 Manager] Terminated stale process on port {target_port} (PID {pid}).")
    except Exception:
        pass


class QwenTTSManager:
    @classmethod
    def get_client(cls) -> httpx.AsyncClient:
        global _client
        if _client is None or _client.is_closed:
            _client = httpx.AsyncClient(
                timeout=httpx.Timeout(90.0, connect=5.0, read=90.0),
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
                follow_redirects=False,
            )
        return _client

    @classmethod
    def get_python_executable(cls) -> Optional[str]:
        dynamic_first = [
            os.environ.get("QWEN_PYTHON", ""),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "Scripts", "python.exe"),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "bin", "python"),
        ]
        for candidate in dynamic_first + CANDIDATE_PYTHONS:
            if candidate and os.path.exists(candidate):
                return candidate
        return None

    @classmethod
    def is_running(cls) -> bool:
        return _worker_process is not None and _worker_process.poll() is None

    @classmethod
    def get_last_used_at(cls) -> Optional[float]:
        return _last_used_at

    @classmethod
    def has_local_runtime(cls) -> bool:
        """True only when a dedicated GPU venv (.venv-gpu / .venv-qwen / qwen_env / QWEN_PYTHON) exists."""
        if cls.is_running():
            return True
        if not os.path.exists(WORKER_SCRIPT):
            return False
        dedicated = (
            os.environ.get("QWEN_PYTHON", ""),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "Scripts", "python.exe"),
            os.path.join(str(config.RUNTIME_DIR), ".venv-gpu", "bin", "python"),
            os.path.join(SERVER_DIR, ".venv-gpu", "Scripts", "python.exe"),
            os.path.join(SERVER_DIR, ".venv-gpu", "bin", "python"),
            os.path.join(SERVER_DIR, ".venv-qwen", "Scripts", "python.exe"),
            os.path.join(SERVER_DIR, ".venv-qwen", "bin", "python"),
            os.path.join(SERVER_DIR, "qwen_env", "Scripts", "python.exe"),
            os.path.join(SERVER_DIR, "qwen_env", "bin", "python"),
        )
        return any(cand and os.path.exists(cand) for cand in dedicated)

    @classmethod
    def has_local_weights(cls) -> bool:
        """True if Qwen3-TTS weights exist locally (weights dir or HF cache); gates HF_HUB_OFFLINE."""
        candidates = [
            os.path.join(str(config.get_weights_dir()), "kurisu_qwen3"),
            os.path.join(SERVER_DIR, "weights", "kurisu_qwen3"),
            os.path.join(SERVER_DIR, "Kurisu_Qwen3_TTS"),
        ]
        for local_dir in candidates:
            if os.path.isdir(local_dir) and any(f.endswith(".safetensors") for f in os.listdir(local_dir)):
                return True
        for hub_dir in (
            os.path.expanduser(r"~/.cache/huggingface/hub/models--lucca3447--Makise_Kurisu_Qwen3_TTS_PTBR_added/snapshots"),
            os.path.expanduser(r"~/.cache/huggingface/hub/models--starrydark--Makise_Kurisu_Qwen3_TTS/snapshots"),
            os.path.expanduser(r"~/.cache/huggingface/hub/models--starrydark--Kurisu_Qwen3_TTS/snapshots"),
        ):
            if os.path.isdir(hub_dir):
                for snap in os.listdir(hub_dir):
                    snap_dir = os.path.join(hub_dir, snap)
                    if os.path.isdir(snap_dir) and any(f.endswith(".safetensors") for f in os.listdir(snap_dir)):
                        return True
        return False

    @classmethod
    def is_remote_stale(cls, url: str) -> bool:
        key = (url or "").strip().rstrip("/")
        if not key or not cls.is_remote_url(key):
            return False
        failed_at = _remote_breaker.get(key)
        if failed_at is None:
            return False
        if (time.monotonic() - failed_at) < REMOTE_BREAKER_COOLDOWN_SEC:
            return True
        _remote_breaker.pop(key, None)
        return False

    @classmethod
    def mark_remote_failed(cls, url: str) -> None:
        key = (url or "").strip().rstrip("/")
        if key and cls.is_remote_url(key):
            _remote_breaker[key] = time.monotonic()

    @classmethod
    def clear_remote_breaker(cls, url: Optional[str] = None) -> None:
        if url is None:
            _remote_breaker.clear()
        else:
            _remote_breaker.pop(url.strip().rstrip("/"), None)

    @classmethod
    def is_allowed_worker_url(cls, url: str) -> bool:
        """Validates worker URLs to prevent SSRF against internal/private endpoints."""
        cleaned = (url or "").strip().rstrip("/")
        if not cleaned:
            return False
        env_remote = os.environ.get("QWEN_REMOTE_URL", "").strip().rstrip("/")
        if env_remote and cleaned == env_remote:
            return True
        ok, _ = validate_ssrf_url(
            cleaned,
            allow_http_local=True,
            allowed_local_port=WORKER_PORT,
            allow_local_bridge=False,
            require_root_path=True,
        )
        return ok

    @classmethod
    def resolve_target_url(
        cls,
        qwen_mode: Optional[str] = None,
        custom_url: Optional[str] = None,
    ) -> str:
        """
        Resolves the target Qwen worker URL:
        1. Explicit custom_url (from request or frontend settings)
        2. Environment variable QWEN_REMOTE_URL (if mode is remote or auto)
        3. Local loopback default (http://127.0.0.1:8005)
        """
        mode = (qwen_mode or os.environ.get("QWEN_MODE", "remote")).lower()
        if mode == "local":
            if custom_url and custom_url.strip() and not cls.is_remote_url(custom_url):
                url = custom_url.strip().rstrip("/")
                if cls.is_allowed_worker_url(url):
                    return url
            return f"http://127.0.0.1:{WORKER_PORT}"

        if custom_url and custom_url.strip():
            url = custom_url.strip().rstrip("/")
            if cls.is_allowed_worker_url(url):
                return url

        if mode in ("remote", "auto"):
            env_remote = os.environ.get("QWEN_REMOTE_URL", "").strip().rstrip("/")
            if env_remote and (env_remote.startswith("http://") or env_remote.startswith("https://")):
                return env_remote

        return f"http://127.0.0.1:{WORKER_PORT}"

    @classmethod
    def is_remote_url(cls, url: str) -> bool:
        try:
            host = (urlparse((url or "").strip()).hostname or "").lower().strip("[]")
        except ValueError:
            return True
        return host not in ("127.0.0.1", "localhost", "::1")

    @classmethod
    async def is_allowed_worker_url_async(cls, url: str) -> bool:
        return await asyncio.to_thread(cls.is_allowed_worker_url, url)

    @classmethod
    async def resolve_target_url_async(
        cls,
        qwen_mode: Optional[str] = None,
        custom_url: Optional[str] = None,
    ) -> str:
        return await asyncio.to_thread(cls.resolve_target_url, qwen_mode, custom_url)

    @classmethod
    async def ping_worker(cls, target_url: Optional[str] = None) -> dict:
        """
        Probes the target worker /health endpoint, returning status, device telemetry,
        and latency in milliseconds.
        """
        url = (target_url or await cls.resolve_target_url_async()).strip().rstrip("/")
        if not await cls.is_allowed_worker_url_async(url):
            return {
                "status": "error",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": 0.0,
                "url": url,
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": "URL de worker não permitida.",
            }
        import time
        t0 = time.perf_counter()
        try:
            client = cls.get_client()
            probe_timeout = 3.5 if cls.is_remote_url(url) else 0.75
            res = await client.get(f"{url}/health", timeout=probe_timeout)
            ping_ms = round((time.perf_counter() - t0) * 1000, 1)
            if res.status_code == 200:
                data = res.json()
                cls.clear_remote_breaker(url)
                return {
                    "status": data.get("status", "unknown"),
                    "device": data.get("device", "unknown"),
                    "vram_allocated_mb": data.get("vram_allocated_mb"),
                    "ping_ms": ping_ms,
                    "url": url,
                    "mode": "remote" if cls.is_remote_url(url) else "local",
                    "error": None,
                }
            return {
                "status": "error",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": ping_ms,
                "url": url,
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": f"HTTP {res.status_code}: {res.text[:100]}",
            }
        except Exception as e:
            ping_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "status": "offline",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": ping_ms,
                "url": url,
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": str(e),
            }

    @classmethod
    async def is_worker_healthy(cls, target_url: Optional[str] = None) -> bool:
        url = (target_url or cls.resolve_target_url()).rstrip("/")
        timeout_sec = 4.0 if cls.is_remote_url(url) else 1.5
        try:
            client = cls.get_client()
            res = await client.get(f"{url}/health", timeout=timeout_sec)
            if res.status_code == 200:
                data = res.json()
                return data.get("status") == "ready"
        except Exception:
            pass
        return False

    @classmethod
    def start_worker_process(cls) -> bool:
        global _worker_process

        if _worker_process is not None and _worker_process.poll() is None:
            return True

        py_exe = cls.get_python_executable()
        if not py_exe or not os.path.exists(WORKER_SCRIPT):
            print(f"[Qwen3 Manager] Cannot start worker: python binary ({py_exe}) or script not found.")
            return False

        try:
            print(f"[Qwen3 Manager] Spawning Qwen3 background worker via {py_exe} on port {WORKER_PORT}...")
            creationflags = 0
            if sys.platform == "win32":
                if os.environ.get("AMADEUS_DESKTOP", "0").strip() in ("1", "true", "yes"):
                    creationflags = subprocess.CREATE_NO_WINDOW
                else:
                    creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

            log_file = str(config.DATA_DIR / "qwen_worker.log")
            os.makedirs(os.path.dirname(log_file), exist_ok=True)

            env = os.environ.copy()
            for secret_key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "YOUTUBE_API_KEY"):
                env.pop(secret_key, None)
            env["PYTHONUNBUFFERED"] = "1"
            env["QWEN_WORKER_PORT"] = str(WORKER_PORT)
            env["AMADEUS_WEIGHTS_DIR"] = str(config.get_weights_dir())
            if cls.has_local_weights():
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
            else:
                env.pop("HF_HUB_OFFLINE", None)
                env.pop("TRANSFORMERS_OFFLINE", None)

            with open(log_file, "a", encoding="utf-8") as log_handle:
                _worker_process = subprocess.Popen(
                    [py_exe, WORKER_SCRIPT],
                    cwd=CURRENT_DIR,
                    creationflags=creationflags,
                    stdout=log_handle,
                    stderr=log_handle,
                    env=env,
                )
            return True
        except Exception as e:
            print(f"[Qwen3 Manager] Error spawning worker: {e}")
            return False

    @classmethod
    async def shutdown(cls) -> None:
        global _worker_process, _client
        if _client is not None and not _client.is_closed:
            try:
                await _client.aclose()
            except Exception:
                pass
        _client = None
        if _worker_process is not None and _worker_process.poll() is None:
            proc = _worker_process
            try:
                proc.terminate()
                await asyncio.to_thread(proc.wait, 3.0)
            except Exception:
                try:
                    proc.kill()
                    await asyncio.to_thread(proc.wait, 2.0)
                except Exception:
                    pass
        _worker_process = None
        global _last_used_at
        _last_used_at = None

    @classmethod
    async def unload(cls) -> bool:
        """Stops the local Qwen3 worker process to release GPU VRAM immediately."""
        global _worker_process, _last_used_at
        was_running = cls.is_running()
        if _worker_process is not None and _worker_process.poll() is None:
            proc = _worker_process
            try:
                proc.terminate()
                await asyncio.to_thread(proc.wait, 3.0)
            except Exception:
                try:
                    proc.kill()
                    await asyncio.to_thread(proc.wait, 2.0)
                except Exception:
                    pass
        _worker_process = None
        _last_used_at = None
        return was_running

    @classmethod
    async def get_worker_status(cls, target_url: Optional[str] = None) -> Optional[str]:
        url = (target_url or cls.resolve_target_url()).rstrip("/")
        timeout_sec = 4.0 if cls.is_remote_url(url) else 2.0
        try:
            client = cls.get_client()
            res = await client.get(f"{url}/health", timeout=timeout_sec)
            if res.status_code == 200:
                data = res.json()
                return data.get("status")
        except Exception:
            pass
        return None

    @classmethod
    async def ensure_worker(cls, max_wait_sec: float = 150.0, target_url: Optional[str] = None) -> bool:
        url = target_url or cls.resolve_target_url()
        # If targeting a remote server, do not attempt to spawn local subprocesses
        if cls.is_remote_url(url):
            return await cls.is_worker_healthy(url)

        if await cls.is_worker_healthy(url):
            return True

        async with _get_spawn_lock():
            if await cls.is_worker_healthy(url):
                return True

            status = None
            if await asyncio.to_thread(is_port_in_use, WORKER_PORT):
                status = await cls.get_worker_status(url)
                if status == "ready":
                    return True
                if status != "initializing":
                    print(f"[Qwen3 Manager] Port {WORKER_PORT} occupied by unresponsive process. Clearing stale port...")
                    await asyncio.to_thread(kill_process_on_port, WORKER_PORT)
                    await asyncio.sleep(0.5)

            if status != "initializing" and not cls.start_worker_process():
                return False

            print("[Qwen3 Manager] Waiting for local model to load into GPU memory...")
            start_time = asyncio.get_event_loop().time()
            while asyncio.get_event_loop().time() - start_time < max_wait_sec:
                await asyncio.sleep(1.0)
                status = await cls.get_worker_status(url)
                if status == "ready":
                    print("[Qwen3 Manager] Qwen3 Worker is ready and resident in GPU memory!")
                    return True
                if status and status.startswith("error:"):
                    print(f"[Qwen3 Manager] Worker reported initialization failure: {status}")
                    return False

            print("[Qwen3 Manager] Timeout waiting for local Qwen3 Worker initialization.")
            return False

    @classmethod
    async def synthesize(
        cls,
        text: str,
        emotion: Optional[str] = None,
        custom_instruct: Optional[str] = None,
        language: str = "Portuguese",
        speaker: str = "kurisu",
        qwen_mode: Optional[str] = "remote",
        qwen_remote_url: Optional[str] = None,
    ) -> Optional[bytes]:
        """
        Synthesizes speech using the Qwen3-TTS worker (either remote Colab/tunnel or local GPU).
        Returns WAV audio bytes, or None if worker is offline or fails (allowing graceful fallback).
        """
        target_url = await cls.resolve_target_url_async(qwen_mode=qwen_mode, custom_url=qwen_remote_url)
        is_remote = cls.is_remote_url(target_url)

        print(f"[Qwen3 Manager] Selected target: {target_url} (mode: {'remote' if is_remote else 'local'})")

        if is_remote:
            if cls.is_remote_stale(target_url):
                logger.info("[Qwen3 Manager] Skipping stale remote worker %s (circuit-breaker active).", target_url)
                return None
            # Remote check with quick probe
            is_healthy = await cls.is_worker_healthy(target_url)
            if not is_healthy:
                cls.mark_remote_failed(target_url)
                logger.warning("[Qwen3 Manager] Remote worker at %s is unreachable or not ready.", target_url)
                return None
            cls.clear_remote_breaker(target_url)
        else:
            if not cls.has_local_runtime():
                return None
            # Local worker management
            is_healthy = await cls.ensure_worker(max_wait_sec=150.0, target_url=target_url)
            if not is_healthy:
                logger.warning("[Qwen3 Manager] Local worker offline or initialization timed out.")
                return None

        # Resolve emotional and acoustic environment prompt
        instruct = resolve_acoustic_instruct(emotion=emotion, custom_instruct=custom_instruct)

        try:
            logger.info("[Qwen3 Manager] Dispatching synthesis to %s (chars: %d)...", target_url, len(text))
            client = cls.get_client()
            res = await client.post(
                f"{target_url}/synthesize",
                json={
                    "text": text,
                    "language": language or "Portuguese",
                    "speaker": speaker or "kurisu",
                    "instruct": instruct,
                    "temperature": 0.75,
                    "top_p": 0.85,
                    "repetition_penalty": 1.05,
                    "max_new_tokens": 2048,
                },
                timeout=90.0,
            )
            if res.status_code == 200:
                if not is_remote:
                    global _last_used_at
                    _last_used_at = time.monotonic()
                return res.content
            if is_remote and res.status_code >= 500:
                cls.mark_remote_failed(target_url)
            logger.warning("[Qwen3 Manager] Worker at %s returned error %s: %s", target_url, res.status_code, res.text[:150])
        except httpx.TimeoutException:
            if is_remote:
                cls.mark_remote_failed(target_url)
            logger.warning("[Qwen3 Manager] Synthesis timed out after 90s at %s (utterance: %d chars).", target_url, len(text))
        except Exception as e:
            if is_remote:
                cls.mark_remote_failed(target_url)
            logger.warning("[Qwen3 Manager] Communication error with %s: %s", target_url, e)

        return None

    @classmethod
    async def synthesize_stream(
        cls,
        text: str,
        emotion: Optional[str] = None,
        custom_instruct: Optional[str] = None,
        language: str = "Portuguese",
        speaker: str = "kurisu",
        qwen_mode: Optional[str] = "remote",
        qwen_remote_url: Optional[str] = None,
    ) -> Tuple[str, AsyncGenerator[bytes, None]]:
        """
        Synthesizes speech using streaming chunked transfer from Qwen3-TTS worker.
        Yields raw PCM16 (audio/L16;rate=24000) chunks as they are generated by CUDA graphs.
        """
        target_url = await cls.resolve_target_url_async(qwen_mode=qwen_mode, custom_url=qwen_remote_url)
        is_remote = cls.is_remote_url(target_url)

        print(f"[Qwen3 Manager] Selected streaming target: {target_url} (mode: {'remote' if is_remote else 'local'})")

        if is_remote:
            if cls.is_remote_stale(target_url):
                raise RuntimeError("Remote Qwen3 worker circuit-breaker active (tunnel stale).")
        else:
            if not cls.has_local_runtime():
                raise RuntimeError("Local Qwen3 GPU runtime is not installed.")
            is_healthy = await cls.ensure_worker(max_wait_sec=150.0, target_url=target_url)
            if not is_healthy:
                raise RuntimeError("Local Qwen3 worker offline or initialization timed out.")

        instruct = resolve_acoustic_instruct(emotion=emotion, custom_instruct=custom_instruct)
        client = cls.get_client()

        req = client.build_request(
            "POST",
            f"{target_url}/synthesize_stream",
            json={
                "text": text,
                "language": language or "Portuguese",
                "speaker": speaker or "kurisu",
                "instruct": instruct,
                "temperature": 0.75,
                "top_p": 0.85,
                "repetition_penalty": 1.05,
                "max_new_tokens": 2048,
            },
            timeout=httpx.Timeout(90.0, connect=8.0, read=90.0),
        )

        try:
            res = await client.send(req, stream=True)
        except Exception as conn_err:
            if is_remote:
                cls.mark_remote_failed(target_url)
            raise RuntimeError(f"Qwen3 worker ({target_url}) stream handshake failed: {conn_err}") from conn_err

        if res.status_code != 200:
            body = await res.aread()
            await res.aclose()
            if is_remote and res.status_code >= 500:
                cls.mark_remote_failed(target_url)
            raise RuntimeError(f"Worker streaming error {res.status_code}: {body.decode('utf-8', errors='ignore')}")

        if is_remote:
            cls.clear_remote_breaker(target_url)
        else:
            global _last_used_at
            _last_used_at = time.monotonic()

        async def _stream_generator() -> AsyncGenerator[bytes, None]:
            try:
                async for chunk in res.aiter_bytes():
                    if chunk:
                        yield chunk
            except Exception as stream_err:
                print(f"[Qwen3 Manager] In-flight stream interrupted: {stream_err}")
                raise
            finally:
                await res.aclose()

        return "audio/L16;rate=24000", _stream_generator()


