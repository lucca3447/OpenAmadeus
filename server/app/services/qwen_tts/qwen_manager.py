import os
import re
import secrets
import sys
import subprocess
import asyncio
import threading
import time
from typing import Optional, Tuple, AsyncGenerator, Dict, Any
from urllib.parse import urlparse
import httpx

from app.core.ssrf import _is_ip_allowed, parse_ip_literal, validate_ssrf_url
from .emotion_mapper import resolve_acoustic_instruct

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
GPU_WORKER_SCRIPT = os.path.join(SERVER_DIR, "gpu_worker", "main.py")
_URL_TOKEN_FRAGMENT_RE = re.compile(r"(#(?:[^#\s]*&)?token=)[^&\s]+", re.IGNORECASE)
_URL_TOKEN_QUERY_RE = re.compile(r"([?&]token=)[^&#\s]+", re.IGNORECASE)

# Candidate virtual environments with qwen-tts and torch+cu124 installed
CANDIDATE_PYTHONS = [
    os.environ.get("QWEN_PYTHON", ""),
    os.path.join(SERVER_DIR, ".venv-qwen", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv-qwen", "bin", "python"),
    os.path.join(SERVER_DIR, "qwen_env", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "qwen_env", "bin", "python"),
    os.path.join(SERVER_DIR, ".venv", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, ".venv", "bin", "python"),
    os.path.join(SERVER_DIR, "venv", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "venv", "bin", "python"),
    os.path.join(SERVER_DIR, "rvc_env", "Scripts", "python.exe"),
    os.path.join(SERVER_DIR, "rvc_env", "bin", "python"),
    sys.executable,
]

import socket

DEFAULT_WORKER_PORT = 8005
WORKER_PORT = int(os.environ.get("QWEN_WORKER_PORT", str(DEFAULT_WORKER_PORT)))
WORKER_SCRIPT = os.path.join(CURRENT_DIR, "qwen_worker.py")
WORKER_URL = f"http://127.0.0.1:{WORKER_PORT}"

_worker_process: Optional[subprocess.Popen] = None
_spawn_lock: Optional[asyncio.Lock] = None
_worker_config_lock = threading.Lock()
_configured_remote_url: str = ""
_configured_remote_token: str = ""
_local_session_token: Optional[str] = None


def mask_url_for_log(text: Optional[str]) -> str:
    """Masks any #token=... or ?token=... before printing/logging."""
    if not text:
        return ""
    masked = _URL_TOKEN_FRAGMENT_RE.sub(r"\1[REDACTED]", str(text))
    return _URL_TOKEN_QUERY_RE.sub(r"\1[REDACTED]", masked)


def _get_spawn_lock() -> asyncio.Lock:
    global _spawn_lock
    if _spawn_lock is None:
        _spawn_lock = asyncio.Lock()
    return _spawn_lock
_client: Optional[httpx.AsyncClient] = None
_DNS_CACHE_TTL_SEC = 300.0
_dns_fallback_cache: dict[str, Tuple[str, float]] = {}


def _parse_dns_a_record(resp: bytes, txid: bytes) -> Optional[str]:
    """Extracts the first public IPv4 A record from an RFC 1035 DNS response."""
    if len(resp) < 12 or resp[:2] != txid:
        return None
    qdcount = int.from_bytes(resp[4:6], "big")
    ancount = int.from_bytes(resp[6:8], "big")
    offset = 12
    for _ in range(qdcount):
        while offset < len(resp) and resp[offset] != 0:
            if (resp[offset] & 0xC0) == 0xC0:
                offset += 2
                break
            offset += resp[offset] + 1
        else:
            offset += 1
        offset += 4
    for _ in range(ancount):
        if offset >= len(resp):
            break
        if (resp[offset] & 0xC0) == 0xC0:
            offset += 2
        else:
            while offset < len(resp) and resp[offset] != 0:
                offset += resp[offset] + 1
            offset += 1
        if offset + 10 > len(resp):
            break
        rtype = int.from_bytes(resp[offset : offset + 2], "big")
        rdlength = int.from_bytes(resp[offset + 8 : offset + 10], "big")
        offset += 10
        if rtype == 1 and rdlength == 4 and offset + 4 <= len(resp):
            ip_str = socket.inet_ntoa(resp[offset : offset + 4])
            parsed = parse_ip_literal(ip_str)
            if parsed is not None and _is_ip_allowed(parsed, allow_local_bridge=False):
                return ip_str
        offset += rdlength
    return None


def _resolve_public_ipv4_via_udp_dns(
    host: str,
    servers: Tuple[str, ...] = ("1.1.1.1", "8.8.8.8"),
    timeout: float = 2.0,
) -> Optional[str]:
    """Fallback A-record resolver via 1.1.1.1/8.8.8.8 when Windows/ISP DNS fails on fresh *.trycloudflare.com hosts."""
    clean = (host or "").strip().lower().rstrip(".")
    if not clean or clean in ("localhost", "127.0.0.1", "::1") or parse_ip_literal(clean) is not None:
        return None
    cached = _dns_fallback_cache.get(clean)
    now = time.monotonic()
    if cached and (now - cached[1]) < _DNS_CACHE_TTL_SEC:
        return cached[0]

    labels = clean.split(".")
    if any(not lbl or len(lbl) > 63 for lbl in labels):
        return None
    try:
        qname = b"".join(bytes([len(lbl)]) + lbl.encode("ascii") for lbl in labels) + b"\x00"
    except UnicodeEncodeError:
        return None

    txid = os.urandom(2)
    packet = txid + b"\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00" + qname + b"\x00\x01\x00\x01"
    for server in servers:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(timeout)
                sock.sendto(packet, (server, 53))
                resp, _ = sock.recvfrom(512)
            ip_str = _parse_dns_a_record(resp, txid)
            if ip_str:
                _dns_fallback_cache[clean] = (ip_str, now)
                return ip_str
        except OSError:
            continue
    return None


class _FallbackDnsNetworkBackend:
    """Wraps httpcore's AsyncNetworkBackend so OS gaierror retries via public UDP DNS while preserving TLS SNI."""

    def __init__(self, inner):
        self._inner = inner

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            return await self._inner.connect_tcp(
                host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
            )
        except Exception as exc:
            if isinstance(exc.__cause__, socket.gaierror) or "getaddrinfo" in str(exc).lower():
                fallback_ip = await asyncio.to_thread(_resolve_public_ipv4_via_udp_dns, host)
                if fallback_ip:
                    return await self._inner.connect_tcp(
                        fallback_ip,
                        port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
            raise

    def __getattr__(self, name):
        return getattr(self._inner, name)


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


def estimate_qwen_max_new_tokens(text: str, language: str = "Portuguese") -> int:
    """Computes a bounded 12Hz codec token budget proportional to text length to prevent EOS runaways."""
    clean = (text or "").strip()
    norm_lang = (language or "Portuguese").strip().lower()
    is_ja = norm_lang.startswith(("jap", "ja")) or any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9faf" for ch in clean)
    if is_ja:
        return min(768, max(96, len(clean) * 6 + 48))
    return min(768, max(96, int(len(clean) * 2.2) + 48))


class QwenTTSManager:
    @classmethod
    def get_client(cls) -> httpx.AsyncClient:
        global _client
        if _client is None or _client.is_closed:
            transport = httpx.AsyncHTTPTransport(
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
            pool = getattr(transport, "_pool", None)
            inner_backend = getattr(pool, "_network_backend", None)
            if pool is not None and inner_backend is not None:
                pool._network_backend = _FallbackDnsNetworkBackend(inner_backend)
            _client = httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(90.0, connect=5.0, read=90.0),
                follow_redirects=False,
            )
        return _client

    @classmethod
    def _is_desktop_mode(cls) -> bool:
        return os.environ.get("AMADEUS_DESKTOP", "0").strip().lower() in ("1", "true", "yes")

    @classmethod
    def set_remote_config(
        cls,
        remote_url: Optional[str] = None,
        token: Optional[str] = None,
        *,
        clear_token: bool = False,
    ) -> Dict[str, Any]:
        """Stores remote GPU worker (url, token) in sidecar RAM (shared by TTS and MotionBroker)."""
        global _configured_remote_url, _configured_remote_token
        with _worker_config_lock:
            if remote_url is not None:
                _configured_remote_url = remote_url.strip().rstrip("/")
            if clear_token:
                _configured_remote_token = ""
            elif token is not None:
                _configured_remote_token = token.strip()
            return {
                "remote_url": _configured_remote_url,
                "token_configured": bool(_configured_remote_token),
            }

    @classmethod
    def get_remote_config(cls) -> Tuple[str, str]:
        with _worker_config_lock:
            return _configured_remote_url, _configured_remote_token

    @classmethod
    def get_or_create_local_token(cls) -> str:
        global _local_session_token
        env_tok = (os.environ.get("AMADEUS_WORKER_TOKEN") or "").strip()
        if env_tok:
            return env_tok
        with _worker_config_lock:
            if not _local_session_token:
                _local_session_token = secrets.token_urlsafe(32)
            return _local_session_token

    @classmethod
    def build_auth_headers(
        cls,
        target_url: str,
        explicit_token: Optional[str] = None,
    ) -> Dict[str, str]:
        """Builds Authorization: Bearer headers for local or remote GPU worker requests."""
        tok = (explicit_token or "").strip()
        if not tok:
            if cls.is_remote_url(target_url):
                _, saved_tok = cls.get_remote_config()
                tok = saved_tok or (os.environ.get("AMADEUS_WORKER_TOKEN") or "").strip()
            else:
                tok = cls.get_or_create_local_token()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    @classmethod
    def get_managed_venv_python(cls) -> Optional[str]:
        from app.services import model_hub

        unified_py = model_hub.get_gpu_worker_venv_python()
        if model_hub.read_gpu_worker_ready_manifest() is not None and unified_py.is_file():
            return str(unified_py)

        if model_hub.read_qwen_ready_manifest() is None:
            return None
        py_path = model_hub.get_qwen_venv_python()
        return str(py_path) if py_path.is_file() else None

    @classmethod
    def get_python_executable(cls) -> Optional[str]:
        """Priority: AMADEUS_QWEN_PYTHON > QWEN_PYTHON > managed Model Hub venv > dev venvs."""
        for env_key in ("AMADEUS_QWEN_PYTHON", "QWEN_PYTHON"):
            explicit = (os.environ.get(env_key) or "").strip()
            if explicit and os.path.isfile(explicit):
                return explicit

        managed = cls.get_managed_venv_python()
        if managed:
            return managed

        py_rel_win = os.path.join("Scripts", "python.exe")
        py_rel_posix = os.path.join("bin", "python")
        for folder in ("rvc_env", ".venv-qwen", "qwen_env", ".venv", "venv"):
            for rel in (py_rel_win, py_rel_posix):
                candidate = os.path.join(SERVER_DIR, folder, rel)
                if os.path.isfile(candidate):
                    return candidate

        if not cls._is_desktop_mode() and sys.executable and os.path.isfile(sys.executable):
            return sys.executable
        return None

    @classmethod
    def has_local_weights(cls) -> bool:
        from app.core import config as app_config

        candidates = []
        for root in app_config.get_weights_search_roots():
            candidates.append(root / "qwen3")
            candidates.append(root / "kurisu_qwen3")
        candidates.append(app_config.SERVER_DIR / "Kurisu_Qwen3_TTS")
        for cand in candidates:
            if cand.is_dir():
                try:
                    if any(p.is_file() and p.name.endswith(".safetensors") for p in cand.iterdir()):
                        return True
                except OSError:
                    continue
        return False

    @classmethod
    def check_local_readiness(cls) -> Tuple[bool, Optional[str]]:
        """Validates GPU availability, isolated runtime, and weights before spawning local worker."""
        from app.services.system_probe import probe_nvidia_gpu

        gpu = probe_nvidia_gpu()
        if not gpu.get("available"):
            return (
                False,
                "Nenhuma GPU NVIDIA detectada para Qwen3-TTS local. Use Kokoro ONNX (CPU), Edge-TTS ou configure um worker Qwen3 remoto (Colab).",
            )
        py_exe = cls.get_python_executable()
        if not py_exe:
            from app.services import model_hub

            state = model_hub.inspect_qwen_ready_state()
            if state.get("needs_repair"):
                return (
                    False,
                    "Ambiente Qwen3-TTS (GPU NVIDIA) está desatualizado ou inconsistente (.ready.json drift). "
                    "Clique em Reparar (1-Click) em Configurações -> Voz -> Model Hub.",
                )
            return (
                False,
                "Pacote Qwen3-TTS (GPU NVIDIA) não está instalado. Instale-o em Configurações -> Voz -> Model Hub (1-Click) ou use Kokoro / Edge-TTS.",
            )
        if cls._is_desktop_mode() and not cls.has_local_weights():
            return (
                False,
                "Pesos do Qwen3-TTS não encontrados no disco. Instale o pacote Qwen3-TTS (GPU NVIDIA) no Model Hub.",
            )
        return True, None

    @classmethod
    def is_running_local(cls) -> bool:
        return _worker_process is not None and _worker_process.poll() is None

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
            saved_remote, _ = cls.get_remote_config()
            if saved_remote and cls.is_allowed_worker_url(saved_remote):
                return saved_remote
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
    def _extract_tts_health(cls, data: Dict[str, Any]) -> Tuple[str, bool]:
        """Distinguishes warming_up / per-module readiness from offline/error."""
        raw_status = str(data.get("status") or "unknown")
        modules = data.get("modules")
        if isinstance(modules, dict) and "tts" in modules:
            tts_st = str(modules.get("tts") or "idle")
            if tts_st == "ready":
                return "ready", True
            if tts_st in ("loading", "idle") or raw_status in ("warming_up", "initializing"):
                return "warming_up", False
            if tts_st == "error":
                return raw_status if raw_status.startswith("error") else "error: tts module failed", False
        if raw_status == "ready":
            return "ready", True
        if raw_status in ("warming_up", "initializing"):
            return "warming_up", False
        return raw_status, False

    @classmethod
    async def ping_worker(
        cls,
        target_url: Optional[str] = None,
        worker_token: Optional[str] = None,
    ) -> dict:
        """
        Probes the target worker /health endpoint, returning status, device telemetry,
        per-module states, and latency in milliseconds.
        """
        url = (target_url or await cls.resolve_target_url_async()).strip().rstrip("/")
        if not await cls.is_allowed_worker_url_async(url):
            return {
                "status": "error",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": 0.0,
                "url": mask_url_for_log(url),
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": "URL de worker não permitida.",
            }
        import time
        t0 = time.perf_counter()
        try:
            client = cls.get_client()
            probe_timeout = 3.5 if cls.is_remote_url(url) else 0.75
            headers = cls.build_auth_headers(url, explicit_token=worker_token)
            res = await client.get(f"{url}/health", headers=headers, timeout=probe_timeout)
            ping_ms = round((time.perf_counter() - t0) * 1000, 1)
            if res.status_code == 200:
                data = res.json()
                eff_status, _ = cls._extract_tts_health(data)
                return {
                    "status": eff_status,
                    "device": data.get("device", "unknown"),
                    "vram_allocated_mb": data.get("vram_allocated_mb"),
                    "ping_ms": ping_ms,
                    "url": mask_url_for_log(url),
                    "mode": "remote" if cls.is_remote_url(url) else "local",
                    "error": None,
                    "modules": data.get("modules") if isinstance(data.get("modules"), dict) else None,
                    "model_id": data.get("model_id"),
                    "warning": data.get("warning"),
                }
            err_detail = (
                "Unauthorized (verifique o token Bearer do GPU Worker)"
                if res.status_code == 401
                else f"HTTP {res.status_code}: {res.text[:100]}"
            )
            return {
                "status": "error",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": ping_ms,
                "url": mask_url_for_log(url),
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": err_detail,
            }
        except Exception as e:
            ping_ms = round((time.perf_counter() - t0) * 1000, 1)
            err_msg = mask_url_for_log(str(e))
            if not cls.is_remote_url(url):
                ready, reason = cls.check_local_readiness()
                if not ready and reason:
                    err_msg = reason
            return {
                "status": "offline",
                "device": None,
                "vram_allocated_mb": None,
                "ping_ms": ping_ms,
                "url": mask_url_for_log(url),
                "mode": "remote" if cls.is_remote_url(url) else "local",
                "error": err_msg,
            }

    @classmethod
    async def is_worker_healthy(
        cls,
        target_url: Optional[str] = None,
        worker_token: Optional[str] = None,
    ) -> bool:
        url = (target_url or cls.resolve_target_url()).rstrip("/")
        timeout_sec = 4.0 if cls.is_remote_url(url) else 1.5
        try:
            client = cls.get_client()
            headers = cls.build_auth_headers(url, explicit_token=worker_token)
            res = await client.get(f"{url}/health", headers=headers, timeout=timeout_sec)
            if res.status_code == 200:
                data = res.json()
                _, is_ready = cls._extract_tts_health(data)
                return is_ready
        except Exception:
            pass
        return False

    @classmethod
    def start_worker_process(cls) -> bool:
        global _worker_process

        if _worker_process is not None and _worker_process.poll() is None:
            return True

        py_exe = cls.get_python_executable()
        target_script = GPU_WORKER_SCRIPT if os.path.exists(GPU_WORKER_SCRIPT) else WORKER_SCRIPT
        if not py_exe or not os.path.exists(target_script):
            print(f"[Qwen3 Manager] Cannot start worker: python binary ({py_exe}) or script not found.")
            return False

        try:
            print(f"[Qwen3 Manager] Spawning unified GPU worker via {py_exe} on 127.0.0.1:{WORKER_PORT}...")
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP

            from app.core import config as app_config
            from app.services.model_hub import sanitize_subprocess_env

            log_file = str(app_config.DATA_DIR / "qwen_worker.log")
            os.makedirs(os.path.dirname(log_file), exist_ok=True)

            env = sanitize_subprocess_env(os.environ)
            # Prevent host/sidecar Python paths from leaking into the isolated GPU venv
            env["PYTHONPATH"] = SERVER_DIR
            env.pop("PYTHONHOME", None)
            weights_dir = app_config.get_weights_dir()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONUTF8"] = "1"
            env["AMADEUS_WORKER_HOST"] = "127.0.0.1"
            env["AMADEUS_WORKER_PORT"] = str(WORKER_PORT)
            env["QWEN_WORKER_PORT"] = str(WORKER_PORT)
            env["AMADEUS_WORKER_TOKEN"] = cls.get_or_create_local_token()
            env["AMADEUS_DATA_DIR"] = str(app_config.DATA_DIR)
            env["AMADEUS_WEIGHTS_DIR"] = str(weights_dir)
            env["HF_HOME"] = str(weights_dir / "qwen3" / ".hf_cache")
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"

            with open(log_file, "a", encoding="utf-8") as log_handle:
                _worker_process = subprocess.Popen(
                    [py_exe, target_script],
                    cwd=SERVER_DIR,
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
    def shutdown_sync(cls) -> bool:
        """Synchronously terminates the local Qwen3 worker process to release VRAM and Windows file locks."""
        global _worker_process
        stopped = False
        if _worker_process is not None and _worker_process.poll() is None:
            proc = _worker_process
            stopped = True
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        _worker_process = None
        if is_port_in_use(WORKER_PORT):
            kill_process_on_port(WORKER_PORT)
            stopped = True
        return stopped

    @classmethod
    async def shutdown(cls) -> bool:
        global _client
        if _client is not None and not _client.is_closed:
            try:
                await _client.aclose()
            except Exception:
                pass
        _client = None
        return await asyncio.to_thread(cls.shutdown_sync)

    @classmethod
    async def get_worker_status(
        cls,
        target_url: Optional[str] = None,
        worker_token: Optional[str] = None,
    ) -> Optional[str]:
        url = (target_url or cls.resolve_target_url()).rstrip("/")
        timeout_sec = 4.0 if cls.is_remote_url(url) else 2.0
        try:
            client = cls.get_client()
            headers = cls.build_auth_headers(url, explicit_token=worker_token)
            res = await client.get(f"{url}/health", headers=headers, timeout=timeout_sec)
            if res.status_code == 200:
                data = res.json()
                eff_status, _ = cls._extract_tts_health(data)
                return eff_status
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
                if status not in ("initializing", "warming_up"):
                    print(f"[Qwen3 Manager] Port {WORKER_PORT} occupied by unresponsive process. Clearing stale port...")
                    await asyncio.to_thread(kill_process_on_port, WORKER_PORT)
                    await asyncio.sleep(0.5)

            if status not in ("initializing", "warming_up") and not cls.start_worker_process():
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
        safe_url = mask_url_for_log(target_url)

        print(f"[Qwen3 Manager] Selected target: {safe_url} (mode: {'remote' if is_remote else 'local'})")

        if not is_remote:
            # Local worker management
            ready, reason = await asyncio.to_thread(cls.check_local_readiness)
            if not ready and not await cls.is_worker_healthy(target_url):
                raise RuntimeError(reason or "Qwen3-TTS local runtime is not installed.")
            is_healthy = await cls.ensure_worker(max_wait_sec=150.0, target_url=target_url)
            if not is_healthy:
                print("[Qwen3 Manager] Local worker offline or initialization timed out.")
                return None

        # Resolve emotional and acoustic environment prompt
        instruct = resolve_acoustic_instruct(emotion=emotion, custom_instruct=custom_instruct)

        try:
            print(f"[Qwen3 Manager] Dispatching synthesis to {safe_url} (chars: {len(text)})...")
            client = cls.get_client()
            headers = cls.build_auth_headers(target_url)
            res = await client.post(
                f"{target_url}/synthesize",
                headers=headers,
                json={
                    "text": text,
                    "language": language or "Portuguese",
                    "speaker": speaker or "kurisu",
                    "instruct": instruct,
                    "temperature": 0.75,
                    "top_p": 0.85,
                    "repetition_penalty": 1.05,
                    "max_new_tokens": estimate_qwen_max_new_tokens(text, language or "Portuguese"),
                },
                timeout=httpx.Timeout(90.0, connect=5.0, read=90.0),
            )
            if res.status_code == 200:
                return res.content
            print(f"[Qwen3 Manager] Worker at {safe_url} returned error {res.status_code}: {res.text[:150]}")
        except httpx.TimeoutException:
            print(f"[Qwen3 Manager] Synthesis timed out after 90s at {safe_url} (utterance: {len(text)} chars).")
        except Exception as e:
            print(f"[Qwen3 Manager] Communication error with {safe_url}: {mask_url_for_log(str(e))}")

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
        safe_url = mask_url_for_log(target_url)

        print(f"[Qwen3 Manager] Selected streaming target: {safe_url} (mode: {'remote' if is_remote else 'local'})")

        if not is_remote:
            ready, reason = await asyncio.to_thread(cls.check_local_readiness)
            if not ready and not await cls.is_worker_healthy(target_url):
                raise RuntimeError(reason or "Qwen3-TTS local runtime is not installed.")
            is_healthy = await cls.ensure_worker(max_wait_sec=150.0, target_url=target_url)
            if not is_healthy:
                raise RuntimeError("Local Qwen3 worker offline or initialization timed out.")

        instruct = resolve_acoustic_instruct(emotion=emotion, custom_instruct=custom_instruct)
        client = cls.get_client()
        headers = cls.build_auth_headers(target_url)

        req = client.build_request(
            "POST",
            f"{target_url}/synthesize_stream",
            headers=headers,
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
            raise RuntimeError(f"Qwen3 worker ({safe_url}) stream handshake failed: {mask_url_for_log(str(conn_err))}") from conn_err

        if res.status_code != 200:
            body = await res.aread()
            await res.aclose()
            raise RuntimeError(f"Worker streaming error {res.status_code}: {body.decode('utf-8', errors='ignore')}")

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


