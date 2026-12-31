"""Google Colab Fast-Boot & Tunnel Chain orchestrator for OpenAmadeus Unified GPU Worker.

Design invariants:
- Venv cache stored as ``tar.zst`` on Google Drive with deterministic key
  ``py{M.m}-cuda{ver}-{sha256(reqs)[:12]}`` and extracted to local SSD ``/content/venv``.
- Hugging Face weights are copied from Drive to local SSD ``/content/hf_cache`` with
  ``HF_HUB_OFFLINE=1`` when populated (never point ``HF_HOME`` directly at Drive FUSE).
- Worker binds strictly to ``127.0.0.1`` and requires ``Authorization: Bearer <AMADEUS_WORKER_TOKEN>``.
- Tunnel chain (zero ``bore``, zero ``localtunnel``):
  1. Cloudflare Named Tunnel (``CF_TUNNEL_TOKEN``, ``--protocol http2``)
  2. Cloudflare Quick Tunnel (``--protocol http2``, probe 15s x 2 attempts)
  3. zrok (``ZROK_TOKEN``)
  4. ngrok BYO (``NGROK_TOKEN``)
  5. Pinggy SSH (zero-token fallback, 60-minute session warning)
- Prints a 1-click ``https://...#token=...`` URL for OpenAmadeus Settings -> Voice.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_WORKER_HOST = "127.0.0.1"
DEFAULT_WORKER_PORT = 8005
DEFAULT_VENV_DIR = Path("/content/venv")
DEFAULT_LOCAL_HF_CACHE = Path("/content/hf_cache")
DEFAULT_DRIVE_CACHE_ROOT = Path("/content/drive/MyDrive/OpenAmadeus/colab_cache")

# Ordered tunnel providers (strictly excludes bore and localtunnel).
TUNNEL_CHAIN_ORDER: Tuple[str, ...] = (
    "cloudflare_named",
    "cloudflare_quick",
    "zrok",
    "ngrok",
    "pinggy_ssh",
)

CF_QUICK_PROBE_TIMEOUT_SEC = 15.0
CF_QUICK_MAX_ATTEMPTS = 2

_HTTPS_URL_RE = re.compile(r"https://[a-zA-Z0-9._-]+(?:\.[a-zA-Z]{2,})(?::\d+)?(?:/[^\s\"'<>]*)?")
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_ZROK_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.share\.zrok\.io")
_PINGGY_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.pinggy\.(?:link|io|online)")


@dataclass(frozen=True)
class TunnelResult:
    provider: str
    public_url: str
    process: Any = None
    warning: Optional[str] = None


def compute_requirements_digest(req_files: Sequence[Path]) -> str:
    """Computes a deterministic SHA-256 hex digest over one or more requirements files."""
    hasher = hashlib.sha256()
    for path in req_files:
        p = Path(path)
        hasher.update(p.name.encode("utf-8"))
        hasher.update(b"\0")
        if p.is_file():
            raw = p.read_bytes().replace(b"\r\n", b"\n")
            hasher.update(raw)
        hasher.update(b"\n")
    return hasher.hexdigest()


def normalize_cuda_tag(cuda_version: Optional[str]) -> str:
    """Normalizes CUDA version strings (e.g. '12.4', 'cu124', '12.4.1') -> '12.4' or 'cpu'."""
    raw = (cuda_version or "").strip().lower()
    if not raw or raw in ("none", "cpu"):
        return "cpu"
    m_cu = re.match(r"^cu(\d{2})(\d+)$", raw)
    if m_cu:
        return f"{m_cu.group(1)}.{m_cu.group(2)}"
    m_ver = re.search(r"(\d+\.\d+)", raw)
    if m_ver:
        return m_ver.group(1)
    return re.sub(r"[^a-z0-9.]+", "", raw) or "cpu"


def compute_venv_cache_key(
    *,
    python_version: Optional[str] = None,
    cuda_version: Optional[str] = None,
    req_files: Sequence[Path],
) -> str:
    """Builds the canonical Drive archive key ``py{M.m}-cuda{ver}-{sha256[:12]}``."""
    if python_version:
        m = re.match(r"^\s*(\d+)\.(\d+)", python_version)
        py_mm = f"{m.group(1)}.{m.group(2)}" if m else python_version.strip()
    else:
        py_mm = f"{sys.version_info.major}.{sys.version_info.minor}"
    cuda_norm = normalize_cuda_tag(cuda_version)
    digest12 = compute_requirements_digest(req_files)[:12]
    return f"py{py_mm}-cuda{cuda_norm}-{digest12}"


def parse_cuda_version_tuple(cuda_version: Optional[str]) -> Tuple[int, int]:
    """Parses a normalized CUDA version string into (major, minor), or (0, 0) for CPU."""
    norm = normalize_cuda_tag(cuda_version)
    m = re.match(r"^(\d+)\.(\d+)$", norm)
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2)))


def detect_system_torch_cuda() -> Optional[str]:
    """Detects CUDA version of an already-installed system PyTorch (e.g. Colab '13.0'), if usable."""
    try:
        import torch  # type: ignore[import-not-found]

        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        if cuda_ver and torch.cuda.is_available():
            return normalize_cuda_tag(str(cuda_ver))
    except Exception:
        pass
    return None


def detect_colab_cuda_version() -> str:
    """Detects real CUDA version from torch or nvidia-smi; falls back to '12.4' if unavailable."""
    sys_torch_cuda = detect_system_torch_cuda()
    if sys_torch_cuda:
        return sys_torch_cuda
    try:
        out = subprocess.check_output(
            ["nvidia-smi"], stderr=subprocess.STDOUT, text=True, timeout=5
        )
        m = re.search(r"CUDA Version:\s*(\d+\.\d+)", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "12.4"


def select_requirements_files(
    repo_root: Path,
    cuda_version: str,
    *,
    reuse_system_torch: bool = False,
) -> List[Path]:
    """Returns ordered GPU worker requirements files without downgrading CUDA >= 12.8 / 13.0."""
    gw_dir = Path(repo_root) / "server" / "gpu_worker"
    base = gw_dir / "requirements-base.txt"
    cuda_tuple = parse_cuda_version_tuple(cuda_version)
    if reuse_system_torch and cuda_tuple >= (12, 8):
        # Preserve preinstalled Colab PyTorch (e.g. torch 2.14.1+cu130) via --system-site-packages
        return [base]
    overlay = gw_dir / ("requirements-cu128.txt" if cuda_tuple >= (12, 8) else "requirements-cu124.txt")
    return [overlay, base]


def ensure_sox_binary(
    *,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    runner: Callable[..., Any] = subprocess.run,
    platform_name: str = sys.platform,
) -> bool:
    """Ensures `sox` is available on Linux Colab runtimes (best-effort, non-fatal)."""
    if which_fn("sox"):
        return True
    if platform_name != "linux":
        return False
    if not which_fn("apt-get"):
        return False
    try:
        runner(["apt-get", "update", "-qq"], check=True)
        runner(["apt-get", "install", "-y", "-qq", "sox", "libsox-fmt-all"], check=True)
        return bool(which_fn("sox"))
    except Exception:
        return False


def restore_or_build_venv(
    *,
    repo_root: Path,
    venv_dir: Path = DEFAULT_VENV_DIR,
    drive_cache_root: Optional[Path] = DEFAULT_DRIVE_CACHE_ROOT,
    cuda_version: Optional[str] = None,
    system_torch_cuda: Optional[str] = None,
    python_executable: str = sys.executable,
    runner: Callable[..., Any] = subprocess.run,
) -> Dict[str, Any]:
    """Extracts cached ``tar.zst`` venv from Drive to ``/content/venv`` or builds & caches it."""
    detected_sys_cuda = system_torch_cuda if system_torch_cuda is not None else detect_system_torch_cuda()
    cuda_ver = cuda_version or detected_sys_cuda or detect_colab_cuda_version()
    reuse_sys_torch = bool(detected_sys_cuda and parse_cuda_version_tuple(detected_sys_cuda) >= (12, 8))
    req_files = select_requirements_files(repo_root, cuda_ver, reuse_system_torch=reuse_sys_torch)
    cache_key = compute_venv_cache_key(cuda_version=cuda_ver, req_files=req_files)
    venv_python = venv_dir / "bin" / "python"

    archive_path: Optional[Path] = None
    if drive_cache_root is not None and drive_cache_root.parent.exists():
        drive_cache_root.mkdir(parents=True, exist_ok=True)
        archive_path = drive_cache_root / f"{cache_key}.tar.zst"

    if venv_python.is_file():
        return {
            "status": "reused_local",
            "cache_key": cache_key,
            "venv_dir": str(venv_dir),
            "venv_python": str(venv_python),
            "archive_path": str(archive_path) if archive_path else None,
        }

    if archive_path is not None and archive_path.is_file():
        if sys.platform == "linux" and not shutil.which("zstd") and shutil.which("apt-get"):
            runner(["apt-get", "update", "-qq"], check=False)
            runner(["apt-get", "install", "-y", "-qq", "zstd"], check=False)
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        runner(["tar", "--zstd", "-xf", str(archive_path), "-C", str(venv_dir.parent)], check=True)
        if venv_python.is_file():
            return {
                "status": "restored_from_drive",
                "cache_key": cache_key,
                "venv_dir": str(venv_dir),
                "venv_python": str(venv_python),
                "archive_path": str(archive_path),
            }

    # Cold build into local SSD venv_dir (preserve Colab's CUDA >= 12.8/13.0 system torch when present)
    venv_cmd = [python_executable, "-m", "venv"]
    if reuse_sys_torch:
        venv_cmd.append("--system-site-packages")
    venv_cmd.append(str(venv_dir))
    try:
        runner(venv_cmd, check=True)
    except subprocess.CalledProcessError:
        # Colab/Ubuntu images sometimes omit python3.X-venv (ensurepip); install it and retry once.
        if sys.platform == "linux" and shutil.which("apt-get"):
            py_mm = f"{sys.version_info.major}.{sys.version_info.minor}"
            shutil.rmtree(venv_dir, ignore_errors=True)
            runner(["apt-get", "update", "-qq"], check=False)
            runner(["apt-get", "install", "-y", "-qq", f"python{py_mm}-venv"], check=False)
            runner(venv_cmd, check=True)
        else:
            raise
    pip_bin = str(venv_dir / "bin" / "pip")
    runner([pip_bin, "install", "--upgrade", "pip", "wheel"], check=True)
    runner([pip_bin, "install", "-r", str(req_files[0])], check=True)

    cached_to_drive = False
    if archive_path is not None:
        if sys.platform == "linux" and not shutil.which("zstd") and shutil.which("apt-get"):
            runner(["apt-get", "update", "-qq"], check=False)
            runner(["apt-get", "install", "-y", "-qq", "zstd"], check=False)
        tmp_archive = archive_path.with_suffix(".tar.zst.tmp")
        try:
            runner(
                ["tar", "--zstd", "-cf", str(tmp_archive), "-C", str(venv_dir.parent), venv_dir.name],
                check=True,
            )
            os.replace(tmp_archive, archive_path)
            cached_to_drive = True
        except Exception as exc:
            print(f"[ColabBootstrap] Warning: could not write Drive tar.zst cache ({exc}); continuing.", flush=True)
        finally:
            if tmp_archive.exists():
                tmp_archive.unlink(missing_ok=True)

    return {
        "status": "built_fresh",
        "cache_key": cache_key,
        "venv_dir": str(venv_dir),
        "venv_python": str(venv_python),
        "archive_path": str(archive_path) if archive_path else None,
        "cached_to_drive": cached_to_drive,
    }


def sync_hf_cache_from_drive(
    *,
    drive_hf_dir: Optional[Path],
    local_hf_dir: Path = DEFAULT_LOCAL_HF_CACHE,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Copies HF cache from Google Drive FUSE to local SSD ``/content/hf_cache``.

    Never points ``HF_HOME`` at Drive FUSE. Sets ``HF_HUB_OFFLINE=1`` when the local
    cache is already populated so model loads avoid network round-trips.
    """
    target_env = os.environ if env is None else env
    local_hf_dir.mkdir(parents=True, exist_ok=True)
    copied_files = 0

    if drive_hf_dir is not None and drive_hf_dir.is_dir():
        for src in drive_hf_dir.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(drive_hf_dir)
            dst = local_hf_dir / rel
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied_files += 1

    has_cached_weights = any(local_hf_dir.rglob("*"))
    target_env["HF_HOME"] = str(local_hf_dir)
    target_env["HUGGINGFACE_HUB_CACHE"] = str(local_hf_dir / "hub")
    if has_cached_weights:
        target_env["HF_HUB_OFFLINE"] = "1"
    else:
        target_env.pop("HF_HUB_OFFLINE", None)

    return {
        "local_hf_dir": str(local_hf_dir),
        "copied_files": copied_files,
        "offline": bool(has_cached_weights),
    }


def sync_hf_cache_to_drive(
    *,
    local_hf_dir: Path = DEFAULT_LOCAL_HF_CACHE,
    drive_hf_dir: Optional[Path] = None,
) -> int:
    """Copies newly downloaded local HF cache files back to Drive for future fast boots."""
    if drive_hf_dir is None or not local_hf_dir.is_dir():
        return 0
    drive_hf_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in local_hf_dir.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(local_hf_dir)
        dst = drive_hf_dir / rel
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    return copied


def generate_worker_token(env: Optional[Dict[str, str]] = None) -> str:
    """Returns existing AMADEUS_WORKER_TOKEN or generates a fresh 32-byte URL-safe token."""
    target_env = os.environ if env is None else env
    existing = (target_env.get("AMADEUS_WORKER_TOKEN") or "").strip()
    if existing:
        return existing
    token = secrets.token_urlsafe(32)
    target_env["AMADEUS_WORKER_TOKEN"] = token
    return token


def format_worker_connect_url(public_url: str, token: str) -> str:
    """Formats the 1-click OpenAmadeus pasteable URL: ``https://...#token=...``."""
    base = public_url.strip().rstrip("/")
    tok = token.strip()
    if not base.startswith("https://"):
        raise ValueError("Public worker tunnel URL must start with https://")
    if not tok:
        raise ValueError("Worker bearer token cannot be empty")
    return f"{base}#token={tok}"


_PROBE_STATE = threading.local()


def _clear_last_probe_state() -> None:
    _PROBE_STATE.last_err = None
    _PROBE_STATE.last_http_status = None


def _set_last_probe_state(err: Optional[str], http_status: Optional[int] = None) -> None:
    _PROBE_STATE.last_err = err
    _PROBE_STATE.last_http_status = http_status


def _get_last_probe_error() -> Optional[str]:
    return getattr(_PROBE_STATE, "last_err", None)


def _get_last_probe_http_status() -> Optional[int]:
    return getattr(_PROBE_STATE, "last_http_status", None)


def _resolve_public_dns_a(host: str, timeout_sec: float = 2.0) -> Optional[str]:
    """Resolves an IPv4 A record via DNS-over-HTTPS (TCP 443) to bypass Colab GCE DNS & blocked UDP 53."""
    clean_host = host.strip().strip(".")
    if not clean_host:
        return None
    encoded = urllib.parse.quote(clean_host, safe="")
    endpoints = (
        f"https://cloudflare-dns.com/dns-query?name={encoded}&type=A",
        f"https://dns.google/resolve?name={encoded}&type=A",
    )
    headers = {
        "Accept": "application/dns-json",
        "User-Agent": "OpenAmadeus-ColabBootstrap/0.10.5",
    }
    for endpoint in endpoints:
        req = urllib.request.Request(endpoint, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        for ans in payload.get("Answer") or ():
            if not isinstance(ans, dict) or ans.get("type") != 1:
                continue
            ip = str(ans.get("data") or "").strip()
            try:
                socket.inet_aton(ip)
                return ip
            except OSError:
                continue
    return None


def _probe_https_via_ip(host: str, port: int, path: str, ip: str, token: Optional[str], timeout_sec: float) -> bool:
    """Probes an HTTPS endpoint via explicit IP while preserving TLS SNI and Host header."""
    ctx = ssl.create_default_context()
    raw_sock: Optional[socket.socket] = None
    try:
        raw_sock = socket.create_connection((ip, port), timeout=timeout_sec)
        with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
            tls_sock.settimeout(timeout_sec)
            hdrs = [
                f"GET {path} HTTP/1.1",
                f"Host: {host}",
                "User-Agent: OpenAmadeus-ColabBootstrap/0.10.5",
                "Connection: close",
            ]
            if token:
                hdrs.append(f"Authorization: Bearer {token}")
            tls_sock.sendall(("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii"))
            raw_resp = tls_sock.recv(256).decode("latin-1", errors="replace")
            first_line = raw_resp.splitlines()[0] if raw_resp else ""
            parts = first_line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                code = int(parts[1])
                if code in (200, 401):
                    _set_last_probe_state(None, code)
                    return True
                _set_last_probe_state(f"HTTP {code} via DoH IP {ip}", code)
                return False
            _set_last_probe_state(f"Malformed HTTP response via DoH IP {ip}: {first_line[:80]}", None)
            return False
    except Exception as exc:
        _set_last_probe_state(f"{type(exc).__name__} via DoH IP {ip}: {exc}", None)
        return False
    finally:
        if raw_sock is not None:
            try:
                raw_sock.close()
            except Exception:
                pass


def probe_http_health(url: str, token: Optional[str] = None, timeout_sec: float = 5.0) -> bool:
    """Returns True if ``GET {url}/health`` reaches the worker (HTTP 200 or 401)."""
    _clear_last_probe_state()
    target = f"{url.rstrip('/')}/health"
    headers = {"User-Agent": "OpenAmadeus-ColabBootstrap/0.10.5"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(target, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            code = int(resp.status)
            if code in (200, 401):
                _set_last_probe_state(None, code)
                return True
            _set_last_probe_state(f"HTTP {code}", code)
            return False
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        if code == 401:
            _set_last_probe_state(None, 401)
            return True
        _set_last_probe_state(f"HTTP {code}: {exc.reason}", code)
        return False
    except urllib.error.URLError as exc:
        # On Colab, GCE's resolver can negative-cache new *.trycloudflare.com subdomains.
        # Fall back to DoH (TCP 443) + direct TLS SNI probe.
        parsed = urllib.parse.urlparse(target)
        if parsed.scheme == "https" and parsed.hostname and isinstance(exc.reason, socket.gaierror):
            ip = _resolve_public_dns_a(parsed.hostname, timeout_sec=min(2.5, timeout_sec))
            if ip:
                return _probe_https_via_ip(
                    parsed.hostname,
                    parsed.port or 443,
                    parsed.path or "/health",
                    ip,
                    token,
                    timeout_sec,
                )
            _set_last_probe_state(f"DNS lookup failed ({exc.reason}; DoH returned no A record)", None)
            return False
        _set_last_probe_state(f"URLError: {exc.reason}", None)
        return False
    except Exception as exc:
        _set_last_probe_state(f"{type(exc).__name__}: {exc}", None)
        return False


def wait_for_local_worker(
    host: str = DEFAULT_WORKER_HOST,
    port: int = DEFAULT_WORKER_PORT,
    token: Optional[str] = None,
    timeout_sec: float = 30.0,
    probe_fn: Callable[[str, Optional[str], float], bool] = probe_http_health,
) -> bool:
    """Polls ``http://127.0.0.1:<port>/health`` until the worker accepts connections."""
    base = f"http://{host}:{port}"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if probe_fn(base, token, 2.0):
            return True
        time.sleep(0.5)
    return False


def start_worker_process(
    *,
    repo_root: Path,
    python_bin: Optional[str] = None,
    host: str = DEFAULT_WORKER_HOST,
    port: int = DEFAULT_WORKER_PORT,
    token: Optional[str] = None,
    preload_modules: str = "tts",
    extra_env: Optional[Dict[str, str]] = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> Tuple[Any, str]:
    """Starts ``server/gpu_worker/main.py`` bound strictly to ``127.0.0.1`` with Bearer auth."""
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    resolved_token = (token or "").strip() or generate_worker_token(env)
    env["AMADEUS_WORKER_TOKEN"] = resolved_token
    env["AMADEUS_WORKER_HOST"] = host
    env["AMADEUS_WORKER_PORT"] = str(port)
    env["AMADEUS_GPU_PRELOAD_MODULES"] = preload_modules
    server_dir = str(Path(repo_root) / "server")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{server_dir}{os.pathsep}{existing_pp}" if existing_pp else server_dir

    py = python_bin or (
        str(DEFAULT_VENV_DIR / "bin" / "python")
        if (DEFAULT_VENV_DIR / "bin" / "python").is_file()
        else sys.executable
    )
    cmd = [py, "-m", "gpu_worker.main"]
    proc = popen_fn(cmd, cwd=server_dir, env=env)
    return proc, resolved_token


def _readline_with_timeout(stream: Any, timeout_sec: float) -> Optional[str]:
    """Reads one line from ``stream`` without hanging past ``timeout_sec`` on POSIX pipes."""
    if timeout_sec <= 0:
        return None
    if sys.platform != "win32" and hasattr(stream, "fileno"):
        try:
            fd = stream.fileno()
            ready, _, _ = select.select([fd], [], [], timeout_sec)
            if not ready:
                return None
        except Exception:
            pass
    line = stream.readline()
    if not line:
        return ""
    return line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)


def _read_url_from_process(
    proc: Any,
    pattern: re.Pattern[str],
    timeout_sec: float,
    captured_lines: Optional[List[str]] = None,
) -> Optional[str]:
    """Reads lines from a subprocess stdout/stderr stream until ``pattern`` matches or timeout."""
    stream = getattr(proc, "stdout", None)
    if stream is None:
        return None
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        text = _readline_with_timeout(stream, min(0.5, remaining))
        if text is None:
            if proc.poll() is not None:
                break
            continue
        if text == "":
            if proc.poll() is not None:
                break
            time.sleep(0.05)
            continue
        if captured_lines is not None:
            captured_lines.append(text.rstrip("\r\n"))
        match = pattern.search(text)
        if match:
            return match.group(0).rstrip(".,;)")
    return None


def _wait_for_log_token(proc: Any, token: str, timeout_sec: float) -> bool:
    """Waits up to ``timeout_sec`` for a substring in ``proc.stdout`` (non-fatal on EOF/timeout)."""
    stream = getattr(proc, "stdout", None)
    if stream is None or timeout_sec <= 0:
        return False
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        text = _readline_with_timeout(stream, min(0.5, remaining))
        if text is None:
            if proc.poll() is not None:
                return False
            continue
        if text == "":
            return False
        if token in text:
            return True
    return False


def _drain_proc_stdout_bg(proc: Any) -> None:
    """Drains a live tunnel subprocess pipe in a daemon thread so the 64 KB pipe buffer never stalls."""
    stream = getattr(proc, "stdout", None)
    if stream is None or not hasattr(stream, "fileno"):
        return

    def _drain() -> None:
        try:
            while stream.readline():
                pass
        except Exception:
            pass

    threading.Thread(target=_drain, daemon=True).start()


def _terminate_proc(proc: Any) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _try_cloudflare_named(
    *,
    port: int,
    env: Dict[str, str],
    token: str,
    popen_fn: Callable[..., Any],
    probe_fn: Callable[[str, Optional[str], float], bool],
    which_fn: Callable[[str], Optional[str]],
) -> Optional[TunnelResult]:
    cf_token = (env.get("CF_TUNNEL_TOKEN") or "").strip()
    if not cf_token or not which_fn("cloudflared"):
        return None
    cmd = [
        "cloudflared",
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        "http2",
        "run",
        "--token",
        cf_token,
    ]
    proc = popen_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    public_url = (env.get("CF_TUNNEL_URL") or "").strip().rstrip("/")
    if public_url.startswith("https://"):
        deadline = time.monotonic() + CF_QUICK_PROBE_TIMEOUT_SEC
        while time.monotonic() < deadline:
            if probe_fn(public_url, token, 4.0):
                return TunnelResult(provider="cloudflare_named", public_url=public_url, process=proc)
            time.sleep(1.0)
        _terminate_proc(proc)
        return None
    # Named tunnel running without explicit CF_TUNNEL_URL: keep process alive if healthy
    time.sleep(2.0)
    if proc.poll() is not None:
        return None
    return TunnelResult(
        provider="cloudflare_named",
        public_url=f"https://<your-named-tunnel-hostname>",
        process=proc,
        warning="Set CF_TUNNEL_URL to print the exact 1-click #token= link automatically.",
    )


def _try_cloudflare_quick(
    *,
    port: int,
    token: str,
    popen_fn: Callable[..., Any],
    probe_fn: Callable[[str, Optional[str], float], bool],
    which_fn: Callable[[str], Optional[str]],
    probe_timeout_sec: float = CF_QUICK_PROBE_TIMEOUT_SEC,
    max_attempts: int = CF_QUICK_MAX_ATTEMPTS,
) -> Optional[TunnelResult]:
    if not which_fn("cloudflared"):
        return None
    cmd = [
        "cloudflared",
        "tunnel",
        "--no-autoupdate",
        "--protocol",
        "http2",
        "--url",
        f"http://{DEFAULT_WORKER_HOST}:{port}",
    ]
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        print(f"[ColabBootstrap] Trying cloudflare_quick (attempt {attempt}/{attempts})...", flush=True)
        proc = popen_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        url = _read_url_from_process(proc, _TRYCLOUDFLARE_RE, timeout_sec=probe_timeout_sec)
        if url:
            # Wait for Cloudflare edge registration before first DNS/HTTP probe so GCE doesn't cache NXDOMAIN.
            registered = _wait_for_log_token(proc, "Registered tunnel connection", min(8.0, probe_timeout_sec))
            print(f"[ColabBootstrap] cloudflare_quick URL: {url} (registered={registered})", flush=True)
            if registered and probe_timeout_sec >= 2.0:
                time.sleep(2.0)
            probe_deadline = time.monotonic() + probe_timeout_sec
            last_err: Optional[str] = None
            last_http_status: Optional[int] = None
            while time.monotonic() < probe_deadline:
                _clear_last_probe_state()
                if probe_fn(url, token, 4.0):
                    return TunnelResult(provider="cloudflare_quick", public_url=url, process=proc)
                last_err = _get_last_probe_error() or last_err
                last_http_status = _get_last_probe_http_status()
                if proc.poll() is not None:
                    break
                time.sleep(1.5)
            print(
                f"[ColabBootstrap] cloudflare_quick probe timed out for {url} (last_err={last_err or 'timeout'}).",
                flush=True,
            )
            if (
                attempt == attempts
                and registered
                and proc.poll() is None
                and last_http_status not in (502, 503)
                and probe_fn(f"http://{DEFAULT_WORKER_HOST}:{port}", token, 2.0)
            ):
                return TunnelResult(
                    provider="cloudflare_quick",
                    public_url=url,
                    process=proc,
                    warning=(
                        f"Local Colab self-probe timed out ({last_err or 'DNS/timeout'}), "
                        "but cloudflared registered the tunnel and local /health is 200 OK. "
                        "Your PC should resolve trycloudflare.com normally."
                    ),
                )
        else:
            print("[ColabBootstrap] cloudflare_quick did not emit a trycloudflare.com URL.", flush=True)
        _terminate_proc(proc)
    return None


def _try_zrok(
    *,
    port: int,
    env: Dict[str, str],
    token: str,
    popen_fn: Callable[..., Any],
    probe_fn: Callable[[str, Optional[str], float], bool],
    which_fn: Callable[[str], Optional[str]],
) -> Optional[TunnelResult]:
    zrok_token = (env.get("ZROK_TOKEN") or "").strip()
    if not zrok_token or not which_fn("zrok"):
        return None
    cmd = [
        "zrok",
        "share",
        "public",
        "--headless",
        f"http://{DEFAULT_WORKER_HOST}:{port}",
    ]
    zrok_env = dict(env)
    zrok_env["ZROK_ENABLE_TOKEN"] = zrok_token
    proc = popen_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=zrok_env)
    url = _read_url_from_process(proc, _ZROK_URL_RE, timeout_sec=15.0)
    if url and probe_fn(url, token, 5.0):
        return TunnelResult(provider="zrok", public_url=url, process=proc)
    _terminate_proc(proc)
    return None


def _try_ngrok_byo(
    *,
    port: int,
    env: Dict[str, str],
    token: str,
    popen_fn: Callable[..., Any],
    probe_fn: Callable[[str, Optional[str], float], bool],
    which_fn: Callable[[str], Optional[str]],
    ngrok_api_url: str = "http://127.0.0.1:4040/api/tunnels",
) -> Optional[TunnelResult]:
    ngrok_token = (env.get("NGROK_TOKEN") or "").strip()
    if not ngrok_token or not which_fn("ngrok"):
        return None
    cmd = [
        "ngrok",
        "http",
        f"{DEFAULT_WORKER_HOST}:{port}",
        "--authtoken",
        ngrok_token,
        "--log",
        "stdout",
    ]
    proc = popen_fn(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = _read_url_from_process(proc, _HTTPS_URL_RE, timeout_sec=10.0)
    if not url:
        try:
            with urllib.request.urlopen(ngrok_api_url, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for t in data.get("tunnels", []):
                    pub = str(t.get("public_url") or "")
                    if pub.startswith("https://"):
                        url = pub
                        break
        except Exception:
            url = None
    if url and probe_fn(url, token, 5.0):
        return TunnelResult(provider="ngrok", public_url=url, process=proc)
    _terminate_proc(proc)
    return None


def _try_pinggy_ssh(
    *,
    port: int,
    token: str,
    popen_fn: Callable[..., Any],
    probe_fn: Callable[[str, Optional[str], float], bool],
    which_fn: Callable[[str], Optional[str]],
) -> Optional[TunnelResult]:
    if not which_fn("ssh"):
        return None
    print("[ColabBootstrap] Trying pinggy_ssh fallback...", flush=True)
    cmd = [
        "ssh",
        "-p",
        "443",
        "-T",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=30",
        f"-R0:{DEFAULT_WORKER_HOST}:{port}",
        "a.pinggy.io",
    ]
    proc = popen_fn(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    captured_lines: List[str] = []
    url = _read_url_from_process(proc, _PINGGY_URL_RE, timeout_sec=15.0, captured_lines=captured_lines)
    if url:
        print(f"[ColabBootstrap] pinggy_ssh URL: {url}", flush=True)
        _clear_last_probe_state()
        if probe_fn(url, token, 5.0):
            return TunnelResult(
                provider="pinggy_ssh",
                public_url=url,
                process=proc,
                warning="Pinggy free SSH tunnel expires after ~60 minutes; re-run Cell 3 to refresh.",
            )
        last_err = _get_last_probe_error() or "unknown"
        print(f"[ColabBootstrap] pinggy_ssh health probe failed for {url} (last_err={last_err}).", flush=True)
    else:
        tail = [ln.strip() for ln in captured_lines if ln.strip()][-6:]
        if tail:
            print(
                f"[ColabBootstrap] pinggy_ssh did not emit a public URL. Last output: {' | '.join(tail)}",
                flush=True,
            )
        else:
            print(
                f"[ColabBootstrap] pinggy_ssh did not emit a public URL (no output, rc={proc.poll()}).",
                flush=True,
            )
    _terminate_proc(proc)
    return None


def open_tunnel_chain(
    *,
    port: int = DEFAULT_WORKER_PORT,
    token: str,
    env: Optional[Dict[str, str]] = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    probe_fn: Callable[[str, Optional[str], float], bool] = probe_http_health,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    cf_quick_timeout_sec: float = CF_QUICK_PROBE_TIMEOUT_SEC,
    cf_quick_attempts: int = CF_QUICK_MAX_ATTEMPTS,
) -> TunnelResult:
    """Attempts tunnels in strict priority order: CF Named -> CF Quick -> zrok -> ngrok -> Pinggy."""
    resolved_env = dict(os.environ if env is None else env)
    attempts: List[Tuple[str, Callable[[], Optional[TunnelResult]]]] = [
        (
            "cloudflare_named",
            lambda: _try_cloudflare_named(
                port=port,
                env=resolved_env,
                token=token,
                popen_fn=popen_fn,
                probe_fn=probe_fn,
                which_fn=which_fn,
            ),
        ),
        (
            "cloudflare_quick",
            lambda: _try_cloudflare_quick(
                port=port,
                token=token,
                popen_fn=popen_fn,
                probe_fn=probe_fn,
                which_fn=which_fn,
                probe_timeout_sec=cf_quick_timeout_sec,
                max_attempts=cf_quick_attempts,
            ),
        ),
        (
            "zrok",
            lambda: _try_zrok(
                port=port,
                env=resolved_env,
                token=token,
                popen_fn=popen_fn,
                probe_fn=probe_fn,
                which_fn=which_fn,
            ),
        ),
        (
            "ngrok",
            lambda: _try_ngrok_byo(
                port=port,
                env=resolved_env,
                token=token,
                popen_fn=popen_fn,
                probe_fn=probe_fn,
                which_fn=which_fn,
            ),
        ),
        (
            "pinggy_ssh",
            lambda: _try_pinggy_ssh(
                port=port,
                token=token,
                popen_fn=popen_fn,
                probe_fn=probe_fn,
                which_fn=which_fn,
            ),
        ),
    ]

    for name, fn in attempts:
        try:
            res = fn()
        except Exception as exc:
            print(f"[ColabBootstrap] Tunnel '{name}' failed: {exc}")
            res = None
        if res is not None:
            _drain_proc_stdout_bg(res.process)
            return res

    raise RuntimeError(
        "All tunnel providers failed (cloudflare_named -> cloudflare_quick -> zrok -> ngrok -> pinggy_ssh)."
    )


def ensure_cloudflared_binary() -> Optional[str]:
    """Ensures ``cloudflared`` is installed on Linux Colab runtimes when missing."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    if sys.platform != "linux":
        return None
    dest = Path("/usr/local/bin/cloudflared")
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    try:
        print(f"[ColabBootstrap] Downloading cloudflared -> {dest}...", flush=True)
        urllib.request.urlretrieve(url, str(dest))
        os.chmod(dest, 0o755)
        return str(dest)
    except Exception as exc:
        print(f"[ColabBootstrap] cloudflared download failed: {exc}", flush=True)
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAmadeus Colab GPU Worker Fast-Boot")
    parser.add_argument("--step", choices=("setup", "start", "all"), default="all")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    parser.add_argument("--drive-cache", type=Path, default=DEFAULT_DRIVE_CACHE_ROOT)
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_LOCAL_HF_CACHE)
    parser.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT)
    parser.add_argument("--preload", default=os.environ.get("AMADEUS_GPU_PRELOAD_MODULES", "tts"))
    parser.add_argument("--no-drive", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    drive_root = None if args.no_drive else args.drive_cache
    drive_hf = (drive_root / "hf_cache") if drive_root is not None else None

    if args.step in ("setup", "all"):
        venv_info = restore_or_build_venv(
            repo_root=args.repo_root,
            venv_dir=args.venv_dir,
            drive_cache_root=drive_root,
        )
        hf_info = sync_hf_cache_from_drive(
            drive_hf_dir=drive_hf,
            local_hf_dir=args.hf_cache,
        )
        ensure_cloudflared_binary()
        sox_ok = ensure_sox_binary()
        print(f"[ColabBootstrap] Venv ready: {json.dumps(venv_info)}")
        print(f"[ColabBootstrap] HF cache: {json.dumps(hf_info)} | sox={sox_ok}")

    if args.step in ("start", "all"):
        hf_info = sync_hf_cache_from_drive(
            drive_hf_dir=drive_hf,
            local_hf_dir=args.hf_cache,
        )
        hub_dir = Path(hf_info["local_hf_dir"]) / "hub"
        preload_mods = {m.strip().lower() for m in str(args.preload or "").split(",") if m.strip() and m.strip() != "none"}
        # Only enforce HF_HUB_OFFLINE=1 when newly requested preload modules are already present in local hub cache.
        missing_face3d = "face3d" in preload_mods and not (hub_dir / "models--3DAIGC--LAM_audio2exp").is_dir()
        worker_env = {
            "HF_HOME": hf_info["local_hf_dir"],
            "HUGGINGFACE_HUB_CACHE": str(hub_dir),
        }
        if hf_info["offline"] and not missing_face3d:
            worker_env["HF_HUB_OFFLINE"] = "1"
        else:
            worker_env["HF_HUB_OFFLINE"] = "0"

        worker_proc, token = start_worker_process(
            repo_root=args.repo_root,
            python_bin=str(args.venv_dir / "bin" / "python")
            if (args.venv_dir / "bin" / "python").is_file()
            else sys.executable,
            host=DEFAULT_WORKER_HOST,
            port=args.port,
            preload_modules=args.preload,
            extra_env=worker_env,
        )
        tunnel: Optional[TunnelResult] = None
        try:
            if not wait_for_local_worker(host=DEFAULT_WORKER_HOST, port=args.port, token=token, timeout_sec=30.0):
                raise RuntimeError(f"GPU Worker failed to bind on {DEFAULT_WORKER_HOST}:{args.port}")

            ensure_cloudflared_binary()
            tunnel = open_tunnel_chain(port=args.port, token=token)
            connect_url = (
                format_worker_connect_url(tunnel.public_url, token)
                if tunnel.public_url.startswith("https://") and "<" not in tunnel.public_url
                else f"{tunnel.public_url}#token={token}"
            )
            print("=" * 72, flush=True)
            print(f"[OpenAmadeus GPU Worker] Provider: {tunnel.provider}", flush=True)
            if tunnel.warning:
                print(f"[WARNING] {tunnel.warning}", flush=True)
            print("Paste this 1-click link in OpenAmadeus -> Setup -> VOICE:", flush=True)
            print(f"  {connect_url}", flush=True)
            print("=" * 72, flush=True)

            worker_proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            if tunnel is not None:
                _terminate_proc(tunnel.process)
            _terminate_proc(worker_proc)
            if drive_hf is not None:
                sync_hf_cache_to_drive(local_hf_dir=args.hf_cache, drive_hf_dir=drive_hf)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
