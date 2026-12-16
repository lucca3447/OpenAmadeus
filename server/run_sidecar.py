"""Desktop sidecar launcher for OpenAmadeus FastAPI backend.

Provides:
1. Clean uvicorn execution with reload=False (no orphan watchfiles process).
2. Stdin EOF / SHUTDOWN watcher so Electron closing stdin (or crashing) triggers
   graceful uvicorn/FastAPI lifespan shutdown (SQLite, ChromaDB, MCP, Qwen, RVC).
3. Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) so every descendant
   process — including DETACHED_PROCESS voice/GPU workers — is atomically reaped
   by the OS kernel when this sidecar exits.
"""

import ctypes
import logging
import os
import signal
import sys
import threading
import time
from typing import Callable, Optional, TextIO

logger = logging.getLogger("amadeus.sidecar")

_JOB_HANDLE: Optional[int] = None
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


def assign_kill_on_close_job() -> Optional[int]:
    """Binds the current process tree to a Windows Job Object with KILL_ON_JOB_CLOSE."""
    global _JOB_HANDLE
    if sys.platform != "win32":
        return None
    if _JOB_HANDLE is not None:
        return _JOB_HANDLE

    from ctypes import wintypes

    class _JobObjectBasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobObjectExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        logger.warning("CreateJobObjectW failed (err=%s)", ctypes.get_last_error())
        return None

    info = _JobObjectExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        job,
        _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        err = ctypes.get_last_error()
        kernel32.CloseHandle(job)
        logger.warning("SetInformationJobObject failed (err=%s)", err)
        return None

    if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
        err = ctypes.get_last_error()
        kernel32.CloseHandle(job)
        logger.warning("AssignProcessToJobObject failed (err=%s)", err)
        return None

    # Keep handle open for the process lifetime; kernel terminates all descendants on close.
    _JOB_HANDLE = int(job)
    return _JOB_HANDLE


def _watch_win32_stdin_pipe() -> None:
    """Lock-free Win32 pipe watcher using PeekNamedPipe.

    Avoids UCRT _read(0) holding _lock_fhandle(0), which deadlocks _isatty(0)
    called by uvicorn/colorama during startup on Windows.
    """
    from ctypes import wintypes

    STD_INPUT_HANDLE = -10
    ERROR_BROKEN_PIPE = 109
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.PeekNamedPipe.restype = wintypes.BOOL
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    kernel32.ReadFile.restype = wintypes.BOOL

    handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
    if not handle or handle == wintypes.HANDLE(-1).value:
        return

    buf = b""
    while True:
        avail = wintypes.DWORD(0)
        ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
        if not ok:
            err = ctypes.get_last_error()
            if err == ERROR_BROKEN_PIPE:
                return
            # Not a pipe (e.g. interactive console) -> stop watching without triggering exit
            raise RuntimeError(f"stdin is not a pipe (err={err})")
        if avail.value > 0:
            to_read = min(avail.value, 256)
            chunk = ctypes.create_string_buffer(to_read)
            read_count = wintypes.DWORD(0)
            if not kernel32.ReadFile(handle, chunk, to_read, ctypes.byref(read_count), None) or read_count.value == 0:
                return
            buf += chunk.raw[: read_count.value]
            if b"SHUTDOWN" in buf.upper():
                return
            if len(buf) > 256:
                buf = buf[-64:]
        else:
            time.sleep(0.15)


def start_stdin_shutdown_watcher(
    on_shutdown: Callable[[], None],
    stream: Optional[TextIO] = None,
) -> threading.Thread:
    """Watches parent-owned stdin pipe; invokes on_shutdown on EOF or SHUTDOWN line."""
    def _watch() -> None:
        try:
            if stream is None and sys.platform == "win32":
                try:
                    _watch_win32_stdin_pipe()
                except RuntimeError:
                    return
                on_shutdown()
                return

            target = stream if stream is not None else sys.stdin
            while True:
                line = target.readline()
                if not line:
                    break
                if line.strip().upper() == "SHUTDOWN":
                    break
        except Exception:
            pass
        on_shutdown()

    thread = threading.Thread(target=_watch, name="amadeus-stdin-watcher", daemon=True)
    thread.start()
    return thread


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )
    host = (os.environ.get("AMADEUS_HOST") or "127.0.0.1").strip()
    try:
        port = int((os.environ.get("AMADEUS_PORT") or "8000").strip())
    except ValueError:
        port = 8000

    job = assign_kill_on_close_job()
    if job is not None:
        logger.info("Windows Job Object active (KILL_ON_JOB_CLOSE).")

    import uvicorn

    config = uvicorn.Config(
        "main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )
    server = uvicorn.Server(config)

    def _request_exit() -> None:
        if not server.should_exit:
            logger.info("Shutdown signal received; stopping uvicorn gracefully.")
            server.should_exit = True

    if os.environ.get("AMADEUS_WATCH_STDIN", "1").strip().lower() not in ("0", "false", "no"):
        start_stdin_shutdown_watcher(_request_exit)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda *_args: _request_exit())
            except Exception:
                pass

    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
