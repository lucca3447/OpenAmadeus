import io
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import run_sidecar


def _is_pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class TestSidecarRunner(unittest.TestCase):
    def test_desktop_requirements_include_all_core_requirements(self):
        def _parse_pkg_names(req_path: Path) -> set[str]:
            names: set[str] = set()
            for raw in req_path.read_text(encoding="utf-8").splitlines():
                line = raw.split("#", 1)[0].strip()
                if not line or line.startswith("-"):
                    continue
                match = re.match(r"^([A-Za-z0-9._-]+)", line)
                if match:
                    names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
            return names

        core_pkgs = _parse_pkg_names(SERVER_DIR / "requirements.txt")
        desktop_pkgs = _parse_pkg_names(SERVER_DIR / "requirements-desktop.txt")
        missing = sorted(core_pkgs - desktop_pkgs)
        self.assertEqual(
            missing,
            [],
            f"server/requirements-desktop.txt is missing core packages: {missing}",
        )

    def test_default_cors_origins_has_no_tauri_and_includes_electron_prod(self):
        with tempfile.TemporaryDirectory(prefix="amadeus_cors_test_") as tmp_dir:
            env = os.environ.copy()
            env["AMADEUS_DATA_DIR"] = tmp_dir
            env.pop("CORS_ORIGINS", None)
            code = (
                "import sys; sys.path.insert(0, r'" + str(SERVER_DIR) + "'); "
                "import main; print(main.DEFAULT_CORS_ORIGINS)"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            origins = res.stdout.strip().lower()
            self.assertNotIn("tauri", origins)
            self.assertIn("http://127.0.0.1:5174", origins)
            self.assertIn("http://127.0.0.1:5173", origins)

    def test_stdin_watcher_triggers_on_eof_and_shutdown_token(self):
        triggered = threading.Event()
        t = run_sidecar.start_stdin_shutdown_watcher(triggered.set, stream=io.StringIO(""))
        t.join(timeout=2.0)
        self.assertTrue(triggered.is_set())

        triggered2 = threading.Event()
        t2 = run_sidecar.start_stdin_shutdown_watcher(triggered2.set, stream=io.StringIO("SHUTDOWN\n"))
        t2.join(timeout=2.0)
        self.assertTrue(triggered2.is_set())

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Object test only runs on win32")
    def test_windows_job_object_reaps_detached_grandchild(self):
        helper = (
            "import subprocess, sys, time; "
            f"sys.path.insert(0, r'{SERVER_DIR}'); "
            "import run_sidecar; "
            "job = run_sidecar.assign_kill_on_close_job(); "
            "assert job is not None, 'Job object creation failed'; "
            "flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], creationflags=flags); "
            "print(child.pid, flush=True); "
            "sys.stdin.read()"
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", helper],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        grandchild_pid = None
        try:
            assert parent.stdout is not None
            pid_line = parent.stdout.readline().strip()
            self.assertTrue(pid_line.isdigit(), msg=f"Unexpected stdout: {pid_line!r}")
            grandchild_pid = int(pid_line)
            self.assertTrue(_is_pid_alive(grandchild_pid))

            # Close parent stdin -> parent exits -> kernel must reap detached grandchild via Job Object
            assert parent.stdin is not None
            parent.stdin.close()
            parent.wait(timeout=5.0)

            deadline = time.time() + 3.0
            while time.time() < deadline and _is_pid_alive(grandchild_pid):
                time.sleep(0.1)
            self.assertFalse(
                _is_pid_alive(grandchild_pid),
                f"Detached grandchild PID {grandchild_pid} survived parent exit!",
            )
        finally:
            if parent.poll() is None:
                parent.kill()
            if grandchild_pid and _is_pid_alive(grandchild_pid):
                subprocess.run(["taskkill", "/F", "/PID", str(grandchild_pid)], capture_output=True)


if __name__ == "__main__":
    unittest.main()
