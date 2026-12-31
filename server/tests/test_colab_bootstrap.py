"""Unit tests for server/gpu_worker/colab_bootstrap.py and thin Colab notebooks."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from gpu_worker import colab_bootstrap as cb


class _FakeProc:
    def __init__(self, lines: list[str], returncode: int | None = None) -> None:
        self.stdout = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
        self._rc = returncode
        self.terminated = False

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        self._rc = 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.terminated = True
        self._rc = -9


class TestColabBootstrap(unittest.TestCase):
    def test_cache_key_format_and_determinism(self) -> None:
        reqs = cb.select_requirements_files(REPO_ROOT, "12.4")
        k1 = cb.compute_venv_cache_key(python_version="3.12.7", cuda_version="12.4", req_files=reqs)
        k2 = cb.compute_venv_cache_key(python_version="3.12.7", cuda_version="cu124", req_files=reqs)
        self.assertEqual(k1, k2)
        self.assertRegex(k1, r"^py3\.12-cuda12\.4-[0-9a-f]{12}$")

        # Changing requirements changes the hash suffix
        with tempfile.TemporaryDirectory() as td:
            req_a = Path(td) / "a.txt"
            req_a.write_text("torch==2.6.0+cu124\n", encoding="utf-8")
            ka = cb.compute_venv_cache_key(python_version="3.12", cuda_version="12.4", req_files=[req_a])
            req_a.write_text("torch==2.10.0+cu128\n", encoding="utf-8")
            kb = cb.compute_venv_cache_key(python_version="3.12", cuda_version="12.4", req_files=[req_a])
            self.assertNotEqual(ka, kb)

    def test_sync_hf_cache_sets_local_ssd_and_offline_when_populated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drive_hf = Path(td) / "drive_hf"
            local_hf = Path(td) / "local_hf"
            (drive_hf / "hub" / "models--demo").mkdir(parents=True)
            (drive_hf / "hub" / "models--demo" / "weights.bin").write_bytes(b"abc123")

            env: dict[str, str] = {}
            res = cb.sync_hf_cache_from_drive(drive_hf_dir=drive_hf, local_hf_dir=local_hf, env=env)
            self.assertEqual(res["copied_files"], 1)
            self.assertTrue(res["offline"])
            self.assertEqual(env["HF_HOME"], str(local_hf))
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("drive_hf", env["HF_HOME"])

    def test_start_worker_binds_loopback_and_generates_token(self) -> None:
        captured: dict[str, object] = {}

        def fake_popen(cmd, cwd=None, env=None):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            captured["env"] = env
            return _FakeProc([])

        _, token = cb.start_worker_process(repo_root=REPO_ROOT, popen_fn=fake_popen)
        self.assertGreaterEqual(len(token), 32)
        env = captured["env"]
        assert isinstance(env, dict)
        self.assertEqual(env["AMADEUS_WORKER_HOST"], "127.0.0.1")
        self.assertEqual(env["AMADEUS_WORKER_PORT"], "8005")
        self.assertEqual(env["AMADEUS_WORKER_TOKEN"], token)

    def test_format_worker_connect_url_uses_fragment_never_query(self) -> None:
        url = cb.format_worker_connect_url("https://demo.trycloudflare.com/", "secret-tok")
        self.assertEqual(url, "https://demo.trycloudflare.com#token=secret-tok")
        self.assertNotIn("?token=", url)

    def test_tunnel_chain_order_and_zero_banned_providers(self) -> None:
        self.assertEqual(
            cb.TUNNEL_CHAIN_ORDER,
            ("cloudflare_named", "cloudflare_quick", "zrok", "ngrok", "pinggy_ssh"),
        )
        src = (SERVER_DIR / "gpu_worker" / "colab_bootstrap.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("localtunnel", src.replace("zero ``localtunnel``", "").replace("excludes bore and localtunnel", ""))
        self.assertNotIn("bore.pub", src)

    def test_tunnel_chain_uses_cf_named_first_with_http2(self) -> None:
        cmds: list[list[str]] = []

        def fake_popen(cmd, **kwargs):
            cmds.append(list(cmd))
            return _FakeProc([])

        res = cb.open_tunnel_chain(
            port=8005,
            token="tok",
            env={"CF_TUNNEL_TOKEN": "cf-secret", "CF_TUNNEL_URL": "https://worker.example.com"},
            popen_fn=fake_popen,
            probe_fn=lambda url, tok, t: url == "https://worker.example.com",
            which_fn=lambda b: f"/usr/bin/{b}",
        )
        self.assertEqual(res.provider, "cloudflare_named")
        self.assertEqual(res.public_url, "https://worker.example.com")
        self.assertIn("--protocol", cmds[0])
        self.assertIn("http2", cmds[0])

    def test_tunnel_chain_cf_quick_retries_twice_then_falls_back_to_zrok_ngrok_pinggy(self) -> None:
        cmds: list[list[str]] = []

        def fake_popen(cmd, **kwargs):
            cmds.append(list(cmd))
            exe = cmd[0]
            if exe == "cloudflared":
                return _FakeProc(["https://bad.trycloudflare.com"])
            if exe == "zrok":
                return _FakeProc(["https://bad.share.zrok.io"])
            if exe == "ngrok":
                return _FakeProc(["https://bad.ngrok-free.app"])
            if exe == "ssh":
                return _FakeProc(["https://ok.a.free.pinggy.link"])
            return _FakeProc([])

        res = cb.open_tunnel_chain(
            port=8005,
            token="tok",
            env={"ZROK_TOKEN": "z-tok", "NGROK_TOKEN": "n-tok"},
            popen_fn=fake_popen,
            probe_fn=lambda url, tok, t: "pinggy.link" in url,
            which_fn=lambda b: f"/usr/bin/{b}",
            cf_quick_timeout_sec=0.05,
            cf_quick_attempts=2,
        )
        self.assertEqual(res.provider, "pinggy_ssh")
        self.assertEqual(res.public_url, "https://ok.a.free.pinggy.link")
        self.assertIn("60 minutes", res.warning or "")
        cf_calls = [c for c in cmds if c[0] == "cloudflared"]
        self.assertEqual(len(cf_calls), 2)
        for c in cf_calls:
            self.assertIn("--protocol", c)
            self.assertIn("http2", c)
        self.assertEqual([c[0] for c in cmds], ["cloudflared", "cloudflared", "zrok", "ngrok", "ssh"])

    def test_cuda_13_and_12_8_never_downgrade_to_cu124_and_sox_check(self) -> None:
        # CUDA 13.0 / 12.8 standalone selects cu128, never cu124
        reqs_13 = cb.select_requirements_files(REPO_ROOT, "13.0", reuse_system_torch=False)
        self.assertEqual(reqs_13[0].name, "requirements-cu128.txt")
        reqs_128 = cb.select_requirements_files(REPO_ROOT, "12.8", reuse_system_torch=False)
        self.assertEqual(reqs_128[0].name, "requirements-cu128.txt")
        reqs_124 = cb.select_requirements_files(REPO_ROOT, "12.4", reuse_system_torch=False)
        self.assertEqual(reqs_124[0].name, "requirements-cu124.txt")

        # When Colab already has working torch+cu130, reuse system torch via --system-site-packages
        reqs_sys = cb.select_requirements_files(REPO_ROOT, "13.0", reuse_system_torch=True)
        self.assertEqual([p.name for p in reqs_sys], ["requirements-base.txt"])

        cmds: list[list[str]] = []
        with tempfile.TemporaryDirectory() as td:
            venv_dir = Path(td) / "venv"
            cb.restore_or_build_venv(
                repo_root=REPO_ROOT,
                venv_dir=venv_dir,
                drive_cache_root=None,
                cuda_version="13.0",
                system_torch_cuda="13.0",
                runner=lambda cmd, **kw: cmds.append(list(cmd)),
            )
        self.assertIn("--system-site-packages", cmds[0])
        self.assertTrue(cmds[-1][-1].endswith("requirements-base.txt"))

        # ensure_sox_binary succeeds immediately when present and is non-fatal on non-linux
        self.assertTrue(cb.ensure_sox_binary(which_fn=lambda b: "/usr/bin/sox" if b == "sox" else None))
        self.assertFalse(cb.ensure_sox_binary(which_fn=lambda b: None, platform_name="win32"))

    def test_notebooks_structure(self) -> None:
        new_nb = json.loads((REPO_ROOT / "notebooks" / "Amadeus_GPU_Worker_Colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(new_nb["cells"]), 3)
        joined = "\n".join("".join(c.get("source", [])) for c in new_nb["cells"])
        self.assertIn("REPO_REF", joined)
        self.assertIn("colab_bootstrap.py", joined)
        self.assertNotIn("FastAPI(", joined)
        self.assertNotIn("uvicorn.run", joined)

        legacy_nb = json.loads((REPO_ROOT / "notebooks" / "Amadeus_Qwen3_TTS_Colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(legacy_nb["cells"]), 1)
        self.assertIn("Amadeus_GPU_Worker_Colab.ipynb", "".join(legacy_nb["cells"][0]["source"]))

    def test_pinggy_url_regex_and_dns_fallback_probe(self) -> None:
        import socket
        import urllib.error
        from unittest import mock

        for sample in (
            "https://rnxyz-12-34.a.pinggy.link",
            "https://ok.a.free.pinggy.link",
            "https://demo.pinggy.io",
        ):
            self.assertIsNotNone(cb._PINGGY_URL_RE.search(sample), sample)

        with (
            mock.patch.object(cb.urllib.request, "urlopen", side_effect=urllib.error.URLError(socket.gaierror(-2, "NXDOMAIN"))),
            mock.patch.object(cb, "_resolve_public_dns_a", return_value="104.16.1.1") as mock_dns,
            mock.patch.object(cb, "_probe_https_via_ip", return_value=True) as mock_ip_probe,
        ):
            self.assertTrue(cb.probe_http_health("https://demo.trycloudflare.com", token="tok", timeout_sec=2.0))
            mock_dns.assert_called_once()
            mock_ip_probe.assert_called_once_with("demo.trycloudflare.com", 443, "/health", "104.16.1.1", "tok", 2.0)


if __name__ == "__main__":
    unittest.main()
