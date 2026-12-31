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

    def test_doh_resolver_uses_cloudflare_then_google_fallback(self) -> None:
        from unittest import mock

        seen_reqs: list[tuple[str, str | None]] = []

        class _FakeResp:
            def __init__(self, payload: dict) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=2.0):
            seen_reqs.append((req.full_url, req.get_header("Accept")))
            if "cloudflare-dns.com" in req.full_url:
                raise OSError("cf doh blocked")
            return _FakeResp({"Status": 0, "Answer": [{"type": 1, "data": "104.16.2.3"}]})

        with mock.patch.object(cb.urllib.request, "urlopen", side_effect=fake_urlopen):
            ip = cb._resolve_public_dns_a("demo.trycloudflare.com", timeout_sec=1.5)

        self.assertEqual(ip, "104.16.2.3")
        self.assertEqual(len(seen_reqs), 2)
        self.assertIn("cloudflare-dns.com/dns-query?name=demo.trycloudflare.com&type=A", seen_reqs[0][0])
        self.assertEqual(seen_reqs[0][1], "application/dns-json")
        self.assertIn("dns.google/resolve?name=demo.trycloudflare.com&type=A", seen_reqs[1][0])

    def test_cf_quick_keeps_registered_tunnel_on_local_dns_timeout_but_rejects_502(self) -> None:
        import contextlib
        import urllib.error
        from unittest import mock

        # Case 1: registered=True, local /health 200 OK, external probe fails due to DNS/timeout -> keep alive
        procs_ok: list[_FakeProc] = []

        def popen_ok(cmd, **kwargs):
            p = _FakeProc(["https://alive.trycloudflare.com", "INF Registered tunnel connection connIndex=0"])
            procs_ok.append(p)
            return p

        def probe_dns_fail(url: str, tok: str | None, timeout: float) -> bool:
            if url.startswith("http://127.0.0.1:"):
                return True
            cb._set_last_probe_state("DNS lookup failed (NXDOMAIN)", None)
            return False

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = cb._try_cloudflare_quick(
                port=8005,
                token="tok",
                popen_fn=popen_ok,
                probe_fn=probe_dns_fail,
                which_fn=lambda b: "/usr/bin/cloudflared",
                probe_timeout_sec=0.05,
                max_attempts=2,
            )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.provider, "cloudflare_quick")
        self.assertEqual(res.public_url, "https://alive.trycloudflare.com")
        self.assertIn("self-probe timed out", res.warning or "")
        self.assertTrue(procs_ok[0].terminated)
        self.assertFalse(procs_ok[1].terminated)
        self.assertIn("last_err=DNS lookup failed", buf.getvalue())

        # Case 2: external probe returns HTTP 502 -> do NOT keep tunnel alive
        procs_502: list[_FakeProc] = []

        def popen_502(cmd, **kwargs):
            p = _FakeProc(["https://bad502.trycloudflare.com", "INF Registered tunnel connection connIndex=0"])
            procs_502.append(p)
            return p

        def probe_502(url: str, tok: str | None, timeout: float) -> bool:
            if url.startswith("http://127.0.0.1:"):
                return True
            with mock.patch.object(
                cb.urllib.request,
                "urlopen",
                side_effect=urllib.error.HTTPError(url, 502, "Bad Gateway", {}, None),
            ):
                return cb.probe_http_health(url, tok, timeout)

        res_502 = cb._try_cloudflare_quick(
            port=8005,
            token="tok",
            popen_fn=popen_502,
            probe_fn=probe_502,
            which_fn=lambda b: "/usr/bin/cloudflared",
            probe_timeout_sec=0.05,
            max_attempts=1,
        )
        self.assertIsNone(res_502)
        self.assertTrue(procs_502[0].terminated)

    def test_pinggy_uses_port_443_and_logs_tail_on_missing_url(self) -> None:
        import contextlib

        cmds: list[list[str]] = []

        def fake_popen(cmd, **kwargs):
            cmds.append(list(cmd))
            return _FakeProc(["ssh: connect to host a.pinggy.io port 443: Connection refused"], returncode=255)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = cb._try_pinggy_ssh(
                port=8005,
                token="tok",
                popen_fn=fake_popen,
                probe_fn=lambda u, t, s: False,
                which_fn=lambda b: "/usr/bin/ssh",
            )
        self.assertIsNone(res)
        self.assertIn("-p", cmds[0])
        self.assertEqual(cmds[0][cmds[0].index("-p") + 1], "443")
        self.assertIn("a.pinggy.io", cmds[0])
        self.assertIn("Connection refused", buf.getvalue())

    def test_main_terminates_worker_when_tunnel_chain_raises(self) -> None:
        from unittest import mock

        worker = _FakeProc([])
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(cb, "start_worker_process", return_value=(worker, "tok")),
            mock.patch.object(cb, "wait_for_local_worker", return_value=True),
            mock.patch.object(cb, "ensure_cloudflared_binary", return_value="/usr/bin/cloudflared"),
            mock.patch.object(cb, "open_tunnel_chain", side_effect=RuntimeError("all tunnels failed")),
        ):
            with self.assertRaises(RuntimeError):
                cb.main(["--step", "start", "--no-drive", "--hf-cache", str(Path(td) / "hf")])
        self.assertTrue(worker.terminated)


if __name__ == "__main__":
    unittest.main()
