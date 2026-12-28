import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.services.sensors.game_sensor import (
    QUNS_ACCEPTS_NOTIFICATIONS,
    QUNS_BUSY,
    QUNS_PRESENTATION_MODE,
    QUNS_RUNNING_D3D_FULL_SCREEN,
    classify_quns_state,
)
from app.services.sensors.media_sensor import (
    format_now_playing,
    parse_media_control_json,
    parse_mpris_output,
    parse_smtc_output,
)
from app.services.vision.world_state import world_state_buffer
from app.services.vram_profile import vram_coordinator
from main import app


class TestDesktopSensors(unittest.TestCase):
    def tearDown(self):
        world_state_buffer.clear()
        vram_coordinator.reset_for_tests()
    def test_classify_quns_d3d_fullscreen_always_active(self):
        snap = classify_quns_state(QUNS_RUNNING_D3D_FULL_SCREEN, foreground_title="Elden Ring", include_busy=False)
        self.assertTrue(snap["supported"])
        self.assertTrue(snap["active"])
        self.assertEqual(snap["state"], "d3d_fullscreen")

    def test_classify_quns_busy_respects_self_window_and_flag(self):
        # Busy with external borderless game -> active
        snap_game = classify_quns_state(QUNS_BUSY, foreground_title="Cyberpunk 2077", include_busy=True)
        self.assertTrue(snap_game["active"])
        self.assertEqual(snap_game["state"], "fullscreen_busy")

        # Busy with OpenAmadeus itself -> never pauses itself
        snap_self = classify_quns_state(QUNS_BUSY, foreground_title="OpenAmadeus", include_busy=True)
        self.assertFalse(snap_self["active"])

        # Strict D3D-only mode ignores QUNS_BUSY
        snap_strict = classify_quns_state(QUNS_BUSY, foreground_title="Cyberpunk 2077", include_busy=False)
        self.assertFalse(snap_strict["active"])

        # Presentation mode pauses when include_busy=True
        snap_pres = classify_quns_state(QUNS_PRESENTATION_MODE, foreground_title="PowerPoint", include_busy=True)
        self.assertTrue(snap_pres["active"])

        # Normal desktop is never active
        snap_norm = classify_quns_state(QUNS_ACCEPTS_NOTIFICATIONS, foreground_title="VS Code", include_busy=True)
        self.assertFalse(snap_norm["active"])

    def test_parse_smtc_mpris_and_media_control(self):
        smtc = parse_smtc_output(
            '{"status":"Playing","title":"Hacking to the Gate","artist":"Kanako Ito","album":"SG","app":"Spotify.exe"}'
        )
        self.assertEqual(smtc["status"], "playing")
        self.assertEqual(smtc["source"], "smtc")
        self.assertEqual(format_now_playing(smtc), "Hacking to the Gate — Kanako Ito")

        mpris = parse_mpris_output("Playing\tGate of Steiner\tTakeshi Abo\tOST\tspotify")
        self.assertEqual(mpris["status"], "playing")
        self.assertEqual(mpris["source"], "mpris")
        self.assertEqual(format_now_playing(mpris), "Gate of Steiner — Takeshi Abo")

        mac = parse_media_control_json('{"playing": true, "title": "Skyclad Observer", "artist": "Kanako Ito"}')
        self.assertEqual(mac["status"], "playing")
        self.assertEqual(mac["source"], "media-control")
        self.assertEqual(format_now_playing(mac), "Skyclad Observer — Kanako Ito")

        paused = parse_media_control_json('{"playing": false, "title": "Skyclad Observer", "artist": "Kanako Ito"}')
        self.assertEqual(paused["status"], "paused")
        self.assertIsNone(format_now_playing(paused))

    def test_media_privacy_redacts_sensitive_titles(self):
        incognito = parse_smtc_output(
            '{"status":"Playing","title":"1Password Vault Tutorial - InPrivate","artist":"Browser"}'
        )
        self.assertEqual(incognito["status"], "stopped")
        self.assertIsNone(incognito["title"])
        self.assertIsNone(format_now_playing(incognito))

    def test_smtc_script_uses_utf8_and_resilient_multisession_scan_and_timeout_grace(self):
        import subprocess
        import time
        from app.services.sensors import media_sensor

        self.assertIn("[Console]::OutputEncoding = [System.Text.Encoding]::UTF8", media_sensor._WIN_SMTC_PS)
        self.assertIn("GetSessions()", media_sensor._WIN_SMTC_PS)
        self.assertIn("catch { continue }", media_sensor._WIN_SMTC_PS)

        # Unicode/Japanese title preserved cleanly
        jp = parse_smtc_output('{"status":"Playing","title":"色彩","artist":"Maaya Sakamoto","app":"Spotify.exe"}')
        self.assertEqual(format_now_playing(jp), "色彩 — Maaya Sakamoto")

        # Transient PowerShell timeout preserves a recent playing snapshot instead of flashing stopped
        prev_snap = media_sensor._cached_snapshot
        prev_at = media_sensor._cached_at
        try:
            media_sensor._cached_snapshot = jp
            media_sensor._cached_at = time.monotonic() - 8.0
            with patch.object(media_sensor.sys, "platform", "win32"), patch.object(
                media_sensor.shutil, "which", return_value="powershell.exe"
            ), patch.object(
                media_sensor.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd="powershell.exe", timeout=4.5),
            ):
                res = media_sensor.query_media_context(force_refresh=True)
            self.assertEqual(res["status"], "playing")
            self.assertEqual(res["title"], "色彩")
        finally:
            media_sensor._cached_snapshot = prev_snap
            media_sensor._cached_at = prev_at

    def test_sensors_context_and_release_vram_endpoints(self):
        client = TestClient(app)
        fake_game = {"supported": True, "active": True, "state": "d3d_fullscreen", "stateCode": 3}
        fake_media = {
            "supported": True,
            "source": "smtc",
            "status": "playing",
            "title": "Hacking to the Gate",
            "artist": "Kanako Ito",
            "album": None,
            "app": "Spotify.exe",
        }
        with patch("app.api.v1.endpoints.sensors.query_game_mode", return_value=fake_game), patch(
            "app.api.v1.endpoints.sensors.query_media_context", return_value=fake_media
        ):
            res = client.get("/api/sensors/context")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["gameMode"]["active"])
            self.assertEqual(body["nowPlaying"], "Hacking to the Gate — Kanako Ito")

        with patch("app.api.v1.endpoints.sensors.QwenTTSManager.shutdown", new=AsyncMock(return_value=True)), patch(
            "app.api.v1.endpoints.sensors.RVCManager.is_worker_healthy", new=AsyncMock(return_value=True)
        ), patch("app.api.v1.endpoints.sensors.RVCManager.shutdown") as mock_rvc_shut, patch(
            "app.api.v1.endpoints.sensors.LocalSTTService.unload", return_value=True
        ), patch("app.api.v1.endpoints.sensors.KokoroTTSManager.unload", return_value=True):
            res = client.post("/api/sensors/release-vram")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["unloaded"], ["qwen3_local", "rvc", "local_stt", "kokoro"])
            mock_rvc_shut.assert_called_once()


if __name__ == "__main__":
    unittest.main()
