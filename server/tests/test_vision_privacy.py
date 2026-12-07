import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from app.services.vision.privacy import (
    is_sensitive_window_title,
    prepare_text_attachments,
    redact_secrets,
)
from app.services.vision import window_sensor


class TestVisionPrivacy(unittest.TestCase):
    def test_redact_known_api_keys_and_tokens(self):
        sample = (
            "OPENAI_API_KEY=sk-proj-1234567890abcdefghij\n"
            "GROQ=gsk_abcdefghijklmnopqrstuvwx\n"
            "GEMINI=AIzaSyDummyKey123456789012345678\n"
            "GITHUB=ghp_1234567890abcdefghij123456\n"
            "Authorization: Bearer supersecretbearertoken1234567890\n"
            "DB_PASSWORD=myStrongPassword99!\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
            "SAFE_FLAG=false\n"
            "normal_var = 42\n"
        )
        cleaned, count = redact_secrets(sample)
        self.assertGreaterEqual(count, 7)
        self.assertNotIn("sk-proj-1234567890abcdefghij", cleaned)
        self.assertNotIn("gsk_abcdefghijklmnopqrstuvwx", cleaned)
        self.assertNotIn("AIzaSyDummyKey123456789012345678", cleaned)
        self.assertNotIn("ghp_1234567890abcdefghij123456", cleaned)
        self.assertNotIn("supersecretbearertoken1234567890", cleaned)
        self.assertNotIn("myStrongPassword99!", cleaned)
        self.assertNotIn("MIIEowIBAAKCAQEA", cleaned)
        self.assertIn("[REDACTED:PRIVATE_KEY]", cleaned)
        self.assertIn("[REDACTED:ENV_SECRET]", cleaned)
        self.assertIn("SAFE_FLAG=false", cleaned)
        self.assertIn("normal_var = 42", cleaned)

    def test_sensitive_window_denylist(self):
        for title in (
            "Bitwarden Password Manager - Chrome",
            "1Password",
            "Google Chrome - Navegação Anônima",
            "Microsoft Edge (InPrivate)",
            "Visual Studio Code - .env.local",
            "Nubank - Internet Banking",
        ):
            sens, rule = is_sensitive_window_title(title)
            self.assertTrue(sens, f"Expected sensitive match for {title!r}")
            self.assertIsNotNone(rule)

        for safe in (
            "Visual Studio Code - orchestrator.py",
            "Steins;Gate 0",
            "YouTube - Quantum Physics Lecture",
            "",
        ):
            sens, rule = is_sensitive_window_title(safe)
            self.assertFalse(sens, f"Unexpected sensitive match for {safe!r} ({rule})")

        sens_custom, rule_custom = is_sensitive_window_title("My Secret Diary", extra_keywords=["diary"])
        self.assertTrue(sens_custom)
        self.assertEqual(rule_custom, "custom:diary")

    def test_prepare_text_attachments_budget_and_redaction(self):
        atts = [
            {"name": "a.py", "kind": "code", "content": "KEY = 'gsk_1234567890abcdefghij'\n" + ("x" * 2000)},
            {"name": "b.py", "kind": "code", "content": "y" * 2000},
        ]
        processed, redacted, truncated = prepare_text_attachments(
            atts, total_char_budget=1600, redact=True
        )
        self.assertEqual(len(processed), 2)
        self.assertEqual(redacted, 1)
        self.assertTrue(truncated)
        self.assertNotIn("gsk_1234567890abcdefghij", processed[0]["content"])
        self.assertLessEqual(sum(len(p["content"]) for p in processed), 1750)

    def test_window_sensor_non_windows_safe_noop(self):
        with patch.object(window_sensor.sys, "platform", "linux"):
            self.assertFalse(window_sensor.is_window_sensor_supported())
            self.assertIsNone(window_sensor.get_active_window_title())


if __name__ == "__main__":
    unittest.main()
