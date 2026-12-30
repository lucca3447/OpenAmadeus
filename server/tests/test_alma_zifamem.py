import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.db.memory_store import MemoryStore
from app.services.affect_engine import (
    ACUTE_HALF_LIFE_HOURS,
    BASELINE_PAD,
    FRICTION_GUARD_THRESHOLD,
    KURISU_OCEAN,
    MOOD_HALF_LIFE_HOURS,
    MOOD_INERTIA_ALPHA,
    TRAJECTORY_MAX_LEN,
    decay_affect,
    default_affect_state,
    format_affect_prompt,
    get_persona_affect_profile,
    ocean_to_baseline_pad,
    update_affect,
)
from app.services.llm.prompts import build_system_prompt, build_zone3_tail
from app.services.mcp.amadeus_server import handle_set_mood

_RAW_PAD_RE = re.compile(r"[PAD]\s*=\s*[+-]?\d+\.\d+")
_RAW_RAPPORT_RE = re.compile(r"Rapport\s*=\s*\d+\.\d+")


class TestAlmaAndZifaMem(unittest.TestCase):
    def test_01_ocean_to_baseline_pad_kurisu_profiles(self):
        p0, a0, d0 = ocean_to_baseline_pad(*KURISU_OCEAN)
        self.assertAlmostEqual(p0, -0.16, delta=0.005)
        self.assertAlmostEqual(a0, 0.22, delta=0.006)
        self.assertAlmostEqual(d0, 0.33, delta=0.005)
        self.assertEqual((p0, a0, d0), BASELINE_PAD)

        for pid in ("amadeus_kurisu", "makise_kurisu", "amadeus_real", "kurisu"):
            prof = get_persona_affect_profile(pid)
            self.assertEqual(prof["baseline"], BASELINE_PAD)
            st = default_affect_state(persona_id=pid)
            self.assertAlmostEqual(st["pleasure"], p0, places=4)
            self.assertAlmostEqual(st["arousal"], a0, places=4)
            self.assertAlmostEqual(st["dominance"], d0, places=4)
            self.assertEqual(st["moodPad"], {"pleasure": p0, "arousal": a0, "dominance": d0})

    def test_02_three_scale_decay_15m_vs_6h_and_mood_inertia_alpha(self):
        t0 = 1_750_000_000.0
        state = {
            "personaId": "amadeus_kurisu",
            "pleasure": 0.59,
            "arousal": 0.49,
            "dominance": -0.225,
            "acutePad": {"pleasure": 0.80, "arousal": 0.70, "dominance": -0.40},
            "moodPad": {"pleasure": 0.20, "arousal": 0.10, "dominance": 0.10},
            "trust": 0.50,
            "intimacy": 0.40,
            "friction": 0.0,
            "rapport": 0.45,
            "lastEmotion": "happy",
            "tsundereActive": False,
            "trajectory": [],
            "updatedAt": t0,
        }

        # After 15 min (0.25 h): acute decays 50% toward mood; mood barely moves toward OCEAN baseline
        after_15m = decay_affect(state, now=t0 + ACUTE_HALF_LIFE_HOURS * 3600.0)
        mp_15m = after_15m["moodPad"]["pleasure"]
        self.assertAlmostEqual(
            mp_15m,
            BASELINE_PAD[0] + (0.20 - BASELINE_PAD[0]) * (2.0 ** (-0.25 / MOOD_HALF_LIFE_HOURS)),
            places=3,
        )
        self.assertAlmostEqual(
            after_15m["acutePad"]["pleasure"],
            mp_15m + (0.80 - mp_15m) * 0.5,
            places=3,
        )

        # After 6 h: mood decays 50% back to OCEAN baseline; acute converges to mood
        after_6h = decay_affect(state, now=t0 + MOOD_HALF_LIFE_HOURS * 3600.0)
        self.assertAlmostEqual(after_6h["moodPad"]["pleasure"], (0.20 + BASELINE_PAD[0]) / 2.0, places=3)
        self.assertAlmostEqual(after_6h["moodPad"]["arousal"], (0.10 + BASELINE_PAD[1]) / 2.0, places=3)
        self.assertAlmostEqual(after_6h["moodPad"]["dominance"], (0.10 + BASELINE_PAD[2]) / 2.0, places=3)
        self.assertAlmostEqual(after_6h["acutePad"]["pleasure"], after_6h["moodPad"]["pleasure"], places=3)

        # Verify mood inertia alpha = 0.28 on turn update
        base = default_affect_state(persona_id="amadeus_kurisu", now=t0)
        upd = update_affect(base, "Vamos discutir física de Kerr e neurociência!", "happy", now=t0 + 5.0)
        expected_mp = (1.0 - MOOD_INERTIA_ALPHA) * base["moodPad"]["pleasure"] + MOOD_INERTIA_ALPHA * upd["acutePad"]["pleasure"]
        self.assertAlmostEqual(upd["moodPad"]["pleasure"], expected_mp, places=3)

    def test_03_anti_flattery_friction_guard_blocks_instant_forgiveness(self):
        t0 = 1_750_000_000.0
        clean = default_affect_state(learned_count=6, now=t0, persona_id="amadeus_kurisu")
        # Baseline warm compliment with zero friction
        warm_clean = update_affect(clean, "Você é linda, incrível e maravilhosa, obrigado!", "blushing", now=t0 + 10.0)
        clean_trust_gain = warm_clean["trust"] - clean["trust"]
        clean_p_gain = warm_clean["pleasure"] - clean["pleasure"]

        # Build high friction (> 0.35) through 2 hostile turns
        h1 = update_affect(clean, "Cala a boca, isso é inútil e lixo!", "annoyed", now=t0 + 10.0)
        h2 = update_affect(h1, "Você é burra, odeio isso!", "stern", now=t0 + 20.0)
        self.assertGreater(h2["friction"], FRICTION_GUARD_THRESHOLD)

        # Sudden flattery right after hostility must be heavily damped and NOT wipe friction
        flattered = update_affect(h2, "Você é linda, incrível e maravilhosa, obrigado!", "neutral", now=t0 + 30.0)
        guarded_trust_gain = flattered["trust"] - h2["trust"]
        self.assertGreater(flattered["friction"], FRICTION_GUARD_THRESHOLD)
        self.assertLess(guarded_trust_gain, clean_trust_gain * 0.5)
        self.assertLess(flattered["pleasure"] - h2["pleasure"], clean_p_gain)
        self.assertFalse(flattered["tsundereActive"])
        self.assertEqual(flattered["trajectory"][-1]["trigger"], "flattery_guarded")

        # Prompt directives explicitly enforce dry reserve in pt/en/ja/zh without any raw PAD floats
        for lang, marker in (
            ("pt", "Atrito residual"),
            ("en", "Residual friction"),
            ("ja", "摩擦残存"),
            ("zh", "残留摩擦"),
        ):
            line = format_affect_prompt(flattered, lang=lang)
            self.assertIn(marker, line)
            self.assertIsNone(_RAW_PAD_RE.search(line), line)
            self.assertIsNone(_RAW_RAPPORT_RE.search(line), line)

    def test_04_zifamem_zero_floats_in_zone3_and_trajectory_ring_buffer(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None)
            t0 = 1_750_000_000.0
            st = default_affect_state(persona_id="amadeus_kurisu", now=t0)
            st = update_affect(st, "Vamos revisar a hipótese de física.", "analytical", now=t0 + 10.0)
            st = update_affect(st, "Hahaha boa piada!", "wink", now=t0 + 20.0)
            st = update_affect(st, "Você está fofa hoje!", "blushing", now=t0 + 30.0)
            st = update_affect(st, "Cala a boca, que saco!", "annoyed", now=t0 + 40.0)

            self.assertEqual(len(st["trajectory"]), TRAJECTORY_MAX_LEN)
            self.assertEqual([e["tone"] for e in st["trajectory"]], ["amused", "guarded", "mildly_defensive"])
            store.save_affect_state(st, persona_id="amadeus_kurisu")

            persona = {
                "name": "Kurisu",
                "systemPrompt": "BASE_ZONE_1",
                "languageProfiles": {"pt": "PT", "en": "EN", "ja": "JA", "zh": "ZH"},
            }

            class _NoopMCP:
                def has_tools(self):
                    return False

                def get_tools_prompt_section(self, *_a, **_kw):
                    return ""

            for lang, header in (
                ("pt", "[ESTADO AFETIVO — TRAJETÓRIA]:"),
                ("en", "[AFFECTIVE STATE — TRAJECTORY]:"),
                ("ja", "[感情状態 — 推移]:"),
                ("zh", "[情感状态 — 轨迹]:"),
            ):
                req = SimpleNamespace(lang=lang, canonicalVoice=False, personaId="amadeus_kurisu", enableSubtext=False)
                z1 = build_system_prompt(req, persona, [], "teste", [], "", None, "", mem_store=store, mcp_reg=_NoopMCP())
                z3 = build_zone3_tail(req, persona, [], "teste", [], "", None, "", mem_store=store)

                self.assertNotIn(header, z1)
                self.assertIn(header, z3)
                self.assertIn("→", z3)
                self.assertIsNone(_RAW_PAD_RE.search(z3), f"PAD float leaked in {lang}: {z3}")
                self.assertIsNone(_RAW_RAPPORT_RE.search(z3), f"Rapport float leaked in {lang}: {z3}")

    def test_05_legacy_affect_db_migration_mcp_set_mood_and_rest_compat(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db_path = Path(td) / "amadeus.db"
            # Create pre-ALMA affect_state table (8 columns only)
            conn = sqlite3.connect(str(db_path))
            try:
                conn.executescript(
                    """
                    CREATE TABLE affect_state (
                        persona_id TEXT PRIMARY KEY,
                        pleasure REAL NOT NULL,
                        arousal REAL NOT NULL,
                        dominance REAL NOT NULL,
                        rapport REAL NOT NULL,
                        last_emotion TEXT DEFAULT 'neutral',
                        tsundere_active INTEGER DEFAULT 0,
                        updated_at REAL NOT NULL
                    );
                    INSERT INTO affect_state (
                        persona_id, pleasure, arousal, dominance, rapport, last_emotion, tsundere_active, updated_at
                    ) VALUES (
                        'amadeus_kurisu', 0.30, 0.15, 0.25, 0.65, 'smile', 0, 1750000000.0
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

            store = MemoryStore(sqlite_path=db_path, chroma_dir=None)
            st = store.get_affect_state("amadeus_kurisu", now=1_750_000_000.0, lang="pt")
            self.assertAlmostEqual(st["rapport"], 0.65, places=3)
            self.assertAlmostEqual(st["trust"], 0.70, places=3)
            self.assertAlmostEqual(st["intimacy"], 0.60, places=3)
            self.assertAlmostEqual(st["friction"], 0.0, places=3)
            self.assertAlmostEqual(st["moodPad"]["pleasure"], 0.30, places=3)

            # MCP set_mood updates moodPad and qualitative trajectory cleanly
            mcp_res = handle_set_mood(
                store,
                emotion="analytical",
                intensity=0.8,
                reason="reviewing paper",
                persona_id="amadeus_kurisu",
                cfg={"enabled": True, "allow_set_mood": True},
            )
            self.assertTrue(mcp_res["ok"])
            aff = mcp_res["affectState"]
            self.assertEqual(aff["lastEmotion"], "analytical")
            self.assertTrue(len(aff["trajectory"]) >= 1)
            self.assertEqual(aff["trajectory"][-1]["trigger"], "external_mood")

            # Verify /api/affect preserves full CompanionPanel / UI contract + additive ALMA keys
            from main import app
            import app.api.v1.endpoints.memory as mem_ep

            with patch.object(mem_ep, "memory_store", store):
                client = TestClient(app)
                resp = client.get("/api/affect?persona_id=amadeus_kurisu&lang=pt")
                self.assertEqual(resp.status_code, 200)
                payload = resp.json()
                for key in (
                    "personaId",
                    "pleasure",
                    "arousal",
                    "dominance",
                    "rapport",
                    "stage",
                    "stageLabel",
                    "dominantEmotion",
                    "lastEmotion",
                    "tsundereActive",
                    "updatedAt",
                    "trust",
                    "intimacy",
                    "friction",
                    "trajectory",
                    "moodPad",
                ):
                    self.assertIn(key, payload)

    def test_06_affect_v2_persona_teasing_negation_guard_and_appraisal(self):
        from app.services.affect_engine import apply_cognitive_appraisal

        t0 = 1_750_000_000.0
        # Custom persona gets neutral fallback without S;G teasing leakage
        custom_prof = get_persona_affect_profile("custom_ccv3_researcher")
        self.assertIsNone(custom_prof.get("teasing_re"))
        custom_st = default_affect_state(persona_id="custom_ccv3_researcher", now=t0)
        custom_upd = update_affect(custom_st, "Hey Christina, zombie assistant!", "neutral", now=t0 + 5.0)
        self.assertNotEqual(custom_upd["trajectory"][-1]["trigger"], "teasing")

        # Canonical persona reads teasingPatterns from persona JSON
        kurisu_prof = get_persona_affect_profile("amadeus_kurisu")
        self.assertIsNotNone(kurisu_prof.get("teasing_re"))
        kurisu_st = default_affect_state(persona_id="amadeus_kurisu", now=t0)
        kurisu_upd = update_affect(kurisu_st, "Ei Christina, minha assistente!", "annoyed", now=t0 + 5.0)
        self.assertEqual(kurisu_upd["trajectory"][-1]["trigger"], "teasing")

        # 4-language immediate negation guard prevents false empathy/hostile triggers
        for msg in (
            "Não estou triste nem cansado hoje.",
            "I'm not sad or anxious at all.",
            "全然悲しくないし疲れてないよ。",
            "我一点也不难过。",
        ):
            res = update_affect(kurisu_st, msg, "neutral", now=t0 + 10.0)
            self.assertNotEqual(res["trajectory"][-1]["trigger"], "empathy", msg)

        # apply_cognitive_appraisal: mood-only, acutePad/lastEmotion untouched, staleness 0/1/2 + post-reset noop
        appraisal = {"user_tone": "warm", "valence_delta": 0.35, "friction_delta": -0.1, "sincerity_check": "sincere"}
        full = apply_cognitive_appraisal(kurisu_st, appraisal, staleness_turns=0, captured_at=t0, now=t0 + 1.0)
        damp = apply_cognitive_appraisal(kurisu_st, appraisal, staleness_turns=1, captured_at=t0, now=t0 + 1.0)
        stale = apply_cognitive_appraisal(kurisu_st, appraisal, staleness_turns=2, captured_at=t0, now=t0 + 1.0)
        self.assertEqual(full["acutePad"], kurisu_st["acutePad"])
        self.assertEqual(full["lastEmotion"], kurisu_st["lastEmotion"])
        self.assertGreater(
            abs(full["moodPad"]["pleasure"] - kurisu_st["moodPad"]["pleasure"]),
            abs(damp["moodPad"]["pleasure"] - kurisu_st["moodPad"]["pleasure"]),
        )
        self.assertEqual(stale, kurisu_st)

        reset_st = dict(kurisu_st)
        reset_st["resetAt"] = t0 + 5.0
        post_reset = apply_cognitive_appraisal(reset_st, appraisal, staleness_turns=0, captured_at=t0, now=t0 + 6.0)
        self.assertEqual(post_reset, reset_st)


if __name__ == "__main__":
    unittest.main()
