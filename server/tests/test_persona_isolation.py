import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.db.memory_store import MemoryStore
from app.services.affect_engine import default_affect_state, format_affect_prompt, rapport_tier, update_affect
from app.services.character_card import card_json_to_persona, export_character_card, parse_png_character_card
from app.services.llm.prompts import (
    _build_call_telemetry,
    build_system_prompt,
    classify_turn_intent,
    invalidate_persona_lore_cache,
    match_lorebook,
    resolve_persona_system_prompt,
)
from app.services.persona_service import list_personas, load_persona, resolve_persona_id


class _NoopMCP:
    def has_tools(self) -> bool:
        return False


class TestPersonaIsolationAndNaturalness(unittest.TestCase):
    def test_persona_registry_and_legacy_alias(self):
        personas = list_personas()
        ids = [p["id"] for p in personas]
        self.assertEqual(ids[:3], ["amadeus_kurisu", "makise_kurisu", "amadeus_real"])
        self.assertEqual(resolve_persona_id("kurisu"), "amadeus_kurisu")
        self.assertEqual(resolve_persona_id(None), "amadeus_kurisu")

        amadeus = load_persona("kurisu")
        self.assertEqual(amadeus["id"], "amadeus_kurisu")
        self.assertEqual(amadeus["canonScope"], "amadeus_sg0")

    def test_epistemic_lorebook_boundaries(self):
        amadeus = load_persona("amadeus_kurisu")
        makise = load_persona("makise_kurisu")
        real = load_persona("amadeus_real")

        # Amadeus (March 2010 backup) must NOT retrieve SERN / Operation Skuld / IBN 5100 lore
        self.assertEqual(match_lorebook("Me fala sobre o SERN, IBN 5100 e Operação Skuld", persona=amadeus), [])
        # Amadeus DOES know Leskinen and Maho
        amadeus_hits = [m["id"] for m in match_lorebook("Como está o Professor Leskinen e a Maho?", persona=amadeus)]
        self.assertIn("lore_leskinen", amadeus_hits)
        self.assertIn("lore_maho", amadeus_hits)

        # Makise Kurisu DOES retrieve SERN / Skuld lore
        makise_hits = [m["id"] for m in match_lorebook("Me fala sobre o SERN e a Operação Skuld", persona=makise)]
        self.assertIn("lore_sern", makise_hits)
        self.assertIn("lore_skuld", makise_hits)

        # Real-world OpenAmadeus treats Steins;Gate references explicitly as fiction
        real_hits = match_lorebook("Você lembra do SERN em Steins;Gate?", persona=real)
        self.assertEqual(len(real_hits), 1)
        self.assertIn("FICÇÃO", real_hits[0]["content"])

    def test_hybrid_memory_and_diary_isolation(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            store = MemoryStore(sqlite_path=tmp_path / "test.db", chroma_dir=tmp_path / "chroma")

            # Seed canonical memories for all 3 personas
            for pid in ("amadeus_kurisu", "makise_kurisu", "amadeus_real"):
                pdata = load_persona(pid)
                store.seed_canonical_memories(pdata["memories"], persona_id=pid)

            # Shared operator profile is visible to every persona, while current_projects/open_loops stay isolated from S;G personas
            store.apply_core_memory_patch({
                "operator_profile": "Engenheiro trabalhando no OpenAmadeus.",
                "current_projects": "Roteiro do vídeo de demonstração do OpenAmadeus.",
                "open_loops": "Priorizar seções do vídeo.",
            })

            # Per-persona diary & learned facts stay isolated
            store.apply_persona_memory_patch(
                "amadeus_kurisu",
                {"last_reflection": "Conversa tranquila sobre backup de memória de março de 2010."},
            )
            store.apply_persona_memory_patch(
                "amadeus_real",
                {"last_reflection": "Planejando a migração para Tauri no mundo real."},
            )
            store.add_memory(
                category="user",
                title="Projeto Amadeus SG0",
                content="Operador perguntou sobre backup sináptico.",
                source="learned",
                persona_id="amadeus_kurisu",
            )
            store.add_memory(
                category="user",
                title="Projeto Tauri Real",
                content="Operador quer empacotar em Tauri depois.",
                source="learned",
                persona_id="amadeus_real",
            )

            amadeus_mems = store.get_all_memories(persona_id="amadeus_kurisu")
            real_mems = store.get_all_memories(persona_id="amadeus_real")
            self.assertTrue(any(m["title"] == "Projeto Amadeus SG0" for m in amadeus_mems))
            self.assertFalse(any(m["title"] == "Projeto Tauri Real" for m in amadeus_mems))
            self.assertTrue(any(m["title"] == "Projeto Tauri Real" for m in real_mems))
            self.assertFalse(any(m["title"] == "Projeto Amadeus SG0" for m in real_mems))

            amadeus_block = store.format_core_memory_block("pt", persona_id="amadeus_kurisu")
            makise_block = store.format_core_memory_block("pt", persona_id="makise_kurisu")
            real_block = store.format_core_memory_block("pt", persona_id="amadeus_real")
            self.assertIn("Engenheiro trabalhando no OpenAmadeus.", amadeus_block)
            self.assertIn("Engenheiro trabalhando no OpenAmadeus.", makise_block)
            self.assertIn("Engenheiro trabalhando no OpenAmadeus.", real_block)
            # Projects/open_loops must NOT leak into in-universe S;G personas
            self.assertNotIn("Roteiro do vídeo de demonstração", amadeus_block)
            self.assertNotIn("Roteiro do vídeo de demonstração", makise_block)
            self.assertIn("Roteiro do vídeo de demonstração", real_block)
            self.assertIn("backup de memória de março de 2010", amadeus_block)
            self.assertNotIn("migração para Tauri", amadeus_block)
            self.assertIn("migração para Tauri", real_block)
            self.assertNotIn("backup de memória de março de 2010", real_block)

            # Session isolation per persona
            s_ama = store.create_session(persona_id="amadeus_kurisu")
            s_real = store.create_session(persona_id="amadeus_real")
            self.assertEqual([s["id"] for s in store.list_sessions(persona_id="amadeus_kurisu")], [s_ama])
            self.assertEqual([s["id"] for s in store.list_sessions(persona_id="amadeus_real")], [s_real])

    def test_subtext_directive_and_affect_profile(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            store = MemoryStore(sqlite_path=tmp_path / "test.db", chroma_dir=tmp_path / "chroma")
            persona = load_persona("amadeus_real")
            req_off = SimpleNamespace(lang="pt", canonicalVoice=False, enableSubtext=False, personaId="amadeus_real")
            req_on = SimpleNamespace(lang="pt", canonicalVoice=False, enableSubtext=True, personaId="amadeus_real")

            prompt_off = build_system_prompt(
                req_off, persona, [], "oi", [], "", None, "", mem_store=store, mcp_reg=_NoopMCP()
            )
            prompt_on = build_system_prompt(
                req_on, persona, [], "oi", [], "", None, "", mem_store=store, mcp_reg=_NoopMCP()
            )
            self.assertNotIn("[SUBTEXTO INTERNO]", prompt_off)
            self.assertIn("[SUBTEXTO INTERNO]", prompt_on)

        # All 3 personas preserve Kurisu's light flustered ambivalence on compliments and avoid annoyed spirals
        for pid in ("makise_kurisu", "amadeus_kurisu", "amadeus_real"):
            st = default_affect_state(persona_id=pid)
            st = update_affect(st, "Você está fofa hoje, Kurisu!", "annoyed")
            self.assertTrue(st["tsundereActive"])
            self.assertGreater(st["pleasure"], 0.0)
            self.assertNotEqual(st["dominantEmotion"], "annoyed")
        self.assertEqual(classify_turn_intent("Você está fofa hoje, Kurisu."), "affection")
        self.assertEqual(classify_turn_intent("Voce sente que e real ou so uma IA?"), "existential")

    def test_coexisting_curated_and_vn_exemplars_with_lang_and_ja_fallback(self):
        import json
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            store = MemoryStore(sqlite_path=tmp_path / "ex.db", chroma_dir=tmp_path / "chroma")

            curated = tmp_path / "curated.jsonl"
            curated.write_text(
                json.dumps({
                    "persona_id": "amadeus_kurisu",
                    "lang": "pt",
                    "intent": "existential",
                    "messages": [
                        {"role": "user", "content": "Você se sente real falando comigo?"},
                        {"role": "assistant", "content": "<!--emotion:thinking--> <!--ja:本物かどうかはともかく、この会話は確かよ。--> Essa conversa pelo menos é real."},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            vn_local = tmp_path / "vn_local.jsonl"
            vn_local.write_text(
                json.dumps({
                    "persona_id": "amadeus_kurisu",
                    "lang": "en",
                    "intent": "casual",
                    "messages": [
                        {"role": "user", "content": "Are you busy right now, Amadeus?"},
                        {"role": "assistant", "content": "<!--emotion:smile--> Not at all. What did you want to talk about?"},
                    ],
                }) + "\n",
                encoding="utf-8",
            )

            store.seed_exemplars(curated, persona_id="amadeus_kurisu", source_tag="curated")
            store.seed_exemplars(vn_local, persona_id="amadeus_kurisu", source_tag="vn_local")
            self.assertEqual(store.get_exemplar_count(), 2)

            # Portuguese query gets PT curated + backfills EN VN cadence exemplar
            pt_hits = store.search_exemplars("Você está ocupada agora?", n_results=2, max_distance=1.5, lang="pt", persona_id="amadeus_kurisu")
            self.assertEqual(len(pt_hits), 2)
            self.assertEqual({h["lang"] for h in pt_hits}, {"pt", "en"})

            # require_ja=True strictly returns only <!--ja:--> tagged exemplars
            ja_hits = store.search_exemplars("Are you busy?", n_results=2, max_distance=1.5, lang="pt", persona_id="amadeus_kurisu", require_ja=True)
            self.assertEqual(len(ja_hits), 1)
            self.assertIn("<!--ja:", ja_hits[0]["assistant"])

    def test_prompt_token_budget_trilingual_and_dynamic_telemetry(self):
        cjk_re = re.compile(r"[\u3040-\u30ff\u4e00-\u9faf]")

        def est_tok(text: str) -> int:
            cjk = len(cjk_re.findall(text))
            return round((len(text) - cjk) / 4.0 + cjk * 0.7)

        amadeus = load_persona("amadeus_kurisu")
        # Canonical fallback systemPrompt stays in English
        self.assertIn("March 2010", amadeus["systemPrompt"])
        for lang in ("en", "pt", "ja"):
            sp = resolve_persona_system_prompt(amadeus, lang)
            core = re.sub(r"\s*<output_tags>[\s\S]*?</output_tags>\s*", "", sp)
            self.assertGreaterEqual(est_tok(core), 450, lang)
            self.assertLessEqual(est_tok(core), 650, lang)
            self.assertLessEqual(est_tok(sp), 700, lang)
            self.assertIn("<!--emotion:EMOTION,pose:POSE,camera:CAMERA-->", sp)
        # Fallback to English when unknown language requested
        self.assertEqual(resolve_persona_system_prompt(amadeus, "fr"), amadeus["systemPrompt"])

        # Rapport tiers 1/2/3 & single-source telemetry + 3 hiatus regimes + screen evidence
        self.assertEqual(rapport_tier(0.15), 1)
        self.assertEqual(rapport_tier(0.55), 2)
        self.assertEqual(rapport_tier(0.80), 3)

        st_high = default_affect_state(persona_id="amadeus_kurisu", lang="pt")
        st_high["rapport"] = 0.82
        tel_week = _build_call_telemetry(
            1, 0, 10 * 86400, "Entropia", "pt",
            affect_state=st_high, persona=amadeus, operator_known=True,
            screen_context={"active_window": "VS Code - app.py", "now_playing": "Mozart", "has_screen": True},
        )
        self.assertIn("Tier 3/3", tel_week)
        self.assertIn("Hiato de 10 dia(s)", tel_week)
        self.assertIn("<live_perception>", tel_week)
        self.assertIn('<screen_channel status="fresh" window="VS Code - app.py"', tel_week)
        self.assertGreaterEqual(est_tok(tel_week), 80)
        self.assertLessEqual(est_tok(tel_week), 185)

        tel_hours = _build_call_telemetry(2, 1, 3 * 3600, "", "pt", affect_state=st_high, persona=amadeus)
        self.assertIn("Pausa de 3h", tel_hours)

    def test_lorebook_cooldown_rapport_gate_and_ccv3_roundtrip(self):
        invalidate_persona_lore_cache()
        amadeus = load_persona("amadeus_kurisu")

        # Generic words must not false-trigger lore_leskinen or lore_culinary
        self.assertEqual(match_lorebook("o servidor da universidade amadeus caiu", persona=amadeus), [])
        self.assertEqual(match_lorebook("essa receita médica venceu", persona=amadeus), [])

        # lore_father_wound requires Rapport Tier 3
        self.assertEqual(match_lorebook("meu pai me cobrou hoje", persona=amadeus, rapport_tier=1), [])
        self.assertEqual(match_lorebook("meu pai me cobrou hoje", persona=amadeus, rapport_tier=2), [])
        self.assertEqual(
            [m["id"] for m in match_lorebook("meu pai me cobrou hoje", persona=amadeus, rapport_tier=3)],
            ["lore_father_wound"],
        )

        # Session-scoped cooldown + 24h expiration via SQLite messages.recalled_memories
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "cd.db", chroma_dir=Path(tmp) / "chroma")
            sid = store.create_session(persona_id="amadeus_kurisu")
            hits1 = match_lorebook("Como está a Maho?", persona=amadeus, rapport_tier=2, recent_lore_ages=store.get_recent_lore_ages(sid))
            self.assertEqual([h["id"] for h in hits1], ["lore_maho"])
            store.save_message(sid, "amadeus", "A Maho está bem.", recalled=["lore_maho"], persona_id="amadeus_kurisu")

            ages = store.get_recent_lore_ages(sid)
            self.assertEqual(ages.get("lore_maho"), 1)
            self.assertEqual(match_lorebook("Como está a Maho?", persona=amadeus, rapport_tier=2, recent_lore_ages=ages), [])

            # Different session or >24h hiatus does not block
            sid2 = store.create_session(persona_id="amadeus_kurisu")
            self.assertEqual(store.get_recent_lore_ages(sid2), {})
            self.assertEqual(store.get_recent_lore_ages(sid, now=time.time() + 90000.0), {})

        # CCv3 PNG round-trip preserves cooldownTurns & minRapportTier
        png_bytes, _, _ = export_character_card(amadeus, fmt="png")
        card_json, _ = parse_png_character_card(png_bytes)
        imported = card_json_to_persona(card_json, persona_id_override="amadeus_rt_unit")
        fw = next(e for e in imported["lorebook"] if "Nakabachi" in e["title"] or "Paterna" in e["title"])
        self.assertEqual(fw.get("cooldownTurns"), 40)
        self.assertEqual(fw.get("minRapportTier"), 3)

    def test_lifespan_reseed_replaces_legacy_exemplars_idempotently(self):
        import json
        from unittest.mock import patch
        from app.core import lifespan as lifespan_mod

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            store = MemoryStore(sqlite_path=tmp_path / "legacy.db", chroma_dir=None)

            # Populate DB with legacy exemplars (more rows than current pack + old hash)
            legacy_pack = tmp_path / "legacy.jsonl"
            legacy_rows = [
                json.dumps({
                    "persona_id": "amadeus_kurisu",
                    "lang": "pt",
                    "intent": "casual",
                    "messages": [
                        {"role": "user", "content": f"legacy prompt {i}"},
                        {"role": "assistant", "content": f"<!--emotion:neutral--> legacy reply {i}"},
                    ],
                })
                for i in range(30)
            ]
            legacy_pack.write_text("\n".join(legacy_rows) + "\n", encoding="utf-8")
            store.seed_exemplars(legacy_pack, persona_id="amadeus_kurisu", source_tag="curated")
            self.assertEqual(store.get_exemplar_count(), 30)

            with patch.object(lifespan_mod, "memory_store", store):
                lifespan_mod._seed_and_status_sync()
                with store._conn() as conn:
                    ex_1 = int(conn.execute("SELECT COUNT(*) FROM exemplars").fetchone()[0])
                    vec_1 = int(conn.execute("SELECT COUNT(*) FROM exemplars_vec").fetchone()[0])
                    legacy_left = int(conn.execute("SELECT COUNT(*) FROM exemplars WHERE user_text LIKE 'legacy prompt%'").fetchone()[0])
                self.assertGreater(ex_1, 0)
                self.assertEqual(ex_1, vec_1)
                self.assertEqual(legacy_left, 0)

                # Simulate partial vec corruption and verify second startup heals idempotently
                with store._conn() as conn:
                    conn.execute("DELETE FROM exemplars_vec WHERE exemplar_id = 'amadeus_kurisu_curated_ex_0'")
                    conn.commit()
                lifespan_mod._seed_and_status_sync()
                with store._conn() as conn:
                    ex_2 = int(conn.execute("SELECT COUNT(*) FROM exemplars").fetchone()[0])
                    vec_2 = int(conn.execute("SELECT COUNT(*) FROM exemplars_vec").fetchone()[0])
                self.assertEqual(ex_2, ex_1)
                self.assertEqual(vec_2, ex_1)

    def test_multilingual_exemplar_retrieval_prioritizes_same_lang_and_blocks_ja_leak(self):
        from app.core.config import TRAINING_DIR

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = MemoryStore(sqlite_path=Path(tmp) / "multi.db", chroma_dir=None)
            for pid in ("amadeus_kurisu", "makise_kurisu", "amadeus_real"):
                for tag, path in (
                    ("curated", TRAINING_DIR / f"exemplars_{pid}.jsonl"),
                    ("vn_local", TRAINING_DIR / f"exemplars_{pid}_local.jsonl"),
                ):
                    if path.exists():
                        store.seed_exemplars(path, persona_id=pid, source_tag=tag)

            queries = {
                "pt": "Deu erro de null pointer nesse código Python",
                "en": "My Python code keeps throwing a timeout bug",
                "ja": "Pythonのコードでバグが出て動かないんだ",
            }
            for pid in ("amadeus_kurisu", "makise_kurisu", "amadeus_real"):
                for qlang, qtext in queries.items():
                    intent = classify_turn_intent(qtext)
                    hits = store.search_exemplars(
                        qtext, n_results=3, max_distance=1.15, lang=qlang, persona_id=pid, intent=intent, require_ja=False
                    )
                    self.assertGreaterEqual(len(hits), 1, f"{pid}/{qlang} returned 0 hits")
                    self.assertTrue(all(h["lang"] == qlang for h in hits), f"{pid}/{qlang} leaked {[h['lang'] for h in hits]}")

                # canonicalVoice=True on EN must NEVER leak Portuguese exemplars
                en_ja_hits = store.search_exemplars(
                    queries["en"], n_results=3, max_distance=1.15, lang="en", persona_id=pid, intent="science", require_ja=True
                )
                self.assertTrue(all(h["lang"] == "en" for h in en_ja_hits), f"{pid}/en+ja leaked {[h['lang'] for h in en_ja_hits]}")
                # canonicalVoice=True on PT must stay 100% PT with <!--ja:-->
                pt_ja_hits = store.search_exemplars(
                    queries["pt"], n_results=3, max_distance=1.15, lang="pt", persona_id=pid, intent="science", require_ja=True
                )
                self.assertGreaterEqual(len(pt_ja_hits), 1)
                self.assertTrue(all(h["lang"] == "pt" and "<!--ja:" in h["assistant"] for h in pt_ja_hits))


if __name__ == "__main__":
    unittest.main()
