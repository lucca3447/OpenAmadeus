import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.db.memory_store import MemoryStore
from app.services.affect_engine import default_affect_state, format_affect_prompt, update_affect
from app.services.llm.prompts import build_system_prompt, classify_turn_intent, match_lorebook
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

            req_en_jp = SimpleNamespace(lang="en", canonicalVoice=True, enableSubtext=False, personaId="amadeus_kurisu")
            prompt_en_jp = build_system_prompt(
                req_en_jp, load_persona("amadeus_kurisu"), [], "Just testing you", [], "", None, "", mem_store=store, mcp_reg=_NoopMCP()
            )
            self.assertIn("[JAPANESE VOICE + ENGLISH SUBTITLES MODE]", prompt_en_jp)
            self.assertIn("[OUTPUT LANGUAGE LOCK]", prompt_en_jp)
            self.assertNotIn("Faz sentido visto por esse ângulo", prompt_en_jp)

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
            self.assertEqual(store.exemplars_collection.count(), 2)

            # Portuguese query gets PT curated + backfills EN VN cadence exemplar
            pt_hits = store.search_exemplars("Você está ocupada agora?", n_results=2, max_distance=1.5, lang="pt", persona_id="amadeus_kurisu")
            self.assertEqual(len(pt_hits), 2)
            self.assertEqual({h["lang"] for h in pt_hits}, {"pt", "en"})

            # require_ja=True strictly returns only <!--ja:--> tagged exemplars
            ja_hits = store.search_exemplars("Are you busy?", n_results=2, max_distance=1.5, lang="pt", persona_id="amadeus_kurisu", require_ja=True)
            self.assertEqual(len(ja_hits), 1)
            self.assertIn("<!--ja:", ja_hits[0]["assistant"])


if __name__ == "__main__":
    unittest.main()
