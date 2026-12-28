import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add server directory to sys.path
SERVER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER_DIR))

from fastapi.testclient import TestClient
from main import app
from app.db.memory_store import memory_store

class TestAmadeusBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._env_patch = patch.dict(
            os.environ,
            {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "OPENROUTER_API_KEY": ""},
            clear=False,
        )
        cls._env_patch.start()
        cls.client = TestClient(app)
        cls._initial_sessions = set(r["id"] for r in memory_store.list_sessions())

    @classmethod
    def tearDownClass(cls):
        cls._env_patch.stop()
        current_sessions = set(r["id"] for r in memory_store.list_sessions())
        created = current_sessions - cls._initial_sessions
        if created:
            with memory_store._conn() as conn:
                for sid in created:
                    conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                    conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
                conn.commit()

    def test_01_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "online")
        self.assertIn("AMADEUS OS", data.get("system", ""))
        self.assertIn("totalMemories", data)
        self.assertIn("totalSessions", data)

    def test_02_personas_endpoint(self):
        response = self.client.get("/api/personas/kurisu")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("id"), "amadeus_kurisu")
        self.assertIn("Amadeus", data.get("name", ""))
        self.assertIn("memories", data)

    def test_03_memories_crud(self):
        # 1. Create custom memory
        payload = {
            "title": "Teste Automatizado de Memória",
            "category": "research",
            "content": "Verificando persistência semântica no córtex modular.",
            "emotionalWeight": "Científico",
            "source": "custom"
        }
        res_create = self.client.post("/api/memories", json=payload)
        self.assertEqual(res_create.status_code, 200)
        created_data = res_create.json()
        memory_id = created_data.get("id")
        self.assertTrue(bool(memory_id))

        # 2. Get memories and verify it exists
        res_list = self.client.get("/api/memories")
        self.assertEqual(res_list.status_code, 200)
        memories = res_list.json()
        found = any(m["id"] == memory_id for m in memories)
        self.assertTrue(found)

        # 3. Delete memory
        res_delete = self.client.delete(f"/api/memories/{memory_id}")
        self.assertEqual(res_delete.status_code, 200)
        self.assertTrue(res_delete.json().get("ok"))

    def test_04_sessions_lifecycle(self):
        # 1. Create new session
        res_session = self.client.post("/api/sessions/new")
        self.assertEqual(res_session.status_code, 200)
        session_id = res_session.json().get("sessionId")
        self.assertTrue(bool(session_id))

        # 2. List sessions
        res_list = self.client.get("/api/sessions")
        self.assertEqual(res_list.status_code, 200)
        sessions = res_list.json()
        self.assertTrue(any(s["id"] == session_id for s in sessions))

        # 3. Check session messages initially empty
        res_msgs = self.client.get(f"/api/sessions/{session_id}/messages")
        self.assertEqual(res_msgs.status_code, 200)
        self.assertIsInstance(res_msgs.json(), list)

    def test_05_chat_offline_simulator_greetings(self):
        payload = {
            "message": "Olá Kurisu!",
            "personaId": "kurisu",
            "history": []
        }
        res = self.client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("Olá", data.get("response", ""))
        self.assertEqual(data.get("emotion"), "smile")
        self.assertEqual(data.get("model"), "Simulador Local (sqlite-vec + SQLite)")
        self.assertTrue(bool(data.get("sessionId")))

    def test_06_chat_offline_simulator_easter_egg(self):
        payload = {
            "message": "Nullpo!",
            "personaId": "kurisu"
        }
        res = self.client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("Gah!", data.get("response", ""))
        self.assertIn(data.get("emotion"), ("blushing", "flustered"))

    def test_07_chat_offline_simulator_science(self):
        payload = {
            "message": "Você acha viável construir uma máquina de viagem no tempo?",
            "personaId": "kurisu"
        }
        res = self.client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data.get("emotion"), "thinking")
        self.assertIn("viola", data.get("response", ""))

    def test_08_backward_compatibility_root_routes(self):
        # Verify routes mounted without /api prefix also respond identically
        res_health = self.client.get("/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.json().get("status"), "online")

    def test_10_emotion_service_rules(self):
        from app.services.emotion_service import parse_tags
        # Compliment / blushing test
        clean, emotion, _ = parse_tags("O-obrigada pelo elogio... você é gentil demais.", user_message="Você é muito fofa e bonita!")
        self.assertEqual(emotion, "flustered")

        # Cockroach test
        clean_c, emotion_c, _ = parse_tags("Tem uma barata no chão!", user_message="Olha aquela barata voadora!")
        self.assertEqual(emotion_c, "desperate")

        # Stuttering detection in assistant text
        clean_s, emotion_s, _ = parse_tags("N-não é como se eu quisesse isso!")
        self.assertEqual(emotion_s, "flustered")

    def test_11_offline_simulator_no_baka_and_cockroach(self):
        # Cockroach panic test
        payload = {
            "message": "Socorro, tem uma barata enorme vindo aqui!",
            "personaId": "kurisu"
        }
        res = self.client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data.get("emotion"), "desperate")
        self.assertTrue(any(w in data.get("response", "").lower() for w in ["barata", "mata", "tire"]))

        # Ensure no "baka" exists across offline simulator responses
        from app.services.offline_simulator import offline_simulator
        sample_triggers = [
            "Olá", "Nullpo", "Dr Pepper", "Garfo", "Barata", "Okabe", 
            "Christina", "Divergência", "Promessa", "Você é linda", "Sorria", "Brava"
        ]
        for trig in sample_triggers:
            resp, emo, _ = offline_simulator(trig, {"name": "Makise Kurisu"}, [])
            self.assertNotIn("baka", resp.lower(), f"Found 'baka' in trigger '{trig}': {resp}")

    def test_12_anti_repetition_sanitizer(self):
        from app.services.emotion_service import sanitize_repetitive_openers, parse_tags
        # 1. Direct sanitizer check
        t1 = "Não me entenda mal, mas ver você assim me incomoda..."
        self.assertEqual(sanitize_repetitive_openers(t1), "Ver você assim me incomoda...")

        t2 = "N-não me entenda mal! Confiança cega não substitui testes."
        self.assertEqual(sanitize_repetitive_openers(t2), "Confiança cega não substitui testes.")

        t3 = "Não me entenda mal: eu gosto de ciência de verdade."
        self.assertEqual(sanitize_repetitive_openers(t3), "Eu gosto de ciência de verdade.")

        # 2. Check within parse_tags with emotion
        raw_msg = "Não me entenda mal, mas mexer nas minhas sinapses é perigoso! <!--emotion:tsundere-->"
        clean_text, emo, _ = parse_tags(raw_msg)
        self.assertEqual(clean_text, "Mexer nas minhas sinapses é perigoso!")
        self.assertEqual(emo, "tsundere")

    def test_13_canonical_physical_appearance(self):
        # 1. Offline Simulator physical description
        payload = {
            "message": "Pode descrever sua aparência física, trate isso como um debugging",
            "personaId": "kurisu"
        }
        res = self.client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        resp = data.get("response", "").lower()
        self.assertIn("1,65", resp)
        self.assertIn("ruivo", resp)
        self.assertIn("violeta", resp)

        # 2. Check persona appearance memory exists on default persona (amadeus_kurisu)
        res_p = self.client.get("/api/personas/kurisu")
        self.assertEqual(res_p.status_code, 200)
        mems = res_p.json().get("memories", [])
        app_mem = next((m for m in mems if m.get("id") in ("ama_mem_11", "mk_mem_16", "mem_36")), None)
        self.assertIsNotNone(app_mem)
        self.assertIn("1,65", app_mem.get("content", "").lower())

    def test_14_directive_parser_and_comment_isolation(self):
        from app.services.emotion_service import parse_tags, infer_pose_and_camera

        # 1. Composite directive tag: emotion, pose, camera in a single tag
        composite_raw = "Não faça perguntas tão óbvias! <!--emotion:tsundere,pose:crossed_arms,camera:medium-->"
        clean, emo, _ = parse_tags(composite_raw)
        pose, cam = infer_pose_and_camera(composite_raw, emo)
        self.assertEqual(clean, "Não faça perguntas tão óbvias!")
        self.assertEqual(emo, "tsundere")
        self.assertEqual(pose, "crossed_arms")
        self.assertEqual(cam, "medium")

        # 2. Separate directive tags
        separate_raw = "Aqui estão os dados. <!--emotion:analytical--> <!--pose:crossed_arms--> <!--camera:closeup-->"
        clean_sep, emo_sep, _ = parse_tags(separate_raw)
        pose_sep, cam_sep = infer_pose_and_camera(separate_raw, emo_sep)
        self.assertEqual(clean_sep, "Aqui estão os dados.")
        self.assertEqual(emo_sep, "analytical")
        self.assertEqual(pose_sep, "crossed_arms")
        self.assertEqual(cam_sep, "closeup")

        # 3. Natural dialogue mentioning camera: or pose: outside comments
        natural_raw = "Minha camera: Sony HD. Qual sua pose: braços cruzados?"
        clean_nat, emo_nat, _ = parse_tags(natural_raw)
        pose_nat, cam_nat = infer_pose_and_camera(natural_raw, emo_nat)
        self.assertEqual(clean_nat, "Minha camera: Sony HD. Qual sua pose: braços cruzados?")
        self.assertEqual(pose_nat, "default")
        self.assertEqual(cam_nat, "closeup")

        # 4. Context-aware user_message evaluation without NameError
        clean_user, emo_user, _ = parse_tags("Entendido.", user_message="Você é muito linda!")
        self.assertEqual(emo_user, "flustered")

        # 5. Canonical SC3 surprise and sadness emotion parsing
        clean_surp, emo_surp, _ = parse_tags("O quê?! Isso não faz sentido!", user_message="Você viu aquela máquina?")
        self.assertEqual(emo_surp, "surprised")

        clean_sad, emo_sad, _ = parse_tags("Não posso aceitar esse desfecho...", user_message="A Mayuri se foi...")
        self.assertEqual(emo_sad, "sad")

    def test_15_tag_instructions_and_exemplars_dataset(self):
        import json
        from app.core.config import PERSONAS_DIR, TRAINING_DIR
        from app.services.emotion_service import parse_tags, infer_pose_and_camera

        # 1. Verify kurisu.json prompt has updated tag instructions
        kurisu_file = PERSONAS_DIR / "kurisu.json"
        with open(kurisu_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        prompt = data.get("systemPrompt", "")
        self.assertIn("analytical", prompt)
        self.assertIn("disdain", prompt)
        self.assertIn("<!--emotion:EMOTION,pose:POSE,camera:CAMERA-->", prompt)

        # 2. Verify dataset contains at least 86 lines and includes pose/camera exemplars
        ds_file = TRAINING_DIR / "kurisu_finetuning_dataset_enhanced.jsonl"
        with open(ds_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        self.assertGreaterEqual(len(lines), 86)

        # Check that composite tag is properly parsed
        comp_sample = "As sinapses não armazenam apenas dados brutos... <!--emotion:analytical,pose:crossed_arms,camera:closeup-->"
        c_text, emo, _ = parse_tags(comp_sample)
        pose, cam = infer_pose_and_camera(comp_sample, emo)
        self.assertEqual(emo, "analytical")
        self.assertEqual(pose, "crossed_arms")
        self.assertEqual(cam, "closeup")

    def test_16_naturalness_poses_trilingual_and_lead_expression(self):
        import json
        from app.core.config import TRAINING_DIR
        from app.services.emotion_service import parse_tags, infer_pose_and_camera, infer_lead_expression
        from app.services.voice_service import clean_text_for_tts

        # 1. Organic Pose E (crossed_arms) and Camera JM (medium) inference without explicit pose/camera tag
        raw_analytical = "Do ponto de vista termodinâmico, enviar matéria ao passado criaria paradoxos causais. <!--emotion:analytical-->"
        clean_a, emo_a, _ = parse_tags(raw_analytical)
        pose_a, cam_a = infer_pose_and_camera(raw_analytical, emo_a, clean_text=clean_a)
        self.assertEqual(emo_a, "analytical")
        self.assertEqual(pose_a, "crossed_arms")
        self.assertEqual(cam_a, "medium")

        # 2. Organic Pose F (backview) and Camera JS (full) on nickname offense + turning away
        raw_back = "Humpf! Vou ignorar você e virar de costas se continuar me chamando assim! <!--emotion:annoyed-->"
        clean_b, emo_b, _ = parse_tags(raw_back, user_message="Ei Christina!")
        pose_b, cam_b = infer_pose_and_camera(raw_back, emo_b, user_message="Ei Christina!", clean_text=clean_b)
        self.assertEqual(pose_b, "backview")
        self.assertEqual(cam_b, "full")

        # 3. Trilingual user triggers (JA / EN / PT)
        _, emo_ja_bug, _ = parse_tags("Kyaa!", user_message="ゴキブリがいるよ！")
        self.assertEqual(emo_ja_bug, "desperate")
        _, emo_ja_nullpo, _ = parse_tags("Gah!", user_message="ぬるぽ")
        self.assertEqual(emo_ja_nullpo, "surprised")
        _, emo_en_nick, _ = parse_tags("Stop calling me that.", user_message="Hey Assistant Christina")
        self.assertEqual(emo_en_nick, "annoyed")

        # 4. 2-Beat lead expression inference (semantic shock -> blushing & multi-tag)
        raw_blush = "O quê?! E-eu só fiz café porque sobrou pó na cafeteira do laboratório! Não me entenda mal! <!--emotion:blushing,pose:crossed_arms,camera:closeup-->"
        clean_bl, emo_bl, _ = parse_tags(raw_blush)
        pose_bl, _ = infer_pose_and_camera(raw_blush, emo_bl, clean_text=clean_bl)
        lead_emo, lead_pose = infer_lead_expression(raw_blush, clean_bl, emo_bl, pose_bl)
        self.assertEqual(lead_emo, "surprised")
        self.assertEqual(lead_pose, "default")

        raw_two_tags = "<!--emotion:surprised,pose:default--> Francamente, você me assustou! <!--emotion:annoyed,pose:crossed_arms-->"
        clean_tt, emo_tt, _ = parse_tags(raw_two_tags)
        pose_tt, _ = infer_pose_and_camera(raw_two_tags, emo_tt, clean_text=clean_tt)
        lead_emo_tt, lead_pose_tt = infer_lead_expression(raw_two_tags, clean_tt, emo_tt, pose_tt)
        self.assertEqual(lead_emo_tt, "surprised")
        self.assertEqual(emo_tt, "annoyed")
        self.assertEqual(pose_tt, "crossed_arms")

        # 5. Language-aware TTS cleaner (PT converts '!' -> '.' and strips 'Hmm', JA preserves '!')
        pt_tts = clean_text_for_tts("Hmm, relatório concluído!", lang="pt")
        self.assertEqual(pt_tts, "Relatório concluído.")
        ja_tts = clean_text_for_tts("クリスティーナって呼ぶな!", lang="ja")
        self.assertIn("!", ja_tts)

        # 6. Verify all trilingual exemplars have pose:, camera:, valid lang, and zero 4th-wall breaks
        ds_file = TRAINING_DIR / "kurisu_finetuning_dataset_enhanced.jsonl"
        with open(ds_file, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertGreaterEqual(len(rows), 100)
        langs_seen = set()
        for row in rows:
            lang = row.get("lang")
            self.assertIn(lang, {"pt", "en", "ja"})
            langs_seen.add(lang)
            assistant_txt = row["messages"][-1]["content"]
            self.assertIn("pose:", assistant_txt)
            self.assertIn("camera:", assistant_txt)
            self.assertNotIn("No universo de STEINS;GATE", assistant_txt)
        self.assertEqual(langs_seen, {"pt", "en", "ja"})

    def test_17_temporal_hiatus_and_autonomous_system_events(self):
        from app.services.llm.orchestrator import _build_call_telemetry, _offline_system_event_reply
        from app.db.memory_store import memory_store

        # 1. Telemetry formats multi-day hiatus and prior session topic
        tel = _build_call_telemetry(
            turn_count=1,
            learned_count=2,
            gap_seconds=4 * 86400,
            last_session_topic="Debate sobre buracos negros de Kerr e código Python.",
        )
        self.assertIn("Hiato de 4 dia(s)", tel)
        self.assertIn("FIO DA ÚLTIMA CONVERSA", tel)
        self.assertIn("buracos negros de Kerr", tel)

        # 2. Offline autonomous event replies reference prior topic and mid-call context
        greet_txt, greet_emo = _offline_system_event_reply("call_greeting", [], 3 * 86400, "Teste de CUDA")
        self.assertIn("3 dia(s)", greet_txt)
        self.assertIn(greet_emo, ("smile", "annoyed"))

        idle1_txt, idle1_emo = _offline_system_event_reply(
            "idle_stage_1",
            [{"role": "user", "content": "Como funcionam os tensores no PyTorch?"}],
            120,
            "",
        )
        self.assertIn("tensores no PyTorch", idle1_txt)
        self.assertEqual(idle1_emo, "thinking")

        # 3. Verify systemEvent in handle_chat does NOT save fake user message in SQLite
        import asyncio
        from unittest.mock import patch
        from app.schemas.chat import ChatRequest
        import app.services.llm.orchestrator as orch_mod

        sess_id = memory_store.create_session()
        try:
            with patch.object(memory_store, "search_memories", return_value=[]):
                resp = asyncio.run(
                    orch_mod.orchestrator.handle_chat(
                        ChatRequest(
                            message="[SILENCIO]",
                            sessionId=sess_id,
                            personaId="kurisu",
                            systemEvent="idle_stage_2",
                        )
                    )
                )
            self.assertIn(resp.pose, ("default", "crossed_arms"))
            msgs = memory_store.get_session_messages(sess_id)
            self.assertEqual(len(msgs), 1)
            self.assertEqual(msgs[0]["sender"], "amadeus")
        finally:
            memory_store.delete_session(sess_id)

    def test_18_security_path_traversal_and_env_key_resolution(self):
        from fastapi import HTTPException
        from app.services.persona_service import load_persona
        from app.services.llm.orchestrator import _resolve_api_key
        from app.schemas.chat import ChatRequest

        with self.assertRaises(HTTPException) as ctx:
            load_persona("../../package")
        self.assertEqual(ctx.exception.status_code, 400)

        res = self.client.get("/api/personas/..%2F..%2Fpackage")
        self.assertIn(res.status_code, (400, 404))

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_env_key_test"}, clear=False):
            self.assertEqual(_resolve_api_key(ChatRequest(message="hi")), "gsk_env_key_test")
            self.assertEqual(
                _resolve_api_key(ChatRequest(message="hi", selectedModel="offline")),
                "",
            )
            self.assertEqual(
                _resolve_api_key(ChatRequest(message="hi", apiKey="gsk_req_key")),
                "gsk_req_key",
            )

    def test_19_health_reports_configured_providers_without_leaking_keys(self):
        cases = [
            (
                {"GROQ_API_KEY": "gsk_secret", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "AIza_secret"},
                {"groq": True, "openrouter": False, "gemini": True},
                "groq",
            ),
            (
                {"GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": "AIza_secret"},
                {"groq": False, "openrouter": False, "gemini": True},
                "gemini",
            ),
            (
                {"GROQ_API_KEY": "", "OPENROUTER_API_KEY": "", "GEMINI_API_KEY": ""},
                {"groq": False, "openrouter": False, "gemini": False},
                "offline",
            ),
        ]
        for env_vals, expected_flags, expected_active in cases:
            with patch.dict(os.environ, env_vals, clear=False):
                res = self.client.get("/api/health")
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body.get("configuredProviders"), expected_flags)
                self.assertEqual(body.get("activeLlmProvider"), expected_active)
                serialized = res.text
                self.assertNotIn("gsk_secret", serialized)
                self.assertNotIn("AIza_secret", serialized)

    def test_20_clear_learned_memories_delete_session_and_voice_endpoints(self):
        import tempfile
        from app.db.memory_store import MemoryStore

        # 1. DELETE /api/memories clears learned memories cleanly in an isolated MemoryStore
        with tempfile.TemporaryDirectory(prefix="amadeus_del_mem_", ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_store = MemoryStore(
                sqlite_path=tmp_path / "amadeus.db",
                chroma_dir=tmp_path / "chroma",
                embedding_fn=memory_store.embedding_fn,
            )
            tmp_store.add_memory("user", "Nota aprendida", "Operador prefere café preto.", source="learned")
            with patch("app.api.v1.endpoints.memory.memory_store", tmp_store):
                res_clr = self.client.delete("/api/memories")
                self.assertEqual(res_clr.status_code, 200)
                clr_body = res_clr.json()
                self.assertTrue(clr_body["ok"])
                self.assertGreaterEqual(clr_body["deletedCount"], 1)
                self.assertEqual([m for m in tmp_store.get_all_memories() if m.get("source") == "learned"], [])

        # 2. DELETE /api/sessions/{session_id} deletes both messages and session row
        created = self.client.post("/api/sessions/new")
        self.assertEqual(created.status_code, 200)
        sid = created.json()["sessionId"]
        res_del_sess = self.client.delete(f"/api/sessions/{sid}")
        self.assertEqual(res_del_sess.status_code, 200)
        self.assertEqual(res_del_sess.json(), {"ok": True, "deleted": sid})
        self.assertFalse(any(s["id"] == sid for s in self.client.get("/api/sessions").json()))

        # 3. GET /api/voice/models & POST /api/voice/ping
        models_res = self.client.get("/api/voice/models")
        self.assertEqual(models_res.status_code, 200)
        self.assertIsInstance(models_res.json().get("rvc_models"), list)

        with patch("app.api.v1.endpoints.voice.QwenTTSManager.ping_worker", return_value={
            "status": "ready",
            "mode": "remote",
            "target_url": "https://example.trycloudflare.com",
            "model_loaded": True,
            "ping_ms": 12.0,
        }):
            ping_res = self.client.post("/api/voice/ping", json={"remote_url": "https://example.trycloudflare.com"})
            self.assertEqual(ping_res.status_code, 200)
            self.assertEqual(ping_res.json()["status"], "ready")

    def test_21_memory_value_error_400_and_persona_dir_404(self):
        import tempfile
        from fastapi import HTTPException
        from app.services.persona_service import load_persona

        # ValueError from memory_store maps cleanly to HTTP 400
        with patch("app.api.v1.endpoints.memory.memory_store.apply_core_memory_patch", side_effect=ValueError("bad block")):
            res_core = self.client.put("/api/core-memory", json={"human": "test"})
            self.assertEqual(res_core.status_code, 400)
            self.assertIn("bad block", res_core.json()["detail"])

        with patch("app.api.v1.endpoints.memory.memory_store.add_memory", side_effect=ValueError("bad memory")):
            res_mem = self.client.post("/api/memories", json={"category": "user", "title": "t", "content": "c"})
            self.assertEqual(res_mem.status_code, 400)
            self.assertIn("bad memory", res_mem.json()["detail"])

        # Directory named "<id>.json" returns 404 rather than unhandled IsADirectoryError/PermissionError
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_persona = Path(tmpdir) / "dir_test.json"
            dir_persona.mkdir()
            with patch("app.services.persona_service.PERSONAS_DIR", Path(tmpdir)):
                with self.assertRaises(HTTPException) as ctx:
                    load_persona("dir_test")
                self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()


