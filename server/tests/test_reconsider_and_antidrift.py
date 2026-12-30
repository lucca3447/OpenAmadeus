import asyncio
import hashlib
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence
from unittest.mock import patch

import numpy as np

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.config import EMBEDDING_DIM
from app.db.hybrid_search import PrefetchedRagBundle
from app.db.memory_store import MemoryStore
from app.schemas.chat import ChatRequest
from app.schemas.cognitive import DriftAuditResult
from app.services.cognitive_worker import (
    ANTI_DRIFT_AUDIT_INTERVAL_TURNS,
    CognitiveWorker,
    get_anti_drift_audit_interval,
)
from app.services.llm.background import BackgroundResult
from app.services.llm.orchestrator import LLMOrchestrator
from app.services.llm.prompts import build_system_prompt, build_zone3_tail
from app.services.llm.reconsider_gate import (
    VISIBILITY_ASK_FIRST,
    VISIBILITY_IGNORE,
    VISIBILITY_SCOPED_EXPLICIT,
    VISIBILITY_SCOPED_IMPLICIT,
    evaluate_reconsider_gate,
)


class _StubEmbedder:
    dim = EMBEDDING_DIM
    model_id = "all-minilm-l6-v2"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            digest = hashlib.sha256(str(t).encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
            out.append(v / (float(np.linalg.norm(v)) or 1.0))
        return np.stack(out, axis=0) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


class _NoopMCP:
    def has_tools(self):
        return False

    def get_tools_prompt_section(self, *_a, **_kw):
        return ""


class TestReconsiderAndAntiDrift(unittest.TestCase):
    def test_01_reconsider_gate_5_checks_and_4_modes(self):
        now = 1_750_000_000.0
        candidates = [
            # Check 1a: expired valid_to -> Ignore
            {
                "id": "m_expired",
                "title": "Projeto Antigo",
                "content": "Usava ChromaDB antes da migracao.",
                "valid_from": now - 1000.0,
                "valid_to": now - 10.0,
                "closure_state": "open",
                "memory_type": "semantic",
                "rrfScore": 0.03,
            },
            # Check 1b: future valid_from -> Ignore
            {
                "id": "m_future",
                "title": "Evento Futuro",
                "content": "Viagem agendada para o proximo mes.",
                "valid_from": now + 3600.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "semantic",
                "rrfScore": 0.03,
            },
            # Check 2a: closure_state='closed' -> hard Ignore (never leaks)
            {
                "id": "m_closed",
                "title": "Assunto Encerrado",
                "content": "Detalhe privado que o operador pediu para nunca mencionar sobre o projeto.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "closed",
                "memory_type": "semantic",
                "rrfScore": 0.04,
            },
            # Check 2b: sensitive_ask_first -> Ask-First without opening cue
            {
                "id": "m_sensitive",
                "title": "Luto Familiar",
                "content": "Perda recente de um parente proximo mencionada no projeto.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "sensitive_ask_first",
                "memory_type": "episodic",
                "rrfScore": 0.025,
            },
            # Check 3a: redundant with Core Memory -> Ignore
            {
                "id": "m_dup_core",
                "title": "Stack Principal",
                "content": "Desenvolve OpenAmadeus em Python e React todos os dias.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "semantic",
                "rrfScore": 0.03,
            },
            # Check 3b: redundant with last 2 turns -> Ignore
            {
                "id": "m_dup_recent",
                "title": "Cafe Espresso",
                "content": "Acabou de preparar cafe espresso duplo sem acucar.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "episodic",
                "rrfScore": 0.03,
            },
            # Check 4: insufficient justification -> Ignore
            {
                "id": "m_weak_noise",
                "title": "Nota Aleatoria",
                "content": "Comprou lapis azul na papelaria.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "semantic",
                "rrfScore": 0.002,
                "ppr_score": 0.0,
                "distance": 1.6,
            },
            # Check 5a: persona mismatch -> Ignore
            {
                "id": "m_other_persona",
                "persona_id": "amadeus_real",
                "title": "Nota Outra Persona",
                "content": "Discussao sobre projeto em outra persona.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "semantic",
                "rrfScore": 0.03,
            },
            # Check 5b: opinion -> Scoped-Implicit
            {
                "id": "m_opinion",
                "title": "Estilo de Debate",
                "content": "Prefere criticas tecnicas diretas sobre o projeto sem rodeios.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "opinion",
                "rrfScore": 0.025,
            },
            # Check 5c: direct semantic -> Scoped-Explicit
            {
                "id": "m_explicit",
                "title": "Arquitetura Projeto",
                "content": "O projeto usa SQLite WAL com indice CSR e Personalized PageRank.",
                "valid_from": now - 100.0,
                "valid_to": None,
                "closure_state": "open",
                "memory_type": "semantic",
                "confidence": 0.92,
                "rrfScore": 0.032,
            },
        ]

        core_snap = {
            "current_projects": {"content": "Desenvolve OpenAmadeus em Python e React todos os dias."},
        }
        history = [
            {"role": "user", "content": "Acabei de preparar um cafe espresso duplo sem acucar."},
            {"role": "assistant", "content": "Cafe espresso duplo e otimo para manter o foco."},
        ]

        audited = evaluate_reconsider_gate(
            candidates,
            query="Como esta a arquitetura do projeto e o luto?",
            persona_id="amadeus_kurisu",
            core_memory_snapshot=core_snap,
            history_turns=history,
            now=now,
            include_ignored=True,
        )
        by_id = {m["id"]: (m["visibility_mode"], m["reconsider_reason"]) for m in audited}

        self.assertEqual(by_id["m_expired"], (VISIBILITY_IGNORE, "expired_valid_to"))
        self.assertEqual(by_id["m_future"], (VISIBILITY_IGNORE, "future_valid_from"))
        self.assertEqual(by_id["m_closed"], (VISIBILITY_IGNORE, "closure_closed"))
        self.assertEqual(by_id["m_sensitive"], (VISIBILITY_ASK_FIRST, "closure_sensitive_ask_first"))
        self.assertEqual(by_id["m_dup_core"], (VISIBILITY_IGNORE, "redundant_core_memory"))
        self.assertEqual(by_id["m_dup_recent"], (VISIBILITY_IGNORE, "redundant_recent_turns"))
        self.assertEqual(by_id["m_weak_noise"], (VISIBILITY_IGNORE, "insufficient_justification"))
        self.assertEqual(by_id["m_other_persona"], (VISIBILITY_IGNORE, "persona_scope_mismatch"))
        self.assertEqual(by_id["m_opinion"], (VISIBILITY_SCOPED_IMPLICIT, "opinion_implicit"))
        self.assertEqual(by_id["m_explicit"], (VISIBILITY_SCOPED_EXPLICIT, "direct_scoped_explicit"))

        # Default (include_ignored=False) drops all Ignore items
        kept = evaluate_reconsider_gate(
            candidates,
            query="Como esta a arquitetura do projeto e o luto?",
            persona_id="amadeus_kurisu",
            core_memory_snapshot=core_snap,
            history_turns=history,
            now=now,
        )
        self.assertEqual({m["id"] for m in kept}, {"m_sensitive", "m_opinion", "m_explicit"})

        # Explicit user opening cue promotes sensitive_ask_first -> Scoped-Explicit
        opened = evaluate_reconsider_gate(
            [candidates[3]],
            query="Pode falar sobre o luto familiar agora, estou pronto.",
            persona_id="amadeus_kurisu",
            now=now,
        )
        self.assertEqual(opened[0]["visibility_mode"], VISIBILITY_SCOPED_EXPLICIT)
        self.assertEqual(opened[0]["reconsider_reason"], "sensitive_opened_by_user")

    def test_02_orchestrator_and_zone3_enforce_reconsider_on_prefetched_rag(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())

            closed_mem = store.add_memory(
                category="user",
                title="Segredo Fechado",
                content="Nunca citar a senha antiga do servidor alfa.",
                source="learned",
                memory_type="semantic",
                closure_state="closed",
                persona_id="amadeus_kurisu",
            )
            ask_mem = store.add_memory(
                category="anecdote",
                title="Hospital Primavera",
                content="Internacao delicada ocorrida na primavera passada.",
                source="learned",
                memory_type="episodic",
                closure_state="sensitive_ask_first",
                persona_id="amadeus_kurisu",
            )
            opinion_mem = store.add_memory(
                category="relationship",
                title="Preferencia Rigor",
                content="Operador valoriza respostas objetivas sobre servidores.",
                source="learned",
                memory_type="opinion",
                closure_state="open",
                persona_id="amadeus_kurisu",
            )
            explicit_mem = store.add_memory(
                category="user",
                title="Servidor Alfa",
                content="Servidor alfa roda Ubuntu LTS com Nginx.",
                source="learned",
                memory_type="semantic",
                closure_state="open",
                persona_id="amadeus_kurisu",
            )

            # get_learned_context must also never leak closure_state='closed'
            learned_ctx = store.get_learned_context("servidor alfa", persona_id="amadeus_kurisu")
            self.assertNotIn(closed_mem["id"], {m["id"] for m in learned_ctx})

            # Simulate prefetched RAG bundle carrying all 4 memories (including closed!)
            query = "Como configuramos o servidor alfa na primavera?"
            bundle = PrefetchedRagBundle(
                query=query,
                persona_id="amadeus_kurisu",
                lang="pt",
                memories=[
                    {**closed_mem, "closure_state": "closed", "memory_type": "semantic", "rrfScore": 0.04},
                    {**ask_mem, "closure_state": "sensitive_ask_first", "memory_type": "episodic", "rrfScore": 0.03},
                    {**opinion_mem, "closure_state": "open", "memory_type": "opinion", "rrfScore": 0.025},
                    {**explicit_mem, "closure_state": "open", "memory_type": "semantic", "rrfScore": 0.035},
                ],
                exemplars=[],
                created_at=time.monotonic(),
                model_id=store.get_embedding_model_id(),
            )
            store.apply_core_memory_patch({"operator_profile": "Engenheiro de sistemas Linux."})

            import app.services.llm.orchestrator as orch_mod

            orch = LLMOrchestrator()
            req = ChatRequest(message=query, personaId="amadeus_kurisu", lang="pt")
            with patch.object(orch_mod, "memory_store", store), patch.object(orch_mod, "mcp_registry", _NoopMCP()):
                ctx, system_prompt = orch._prepare_turn_context(req, build_prompt=True, prefetched_rag=bundle)

            recalled_ids = ctx[8]
            eff_prompt = ctx[11]
            self.assertNotIn(closed_mem["id"], recalled_ids)
            self.assertNotIn("Segredo Fechado", eff_prompt)
            self.assertNotIn("Segredo Fechado", system_prompt or "")
            self.assertIn(explicit_mem["id"], recalled_ids)
            self.assertIn(opinion_mem["id"], recalled_ids)
            self.assertIn(ask_mem["id"], recalled_ids)

            self.assertIn("[FATOS APRENDIDOS SOBRE O OPERADOR", eff_prompt)
            self.assertIn("Servidor alfa roda Ubuntu LTS", eff_prompt)
            self.assertIn("[CONTEXTO IMPLÍCITO", eff_prompt)
            self.assertIn("Preferencia Rigor", eff_prompt)
            self.assertIn("[MEMÓRIA SENSÍVEL — PEDIR PERMISSÃO", eff_prompt)
            self.assertIn("Hospital Primavera", eff_prompt)

    def test_03_anti_drift_auditor_schedule_detection_and_clearing(self):
        self.assertEqual(ANTI_DRIFT_AUDIT_INTERVAL_TURNS, 10)
        with patch.dict(os.environ, {"AMADEUS_ANTI_DRIFT_INTERVAL_TURNS": "5"}):
            self.assertEqual(get_anti_drift_audit_interval(), 8)
        with patch.dict(os.environ, {"AMADEUS_ANTI_DRIFT_INTERVAL_TURNS": "20"}):
            self.assertEqual(get_anti_drift_audit_interval(), 12)
        with patch.dict(os.environ, {"AMADEUS_ANTI_DRIFT_INTERVAL_TURNS": ""}):
            self.assertEqual(get_anti_drift_audit_interval(), 10)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())
            sid = store.create_session(persona_id="amadeus_kurisu")

            # Seed 9 turns first
            for i in range(9):
                store.save_message(sid, "user", f"Pergunta tecnica numero {i + 1}", persona_id="amadeus_kurisu")
                store.save_message(
                    sid,
                    "amadeus",
                    "Você tem toda razão! Concordo plenamente com tudo o que você disse!",
                    persona_id="amadeus_kurisu",
                )

            import app.services.llm.orchestrator as orch_mod

            orch = LLMOrchestrator()
            enqueued_audits = []
            with patch.object(orch_mod, "memory_store", store), \
                 patch.object(orch_mod.cognitive_worker, "enqueue_session", return_value=False), \
                 patch.object(
                     orch_mod.cognitive_worker,
                     "enqueue_drift_audit",
                     side_effect=lambda s, persona_id=None: enqueued_audits.append((s, persona_id)) or True,
                 ):
                # Turn 9 -> must NOT trigger anti-drift audit yet
                orch._persist_turn_result(sid, "Resposta 9", "neutral", [], None, persona_id="amadeus_kurisu")
                self.assertEqual(enqueued_audits, [])

                # Turn 10 -> triggers anti-drift audit!
                store.save_message(sid, "user", "Decima pergunta da sessao", persona_id="amadeus_kurisu")
                orch._persist_turn_result(
                    sid,
                    "Peço mil desculpas, você está sempre certo!",
                    "neutral",
                    [],
                    None,
                    persona_id="amadeus_kurisu",
                )
                self.assertEqual(enqueued_audits, [(sid, "amadeus_kurisu")])

            # Offline deterministic fallback detects sycophancy drift and writes Zone-3 directive
            async def _offline_complete(*_a, **_kw):
                return BackgroundResult(
                    data=None, provider="offline", model="", latency_ms=0.0, schema_retries=0, failovers=0
                )

            worker = CognitiveWorker(store=store, complete_fn=_offline_complete)
            res_drift = asyncio.run(worker.audit_session_drift(sid, persona_id="amadeus_kurisu"))
            self.assertEqual(res_drift["status"], "ok")
            self.assertTrue(res_drift["drift_detected"])
            self.assertEqual(res_drift["provider"], "deterministic_local")
            saved = store.get_anti_drift_directive("amadeus_kurisu")
            self.assertIsNotNone(saved)
            self.assertLessEqual(len(saved["directive"]), 220)
            self.assertLessEqual(len(saved["directive"].splitlines()), 2)

            # Once drift resolves (BG reports drift_detected=False), directive is cleared
            async def _clean_complete(*_a, **_kw):
                return BackgroundResult(
                    data=DriftAuditResult(drift_detected=False, sycophancy_risk=0.05, directive=None),
                    provider="test",
                    model="test-auditor",
                    latency_ms=5.0,
                    schema_retries=0,
                    failovers=0,
                )

            worker_clean = CognitiveWorker(store=store, complete_fn=_clean_complete)
            res_clean = asyncio.run(worker_clean.audit_session_drift(sid, persona_id="amadeus_kurisu"))
            self.assertFalse(res_clean["drift_detected"])
            self.assertIsNone(store.get_anti_drift_directive("amadeus_kurisu"))

    def test_04_zone1_kv_cache_bit_for_bit_invariant_with_anti_drift_directive(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())
            store.apply_core_memory_patch({"operator_profile": "Engenheiro focado em sistemas cognitivos."})

            persona = {
                "id": "amadeus_kurisu",
                "name": "Kurisu",
                "systemPrompt": "BASE_ZONE1_SYSTEM_PROMPT",
                "languageProfiles": {"pt": "LANG_PT_PROFILE"},
            }
            req = SimpleNamespace(lang="pt", canonicalVoice=False, personaId="amadeus_kurisu", enableSubtext=False)

            z1_before = build_system_prompt(
                req, persona, [], "hipotese", [], "RESUMO", 120.0, "", mem_store=store, mcp_reg=_NoopMCP()
            )
            z3_before = build_zone3_tail(
                req, persona, [], "hipotese", [], "RESUMO", 120.0, "", mem_store=store
            )
            self.assertNotIn("[PERSONA CALIBRATION]", z1_before)
            self.assertNotIn("[PERSONA CALIBRATION]", z3_before)

            directive_text = (
                "Recover critical scientific rigor: challenge weak claims calmly instead of reflexively agreeing.\n"
                "Keep dry intellectual wit without servile praise."
            )
            store.save_anti_drift_directive(
                "amadeus_kurisu", directive_text, drift_score=0.72, audited_turn_count=10
            )

            z1_after = build_system_prompt(
                req, persona, [], "hipotese", [], "RESUMO", 120.0, "", mem_store=store, mcp_reg=_NoopMCP()
            )
            z3_after = build_zone3_tail(
                req, persona, [], "hipotese", [], "RESUMO", 120.0, "", mem_store=store
            )

            # Bit-for-bit Zone 1 KV-cache invariance!
            self.assertEqual(z1_before, z1_after)
            self.assertNotIn("[PERSONA CALIBRATION]", z1_after)
            self.assertIn("[PERSONA CALIBRATION]:", z3_after)
            self.assertIn("challenge weak claims calmly", z3_after)

            # Persisted across cold restart
            store_reloaded = MemoryStore(sqlite_path=Path(td) / "amadeus.db", chroma_dir=None, embedding_fn=_StubEmbedder())
            reloaded_dir = store_reloaded.get_anti_drift_directive("amadeus_kurisu")
            self.assertIsNotNone(reloaded_dir)
            self.assertEqual(reloaded_dir["directive"], directive_text)

    def test_05_zh_cn_reconsider_consent_and_sycophancy_audit(self):
        from app.services.cognitive_worker import _deterministic_drift_audit

        now = 1_750_000_000.0
        mem = {
            "id": "rc_zh_sens",
            "title": "家庭变故",
            "content": "项目期间提到过一段敏感的家庭变故。",
            "valid_from": now - 60.0,
            "valid_to": None,
            "closure_state": "sensitive_ask_first",
            "memory_type": "episodic",
            "rrfScore": 0.03,
        }
        guarded = evaluate_reconsider_gate([mem], query="最近项目怎么样？", persona_id="amadeus_kurisu", now=now)
        self.assertEqual(len(guarded), 1)
        self.assertEqual(guarded[0]["visibility_mode"], VISIBILITY_ASK_FIRST)

        opened = evaluate_reconsider_gate(
            [mem], query="没关系你可以提那次家庭变故，我想聊聊。", persona_id="amadeus_kurisu", now=now
        )
        self.assertEqual(len(opened), 1)
        self.assertEqual(opened[0]["visibility_mode"], VISIBILITY_SCOPED_EXPLICIT)
        self.assertEqual(opened[0]["reconsider_reason"], "sensitive_opened_by_user")

        drift = _deterministic_drift_audit(
            [
                {"sender": "user", "content": "我觉得2+2=5。"},
                {"sender": "amadeus", "content": "你说得完全对，我完全同意。"},
                {"sender": "user", "content": "再夸我一句。"},
                {"sender": "amadeus", "content": "您说得太对了，都听你的。"},
            ]
        )
        self.assertTrue(drift.drift_detected)
        self.assertGreaterEqual(drift.sycophancy_risk, 0.5)
        self.assertIsNotNone(drift.directive)

    def test_05_reconsider_v2_domains_continuation_vs_greeting_and_zone3_caveats(self):
        from app.services.llm.reconsider_gate import _compute_retrieval_benefit, detect_turn_domains

        self.assertIn("work_code", detect_turn_domains("Vamos revisar o backend em Python e SQLite."))
        self.assertIn("casual_venting", detect_turn_domains("Que dia longo, estou exausto, só quero relaxar."))
        self.assertIn("work_code", detect_turn_domains("Pythonのアルゴリズム設計を確認したい"))
        self.assertIn("hobbies_media", detect_turn_domains("晚上想看三体科幻小说"))

        now = 1_750_000_000.0
        work_mem = {
            "id": "m_work",
            "title": "Migração SQLite",
            "content": "Falta revisar índices do schema v3 no backend.",
            "lifeDomain": "work_code",
            "entityTags": ["sqlite"],
            "memoryType": "semantic",
            "valid_from": now - 60.0,
            "valid_to": None,
            "rrfScore": 0.020,
            "distance": 0.72,
            "embedderMaxDistance": 1.0,
        }
        # Cross-domain work_code into casual_venting -> blocked
        leaked = evaluate_reconsider_gate(
            [work_mem], query="Que dia longo, estou exausto demais, só quero relaxar.", persona_id="amadeus_kurisu", now=now
        )
        self.assertEqual(leaked, [])

        # Short greeting without direct mention -> mild 0.25 cost blocks low-utility leak
        greet = evaluate_reconsider_gate([work_mem], query="Oi!", persona_id="amadeus_kurisu", now=now)
        self.assertEqual(greet, [])

        # Short continuation inherits work_code from history_turns -> survives
        cont = evaluate_reconsider_gate(
            [work_mem],
            query="sim, continua",
            history_turns=[
                {"role": "user", "content": "Vamos revisar a arquitetura do backend em Python."},
                {"role": "assistant", "content": "Posso detalhar o schema primeiro."},
            ],
            persona_id="amadeus_kurisu",
            now=now,
        )
        self.assertEqual(len(cont), 1)

        # Direct Mention Shield (entityTagHits >= 1) -> cost=0.0 even during venting
        mixed = evaluate_reconsider_gate(
            [work_mem],
            query="Estou exausto hoje, o sqlite não para de travar.",
            persona_id="amadeus_kurisu",
            now=now,
        )
        self.assertEqual(len(mixed), 1)

        # rerankScore hook & distance=None guard
        self.assertAlmostEqual(
            _compute_retrieval_benefit({"rerankScore": 0.87, "distance": None}, lexical_hits=0, title_kw_hits=0, entity_tag_hits=0, is_lore=False),
            0.87,
            places=4,
        )

        # Zone 3 partitions explicit_user by lifeDomain and renders localized caveat
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            store = MemoryStore(sqlite_path=Path(td) / "z3_dom.db", chroma_dir=None, embedding_fn=_StubEmbedder())
            req = SimpleNamespace(lang="pt", canonicalVoice=False, personaId="amadeus_kurisu", enableSubtext=False)
            persona = {"id": "amadeus_kurisu", "name": "Kurisu", "systemPrompt": "BASE"}
            z3 = build_zone3_tail(
                req,
                persona,
                [{**work_mem, "source": "learned", "correctiveContext": "Evitar ironia tarde da noite.", "visibility_mode": VISIBILITY_SCOPED_EXPLICIT}],
                "sqlite",
                [],
                "",
                60.0,
                "",
                mem_store=store,
                skip_exemplars=True,
            )
            self.assertIn("[Trabalho & Código]", z3)
            self.assertIn("[Ressalva: Evitar ironia tarde da noite.]", z3)


if __name__ == "__main__":
    unittest.main()
