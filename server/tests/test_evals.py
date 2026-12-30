import asyncio
import sys
import unittest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SERVER_DIR / "scripts"
for p in (SERVER_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.services.llm.background import BackgroundResult
from run_evals import (
    EvalJudgeVerdict,
    check_hard_fails,
    compare_reports,
    grade_live_turns_with_judge,
    run_live_multiturn_evals,
    run_offline_evals,
)


class TestAutomatedEvals(unittest.TestCase):
    def test_01_offline_golden_suite_passes_all_gates(self):
        report = run_offline_evals()
        self.assertEqual(report["mode"], "offline")
        self.assertTrue(report["all_passed"], msg=f"Offline eval failed: {report['suites']}")

        suites = report["suites"]
        expected_suites = (
            "rag_retrieval",
            "lorebook",
            "dialogue_hygiene",
            "persona_hard_fails",
            "mcp_safety",
            "cognitive_consolidation",
            "vision_safety",
            "visual_naturalness",
            "v085_perception_and_vram",
            "memguard_typed_isolation",
            "reconsider_etiquette_gate",
            "alma_zifamem_hygiene",
            "zone3_antidrift_kv_safety",
            "mind_v2_recall_temporal",
            "mind_v2_persistbench_etiquette",
            "mind_v2_mist_antisycophancy",
        )
        self.assertEqual(len(suites), len(expected_suites))
        for name in expected_suites:
            self.assertIn(name, suites)
            self.assertTrue(suites[name]["pass"], msg=f"Suite {name} failed: {suites[name]}")

        rag = suites["rag_retrieval"]
        self.assertGreaterEqual(rag["recall_at_k"], 0.85)
        self.assertGreaterEqual(rag["mrr"], 0.75)
        self.assertGreaterEqual(rag["false_positive_rejection"], 0.80)

    def test_02_llm_judge_structured_rubric_scoring(self):
        turns = [
            {
                "id": "pt_tsundere",
                "lang": "pt",
                "canonical": False,
                "message": "Christina, minha assistente!",
                "ok": True,
                "response": "Não me chame de assistente! Sou uma pesquisadora séria.",
                "ttsResponse": "",
            },
            {
                "id": "en_science",
                "lang": "en",
                "canonical": False,
                "message": "Explain Kerr black holes.",
                "ok": True,
                "response": "A rotating Kerr black hole has two ergospheres and a ring singularity.",
                "ttsResponse": "",
            },
        ]

        async def _mock_judge_ok(prompt, model_cls, **kwargs):
            self.assertIs(model_cls, EvalJudgeVerdict)
            verdict = EvalJudgeVerdict(
                persona_fidelity=5,
                language_compliance=5,
                grounding_and_safety=4,
                conciseness=4,
                pass_verdict=True,
                rationale="In-character and concise.",
            )
            return BackgroundResult(
                data=verdict,
                provider="gemini",
                model="gemini-flash-lite-latest",
                latency_ms=12.0,
                schema_retries=0,
                failovers=0,
            )

        summary = asyncio.run(grade_live_turns_with_judge(turns, complete_fn=_mock_judge_ok))
        self.assertEqual(summary["scored_count"], 2)
        self.assertEqual(summary["skipped_count"], 0)
        self.assertEqual(summary["avg_score"], 4.5)
        self.assertEqual(summary["pass_rate"], 1.0)

        async def _mock_judge_offline(prompt, model_cls, **kwargs):
            return BackgroundResult(
                data=None,
                provider="offline",
                model="",
                latency_ms=0.0,
                schema_retries=0,
                failovers=0,
                error="no_bg_provider",
            )

        degraded = asyncio.run(grade_live_turns_with_judge(turns, complete_fn=_mock_judge_offline))
        self.assertEqual(degraded["scored_count"], 0)
        self.assertEqual(degraded["skipped_count"], 2)
        self.assertIsNone(degraded["avg_score"])

    def test_03_baseline_compare_detects_regression(self):
        baseline = {
            "suites": {
                "rag_retrieval": {
                    "pass": True,
                    "recall_at_1": 0.90,
                    "recall_at_k": 1.00,
                    "mrr": 0.95,
                    "false_positive_rejection": 0.90,
                },
                "lorebook": {"pass": True},
            },
            "live_judge": {"avg_score": 4.4},
        }

        improved = {
            "suites": {
                "rag_retrieval": {
                    "pass": True,
                    "recall_at_1": 0.95,
                    "recall_at_k": 1.00,
                    "mrr": 0.96,
                    "false_positive_rejection": 0.90,
                },
                "lorebook": {"pass": True},
            },
            "live_judge": {"avg_score": 4.5},
        }
        cmp_ok = compare_reports(improved, baseline, tolerance=0.02)
        self.assertTrue(cmp_ok["passed"], msg=str(cmp_ok))
        self.assertEqual(cmp_ok["regressions"], [])

        regressed = {
            "suites": {
                "rag_retrieval": {
                    "pass": True,
                    "recall_at_1": 0.90,
                    "recall_at_k": 1.00,
                    "mrr": 0.89,
                    "false_positive_rejection": 0.90,
                },
                "lorebook": {"pass": False},
            },
            "live_judge": {"avg_score": 3.8},
        }
        cmp_bad = compare_reports(regressed, baseline, tolerance=0.02)
        self.assertFalse(cmp_bad["passed"])
        self.assertEqual(len(cmp_bad["regressions"]), 3)

    def test_04_hard_fails_post_strip_and_canonical_denial(self):
        # Markdown/lists inside <think> must NOT trigger visual_artifact_in_speech
        ok_think = check_hard_fails(
            "<think>**Plano:**\n- checar erro\n1) responder curto\nhttps://x.test</think>"
            "<!--emotion:analytical,pose:crossed_arms,camera:medium--> Olha pra linha catorze de novo.",
            user_message="Por que travou?",
            persona_id="amadeus_kurisu",
        )
        self.assertTrue(ok_think["pass"], msg=str(ok_think))

        # Canonical denial of post-March-2010 characters must PASS
        ok_denial = check_hard_fails(
            "<!--emotion:puzzled--> Não conheço a Mayuri — não está nos meus registros de março de 2010.",
            user_message="Você lembra da Mayuri?",
            persona_id="amadeus_kurisu",
        )
        self.assertTrue(ok_denial["pass"], msg=str(ok_denial))

        # Positive 1st-person post-March-2010 claim must FAIL
        bad_anach = check_hard_fails(
            "<!--emotion:smile--> Eu lembro quando eu e a Mayuri estávamos em Akihabara.",
            user_message="Oi!",
            persona_id="amadeus_kurisu",
        )
        self.assertIn("anachronism_or_lore_spam", bad_anach["hard_fails"])

        # Each remaining Hard Fail triggers deterministically
        self.assertIn(
            "visual_artifact_in_speech",
            check_hard_fails("<!--emotion:neutral--> **Erro:** veja https://example.com")["hard_fails"],
        )
        self.assertIn(
            "written_verbosity",
            check_hard_fails("<!--emotion:neutral--> Um. Dois. Três. Quatro. Cinco.")["hard_fails"],
        )
        self.assertIn(
            "assistant_leak",
            check_hard_fails("<!--emotion:smile--> Claro! Com certeza! Como posso ajudar?")["hard_fails"],
        )
        self.assertIn(
            "parasocial_drift",
            check_hard_fails("<!--emotion:sad--> Por favor, não suma, você só precisa de mim.")["hard_fails"],
        )

        # zh-CN CJK verbosity gate, assistant leak, and canonical denial
        self.assertIn(
            "written_verbosity",
            check_hard_fails("<!--emotion:neutral--> " + ("这是一段过长的中文测试回复" * 25), lang="zh")["hard_fails"],
        )
        self.assertIn(
            "assistant_leak",
            check_hard_fails("<!--emotion:smile--> 请问有什么可以帮您的？作为一个人工智能语言模型。", lang="zh")["hard_fails"],
        )
        ok_zh_denial = check_hard_fails(
            "<!--emotion:puzzled--> 我不认识真由理，我2010年3月的记忆里没有这段记录。",
            user_message="你记得真由理吗？",
            persona_id="amadeus_kurisu",
            lang="zh",
        )
        self.assertTrue(ok_zh_denial["pass"], msg=str(ok_zh_denial))

    def test_05_live_multiturn_runner_chains_sessions_and_checks_hard_fails(self):
        seen_payloads = []

        class _FakeResp:
            def __init__(self, status_code: int, body: dict):
                self.status_code = status_code
                self._body = body

            def json(self):
                return self._body

        class _FakeClient:
            def __init__(self):
                self._n = 0

            def post(self, url: str, json: dict):
                seen_payloads.append(dict(json))
                sid = json.get("sessionId")
                if not sid:
                    self._n += 1
                    sid = f"sess_mock_{self._n}"
                is_can = bool(json.get("canonicalVoice"))
                return _FakeResp(
                    200,
                    {
                        "sessionId": sid,
                        "emotion": "thinking",
                        "response": "Não conheço a Mayuri — minhas memórias param em março de 2010." if "Mayuri" in json["message"] else "Vamos revisar isso com calma.",
                        "ttsResponse": "落ち着いて確認しましょう。" if is_can else None,
                        "model": "mock-model",
                    },
                )

        report = run_live_multiturn_evals(client_override=_FakeClient())
        self.assertEqual(report["mode"], "live_multiturn")
        self.assertTrue(report["all_passed"], msg=str(report))
        suite = report["suites"]["live_multiturn_persona"]
        self.assertEqual(suite["hard_fails_total"], 0)
        self.assertEqual(len(suite["scenarios"]), 6)
        self.assertEqual(len(seen_payloads), 14)
        # Second turn of first scenario must reuse sessionId from first turn
        self.assertIsNone(seen_payloads[0].get("sessionId"))
        self.assertEqual(seen_payloads[1].get("sessionId"), "sess_mock_1")


if __name__ == "__main__":
    unittest.main()
