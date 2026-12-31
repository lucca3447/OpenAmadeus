"""Unit tests for RerankerService (early-return, 120 ms fail-open, remote block, reconsider_gate integration)."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

from app.services.llm.reconsider_gate import evaluate_reconsider_gate
from app.services.reranker_service import RerankerService, _logits_to_scores


class _StubOnnxRunner:
    def __init__(self, scores=None, delay_sec: float = 0.0) -> None:
        self._explicit_dir = "stub"
        self._scores = scores
        self._delay_sec = delay_sec

    def unload(self) -> bool:
        return True

    def score_pairs(self, query, documents):
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)
        if self._scores is not None:
            return list(self._scores[: len(documents)])
        return [0.5 for _ in documents]


class TestRerankerService(unittest.TestCase):
    def _sample_candidates(self, count: int = 3):
        return [
            {
                "id": f"m{i}",
                "title": f"Memory {i}",
                "content": f"Content about topic {i}",
                "rrfScore": round(0.03 - i * 0.002, 6),
                "distance": round(0.3 + i * 0.05, 4),
            }
            for i in range(count)
        ]

    def test_early_return_when_inactive(self) -> None:
        svc = RerankerService()
        svc._cached_onnx_available = False
        svc._cached_avail_at = time.monotonic() + 60.0
        svc.set_gpu_reranker_enabled(False)
        svc._cached_onnx_available = False
        svc._cached_avail_at = time.monotonic() + 60.0

        cands = self._sample_candidates(3)
        out = svc.rerank("hello", cands)
        self.assertIs(out, cands)
        self.assertTrue(all("rerankScore" not in c for c in out))

    def test_onnx_rerank_orders_and_caps_at_12(self) -> None:
        # 15 candidates: only top 12 should get rerankScore; reverse order on top 12
        scores = [round(0.1 + i * 0.07, 4) for i in range(12)]
        svc = RerankerService(onnx_runner=_StubOnnxRunner(scores=scores), timeout_ms=120.0, max_candidates=12)
        cands = self._sample_candidates(15)
        out = svc.rerank("topic query", cands)
        self.assertEqual(len(out), 15)
        self.assertEqual(out[0]["id"], "m11")
        self.assertAlmostEqual(out[0]["rerankScore"], scores[11], places=4)
        # Candidates beyond 12 remain untouched
        for tail_item in out[12:]:
            self.assertNotIn("rerankScore", tail_item)

    def test_hard_timeout_120ms_fails_open(self) -> None:
        svc = RerankerService(onnx_runner=_StubOnnxRunner(delay_sec=0.35), timeout_ms=60.0)
        cands = self._sample_candidates(3)
        t0 = time.perf_counter()
        out = svc.rerank("timeout query", cands)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 220.0)
        self.assertEqual([c["id"] for c in out], ["m0", "m1", "m2"])
        self.assertTrue(all("rerankScore" not in c for c in out))

    def test_remote_gpu_worker_url_is_blocked(self) -> None:
        svc = RerankerService()
        svc._cached_onnx_available = False
        svc._cached_avail_at = time.monotonic() + 60.0
        svc.set_gpu_reranker_enabled(True, worker_url="https://demo.trycloudflare.com")
        svc._cached_onnx_available = False
        svc._cached_avail_at = time.monotonic() + 60.0

        self.assertIsNone(svc._resolve_local_gpu_worker_url())
        self.assertFalse(svc.is_active())

    def test_local_gpu_worker_rerank_uses_bearer_auth(self) -> None:
        svc = RerankerService(timeout_ms=120.0)
        svc.set_gpu_reranker_enabled(True, worker_url="http://127.0.0.1:8005")

        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {"scores": [0.15, 0.92]}

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = None
        mock_client.post.return_value = mock_resp

        with (
            patch("app.services.reranker_service.httpx.Client", return_value=mock_client),
            patch("app.services.qwen_tts.qwen_manager.QwenTTSManager.get_or_create_local_token", return_value="local-secret-tok"),
        ):
            cands = self._sample_candidates(2)
            out = svc.rerank("important topic", cands)

        self.assertEqual(out[0]["id"], "m1")
        self.assertEqual(out[0]["rerankScore"], 0.92)
        call_kwargs = mock_client.post.call_args.kwargs
        self.assertEqual(call_kwargs["headers"].get("Authorization"), "Bearer local-secret-tok")

    def test_rerank_score_drives_reconsider_gate(self) -> None:
        low_cand = {
            "id": "m_low",
            "title": "Stack Backend",
            "content": "FastAPI com SQLite",
            "source": "learned",
            "lifeDomain": "work_code",
            "rrfScore": 0.03,
            "distance": 0.35,
            "rerankScore": 0.05,
        }
        high_cand = {
            "id": "m_high",
            "title": "Stack Backend",
            "content": "FastAPI com SQLite",
            "source": "learned",
            "lifeDomain": "work_code",
            "rrfScore": 0.01,
            "distance": 0.85,
            "rerankScore": 0.95,
        }
        admitted = evaluate_reconsider_gate(
            [low_cand, high_cand],
            query="Oi, tudo bem?",
            persona_id="amadeus_kurisu",
        )
        admitted_ids = [m["id"] for m in admitted]
        self.assertIn("m_high", admitted_ids)
        self.assertNotIn("m_low", admitted_ids)

    def test_raw_logits_normalized_via_sigmoid_to_unit_interval(self) -> None:
        import numpy as np

        scores_1d = _logits_to_scores(np.array([-5.0, 0.0, 5.0], dtype=np.float32), 3)
        self.assertEqual(len(scores_1d), 3)
        self.assertLess(scores_1d[0], 0.02)
        self.assertAlmostEqual(scores_1d[1], 0.5, places=4)
        self.assertGreater(scores_1d[2], 0.98)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores_1d))

        scores_2d = _logits_to_scores(np.array([[-4.0], [4.0]], dtype=np.float32), 2)
        self.assertLess(scores_2d[0], 0.05)
        self.assertGreater(scores_2d[1], 0.95)


if __name__ == "__main__":
    unittest.main()
