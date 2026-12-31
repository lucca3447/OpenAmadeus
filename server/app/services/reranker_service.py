"""Post-retrieval cross-encoder reranker (hs-rerank-1 CPU ONNX + local-only rag_gpu Qwen3-Reranker-0.6B).

Design invariants:
- Zero-cost (~0 ms) early-return when neither local rag_gpu nor hs-rerank-1 ONNX is active,
  preserving T5 6.3 ms P95 recall latency.
- Hard 120 ms timeout, fail-open to original RRF/distance ranking.
- Capped at 12 candidates per call.
- Remote gpu_worker URLs are strictly forbidden for RAG reranking (privacy & latency);
  only local loopback gpu_worker (!is_remote_url) with Bearer auth is permitted.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import gc
import hashlib
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import httpx
import numpy as np

from app.core.config import get_weights_search_roots
from app.core.execution_policy import WorkloadClass, build_ort_session_config

logger = logging.getLogger(__name__)

MAX_RERANK_CANDIDATES = 12
DEFAULT_RERANK_TIMEOUT_MS = 120.0
HS_RERANK_MAX_SEQ_LEN = 512
HS_RERANK_MODEL_ID = "hs-rerank-1"
QWEN3_RERANKER_MODEL_ID = "qwen3-reranker-0.6b"

# Verified SHA-256 digests for hindsight-ai/hs-rerank-1 @ 6bc7caf42bfcd5873ed76309cd0785cb1f550f51 (MIT)
HS_RERANK_EXPECTED_FILE_SHA256: Dict[str, str] = {
    "model.onnx": "c866580692c6bf274b11ca622db4329f4cbfd6f08f96af964badc31d748ef243",
    "tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
}

_AVAIL_CACHE_TTL_SEC = 5.0


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_hs_rerank_dir(model_dir: Path, *, verify_sha256: bool = True) -> bool:
    if not model_dir.is_dir():
        return False
    for fname, expected_hex in HS_RERANK_EXPECTED_FILE_SHA256.items():
        fp = model_dir / fname
        if not fp.is_file():
            return False
        try:
            if fp.stat().st_size <= 0:
                return False
            if verify_sha256 and _sha256_file(fp) != expected_hex:
                logger.warning("hs-rerank-1 file failed SHA-256 check (%s); ignoring %s.", fname, model_dir)
                return False
        except OSError:
            return False
    return True


def resolve_hs_rerank_dir(*, verify_sha256: bool = True) -> Optional[Path]:
    """Resolves locally installed hs-rerank-1 ONNX directory (never auto-downloads)."""
    env_dir = (os.environ.get("AMADEUS_RERANKER_MODEL_DIR") or "").strip()
    if env_dir:
        p = Path(env_dir)
        if _validate_hs_rerank_dir(p, verify_sha256=False):
            return p

    for root in get_weights_search_roots():
        cand = root / "reranker" / "hs-rerank-1"
        if _validate_hs_rerank_dir(cand, verify_sha256=verify_sha256):
            return cand
    return None


def _configure_pair_tokenizer(tok: Any, *, max_seq_len: int = HS_RERANK_MAX_SEQ_LEN) -> Any:
    import tokenizers as _tok_mod

    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_seq_len)
    elif hasattr(tok, "truncation"):
        trunc_cls = getattr(_tok_mod, "Truncation", None)
        if trunc_cls is not None:
            tok.truncation = trunc_cls(max_length=max_seq_len)

    pad_id = 0
    pad_token = "[PAD]"
    if hasattr(tok, "token_to_id"):
        for cand_tok in ("[PAD]", "<pad>"):
            resolved = tok.token_to_id(cand_tok)
            if isinstance(resolved, int):
                pad_id = resolved
                pad_token = cand_tok
                break

    if hasattr(tok, "enable_padding"):
        tok.enable_padding(pad_id=pad_id, pad_token=pad_token, length=None)
    elif hasattr(tok, "padding"):
        pad_cls = getattr(_tok_mod, "Padding", None)
        if pad_cls is not None:
            tok.padding = pad_cls(pad_id=pad_id, pad_token=pad_token, length=None)

    if hasattr(tok, "compile") and not hasattr(tok, "encode_batch"):
        return tok.compile()
    return tok


def _logits_to_scores(raw_logits: np.ndarray, expected_count: int) -> List[float]:
    arr = np.asarray(raw_logits, dtype=np.float64)
    if arr.ndim == 1:
        vals = [_sigmoid(float(v)) for v in arr[:expected_count]]
    elif arr.ndim == 2 and arr.shape[1] == 1:
        vals = [_sigmoid(float(v)) for v in arr[:expected_count, 0]]
    elif arr.ndim == 2 and arr.shape[1] >= 2:
        vals = []
        for row in arr[:expected_count]:
            shifted = row[:2] - np.max(row[:2])
            exp = np.exp(shifted)
            vals.append(float(exp[1] / np.sum(exp)))
    else:
        flat = arr.reshape(-1)
        vals = [_sigmoid(float(v)) for v in flat[:expected_count]]
    return [max(0.0, min(1.0, float(v))) for v in vals]


def _format_candidate_doc(cand: Dict[str, Any]) -> str:
    title = str(cand.get("title") or "").strip()
    content = str(cand.get("content") or "").strip()
    if title and content:
        return f"{title}: {content}"
    return content or title


class HSRerankONNXRunner:
    """Lazy CPU ONNX cross-encoder runner for hs-rerank-1 using WorkloadClass.EMBEDDINGS."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self._explicit_dir = Path(model_dir) if model_dir is not None else None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ready = False
        self._session: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._input_names: Sequence[str] = ()

    def unload(self) -> bool:
        with self._init_lock:
            with self._infer_lock:
                had = self._session is not None or self._ready
                self._session = None
                self._tokenizer = None
                self._input_names = ()
                self._ready = False
        if had:
            gc.collect()
        return had

    def _ensure_ready(self) -> bool:
        if self._ready:
            return True
        with self._init_lock:
            if self._ready:
                return True
            model_dir = self._explicit_dir if self._explicit_dir is not None else resolve_hs_rerank_dir()
            if model_dir is None:
                return False
            import onnxruntime as ort
            from tokenizers import Tokenizer

            providers, so = build_ort_session_config(WorkloadClass.EMBEDDINGS, ort_module=ort)
            self._session = ort.InferenceSession(
                str(model_dir / "model.onnx"),
                sess_options=so,
                providers=providers,
            )
            self._input_names = tuple(inp.name for inp in self._session.get_inputs())
            self._tokenizer = _configure_pair_tokenizer(
                Tokenizer.from_file(str(model_dir / "tokenizer.json")),
                max_seq_len=HS_RERANK_MAX_SEQ_LEN,
            )
            self._ready = True
            return True

    def score_pairs(self, query: str, documents: Sequence[str]) -> List[float]:
        if not documents:
            return []
        if not self._ensure_ready():
            raise FileNotFoundError("hs-rerank-1 ONNX model is not installed.")
        pairs = [(str(query or ""), str(doc or "")) for doc in documents]
        with self._infer_lock:
            encoded = self._tokenizer.encode_batch(pairs)  # type: ignore[union-attr]
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            onnx_inputs: Dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                type_ids = [getattr(e, "type_ids", None) or [0] * len(e.ids) for e in encoded]
                onnx_inputs["token_type_ids"] = np.array(type_ids, dtype=np.int64)
            raw_out = self._session.run(None, onnx_inputs)[0]  # type: ignore[union-attr]
        return _logits_to_scores(raw_out, len(documents))


class RerankerService:
    """Coordinates post-retrieval reranking with strict 120 ms fail-open timeout and ~0 ms idle bypass."""

    def __init__(
        self,
        *,
        onnx_runner: Optional[HSRerankONNXRunner] = None,
        timeout_ms: float = DEFAULT_RERANK_TIMEOUT_MS,
        max_candidates: int = MAX_RERANK_CANDIDATES,
    ) -> None:
        self._onnx_runner = onnx_runner or HSRerankONNXRunner()
        self.timeout_ms = max(10.0, float(timeout_ms))
        self.max_candidates = max(1, int(max_candidates))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="amadeus_rerank")
        self._avail_lock = threading.Lock()
        self._cached_onnx_available: Optional[bool] = None
        self._cached_avail_at: float = 0.0
        self._gpu_reranker_enabled: bool = (
            os.environ.get("AMADEUS_GPU_RERANKER_ENABLED", "0").strip().lower() in ("1", "true", "yes")
        )
        self._gpu_worker_url_override: Optional[str] = None

    def invalidate_availability_cache(self) -> None:
        with self._avail_lock:
            self._cached_onnx_available = None
            self._cached_avail_at = 0.0

    def set_gpu_reranker_enabled(self, enabled: bool, *, worker_url: Optional[str] = None) -> None:
        self._gpu_reranker_enabled = bool(enabled)
        if worker_url is not None:
            self._gpu_worker_url_override = worker_url.strip().rstrip("/") or None
        self.invalidate_availability_cache()

    def unload(self) -> bool:
        self.invalidate_availability_cache()
        return self._onnx_runner.unload()

    def _resolve_local_gpu_worker_url(self) -> Optional[str]:
        """Returns local loopback gpu_worker URL only when gpu reranker is enabled and strictly local."""
        if not self._gpu_reranker_enabled:
            return None
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        if self._gpu_worker_url_override:
            url = self._gpu_worker_url_override
        else:
            remote_url, _ = QwenTTSManager.get_remote_config()
            if remote_url:
                # If a remote worker is configured, never route RAG rerank to it.
                return None
            if not QwenTTSManager.is_running_local():
                return None
            url = QwenTTSManager.resolve_target_url(qwen_mode="local")

        if not url or QwenTTSManager.is_remote_url(url):
            return None
        return url.rstrip("/")

    def _is_onnx_available(self) -> bool:
        if self._onnx_runner._explicit_dir is not None:
            return True
        now = time.monotonic()
        with self._avail_lock:
            if self._cached_onnx_available is not None and (now - self._cached_avail_at) < _AVAIL_CACHE_TTL_SEC:
                return self._cached_onnx_available
        avail = resolve_hs_rerank_dir(verify_sha256=False) is not None
        with self._avail_lock:
            self._cached_onnx_available = avail
            self._cached_avail_at = now
        return avail

    def is_active(self) -> bool:
        """Fast check for ~0 ms early-return when no reranker backend is active."""
        if os.environ.get("AMADEUS_RERANKER_ENABLED", "1").strip().lower() in ("0", "false", "off", "no"):
            return False
        if self._resolve_local_gpu_worker_url() is not None:
            return True
        return self._is_onnx_available()

    def _score_via_local_gpu_worker(
        self,
        worker_url: str,
        query: str,
        documents: Sequence[str],
        *,
        timeout_sec: float,
    ) -> List[float]:
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        if QwenTTSManager.is_remote_url(worker_url):
            raise PermissionError("Remote gpu_worker URL is forbidden for RAG reranking.")
        headers = QwenTTSManager.build_auth_headers(worker_url)
        with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=min(timeout_sec, 0.05)), follow_redirects=False) as client:
            resp = client.post(
                f"{worker_url}/v1/rag/rerank",
                json={
                    "query": str(query or ""),
                    "documents": [str(d or "") for d in documents],
                    "model_id": QWEN3_RERANKER_MODEL_ID,
                },
                headers=headers,
            )
            resp.raise_for_status()
            payload = resp.json()
        raw_scores = payload.get("scores")
        if not isinstance(raw_scores, list) or len(raw_scores) != len(documents):
            raise ValueError("Malformed scores returned by local gpu_worker /v1/rag/rerank.")
        out: List[float] = []
        for val in raw_scores:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError("Non-finite rerank score returned by local gpu_worker.")
            out.append(max(0.0, min(1.0, fval)))
        return out

    def _score_via_onnx(
        self,
        query: str,
        documents: Sequence[str],
        *,
        timeout_sec: float,
    ) -> List[float]:
        fut = self._executor.submit(self._onnx_runner.score_pairs, query, list(documents))
        try:
            scores = fut.result(timeout=timeout_sec)
        except FutureTimeoutError:
            fut.cancel()
            raise TimeoutError(f"hs-rerank-1 exceeded hard timeout ({timeout_sec * 1000.0:.0f} ms).")
        if len(scores) != len(documents):
            raise ValueError("hs-rerank-1 returned unexpected score count.")
        return scores

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        timeout_ms: Optional[float] = None,
        max_candidates: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Optionally reranks top candidates in-place (fail-open on timeout or error)."""
        if not candidates or not (query or "").strip():
            return candidates
        if not self.is_active():
            return candidates

        cap = max(1, int(max_candidates if max_candidates is not None else self.max_candidates))
        timeout_sec = max(0.01, float(timeout_ms if timeout_ms is not None else self.timeout_ms) / 1000.0)
        head = candidates[:cap]
        tail = candidates[cap:]
        docs = [_format_candidate_doc(c) for c in head]

        scores: Optional[List[float]] = None
        local_url = self._resolve_local_gpu_worker_url()
        if local_url is not None:
            try:
                scores = self._score_via_local_gpu_worker(local_url, query, docs, timeout_sec=timeout_sec)
            except Exception as exc:
                logger.debug("Local gpu_worker rerank failed (fail-open/fallback): %s", exc)
                scores = None

        if scores is None and self._is_onnx_available():
            try:
                scores = self._score_via_onnx(query, docs, timeout_sec=timeout_sec)
            except Exception as exc:
                logger.debug("hs-rerank-1 ONNX rerank failed (fail-open): %s", exc)
                scores = None

        if scores is None or len(scores) != len(head):
            return candidates

        reranked_head: List[Dict[str, Any]] = []
        for item, sc in zip(head, scores):
            updated = dict(item)
            updated["rerankScore"] = round(max(0.0, min(1.0, float(sc))), 4)
            reranked_head.append(updated)

        reranked_head.sort(
            key=lambda m: (
                -float(m.get("rerankScore") or 0.0),
                -float(m.get("rrfScore") or 0.0),
                float(m.get("distance") if m.get("distance") is not None else 999.0),
            )
        )
        return reranked_head + tail


reranker_service = RerankerService()


def apply_optional_rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    *,
    timeout_ms: Optional[float] = None,
    max_candidates: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Hot-path hook for hybrid_search.py:search_memories() (~0 ms early-return when inactive)."""
    if not candidates or not reranker_service.is_active():
        return candidates
    return reranker_service.rerank(
        query,
        candidates,
        timeout_ms=timeout_ms,
        max_candidates=max_candidates,
    )
