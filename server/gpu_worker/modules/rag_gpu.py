"""Lazy-loaded GPU RAG module for the Unified GPU Worker (Qwen3-Embedding-0.6B/4B + Qwen3-Reranker-0.6B).

Runs strictly on local 12-24 GB+ GPUs (never invoked for remote Colab workers).
- /v1/rag/embed: Qwen3-Embedding-0.6B or Qwen3-Embedding-4B with MRL truncation (default 1024-d) & L2 norm.
- /v1/rag/rerank: Qwen3-Reranker-0.6B cross-encoder scoring returning normalized [0.0, 1.0] scores.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError:
    torch = None

EMBED_MODEL_MAP: Dict[str, str] = {
    "qwen3-embedding-0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-embedding-4b": "Qwen/Qwen3-Embedding-4B",
}
RERANK_MODEL_MAP: Dict[str, str] = {
    "qwen3-reranker-0.6b": "Qwen/Qwen3-Reranker-0.6B",
}
DEFAULT_EMBED_MODEL_KEY = "qwen3-embedding-0.6b"
DEFAULT_RERANK_MODEL_KEY = "qwen3-reranker-0.6b"
DEFAULT_MRL_DIM = 1024
QUERY_INSTRUCT_PREFIX = (
    "Instruct: Given a conversational query, retrieve relevant personal and persona memories\nQuery: "
)
_RERANK_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
_RERANK_INSTRUCT = "Given a conversational query, retrieve relevant personal and persona memories"


def _normalize_l2_np(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (arr / norms).astype(np.float32, copy=False)


class RAGGPUModule:
    """Manages independent lazy loading for Qwen3-Embedding and Qwen3-Reranker on the local GPU worker."""

    def __init__(self, gpu_lock: threading.Lock, gpu_executor: ThreadPoolExecutor) -> None:
        self._gpu_lock = gpu_lock
        self._gpu_executor = gpu_executor
        self._state_lock = threading.Lock()
        self.status: str = "idle"  # idle | loading | ready | error
        self.load_error: Optional[str] = None
        self.embed_model_key: Optional[str] = None
        self.rerank_model_key: Optional[str] = None
        self._embed_model: Any = None
        self._embed_tokenizer: Any = None
        self._rerank_model: Any = None
        self._rerank_tokenizer: Any = None
        self._yes_token_id: Optional[int] = None
        self._no_token_id: Optional[int] = None

    def _select_device_and_dtype(self):
        if torch is None:
            raise RuntimeError("PyTorch is not installed in this GPU worker environment.")
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return "cuda", dtype
        return "cpu", torch.float32

    def _ensure_embed_loaded(self, model_key: str) -> None:
        norm_key = (model_key or DEFAULT_EMBED_MODEL_KEY).strip().lower()
        hf_repo = EMBED_MODEL_MAP.get(norm_key)
        if not hf_repo:
            raise ValueError(f"Unsupported Qwen3 embedding model_id: {model_key!r}")

        with self._state_lock:
            if self._embed_model is not None and self.embed_model_key == norm_key:
                return
            self.status = "loading"
            self.load_error = None

        try:
            from transformers import AutoModel, AutoTokenizer

            device, dtype = self._select_device_and_dtype()
            tok = AutoTokenizer.from_pretrained(hf_repo, padding_side="left")
            model = AutoModel.from_pretrained(hf_repo, torch_dtype=dtype).to(device)
            model.eval()
            with self._state_lock:
                self._embed_tokenizer = tok
                self._embed_model = model
                self.embed_model_key = norm_key
                self.status = "ready"
        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.load_error = str(exc)
            raise

    def _ensure_rerank_loaded(self, model_key: str) -> None:
        norm_key = (model_key or DEFAULT_RERANK_MODEL_KEY).strip().lower()
        hf_repo = RERANK_MODEL_MAP.get(norm_key)
        if not hf_repo:
            raise ValueError(f"Unsupported Qwen3 reranker model_id: {model_key!r}")

        with self._state_lock:
            if self._rerank_model is not None and self.rerank_model_key == norm_key:
                return
            self.status = "loading"
            self.load_error = None

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device, dtype = self._select_device_and_dtype()
            tok = AutoTokenizer.from_pretrained(hf_repo, padding_side="left")
            model = AutoModelForCausalLM.from_pretrained(hf_repo, torch_dtype=dtype).to(device)
            model.eval()
            yes_id = tok.convert_tokens_to_ids("yes")
            no_id = tok.convert_tokens_to_ids("no")
            with self._state_lock:
                self._rerank_tokenizer = tok
                self._rerank_model = model
                self.rerank_model_key = norm_key
                self._yes_token_id = int(yes_id)
                self._no_token_id = int(no_id)
                self.status = "ready"
        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.load_error = str(exc)
            raise

    def trigger_load_async(self, model_key: Optional[str] = None) -> None:
        target = (model_key or os.environ.get("AMADEUS_GPU_EMBED_MODEL") or DEFAULT_EMBED_MODEL_KEY).strip().lower()
        if self.status in ("loading", "ready") and self._embed_model is not None:
            return
        self._gpu_executor.submit(self._ensure_embed_loaded, target)

    def embed_sync(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        model_id: str = DEFAULT_EMBED_MODEL_KEY,
        mrl_dim: int = DEFAULT_MRL_DIM,
    ) -> List[List[float]]:
        if not texts:
            return []
        target_dim = max(64, min(4096, int(mrl_dim or DEFAULT_MRL_DIM)))
        self._ensure_embed_loaded(model_id)

        prepared = [
            f"{QUERY_INSTRUCT_PREFIX}{str(t or '').strip()}" if is_query else str(t or "").strip()
            for t in texts
        ]
        with self._gpu_lock:
            tok = self._embed_tokenizer
            model = self._embed_model
            device = next(model.parameters()).device
            enc = tok(prepared, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                out = model(**enc)
                # Last-token pooling (left-padded sequence -> final position is the last real token).
                hidden = out.last_hidden_state[:, -1, :]
                if hidden.shape[-1] > target_dim:
                    hidden = hidden[:, :target_dim]
                vecs = hidden.float().cpu().numpy()
        return _normalize_l2_np(vecs).tolist()

    def rerank_sync(
        self,
        query: str,
        documents: Sequence[str],
        *,
        model_id: str = DEFAULT_RERANK_MODEL_KEY,
    ) -> List[float]:
        if not documents:
            return []
        self._ensure_rerank_loaded(model_id)

        prompts = [
            (
                f"<|im_start|>system\n{_RERANK_SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n<Instruct>: {_RERANK_INSTRUCT}\n"
                f"<Query>: {str(query or '').strip()}\n"
                f"<Document>: {str(doc or '').strip()}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            for doc in documents
        ]
        with self._gpu_lock:
            tok = self._rerank_tokenizer
            model = self._rerank_model
            device = next(model.parameters()).device
            enc = tok(prompts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            with torch.inference_mode():
                logits = model(**enc).logits[:, -1, :]
                yes_logits = logits[:, self._yes_token_id].float().cpu().numpy()
                no_logits = logits[:, self._no_token_id].float().cpu().numpy()

        scores: List[float] = []
        for y_val, n_val in zip(yes_logits, no_logits):
            diff = float(y_val) - float(n_val)
            if diff >= 0.0:
                prob = 1.0 / (1.0 + math.exp(-min(diff, 60.0)))
            else:
                z = math.exp(max(diff, -60.0))
                prob = z / (1.0 + z)
            scores.append(round(max(0.0, min(1.0, prob)), 4))
        return scores

    def unload(self) -> None:
        with self._state_lock:
            self._embed_model = None
            self._embed_tokenizer = None
            self._rerank_model = None
            self._rerank_tokenizer = None
            self.embed_model_key = None
            self.rerank_model_key = None
            self.status = "idle"
            self.load_error = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
