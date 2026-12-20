"""Standalone persistent ONNX all-MiniLM-L6-v2 embedder (zero ChromaDB/PyTorch dependency)."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from app.core.config import get_weights_dir, get_weights_search_roots

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
MAX_SEQ_LEN = 256
MODEL_ARCHIVE_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"

# Verified SHA-256 digests for the canonical all-MiniLM-L6-v2 ONNX export
EXPECTED_FILE_SHA256 = {
    "model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}


def serialize_f32(vec: Sequence[float] | np.ndarray) -> bytes:
    """Packs a 1-D float vector into little-endian float32 bytes for sqlite-vec."""
    arr = np.asarray(vec, dtype="<f4")
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr.tobytes()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_model_dir(model_dir: Path, *, verify_sha256: bool = True) -> bool:
    """Checks that model.onnx and tokenizer.json exist, are non-empty, and match SHA-256."""
    if not model_dir.is_dir():
        return False
    for fname, expected_hex in EXPECTED_FILE_SHA256.items():
        fp = model_dir / fname
        if not fp.is_file():
            return False
        try:
            if fp.stat().st_size <= 0:
                return False
            if verify_sha256 and _sha256_file(fp) != expected_hex:
                logger.warning(
                    "ONNX embedding cache file failed SHA-256 check (%s); ignoring cache dir %s.",
                    fname,
                    model_dir,
                )
                return False
        except OSError:
            return False
    return True


def _legacy_chroma_cache_dir() -> Path:
    return Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"


def _download_model_to(target_dir: Path) -> Path:
    """Downloads and atomically extracts all-MiniLM-L6-v2 ONNX assets with SHA-256 verification."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading all-MiniLM-L6-v2 ONNX embedding model into %s...", target_dir)

    with tempfile.TemporaryDirectory(prefix="amadeus_onnx_dl_", dir=str(target_dir.parent)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        archive_path = tmp_root / "onnx.tar.gz"
        with urllib.request.urlopen(MODEL_ARCHIVE_URL, timeout=60) as resp, open(archive_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)

        extract_root = tmp_root / "extracted"
        extract_root.mkdir(parents=True, exist_ok=True)
        resolved_root = extract_root.resolve()

        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                dest = (extract_root / member.name).resolve()
                if not dest.is_relative_to(resolved_root):
                    raise ValueError(f"Unsafe tar member path blocked: {member.name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                with src_f, open(dest, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

        candidate = extract_root / "onnx" if (extract_root / "onnx").is_dir() else extract_root
        if not _validate_model_dir(candidate, verify_sha256=True):
            raise RuntimeError("Downloaded all-MiniLM-L6-v2 ONNX archive failed SHA-256 verification.")

        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in EXPECTED_FILE_SHA256:
            shutil.copy2(candidate / fname, target_dir / fname)

    return target_dir


def resolve_embedding_model_dir(*, allow_download: bool = True) -> Path:
    """
    Resolves a verified all-MiniLM-L6-v2 ONNX directory:
    1. AMADEUS_EMBEDDING_MODEL_DIR env override (explicit user path)
    2. Portable weights roots (<weights>/embeddings/all-MiniLM-L6-v2)
    3. Legacy Chroma cache (~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx), SHA-256 verified
    4. Fresh verified download into WEIGHTS_DIR/embeddings/all-MiniLM-L6-v2
    """
    env_dir = (os.environ.get("AMADEUS_EMBEDDING_MODEL_DIR") or "").strip()
    if env_dir:
        p = Path(env_dir)
        if _validate_model_dir(p, verify_sha256=False):
            return p

    for root in get_weights_search_roots():
        cand = root / "embeddings" / "all-MiniLM-L6-v2"
        if _validate_model_dir(cand, verify_sha256=True):
            return cand

    legacy = _legacy_chroma_cache_dir()
    if _validate_model_dir(legacy, verify_sha256=True):
        return legacy

    if not allow_download:
        raise FileNotFoundError("all-MiniLM-L6-v2 ONNX model not found locally and download disabled.")

    return _download_model_to(get_weights_dir() / "embeddings" / "all-MiniLM-L6-v2")


def _configure_tokenizer(tok: Any, *, padded: bool) -> Any:
    """Configures truncation/padding compatibly across tokenizers <1.0 and >=1.0."""
    import tokenizers as _tok_mod

    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=MAX_SEQ_LEN)
    elif hasattr(tok, "truncation"):
        trunc_cls = getattr(_tok_mod, "Truncation", None)
        if trunc_cls is None:
            raise RuntimeError("Unsupported tokenizers API: missing enable_truncation and Truncation")
        tok.truncation = trunc_cls(max_length=MAX_SEQ_LEN)

    if padded:
        if hasattr(tok, "enable_padding"):
            tok.enable_padding(pad_id=0, pad_token="[PAD]", length=None)
        elif hasattr(tok, "padding"):
            pad_cls = getattr(_tok_mod, "Padding", None)
            if pad_cls is None:
                raise RuntimeError("Unsupported tokenizers API: missing enable_padding and Padding")
            tok.padding = pad_cls(pad_id=0, pad_token="[PAD]", length=None)
    else:
        if hasattr(tok, "no_padding"):
            tok.no_padding()
        elif hasattr(tok, "padding"):
            tok.padding = None

    # tokenizers >= 1.0 separates editable Tokenizer from CompiledTokenizer (.encode / .encode_batch)
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        return tok.compile()
    return tok


def _normalize_l2(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (vecs / norms).astype(np.float32, copy=False)


class ONNXMiniLM_L6_V2:
    """Persistent CPU ONNXMiniLM_L6_V2 embedder with zero-padding single-query fast path."""

    dim: int = EMBEDDING_DIM

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self._explicit_dir = Path(model_dir) if model_dir is not None else None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ready = False
        self._model_dir: Optional[Path] = None
        self._session: Optional[Any] = None
        self._single_tokenizer: Optional[Any] = None
        self._batch_tokenizer: Optional[Any] = None

    def name(self) -> str:
        return "default"

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        with self._init_lock:
            if self._ready:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_dir = (
                self._explicit_dir
                if self._explicit_dir is not None
                else resolve_embedding_model_dir(allow_download=True)
            )
            so = ort.SessionOptions()
            so.log_severity_level = 3
            providers = [p for p in ("CPUExecutionProvider",) if p in ort.get_available_providers()] or None
            self._session = ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=so, providers=providers)

            tok_path = str(model_dir / "tokenizer.json")
            self._single_tokenizer = _configure_tokenizer(Tokenizer.from_file(tok_path), padded=False)
            self._batch_tokenizer = _configure_tokenizer(Tokenizer.from_file(tok_path), padded=True)
            self._model_dir = model_dir
            self._ready = True

    def _run_onnx(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        onnx_input = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": np.zeros_like(input_ids),
        }
        last_hidden = self._session.run(None, onnx_input)[0]  # type: ignore[union-attr]
        mask_exp = np.broadcast_to(np.expand_dims(attention_mask, -1), last_hidden.shape)
        pooled = np.sum(last_hidden * mask_exp, axis=1) / np.clip(mask_exp.sum(axis=1), a_min=1e-9, a_max=None)
        return _normalize_l2(pooled)

    def __call__(self, input: Sequence[str]) -> np.ndarray:
        texts = [str(t or "") for t in input]
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        self._ensure_ready()

        # Fast unpadded single-query path (avoids fixed-256 padding overhead on hot recall path)
        if len(texts) == 1 and self._single_tokenizer is not None:
            with self._infer_lock:
                enc = self._single_tokenizer.encode(texts[0])
                if enc.ids:
                    input_ids = np.array([enc.ids], dtype=np.int64)
                    attention_mask = np.array([enc.attention_mask], dtype=np.int64)
                    return self._run_onnx(input_ids, attention_mask)

        out_batches: List[np.ndarray] = []
        batch_size = 32
        with self._infer_lock:
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                encoded = self._batch_tokenizer.encode_batch(chunk)  # type: ignore[union-attr]
                input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
                attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
                out_batches.append(self._run_onnx(input_ids, attention_mask))

        return np.vstack(out_batches) if len(out_batches) > 1 else out_batches[0]
