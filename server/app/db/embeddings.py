"""Standalone persistent CPU ONNX embedders (zero ChromaDB/PyTorch dependency).

Supports:
- `intfloat/multilingual-e5-small` (ONNX INT8, MIT, 384 dims, PT/EN/JA/ZH) when installed via Model Hub.
- `all-MiniLM-L6-v2` (ONNX, Apache-2.0, 384 dims) as zero-friction offline fallback.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urljoin, urlparse

import httpx
import numpy as np

from app.core.config import (
    DEFAULT_EMBEDDING_MODEL_ID,
    EMBEDDING_DIM_BY_MODEL,
    MULTILINGUAL_E5_MODEL_ID,
    QWEN3_EMBEDDING_06B_MODEL_ID,
    QWEN3_EMBEDDING_4B_MODEL_ID,
    QWEN3_EMBEDDING_DIM,
    get_weights_dir,
    get_weights_search_roots,
)
from app.core.execution_policy import WorkloadClass, build_ort_session_config
from app.core.ssrf import validate_ssrf_url

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
MAX_SEQ_LEN = 256
E5_MAX_SEQ_LEN = 512
MODEL_ARCHIVE_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_ARCHIVE_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MODEL_ARCHIVE_ALLOWED_HOSTS = frozenset({"chroma-onnx-models.s3.amazonaws.com"})
MAX_ARCHIVE_DOWNLOAD_BYTES = 120 * 1024 * 1024
MAX_EXTRACTED_BYTES = 150 * 1024 * 1024

# Verified SHA-256 digests for the canonical all-MiniLM-L6-v2 ONNX export
EXPECTED_FILE_SHA256: Dict[str, str] = {
    "model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}

# Verified SHA-256 digests for Xenova/multilingual-e5-small @ 761b726dd34fb83930e26aab4e9ac3899aa1fa78 (MIT)
E5_EXPECTED_FILE_SHA256: Dict[str, str] = {
    "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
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


def _validate_files_in_dir(
    model_dir: Path,
    expected_hashes: Dict[str, str],
    *,
    verify_sha256: bool = True,
) -> bool:
    if not model_dir.is_dir():
        return False
    for fname, expected_hex in expected_hashes.items():
        fp = model_dir / fname
        if not fp.is_file():
            return False
        try:
            if fp.stat().st_size <= 0:
                return False
            if verify_sha256 and _sha256_file(fp) != expected_hex:
                logger.warning(
                    "ONNX embedding file failed SHA-256 check (%s); ignoring dir %s.",
                    fname,
                    model_dir,
                )
                return False
        except OSError:
            return False
    return True


def _validate_model_dir(model_dir: Path, *, verify_sha256: bool = True) -> bool:
    """Checks that MiniLM model.onnx and tokenizer.json exist, are non-empty, and match SHA-256."""
    return _validate_files_in_dir(model_dir, EXPECTED_FILE_SHA256, verify_sha256=verify_sha256)


def _validate_e5_model_dir(model_dir: Path, *, verify_sha256: bool = True) -> bool:
    """Checks that multilingual-e5-small INT8 ONNX assets exist and match pinned SHA-256."""
    return _validate_files_in_dir(model_dir, E5_EXPECTED_FILE_SHA256, verify_sha256=verify_sha256)


def _legacy_chroma_cache_dir() -> Path:
    return Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"


def _validate_archive_url(url: str) -> str:
    ok, safe_url = validate_ssrf_url(url, allow_http_local=False, allow_local_bridge=False)
    if not ok:
        raise ValueError(f"Embedding archive URL blocked by SSRF policy: {safe_url}")
    host = (urlparse(safe_url).hostname or "").lower().rstrip(".")
    if host not in MODEL_ARCHIVE_ALLOWED_HOSTS:
        raise ValueError(f"Embedding archive host '{host}' is not in the allowlist.")
    return safe_url


def _validate_tar_member_safe(member: tarfile.TarInfo) -> None:
    raw_name = member.name or ""
    norm = raw_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/") or (parts and ":" in parts[0]) or ".." in parts:
        raise ValueError(f"Unsafe tar member path blocked (tar-slip): {raw_name!r}")
    if member.issym() or member.islnk():
        raise ValueError(f"Archive link member blocked (symlink/hardlink): {raw_name!r}")
    if not member.isdir() and not member.isfile():
        raise ValueError(f"Special archive member blocked: {raw_name!r}")


def _atomic_write_bytes(dest_path: Path, payload: bytes) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.stem}_", suffix=".tmp", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_minilm_archive_safe(
    archive_path: Path,
    target_dir: Path,
    *,
    expected_archive_sha256: str = MODEL_ARCHIVE_SHA256,
    expected_file_hashes: Optional[Dict[str, str]] = None,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
) -> Path:
    """Fail-closed SHA-256 verification before tarfile.open(), bounded allowlist extraction, and atomic writes."""
    exp_arch = (expected_archive_sha256 or "").strip().lower()
    if len(exp_arch) != 64:
        raise ValueError("Embedding archive extraction requires a pinned 64-char SHA-256 hash.")

    actual_arch = _sha256_file(archive_path).lower()
    if actual_arch != exp_arch:
        raise RuntimeError(
            f"Downloaded all-MiniLM-L6-v2 archive failed SHA-256 verification "
            f"(expected {exp_arch[:12]}..., got {actual_arch[:12]}...)."
        )

    eff_hashes = expected_file_hashes if expected_file_hashes is not None else EXPECTED_FILE_SHA256
    allow_members: Dict[str, str] = {}
    for fname in eff_hashes:
        allow_members[fname] = fname
        allow_members[f"onnx/{fname}"] = fname

    extracted_payloads: Dict[str, bytes] = {}
    total_extracted = 0

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            _validate_tar_member_safe(member)
            norm = member.name.replace("\\", "/").lstrip("./")
            target_name = allow_members.get(norm)
            if target_name is None:
                continue
            if not member.isfile():
                raise ValueError(f"Expected regular file for allowlisted archive entry: {member.name!r}")
            if member.size < 0 or total_extracted + member.size > max_extracted_bytes:
                raise ValueError(f"Archive extraction exceeds max uncompressed limit ({max_extracted_bytes} bytes).")

            src_f = tf.extractfile(member)
            if src_f is None:
                raise ValueError(f"Could not read archive member: {member.name!r}")
            buf = bytearray()
            with src_f:
                while True:
                    chunk = src_f.read(64 * 1024)
                    if not chunk:
                        break
                    total_extracted += len(chunk)
                    if total_extracted > max_extracted_bytes:
                        raise ValueError(
                            f"Archive extraction stream exceeded max uncompressed limit ({max_extracted_bytes} bytes)."
                        )
                    buf.extend(chunk)
            payload = bytes(buf)
            expected_hex = eff_hashes[target_name].strip().lower()
            actual_hex = hashlib.sha256(payload).hexdigest().lower()
            if actual_hex != expected_hex:
                raise RuntimeError(
                    f"Extracted {target_name} failed SHA-256 verification "
                    f"(expected {expected_hex[:12]}..., got {actual_hex[:12]}...)."
                )
            extracted_payloads[target_name] = payload

    missing = [fname for fname in eff_hashes if fname not in extracted_payloads]
    if missing:
        raise RuntimeError(f"Downloaded all-MiniLM-L6-v2 archive missing required files: {missing}")

    target_resolved = target_dir.resolve()
    target_resolved.mkdir(parents=True, exist_ok=True)
    for fname, payload in extracted_payloads.items():
        dest = (target_resolved / fname).resolve()
        if not dest.is_relative_to(target_resolved):
            raise ValueError(f"Unsafe extraction destination blocked: {fname!r}")
        _atomic_write_bytes(dest, payload)

    return target_dir


def _download_model_to(target_dir: Path) -> Path:
    """Downloads and atomically extracts all-MiniLM-L6-v2 ONNX assets with fail-closed SSRF + SHA-256 checks."""
    safe_url = _validate_archive_url(MODEL_ARCHIVE_URL)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading all-MiniLM-L6-v2 ONNX embedding model into %s...", target_dir)

    def _validate_redirect(response: httpx.Response) -> None:
        if response.is_redirect:
            location = response.headers.get("location")
            if location:
                _validate_archive_url(urljoin(str(response.url), location))

    with tempfile.TemporaryDirectory(prefix="amadeus_onnx_dl_", dir=str(target_dir.parent)) as tmp_dir:
        archive_path = Path(tmp_dir) / "onnx.tar.gz"
        downloaded = 0
        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=15.0),
            event_hooks={"response": [_validate_redirect]},
        ) as client:
            with client.stream("GET", safe_url) as resp:
                resp.raise_for_status()
                with open(archive_path, "wb") as out_f:
                    for chunk in resp.iter_bytes(chunk_size=128 * 1024):
                        if not chunk:
                            continue
                        downloaded += len(chunk)
                        if downloaded > MAX_ARCHIVE_DOWNLOAD_BYTES:
                            raise ValueError(
                                f"Embedding archive download exceeded safety limit ({MAX_ARCHIVE_DOWNLOAD_BYTES} bytes)."
                            )
                        out_f.write(chunk)

        return _extract_minilm_archive_safe(archive_path, target_dir)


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


def resolve_multilingual_e5_dir() -> Optional[Path]:
    """Resolves locally installed multilingual-e5-small INT8 ONNX directory (never auto-downloads)."""
    env_dir = (os.environ.get("AMADEUS_E5_MODEL_DIR") or "").strip()
    if env_dir:
        p = Path(env_dir)
        if _validate_e5_model_dir(p, verify_sha256=False):
            return p

    for root in get_weights_search_roots():
        cand = root / "embeddings" / "multilingual-e5-small"
        if _validate_e5_model_dir(cand, verify_sha256=True):
            return cand
    return None


def _configure_tokenizer(
    tok: Any,
    *,
    padded: bool,
    max_seq_len: int = MAX_SEQ_LEN,
    pad_token: str = "[PAD]",
    default_pad_id: int = 0,
) -> Any:
    """Configures truncation/padding compatibly across tokenizers <1.0 and >=1.0."""
    import tokenizers as _tok_mod

    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_seq_len)
    elif hasattr(tok, "truncation"):
        trunc_cls = getattr(_tok_mod, "Truncation", None)
        if trunc_cls is None:
            raise RuntimeError("Unsupported tokenizers API: missing enable_truncation and Truncation")
        tok.truncation = trunc_cls(max_length=max_seq_len)

    if padded:
        pad_id = default_pad_id
        if hasattr(tok, "token_to_id"):
            resolved = tok.token_to_id(pad_token)
            if isinstance(resolved, int):
                pad_id = resolved
        if hasattr(tok, "enable_padding"):
            tok.enable_padding(pad_id=pad_id, pad_token=pad_token, length=None)
        elif hasattr(tok, "padding"):
            pad_cls = getattr(_tok_mod, "Padding", None)
            if pad_cls is None:
                raise RuntimeError("Unsupported tokenizers API: missing enable_padding and Padding")
            tok.padding = pad_cls(pad_id=pad_id, pad_token=pad_token, length=None)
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


def format_e5_query(text: str) -> str:
    clean = str(text or "").strip()
    if clean.lower().startswith("query:"):
        return clean
    return f"query: {clean}"


def format_e5_passage(text: str) -> str:
    clean = str(text or "").strip()
    if clean.lower().startswith("passage:"):
        return clean
    return f"passage: {clean}"


def get_embedder_model_id(embedding_fn: Any) -> str:
    if embedding_fn is None:
        return DEFAULT_EMBEDDING_MODEL_ID
    mid = getattr(embedding_fn, "model_id", None)
    if isinstance(mid, str) and mid.strip():
        return mid.strip()
    return DEFAULT_EMBEDDING_MODEL_ID


def get_embedder_dim(embedding_fn: Any) -> int:
    if embedding_fn is not None:
        raw_dim = getattr(embedding_fn, "dim", None)
        if isinstance(raw_dim, int) and raw_dim > 0:
            return raw_dim
    mid = get_embedder_model_id(embedding_fn)
    return int(EMBEDDING_DIM_BY_MODEL.get(mid, EMBEDDING_DIM))


def is_gpu_embedding_model_id(model_id: Optional[str]) -> bool:
    clean = (model_id or "").strip().lower()
    return clean.startswith("qwen3-embedding")


class _BaseONNXEmbedder:
    """Shared persistent CPU ONNX mean-pooling embedder with zero-padding single-query fast path."""

    dim: int = EMBEDDING_DIM
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID
    prefix_mode: str = "none"
    model_filename: str = "model.onnx"
    max_seq_len: int = MAX_SEQ_LEN
    pad_token: str = "[PAD]"
    default_pad_id: int = 0

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self._explicit_dir = Path(model_dir) if model_dir is not None else None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ready = False
        self._model_dir: Optional[Path] = None
        self._session: Optional[Any] = None
        self._input_names: Sequence[str] = ()
        self._single_tokenizer: Optional[Any] = None
        self._batch_tokenizer: Optional[Any] = None

    def name(self) -> str:
        return self.model_id

    def _resolve_dir(self) -> Path:
        raise NotImplementedError

    def unload(self) -> bool:
        """Releases ONNX Runtime session handles so Windows can delete weight files cleanly."""
        with self._init_lock:
            with self._infer_lock:
                had = self._session is not None or self._ready
                self._session = None
                self._single_tokenizer = None
                self._batch_tokenizer = None
                self._input_names = ()
                self._ready = False
        if had:
            gc.collect()
        return had

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        with self._init_lock:
            if self._ready:
                return
            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_dir = self._explicit_dir if self._explicit_dir is not None else self._resolve_dir()
            providers, so = build_ort_session_config(WorkloadClass.EMBEDDINGS, ort_module=ort)
            self._session = ort.InferenceSession(
                str(model_dir / self.model_filename),
                sess_options=so,
                providers=providers,
            )
            self._input_names = tuple(inp.name for inp in self._session.get_inputs())

            tok_path = str(model_dir / "tokenizer.json")
            self._single_tokenizer = _configure_tokenizer(
                Tokenizer.from_file(tok_path),
                padded=False,
                max_seq_len=self.max_seq_len,
                pad_token=self.pad_token,
                default_pad_id=self.default_pad_id,
            )
            self._batch_tokenizer = _configure_tokenizer(
                Tokenizer.from_file(tok_path),
                padded=True,
                max_seq_len=self.max_seq_len,
                pad_token=self.pad_token,
                default_pad_id=self.default_pad_id,
            )
            self._model_dir = model_dir
            self._ready = True

    def _run_onnx(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        onnx_input: Dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if not self._input_names or "token_type_ids" in self._input_names:
            onnx_input["token_type_ids"] = np.zeros_like(input_ids)
        last_hidden = self._session.run(None, onnx_input)[0]  # type: ignore[union-attr]
        mask_exp = np.broadcast_to(np.expand_dims(attention_mask, -1), last_hidden.shape)
        pooled = np.sum(last_hidden * mask_exp, axis=1) / np.clip(mask_exp.sum(axis=1), a_min=1e-9, a_max=None)
        return _normalize_l2(pooled)

    def _encode_raw(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        self._ensure_ready()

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

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_raw([str(text or "")])

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_raw([str(t or "") for t in texts])

    def __call__(self, input: Sequence[str]) -> np.ndarray:
        return self.embed_passages(input)


class ONNXMiniLM_L6_V2(_BaseONNXEmbedder):
    """Persistent CPU ONNXMiniLM_L6_V2 embedder (zero-friction offline fallback)."""

    model_id: str = DEFAULT_EMBEDDING_MODEL_ID
    prefix_mode: str = "none"
    model_filename: str = "model.onnx"
    max_seq_len: int = MAX_SEQ_LEN
    pad_token: str = "[PAD]"
    default_pad_id: int = 0

    def name(self) -> str:
        return "default"

    def _resolve_dir(self) -> Path:
        return resolve_embedding_model_dir(allow_download=True)


class ONNXMultilingualE5Small(_BaseONNXEmbedder):
    """Persistent CPU ONNX INT8 intfloat/multilingual-e5-small embedder (MIT, PT/EN/JA/ZH)."""

    model_id: str = MULTILINGUAL_E5_MODEL_ID
    prefix_mode: str = "e5"
    model_filename: str = "model_quantized.onnx"
    max_seq_len: int = E5_MAX_SEQ_LEN
    pad_token: str = "<pad>"
    default_pad_id: int = 1

    def _resolve_dir(self) -> Path:
        resolved = resolve_multilingual_e5_dir()
        if resolved is None:
            raise FileNotFoundError(
                "multilingual-e5-small ONNX INT8 pack is not installed. Download it via Model Hub first."
            )
        return resolved

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_raw([format_e5_query(text)])

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_raw([format_e5_passage(t) for t in texts])


class LocalGPUWorkerEmbedder:
    """Client embedder backed strictly by local gpu_worker (/v1/rag/embed, MRL 1024-d, Bearer auth)."""

    prefix_mode: str = "qwen3_instruct"

    def __init__(
        self,
        *,
        worker_url: str,
        model_id: str = QWEN3_EMBEDDING_06B_MODEL_ID,
        dim: int = QWEN3_EMBEDDING_DIM,
        timeout_sec: float = 5.0,
    ) -> None:
        self.worker_url = (worker_url or "").strip().rstrip("/")
        self.model_id = (model_id or QWEN3_EMBEDDING_06B_MODEL_ID).strip()
        self.dim = int(dim)
        self.timeout_sec = max(0.5, float(timeout_sec))

    def name(self) -> str:
        return self.model_id

    def _post_embed(self, texts: List[str], *, is_query: bool) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        from app.services.qwen_tts.qwen_manager import QwenTTSManager

        if not self.worker_url or QwenTTSManager.is_remote_url(self.worker_url):
            raise RuntimeError("LocalGPUWorkerEmbedder only permits local loopback gpu_worker URLs.")
        headers = QwenTTSManager.build_auth_headers(self.worker_url)
        with httpx.Client(timeout=httpx.Timeout(self.timeout_sec, connect=1.0), follow_redirects=False) as client:
            resp = client.post(
                f"{self.worker_url}/v1/rag/embed",
                json={
                    "texts": texts,
                    "is_query": bool(is_query),
                    "model_id": self.model_id,
                    "mrl_dim": self.dim,
                },
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        vecs = np.asarray(data.get("embeddings") or [], dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(texts) or vecs.shape[1] != self.dim:
            raise ValueError(
                f"Unexpected embedding shape from gpu_worker: expected ({len(texts)}, {self.dim}), got {vecs.shape}"
            )
        return _normalize_l2(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        return self._post_embed([str(text or "")], is_query=True)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._post_embed([str(t or "") for t in texts], is_query=False)

    def __call__(self, input: Sequence[str]) -> np.ndarray:
        return self.embed_passages(input)


def build_default_embedder() -> _BaseONNXEmbedder:
    """Selects multilingual-e5-small when installed locally, falling back cleanly to all-MiniLM-L6-v2."""
    pref = (os.environ.get("AMADEUS_EMBEDDING_MODEL") or "auto").strip().lower()
    if pref != "minilm":
        e5_dir = resolve_multilingual_e5_dir()
        if e5_dir is not None:
            return ONNXMultilingualE5Small(model_dir=e5_dir)
    return ONNXMiniLM_L6_V2()
