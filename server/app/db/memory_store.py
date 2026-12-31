from collections import OrderedDict
import hashlib
import logging
import math
import os
import re
import json
import shutil
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.config import (
    CONSERVATIVE_UNKN_UPSERT_MAX_DISTANCE,
    DEFAULT_EMBEDDING_MODEL_ID,
    DEFAULT_PERSONA_ID,
    EMBEDDING_DIM,
    ENTITY_TAG_STOPWORDS,
    EXEMPLAR_MAX_DISTANCE,
    EXEMPLAR_MAX_DISTANCE_BY_MODEL,
    FTS_TRIGRAM_SCHEMA_VERSION,
    MAX_CONTRADICTIONS_PER_CYCLE,
    MAX_CORRECTIVE_CONTEXT_CHARS,
    MAX_ENTITY_TAGS_PER_MEMORY,
    MEMORY_MAX_DISTANCE,
    MEMORY_MAX_DISTANCE_BY_MODEL,
    QWEN3_EMBEDDING_CALIBRATED,
    SQLITE_PATH,
    CHROMA_DIR,
    UPSERT_MAX_DISTANCE,
    UPSERT_MAX_DISTANCE_BY_MODEL,
    VALID_CLOSURE_STATES,
    VALID_EDGE_REL_TYPES,
    VALID_LIFE_DOMAINS,
    VALID_MEMORY_TYPES,
)
from app.services.persona_service import resolve_persona_id
from app.db.approval_store import ToolApprovalMixin
from app.db.chroma_migration import migrate_legacy_chroma_to_sqlite_vec
from app.db.cognitive_store import CognitiveStateMixin
from app.db.embeddings import (
    ONNXMiniLM_L6_V2,
    build_default_embedder,
    get_embedder_dim,
    get_embedder_model_id,
    is_gpu_embedding_model_id,
    serialize_f32,
)
from app.db.hybrid_search import (
    HybridSearchMixin,
    _compute_actr_boost,
    _count_term_hits,
    _extract_fts_terms,
    _strip_accents,
)
from app.db.memory_graph import MemoryGraphIndex
from app.db.schema import (
    EMBEDDING_DIM_META_KEY,
    backup_sqlite_database,
    bump_memory_graph_revision,
    delete_exemplar_ids,
    delete_fts_ids,
    delete_memory_edges,
    delete_memory_vecs,
    get_schema_meta,
    get_sqlite_vec_version,
    get_stored_embedding_dim,
    init_sqlite_schema,
    load_sqlite_vec,
    recreate_vec_tables,
    rebuild_fts,
    set_schema_meta,
    sync_fts_row,
    upsert_exemplar_row_and_vec,
    upsert_memory_vec,
)
from app.db.session_store import SessionStoreMixin

logger = logging.getLogger(__name__)


def _sanitize_field(value: Optional[str], max_len: int) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_len]


def _infer_memory_type(category: str) -> str:
    cat = (category or "").strip().lower()
    if cat == "anecdote":
        return "episodic"
    if cat == "relationship":
        return "opinion"
    return "semantic"


def _normalize_memory_type(memory_type: Optional[str], category: str) -> str:
    if memory_type is None or not str(memory_type).strip():
        return _infer_memory_type(category)
    clean = str(memory_type).strip().lower()
    if clean not in VALID_MEMORY_TYPES:
        raise ValueError(
            f"Invalid memory_type '{memory_type}'. Allowed: {', '.join(VALID_MEMORY_TYPES)}."
        )
    return clean


def _normalize_closure_state(closure_state: Optional[str], *, default: str = "open") -> str:
    if closure_state is None or not str(closure_state).strip():
        return default
    clean = str(closure_state).strip().lower()
    if clean not in VALID_CLOSURE_STATES:
        raise ValueError(
            f"Invalid closure_state '{closure_state}'. Allowed: {', '.join(VALID_CLOSURE_STATES)}."
        )
    return clean


def _normalize_emotional_intensity(emotional_intensity: Optional[float], *, default: float = 0.0) -> float:
    if emotional_intensity is None:
        return default
    if isinstance(emotional_intensity, bool):
        raise ValueError("emotional_intensity must be numeric.")
    val = float(emotional_intensity)
    if not math.isfinite(val):
        raise ValueError("emotional_intensity must be finite.")
    return max(0.0, min(1.0, val))


def _normalize_edge_rel_type(rel_type: str) -> str:
    clean = str(rel_type or "").strip().lower()
    if clean not in VALID_EDGE_REL_TYPES:
        raise ValueError(
            f"Invalid rel_type '{rel_type}'. Allowed: {', '.join(VALID_EDGE_REL_TYPES)}."
        )
    return clean


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_TAG_SPLIT_RE = re.compile(r"[,;\n|]+")
_POLARITY_NEG_RE = re.compile(
    r"(?:\b(?:n[ãa]o|nunca|jamais|deix(?:ei|ou)\s+de|par(?:ei|ou)\s+de|n[ãa]o\s+mais|"
    r"not|never|no\s+longer|stopped|quit|don't|doesn't|didn't|won't|can't|cannot)\b|"
    r"ない|ません|やめた|不再|没有|没|不是|不喝|不吃|不用|不住|停止)",
    re.IGNORECASE,
)
_TRANSITION_UPDATE_RE = re.compile(
    r"(?:\b(?:deix(?:ei|ou)\s+de|par(?:ei|ou)\s+de|mud(?:ei|ou)(?:\s+para|-se)?|troc(?:uei|ou)|migr(?:ei|ou)\s+para|substitu(?:i|iu)|agora\s+s[óo]|"
    r"switched\s+(?:from|to)|migrated\s+(?:from|to)|moved\s+to|replaced\s+with|no\s+longer|stopped|quit)\b|"
    r"引っ越した|変えた|切り替えた|やめた|移行した|不再|换了|改喝|改用|搬到|迁移到)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_MID_ENTITY_RE = re.compile(r"(?<!^)(?<![.!?:\n]\s)\b([A-ZÀ-ÖØ-Þ][a-zA-ZÀ-ÖØ-öø-ÿ0-9_-]{2,})\b")
_GENERIC_PROPER_STOP = frozenset({
    "operador", "operator", "usuario", "user", "amadeus", "kurisu", "assistant",
    "projeto", "project", "sistema", "system", "linguagem", "language",
})


def _normalize_life_domain(life_domain: Optional[str]) -> str:
    if life_domain is None or not str(life_domain).strip():
        return "general"
    clean = str(life_domain).strip().lower()
    return clean if clean in VALID_LIFE_DOMAINS else "general"


def normalize_entity_tags(raw: Any, max_tags: int = MAX_ENTITY_TAGS_PER_MEMORY) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = _TAG_SPLIT_RE.split(raw)
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(item) for item in raw]
    else:
        parts = [str(raw)]
    out: List[str] = []
    seen = set()
    for part in parts:
        clean = unicodedata.normalize("NFKC", str(part or "")).strip().lower()
        clean = re.sub(r"[\x00-\x1f\x7f]+", " ", clean)
        clean = re.sub(r"\s+", " ", clean).strip(" ,.;:!?\"'()[]{}")
        if not clean or clean in ENTITY_TAG_STOPWORDS:
            continue
        has_cjk = bool(_CJK_CHAR_RE.search(clean))
        if has_cjk:
            if len(clean) < 2:
                continue
        elif len(clean) < 3 or clean.isdigit():
            continue
        clean = clean[:40]
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= max_tags:
                break
    return out


def _serialize_entity_tags(tags: Sequence[str]) -> str:
    return ",".join(normalize_entity_tags(tags))


def _merge_corrective_context(old_ctx: str, new_ctx: str) -> str:
    old_clean = _sanitize_field(old_ctx, MAX_CORRECTIVE_CONTEXT_CHARS)
    new_clean = _sanitize_field(new_ctx, MAX_CORRECTIVE_CONTEXT_CHARS)
    if not new_clean:
        return old_clean
    if not old_clean:
        return new_clean
    old_norm = _strip_accents(old_clean).lower().strip()
    new_norm = _strip_accents(new_clean).lower().strip()
    if new_norm in old_norm:
        return old_clean
    if old_norm in new_norm:
        return new_clean
    return f"{old_clean}; {new_clean}"[:MAX_CORRECTIVE_CONTEXT_CHARS]


def _extract_mid_proper_entities(text: str) -> set[str]:
    ents: set[str] = set()
    for m in _MID_ENTITY_RE.finditer(text or ""):
        tok = _strip_accents(m.group(1)).lower()
        if tok not in _GENERIC_PROPER_STOP:
            ents.add(tok)
    return ents


_EXCLUSIVE_SLOT_RE = re.compile(
    r"(?:\b(?:mora\s+em|vive\s+em|nasceu\s+em|trabalha\s+n[ao]|lives\s+in|born\s+in|works\s+at)\b|に住んで|住在)",
    re.IGNORECASE,
)


def _has_contradiction_signal(old_content: str, new_content: str, *, same_title: bool = False) -> bool:
    """Deterministic 4-language guard distinguishing contradictions from Observations paraphrases."""
    old_neg = bool(_POLARITY_NEG_RE.search(old_content or ""))
    new_neg = bool(_POLARITY_NEG_RE.search(new_content or ""))
    if old_neg != new_neg:
        return True
    if _TRANSITION_UPDATE_RE.search(new_content or "") and not _TRANSITION_UPDATE_RE.search(old_content or ""):
        return True

    # Only supersede when BOTH old and new contain mutually conflicting numeric values
    # or disjoint proper entities inside an exclusive single-value slot (never complementary tech stacks like Python + FastAPI).
    old_nums = set(_NUM_TOKEN_RE.findall(old_content or ""))
    new_nums = set(_NUM_TOKEN_RE.findall(new_content or ""))
    if old_nums and new_nums and (old_nums - new_nums) and (new_nums - old_nums):
        return True
    if _EXCLUSIVE_SLOT_RE.search(old_content or "") and _EXCLUSIVE_SLOT_RE.search(new_content or ""):
        old_ents = _extract_mid_proper_entities(old_content or "")
        new_ents = _extract_mid_proper_entities(new_content or "")
        if old_ents and new_ents and (old_ents - new_ents) and (new_ents - old_ents):
            return True
    return False


# Backwards-compatible alias for tests/callers importing _PersistentDefaultEF
_PersistentDefaultEF = ONNXMiniLM_L6_V2


class MemoryStore(HybridSearchMixin, SessionStoreMixin, CognitiveStateMixin, ToolApprovalMixin):
    def __init__(
        self,
        sqlite_path: Path = SQLITE_PATH,
        chroma_dir: Optional[Path] = CHROMA_DIR,
        embedding_fn: Optional[Any] = None,
    ):
        self.sqlite_path = Path(sqlite_path)
        self.chroma_dir = Path(chroma_dir) if chroma_dir is not None else None
        self.embedding_fn = embedding_fn if embedding_fn is not None else build_default_embedder()
        self._canonical_keywords: Dict[str, List[str]] = {}
        self._local = threading.local()
        self._embed_lock = threading.Lock()
        self._embed_cache: OrderedDict[str, List[float]] = OrderedDict()
        self._core_memory_lock = threading.Lock()
        self._core_memory_cache: Dict[str, Dict[str, Any]] = {}
        self._persona_memory_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._affect_lock = threading.Lock()
        self._affect_cache: Dict[str, Dict[str, Any]] = {}
        self._memory_graph = MemoryGraphIndex()
        self._write_lock = threading.Lock()
        self._init_sqlite()

    @property
    def memory_graph(self) -> MemoryGraphIndex:
        return self._memory_graph

    def get_embedding_model_id(self) -> str:
        return get_embedder_model_id(self.embedding_fn)

    def get_embedding_dim(self) -> int:
        return get_embedder_dim(self.embedding_fn)

    def get_stored_embedding_dim(self) -> int:
        with self._conn() as conn:
            return get_stored_embedding_dim(conn)

    def is_vector_dimension_compatible(self, vec: Optional[Sequence[float]] = None) -> bool:
        stored_dim = self.get_stored_embedding_dim()
        active_dim = len(vec) if vec is not None else self.get_embedding_dim()
        return int(active_dim) == int(stored_dim)

    def get_memory_max_distance(self) -> float:
        mid = self.get_embedding_model_id()
        if mid in MEMORY_MAX_DISTANCE_BY_MODEL:
            return float(MEMORY_MAX_DISTANCE_BY_MODEL[mid])
        return float(MEMORY_MAX_DISTANCE)

    def get_exemplar_max_distance(self) -> float:
        mid = self.get_embedding_model_id()
        if mid in EXEMPLAR_MAX_DISTANCE_BY_MODEL:
            return float(EXEMPLAR_MAX_DISTANCE_BY_MODEL[mid])
        return float(EXEMPLAR_MAX_DISTANCE)

    def get_upsert_max_distance(self) -> float:
        mid = self.get_embedding_model_id()
        if mid in UPSERT_MAX_DISTANCE_BY_MODEL:
            return float(UPSERT_MAX_DISTANCE_BY_MODEL[mid])
        if is_gpu_embedding_model_id(mid) and not QWEN3_EMBEDDING_CALIBRATED:
            # Conservative dedup cutoff until empirical GPU calibration is run.
            return float(CONSERVATIVE_UNKN_UPSERT_MAX_DISTANCE)
        return float(UPSERT_MAX_DISTANCE)

    def unload_embedder(self) -> bool:
        """Releases any open ONNX session held by the active embedder (safe for Windows file deletion)."""
        with self._embed_lock:
            self._embed_cache.clear()
        unload_fn = getattr(self.embedding_fn, "unload", None)
        if callable(unload_fn):
            return bool(unload_fn())
        return False

    def switch_embedder(
        self,
        new_embedder: Any,
        *,
        create_backup: bool = True,
        allow_downgrade: bool = True,
    ) -> Dict[str, Any]:
        """Swaps the active embedder and atomically migrates vector indexes if model_id or dim changed."""
        previous_embedder = self.embedding_fn
        self.unload_embedder()
        self.embedding_fn = new_embedder
        try:
            return self.sync_embedding_schema_if_needed(
                create_backup=create_backup,
                allow_downgrade=allow_downgrade,
            )
        except Exception:
            self.unload_embedder()
            self.embedding_fn = previous_embedder
            with self._embed_lock:
                self._embed_cache.clear()
            raise

    def _embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts or self.embedding_fn is None:
            return []
        passages_fn = getattr(type(self.embedding_fn), "embed_passages", None)
        raw = passages_fn(self.embedding_fn, list(texts)) if callable(passages_fn) else self.embedding_fn(list(texts))
        if raw is None or len(raw) == 0:
            return []
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in raw]

    def _embed_passage(self, text: str) -> Optional[List[float]]:
        """Computes a single passage embedding (with asymmetric 'passage: ' prefix for E5)."""
        key = (text or "").strip()
        if not key or self.embedding_fn is None:
            return None
        try:
            vecs = self._embed_texts([key])
            return vecs[0] if vecs else None
        except Exception:
            return None

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """Computes the query embedding once and reuses it across memory + exemplar queries."""
        key = (query or "").strip()
        if not key or self.embedding_fn is None:
            return None
        with self._embed_lock:
            cached = self._embed_cache.get(key)
            if cached is not None:
                self._embed_cache.move_to_end(key)
                return cached
        try:
            query_fn = getattr(type(self.embedding_fn), "embed_query", None)
            raw = query_fn(self.embedding_fn, key) if callable(query_fn) else self.embedding_fn([key])
            if raw is None or len(raw) == 0:
                return None
            vec = raw[0]
            vec_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        except Exception:
            return None
        with self._embed_lock:
            self._embed_cache[key] = vec_list
            self._embed_cache.move_to_end(key)
            if len(self._embed_cache) > 32:
                self._embed_cache.popitem(last=False)
        return vec_list

    def warmup_embeddings(self) -> float:
        """Primes the ONNX embedding model at server boot so Turn 1 avoids the cold-load stall."""
        t0 = time.perf_counter()
        self._embed_query("amadeus warmup")
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        load_sqlite_vec(conn)
        return conn

    @contextmanager
    def connection_scope(self):
        """Reuses a single SQLite connection on the current thread across a turn (reentrant)."""
        existing = getattr(self._local, "conn", None)
        created_here = existing is None
        conn = self._open_conn() if created_here else existing
        if created_here:
            self._local.conn = conn
        try:
            yield conn
        finally:
            if created_here:
                self._local.conn = None
                conn.close()

    @contextmanager
    def _conn(self):
        scoped = getattr(self._local, "conn", None)
        if scoped is not None:
            prev_factory = scoped.row_factory
            try:
                with scoped:
                    yield scoped
            finally:
                scoped.row_factory = prev_factory
            return

        conn = self._open_conn()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_sqlite(self, legacy_chroma_override: Optional[Path] = None):
        legacy_dir = legacy_chroma_override if legacy_chroma_override is not None else self.chroma_dir
        with self._conn() as conn:
            init_sqlite_schema(conn, initial_dim=self.get_embedding_dim())
            self._migration_report = migrate_legacy_chroma_to_sqlite_vec(
                conn,
                legacy_dir,
                self._embed_texts,
                canonical_keywords=self._canonical_keywords,
            )
            self._hydrate_core_memory_cache(conn)
            self._hydrate_affect_cache(conn)

    def get_vector_count(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0])

    def get_exemplar_count(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM exemplars_vec").fetchone()[0])

    def get_sqlite_vec_version(self) -> str:
        with self._conn() as conn:
            return get_sqlite_vec_version(conn)

    @staticmethod
    def _sync_fts_row(
        conn: sqlite3.Connection,
        mem_id: str,
        source: str,
        title: str,
        content: str,
        keywords: str = "",
    ) -> None:
        sync_fts_row(conn, mem_id, source, title, content, keywords)

    @staticmethod
    def _delete_fts_ids(conn: sqlite3.Connection, ids: List[str]) -> None:
        delete_fts_ids(conn, ids)

    @staticmethod
    def _rebuild_fts(conn: sqlite3.Connection) -> None:
        rebuild_fts(conn)

    def reload_after_restore(
        self,
        extracted_db: Path,
        legacy_chroma: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Atomically swaps SQLite (cleaning WAL/SHM), runs idempotent vec migration if needed, and reloads RAM caches."""
        with self._write_lock:
            scoped = getattr(self._local, "conn", None)
            if scoped is not None:
                try:
                    scoped.close()
                except Exception:
                    pass
                self._local.conn = None

            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            if self.sqlite_path.is_file():
                try:
                    conn = sqlite3.connect(str(self.sqlite_path))
                    try:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    finally:
                        conn.close()
                except Exception as exc:
                    logger.debug("WAL checkpoint before restore skipped: %s", exc)
                shutil.copy2(self.sqlite_path, self.sqlite_path.parent / f"{self.sqlite_path.name}.bak")

            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.sqlite_path}{suffix}")
                if sidecar.exists():
                    try:
                        sidecar.unlink()
                    except OSError:
                        pass

            shutil.copy2(extracted_db, self.sqlite_path)

            with self._embed_lock:
                self._embed_cache.clear()
            self._memory_graph.clear()
            self._init_sqlite(legacy_chroma_override=legacy_chroma)

        return {"restored": ["amadeus.db"], "restart_required": False}

    def upsert_exemplars(self, rows: List[Dict[str, Any]]) -> int:
        """Upserts exemplar dicts ({id, user, assistant, lang, persona_id, source_tag, intent, has_ja, dataset_hash})."""
        if not rows:
            return 0
        docs = [str(r.get("user") or "") for r in rows]
        vecs = self._embed_texts(docs)
        with self._write_lock:
            with self._conn() as conn:
                for row, vec in zip(rows, vecs):
                    upsert_exemplar_row_and_vec(conn, row, serialize_f32(vec))
                conn.commit()
        return len(rows)

    def seed_exemplars(
        self,
        dataset_path: Path,
        persona_id: Optional[str] = None,
        source_tag: str = "default",
    ):
        """
        Seeds dialogue exemplars from a JSONL dataset into SQLite (exemplars + exemplars_vec)
        scoped by persona_id, source_tag ('curated' vs 'vn_local'), and intent.
        """
        if not dataset_path.exists():
            return

        pid = resolve_persona_id(persona_id)
        tag = re.sub(r"[^a-zA-Z0-9_-]", "", source_tag or "default") or "default"
        raw_bytes = dataset_path.read_bytes()
        dataset_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        lines = [line.strip() for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        total_lines = len(lines)

        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            existing_rows = conn.execute(
                "SELECT id, dataset_hash, lang FROM exemplars WHERE persona_id = ? AND source_tag = ?",
                (pid, tag),
            ).fetchall()
            existing_ids = [r["id"] for r in existing_rows]
            if len(existing_rows) == total_lines and total_lines > 0:
                if all(r["dataset_hash"] == dataset_hash and r["lang"] for r in existing_rows):
                    vec_matched = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM exemplars_vec v "
                            "JOIN exemplars e ON e.id = v.exemplar_id "
                            "WHERE e.persona_id = ? AND e.source_tag = ?",
                            (pid, tag),
                        ).fetchone()[0]
                    )
                    if vec_matched == total_lines:
                        return

        parsed_rows: List[Dict[str, Any]] = []
        for idx, line in enumerate(lines):
            try:
                data = json.loads(line)
                msgs = data.get("messages", [])
                user_text = next((m["content"] for m in msgs if m["role"] == "user"), "")
                asst_text = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                lang = (data.get("lang") or "pt").strip().lower()[:2]
                intent = (data.get("intent") or "general").strip().lower()
                row_pid = resolve_persona_id(data.get("persona_id") or pid)
                if user_text and asst_text:
                    ex_id = f"{row_pid}_{tag}_ex_{idx}"
                    parsed_rows.append({
                        "id": ex_id,
                        "user": user_text,
                        "assistant": asst_text,
                        "lang": lang,
                        "persona_id": row_pid,
                        "source_tag": tag,
                        "has_ja": "<!--ja:" in asst_text,
                        "intent": intent,
                        "dataset_hash": dataset_hash,
                    })
            except Exception as e:
                logger.warning("[Amadeus Core] Error parsing exemplar line %s: %s", idx, e)

        if parsed_rows:
            docs = [r["user"] for r in parsed_rows]
            vecs = self._embed_texts(docs)
            new_id_set = {r["id"] for r in parsed_rows}
            stale_ids = [eid for eid in existing_ids if eid not in new_id_set]
            with self._write_lock:
                with self._conn() as conn:
                    if stale_ids:
                        delete_exemplar_ids(conn, stale_ids)
                    for row, vec in zip(parsed_rows, vecs):
                        upsert_exemplar_row_and_vec(conn, row, serialize_f32(vec))
                    conn.commit()
            logger.info(
                "[Amadeus Core] sqlite-vec seeded with %d exemplars for persona '%s' (%s).",
                len(parsed_rows),
                pid,
                tag,
            )

    def _run_exemplar_query(
        self,
        query: str,
        query_vec: Optional[List[float]],
        limit: int,
        filters: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        vec = query_vec if query_vec is not None else self._embed_query(query)
        if vec is None or limit <= 0 or not self.is_vector_dimension_compatible(vec):
            return []
        vec_bytes = serialize_f32(vec)

        where_parts = ["embedding MATCH ?", "k = ?"]
        params: List[Any] = [vec_bytes, int(limit)]
        for col in ("persona_id", "lang", "intent", "has_ja"):
            if col in filters and filters[col] is not None:
                where_parts.append(f"{col} = ?")
                val = filters[col]
                params.append(1 if (col == "has_ja" and bool(val)) else (0 if col == "has_ja" else val))

        sql = f"""
            WITH knn AS (
                SELECT exemplar_id, distance
                FROM exemplars_vec
                WHERE {' AND '.join(where_parts)}
            )
            SELECT knn.distance, e.user_text, e.assistant_text, e.lang, e.persona_id, e.intent
            FROM knn
            JOIN exemplars e ON e.id = knn.exemplar_id
            ORDER BY knn.distance ASC
        """
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def search_exemplars(
        self,
        query: str,
        n_results: int = 2,
        max_distance: Optional[float] = None,
        lang: Optional[str] = None,
        persona_id: Optional[str] = None,
        intent: Optional[str] = None,
        require_ja: bool = False,
    ) -> List[Dict[str, str]]:
        """
        Retrieves semantically relevant dialogue exemplars within max_distance,
        filtered by persona_id and language, falling back to English VN cadence exemplars
        or <!--ja:...-->-tagged exemplars when needed.
        """
        count = self.get_exemplar_count()
        if count == 0:
            return []

        eff_max_dist = float(max_distance) if max_distance is not None else self.get_exemplar_max_distance()
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        eff_lang = lang.strip().lower()[:2] if lang else None
        fetch_limit = min(max(n_results * 3, 6), count)
        query_vec = self._embed_query(query)

        def _collect(
            rows: List[Dict[str, Any]],
            dist_limit: float = eff_max_dist,
            lang_bonus: float = 0.0,
        ) -> List[Tuple[float, Dict[str, str]]]:
            out: List[Tuple[float, Dict[str, str]]] = []
            for r in rows:
                dist = float(r["distance"]) ** 2
                if dist > dist_limit:
                    continue
                asst = str(r.get("assistant_text") or "")
                if require_ja and "<!--ja:" not in asst:
                    continue
                ex_intent = str(r.get("intent") or "general")
                eff_dist = dist - lang_bonus - (0.08 if intent and ex_intent == intent else 0.0)
                out.append((
                    eff_dist,
                    {
                        "user": str(r.get("user_text") or ""),
                        "assistant": asst,
                        "lang": str(r.get("lang") or "pt"),
                        "personaId": str(r.get("persona_id") or DEFAULT_PERSONA_ID),
                        "intent": ex_intent,
                    },
                ))
            return out

        filters: Dict[str, Any] = {}
        if eff_pid:
            filters["persona_id"] = eff_pid
        if eff_lang:
            filters["lang"] = eff_lang
        if require_ja:
            filters["has_ja"] = True

        candidates: List[Tuple[float, Dict[str, str]]] = []
        with self.connection_scope():
            try:
                candidates.extend(
                    _collect(self._run_exemplar_query(query, query_vec, fetch_limit, filters), eff_max_dist, lang_bonus=0.25)
                )
            except Exception:
                pass

            # Backfill remaining slots: exhaust same-language relaxed matches before any cross-lang fallback
            if len(candidates) < n_results and eff_pid:
                seen_asst = {c[1]["assistant"] for c in candidates}
                backfill_queries: List[Tuple[Dict[str, Any], float, float]] = []
                if eff_lang:
                    same_base: Dict[str, Any] = {"persona_id": eff_pid, "lang": eff_lang}
                    if require_ja:
                        same_base["has_ja"] = True
                    same_intent_limit = max(eff_max_dist, 1.95 if require_ja else 1.85)
                    same_general_limit = max(eff_max_dist, 1.95 if require_ja else 1.70)
                    if intent:
                        backfill_queries.append(({**same_base, "intent": intent}, same_intent_limit, 0.25))
                    backfill_queries.append((same_base, same_general_limit, 0.25))
                    # Only fall back to English VN cadence when require_ja=False (prevents PT->EN leakage on canonicalVoice)
                    if not require_ja and eff_lang != "en":
                        if intent:
                            backfill_queries.append(({"persona_id": eff_pid, "lang": "en", "intent": intent}, max(eff_max_dist, 1.95), 0.0))
                        backfill_queries.append(({"persona_id": eff_pid, "lang": "en"}, max(eff_max_dist, 1.85), 0.0))
                elif require_ja:
                    if intent:
                        backfill_queries.append(({"persona_id": eff_pid, "has_ja": True, "intent": intent}, max(eff_max_dist, 1.95), 0.0))
                    backfill_queries.append(({"persona_id": eff_pid, "has_ja": True}, max(eff_max_dist, 1.95), 0.0))

                for fb_filters, fb_limit, fb_bonus in backfill_queries:
                    if len(candidates) >= n_results:
                        break
                    try:
                        fb_rows = self._run_exemplar_query(query, query_vec, fetch_limit, fb_filters)
                        for score, item in _collect(fb_rows, dist_limit=fb_limit, lang_bonus=fb_bonus):
                            if item["assistant"] not in seen_asst:
                                candidates.append((score, item))
                                seen_asst.add(item["assistant"])
                    except Exception:
                        continue
            elif not candidates and not eff_pid:
                try:
                    candidates.extend(
                        _collect(self._run_exemplar_query(query, query_vec, fetch_limit, {}), eff_max_dist, lang_bonus=0.0)
                    )
                except Exception:
                    pass

        candidates.sort(key=lambda pair: pair[0])
        return [item for _, item in candidates[:n_results]]

    def rebuild_index(self, canonical_memories: Optional[List[Dict[str, Any]]] = None) -> int:
        """
        Rebuilds the sqlite-vec (memories_vec) and FTS5 indexes from active SQLite memories (valid_to IS NULL).
        """
        if canonical_memories:
            for mem in canonical_memories:
                if mem.get("id") and mem.get("triggerKeywords"):
                    self._canonical_keywords[mem["id"]] = mem["triggerKeywords"]

        with self._write_lock:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT id, category, title, content, emotional_weight, source, COALESCE(keywords, '') AS keywords, "
                    "COALESCE(persona_id, 'amadeus_kurisu') AS persona_id "
                    "FROM memories WHERE valid_to IS NULL"
                ).fetchall()

            docs: List[str] = []
            for row in rows:
                mem_id = row["id"]
                doc_text = f"{row['title']}: {row['content']}"
                kw_list = self._canonical_keywords.get(mem_id, [])
                keywords = " ".join(kw_list) if kw_list else (row["keywords"] or "").strip()
                docs.append(f"{doc_text} (keywords: {keywords})" if keywords else doc_text)

            vecs = self._embed_texts(docs) if docs else []
            current_dim = len(vecs[0]) if vecs else self.get_embedding_dim()

            with self._conn() as conn:
                self._rebuild_fts(conn)
                stored_dim = get_stored_embedding_dim(conn)
                if stored_dim != current_dim:
                    recreate_vec_tables(conn, current_dim)
                else:
                    conn.execute("DELETE FROM memories_vec")
                for row, vec in zip(rows, vecs):
                    upsert_memory_vec(
                        conn,
                        row["id"],
                        resolve_persona_id(row["persona_id"]),
                        row["source"] or "canonical",
                        serialize_f32(vec),
                    )
                set_schema_meta(conn, "embedding_model_id", self.get_embedding_model_id())
                set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(current_dim))
                set_schema_meta(conn, "fts_trigram_version", FTS_TRIGRAM_SCHEMA_VERSION)
                conn.commit()
            return len(rows)

    def sync_embedding_schema_if_needed(
        self,
        *,
        create_backup: bool = True,
        allow_downgrade: bool = False,
    ) -> Dict[str, Any]:
        """Atomically re-embeds memories + exemplars when active embedding_model_id or dim diverges from schema_meta.

        Supports dynamic sqlite-vec dimension changes (e.g. 384-d <-> 1024-d) via recreate_vec_tables(),
        creates a .pre-<model>.bak backup before mutation, rolls back safely on re-embed/write error,
        and refuses silent boot downgrades from GPU Qwen3-Embedding when gpu_worker is warming up/offline.
        """
        current_model = self.get_embedding_model_id()
        current_dim = self.get_embedding_dim()
        with self._conn() as conn:
            stored_model = get_schema_meta(conn, "embedding_model_id")
            stored_dim_meta = get_schema_meta(conn, EMBEDDING_DIM_META_KEY)
            stored_dim = get_stored_embedding_dim(conn)
            stored_tri_ver = get_schema_meta(conn, "fts_trigram_version")
            vec_count = int(conn.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0])
            ex_vec_count = int(conn.execute("SELECT COUNT(*) FROM exemplars_vec").fetchone()[0])

        has_existing_vecs = (vec_count + ex_vec_count) > 0
        effective_stored = stored_model or (DEFAULT_EMBEDDING_MODEL_ID if has_existing_vecs else None)

        if effective_stored is None:
            with self._write_lock:
                with self._conn() as conn:
                    if stored_dim != current_dim:
                        recreate_vec_tables(conn, current_dim)
                    set_schema_meta(conn, "embedding_model_id", current_model)
                    set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(current_dim))
                    set_schema_meta(conn, "fts_trigram_version", FTS_TRIGRAM_SCHEMA_VERSION)
                    conn.commit()
            return {
                "migrated": False,
                "from_model": None,
                "to_model": current_model,
                "from_dim": stored_dim,
                "to_dim": current_dim,
                "memories_reindexed": 0,
                "exemplars_reindexed": 0,
                "backup_path": None,
            }

        # Anti-downgrade guard: never silently downgrade a GPU Qwen3-Embedding index to CPU 384-d on boot.
        if (
            not allow_downgrade
            and is_gpu_embedding_model_id(effective_stored)
            and not is_gpu_embedding_model_id(current_model)
        ):
            logger.info(
                "[Amadeus Core] Preserving %s (%d-d) vector index while local gpu_worker is warming up/offline "
                "(active fallback %s is %d-d; FTS5 + graph recall active).",
                effective_stored,
                stored_dim,
                current_model,
                current_dim,
            )
            return {
                "migrated": False,
                "skipped_reason": "gpu_worker_warming_up_no_downgrade",
                "from_model": effective_stored,
                "to_model": current_model,
                "from_dim": stored_dim,
                "to_dim": current_dim,
                "memories_reindexed": 0,
                "exemplars_reindexed": 0,
                "backup_path": None,
            }

        if effective_stored == current_model and stored_dim == current_dim:
            if (
                stored_model != current_model
                or stored_tri_ver != FTS_TRIGRAM_SCHEMA_VERSION
                or stored_dim_meta != str(current_dim)
            ):
                with self._write_lock:
                    with self._conn() as conn:
                        if stored_tri_ver != FTS_TRIGRAM_SCHEMA_VERSION:
                            self._rebuild_fts(conn)
                        set_schema_meta(conn, "embedding_model_id", current_model)
                        set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(current_dim))
                        set_schema_meta(conn, "fts_trigram_version", FTS_TRIGRAM_SCHEMA_VERSION)
                        conn.commit()
            return {
                "migrated": False,
                "from_model": effective_stored,
                "to_model": current_model,
                "from_dim": stored_dim,
                "to_dim": current_dim,
                "memories_reindexed": 0,
                "exemplars_reindexed": 0,
                "backup_path": None,
            }

        backup_path_str: Optional[str] = None
        bak_path: Optional[Path] = None
        if create_backup and str(self.sqlite_path) != ":memory:" and self.sqlite_path.exists():
            safe_old = re.sub(r"[^A-Za-z0-9._-]+", "_", effective_stored).strip("_") or "legacy"
            bak_path = self.sqlite_path.with_name(f"{self.sqlite_path.name}.pre-{safe_old}.bak")
            backup_sqlite_database(self.sqlite_path, bak_path)
            backup_path_str = str(bak_path)

        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            mem_rows = conn.execute(
                "SELECT id, title, content, source, COALESCE(keywords, '') AS keywords, "
                "COALESCE(persona_id, 'amadeus_kurisu') AS persona_id "
                "FROM memories WHERE valid_to IS NULL"
            ).fetchall()
            ex_rows = conn.execute(
                "SELECT id, persona_id, source_tag, lang, intent, has_ja, dataset_hash, user_text, assistant_text "
                "FROM exemplars"
            ).fetchall()

        mem_docs: List[str] = []
        for row in mem_rows:
            doc_text = f"{row['title']}: {row['content']}"
            kw_list = self._canonical_keywords.get(row["id"], [])
            keywords = " ".join(kw_list) if kw_list else (row["keywords"] or "").strip()
            mem_docs.append(f"{doc_text} (keywords: {keywords})" if keywords else doc_text)
        ex_docs = [str(r["user_text"] or "") for r in ex_rows]

        # Compute & validate all embeddings outside SQLite write lock so failures never mutate vec0 tables.
        mem_vecs = self._embed_texts(mem_docs) if mem_docs else []
        ex_vecs = self._embed_texts(ex_docs) if ex_docs else []
        if len(mem_vecs) != len(mem_rows):
            raise RuntimeError(
                f"Re-embed count mismatch for memories: expected {len(mem_rows)}, got {len(mem_vecs)}."
            )
        if len(ex_vecs) != len(ex_rows):
            raise RuntimeError(
                f"Re-embed count mismatch for exemplars: expected {len(ex_rows)}, got {len(ex_vecs)}."
            )
        target_dim = current_dim
        for vec in (*mem_vecs, *ex_vecs):
            if len(vec) != target_dim:
                raise ValueError(
                    f"Re-embed dimension mismatch: expected {target_dim}-d for {current_model}, got {len(vec)}-d."
                )

        with self._write_lock:
            with self._conn() as conn:
                try:
                    self._rebuild_fts(conn)
                    if stored_dim != target_dim:
                        recreate_vec_tables(conn, target_dim)
                    else:
                        conn.execute("DELETE FROM memories_vec")
                        conn.execute("DELETE FROM exemplars_vec")
                    for row, vec in zip(mem_rows, mem_vecs):
                        upsert_memory_vec(
                            conn,
                            row["id"],
                            resolve_persona_id(row["persona_id"]),
                            row["source"] or "canonical",
                            serialize_f32(vec),
                        )
                    for row, vec in zip(ex_rows, ex_vecs):
                        upsert_exemplar_row_and_vec(
                            conn,
                            {
                                "id": row["id"],
                                "persona_id": row["persona_id"],
                                "source_tag": row["source_tag"],
                                "lang": row["lang"],
                                "intent": row["intent"],
                                "has_ja": bool(row["has_ja"]),
                                "dataset_hash": row["dataset_hash"],
                                "user": row["user_text"],
                                "assistant": row["assistant_text"],
                            },
                            serialize_f32(vec),
                        )
                    set_schema_meta(conn, "embedding_model_id", current_model)
                    set_schema_meta(conn, EMBEDDING_DIM_META_KEY, str(target_dim))
                    set_schema_meta(conn, "fts_trigram_version", FTS_TRIGRAM_SCHEMA_VERSION)
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                    raise

        with self._embed_lock:
            self._embed_cache.clear()

        logger.info(
            "[Amadeus Core] Migrated vector index %s (%d-d) -> %s (%d-d) (%d memories, %d exemplars).",
            effective_stored,
            stored_dim,
            current_model,
            target_dim,
            len(mem_rows),
            len(ex_rows),
        )
        return {
            "migrated": True,
            "from_model": effective_stored,
            "to_model": current_model,
            "from_dim": stored_dim,
            "to_dim": target_dim,
            "memories_reindexed": len(mem_rows),
            "exemplars_reindexed": len(ex_rows),
            "backup_path": backup_path_str,
        }

    def seed_canonical_memories(
        self,
        memories: List[Dict[str, Any]],
        persona_id: Optional[str] = None,
    ):
        """
        Seeds canonical memories for a persona into SQLite if missing, and synchronizes memories_vec
        via rebuild_index() whenever vector count diverges from active SQLite count.
        """
        pid = resolve_persona_id(persona_id)
        for mem in memories:
            if mem.get("id") and mem.get("triggerKeywords"):
                self._canonical_keywords[mem["id"]] = mem["triggerKeywords"]

        changed_memories: List[Dict[str, Any]] = []
        now = time.time()
        with self._conn() as conn:
            cursor = conn.cursor()
            for mem in memories:
                mem_id = mem["id"]
                emo_weight = mem.get("emotionalWeight", "Factual")
                kw_str = " ".join(mem.get("triggerKeywords") or [])
                mem_cat = mem.get("category", "biography")
                mem_type = _normalize_memory_type(
                    mem.get("memoryType") if "memoryType" in mem else mem.get("memory_type"),
                    mem_cat,
                )
                mem_closure = _normalize_closure_state(
                    mem.get("closureState") if "closureState" in mem else mem.get("closure_state"),
                    default="open",
                )
                mem_intensity = _normalize_emotional_intensity(
                    mem.get("emotionalIntensity") if "emotionalIntensity" in mem else mem.get("emotional_intensity"),
                    default=0.0,
                )
                cursor.execute(
                    "SELECT title, content, emotional_weight, COALESCE(keywords, ''), COALESCE(persona_id, 'amadeus_kurisu') "
                    "FROM memories WHERE id = ?",
                    (mem_id,),
                )
                row = cursor.fetchone()
                if not row:
                    cursor.execute(
                        "INSERT INTO memories "
                        "(id, category, title, content, emotional_weight, source, created_at, confidence, valid_from, valid_to, access_count, keywords, persona_id, memory_type, closure_state, emotional_intensity) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?, ?, ?, ?)",
                        (
                            mem_id,
                            mem_cat,
                            mem["title"],
                            mem["content"],
                            emo_weight,
                            mem.get("source", "canonical"),
                            now,
                            1.0,
                            now,
                            kw_str,
                            pid,
                            mem_type,
                            mem_closure,
                            mem_intensity,
                        ),
                    )
                    self._sync_fts_row(conn, mem_id, mem.get("source", "canonical"), mem["title"], mem["content"], kw_str)
                    changed_memories.append(mem)
                elif (row[0], row[1], row[2], row[3], row[4]) != (mem["title"], mem["content"], emo_weight, kw_str, pid):
                    cursor.execute(
                        "UPDATE memories SET title = ?, content = ?, emotional_weight = ?, keywords = ?, persona_id = ?, valid_to = NULL WHERE id = ?",
                        (mem["title"], mem["content"], emo_weight, kw_str, pid, mem_id),
                    )
                    self._sync_fts_row(conn, mem_id, mem.get("source", "canonical"), mem["title"], mem["content"], kw_str)
                    changed_memories.append(mem)
            if changed_memories:
                bump_memory_graph_revision(conn)
            conn.commit()
            sqlite_count = int(cursor.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL").fetchone()[0])
            vec_count = int(cursor.execute("SELECT COUNT(*) FROM memories_vec").fetchone()[0])
        if changed_memories:
            self._memory_graph.mark_dirty(pid)

        if changed_memories and (vec_count + len(changed_memories) == sqlite_count or vec_count == sqlite_count):
            documents = [
                f"{m['title']}: {m['content']} (keywords: {' '.join(self._canonical_keywords.get(m['id'], []))})"
                if self._canonical_keywords.get(m["id"])
                else f"{m['title']}: {m['content']}"
                for m in changed_memories
            ]
            vecs = self._embed_texts(documents)
            with self._write_lock:
                with self._conn() as conn:
                    for m, vec in zip(changed_memories, vecs):
                        upsert_memory_vec(
                            conn,
                            m["id"],
                            pid,
                            m.get("source", "canonical"),
                            serialize_f32(vec),
                        )
                    conn.commit()
        elif vec_count != sqlite_count:
            self.rebuild_index(memories)

    def get_learned_context(
        self,
        query: str,
        limit: int = 12,
        precomputed_learned: Optional[List[Dict[str, Any]]] = None,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Persona-scoped operator episodic context: returns up to `limit` most recent active learned beliefs
        from SQLite plus any semantic learned matches within MEMORY_MAX_DISTANCE, deduplicated.
        """
        # shortcut: recência pura até limit=12 + top-2 semântico; revisar se passar de ~50 fatos aprendidos.
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            if eff_pid:
                rows = conn.execute(
                    "SELECT id, category, title, content, emotional_weight, confidence, valid_from, "
                    "COALESCE(memory_type, 'semantic') AS memory_type, "
                    "COALESCE(closure_state, 'open') AS closure_state, "
                    "COALESCE(emotional_intensity, 0.0) AS emotional_intensity "
                    "FROM memories WHERE source = 'learned' AND valid_to IS NULL "
                    "AND COALESCE(closure_state, 'open') != 'closed' AND persona_id = ? "
                    "ORDER BY COALESCE(last_accessed_at, created_at) DESC LIMIT ?",
                    (eff_pid, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, category, title, content, emotional_weight, confidence, valid_from, "
                    "COALESCE(memory_type, 'semantic') AS memory_type, "
                    "COALESCE(closure_state, 'open') AS closure_state, "
                    "COALESCE(emotional_intensity, 0.0) AS emotional_intensity "
                    "FROM memories WHERE source = 'learned' AND valid_to IS NULL "
                    "AND COALESCE(closure_state, 'open') != 'closed' "
                    "ORDER BY COALESCE(last_accessed_at, created_at) DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        recent = [
            {
                "id": r["id"],
                "title": _sanitize_field(r["title"], 80),
                "content": _sanitize_field(r["content"], 280),
                "emotionalWeight": _sanitize_field(r["emotional_weight"], 80) or "Factual",
                "source": "learned",
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "validFrom": r["valid_from"],
                "memoryType": str(r["memory_type"] or "semantic"),
                "memory_type": str(r["memory_type"] or "semantic"),
                "closureState": str(r["closure_state"] or "open"),
                "closure_state": str(r["closure_state"] or "open"),
                "emotionalIntensity": float(r["emotional_intensity"] or 0.0),
                "emotional_intensity": float(r["emotional_intensity"] or 0.0),
            }
            for r in rows
            if r["title"] and r["content"]
        ]
        seen = {m["id"] for m in recent}
        semantic_learned = (
            precomputed_learned
            if precomputed_learned is not None
            else self._query_memory_group(
                query,
                is_learned=True,
                group_limit=2,
                max_distance=MEMORY_MAX_DISTANCE,
                persona_id=eff_pid,
                query_embedding=self._embed_query(query),
            )
        )
        extra = [m for m in semantic_learned if m["id"] not in seen]
        return recent + extra

    @staticmethod
    def _memory_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        row_keys = row.keys()
        pid = row["persona_id"] if "persona_id" in row_keys else DEFAULT_PERSONA_ID
        mem_type = (row["memory_type"] if "memory_type" in row_keys else None) or "semantic"
        closure = (row["closure_state"] if "closure_state" in row_keys else None) or "open"
        intensity = float(row["emotional_intensity"] or 0.0) if "emotional_intensity" in row_keys else 0.0
        life_domain = _normalize_life_domain(row["life_domain"] if "life_domain" in row_keys else None)
        entity_tags = normalize_entity_tags(row["entity_tags"] if "entity_tags" in row_keys else "")
        evidence_count = max(1, int((row["evidence_count"] if "evidence_count" in row_keys else 1) or 1))
        corrective_context = _sanitize_field(
            row["corrective_context"] if "corrective_context" in row_keys else "",
            MAX_CORRECTIVE_CONTEXT_CHARS,
        )
        return {
            "id": row["id"],
            "personaId": resolve_persona_id(pid),
            "category": row["category"],
            "title": row["title"],
            "content": row["content"],
            "emotionalWeight": row["emotional_weight"],
            "source": row["source"],
            "createdAt": row["created_at"],
            "confidence": float(row["confidence"] if row["confidence"] is not None else 0.85),
            "validFrom": row["valid_from"] if row["valid_from"] is not None else row["created_at"],
            "validTo": row["valid_to"],
            "validUntil": row["valid_to"],
            "supersededBy": row["superseded_by"],
            "accessCount": int(row["access_count"] or 0),
            "lastAccessedAt": row["last_accessed_at"],
            "memoryType": str(mem_type),
            "closureState": str(closure),
            "emotionalIntensity": round(intensity, 4),
            "lifeDomain": life_domain,
            "entityTags": entity_tags,
            "evidenceCount": evidence_count,
            "correctiveContext": corrective_context,
        }

    def add_memory(
        self,
        category: str,
        title: str,
        content: str,
        emotional_weight: str = "Factual",
        source: str = "learned",
        confidence: float = 0.85,
        keywords: str = "",
        persona_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        closure_state: Optional[str] = None,
        emotional_intensity: Optional[float] = None,
        life_domain: Optional[str] = None,
        entity_tags: Optional[Any] = None,
        corrective_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Persists a persona-scoped typed memory, merges Observations paraphrases (incrementing evidence_count),
        or non-destructively supersedes a colliding/contradicted learned belief of the SAME memory_type (MemGuard).
        Reuses a single embedding call and atomically bumps memory_graph_revision.
        """
        pid = resolve_persona_id(persona_id)
        clean_category = _sanitize_field(category, 40) or "user"
        clean_title = _sanitize_field(title, 80)
        clean_content = _sanitize_field(content, 280)
        clean_emotion = _sanitize_field(emotional_weight, 80) or "Factual"
        clean_source = _sanitize_field(source, 40) or "learned"
        clean_conf = max(0.0, min(1.0, float(confidence if confidence is not None else 0.85)))
        clean_keywords = _sanitize_field(keywords, 240)
        clean_memory_type = _normalize_memory_type(memory_type, clean_category)
        explicit_closure = closure_state is not None and bool(str(closure_state).strip())
        clean_closure = _normalize_closure_state(closure_state, default="open")
        explicit_intensity = emotional_intensity is not None
        clean_intensity = _normalize_emotional_intensity(emotional_intensity, default=0.0)
        explicit_domain = life_domain is not None and bool(str(life_domain).strip())
        clean_domain = _normalize_life_domain(life_domain)
        clean_tags_list = normalize_entity_tags(entity_tags)
        clean_tags_str = _serialize_entity_tags(clean_tags_list)
        clean_corrective = _sanitize_field(corrective_context, MAX_CORRECTIVE_CONTEXT_CHARS)

        if not clean_title or not clean_content:
            raise ValueError("Memory title and content must not be empty.")

        now = time.time()
        doc_text = f"{clean_title}: {clean_content}"
        doc_vec = self._embed_passage(doc_text)
        colliding: Optional[sqlite3.Row] = None
        superseded_id: Optional[str] = None
        reinforced = False

        with self._write_lock:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                semantic_cand_id: Optional[str] = None
                if clean_source == "learned" and doc_vec is not None and self.is_vector_dimension_compatible(doc_vec):
                    try:
                        # MemGuard: inspect top-4 vector neighbors so a closer memory of another memory_type
                        # cannot mask or collide with a same-type belief.
                        vec_rows = cursor.execute(
                            """
                            WITH knn AS (
                                SELECT memory_id, distance
                                FROM memories_vec
                                WHERE embedding MATCH ?
                                  AND k = 4
                                  AND is_learned = 1
                                  AND persona_id = ?
                            )
                            SELECT knn.memory_id, knn.distance
                            FROM knn
                            JOIN memories m ON m.id = knn.memory_id
                            WHERE m.valid_to IS NULL
                              AND COALESCE(m.memory_type, 'semantic') = ?
                            ORDER BY knn.distance ASC
                            LIMIT 1
                            """,
                            (serialize_f32(doc_vec), pid, clean_memory_type),
                        ).fetchall()
                        if vec_rows:
                            vec_row = vec_rows[0]
                            if (float(vec_row["distance"]) ** 2) <= self.get_upsert_max_distance():
                                semantic_cand_id = str(vec_row["memory_id"])
                    except sqlite3.Error:
                        semantic_cand_id = None

                _COLLISION_SELECT = (
                    "SELECT id, category, title, content, emotional_weight, confidence, valid_from, access_count, "
                    "COALESCE(keywords, '') AS keywords, COALESCE(memory_type, 'semantic') AS memory_type, "
                    "COALESCE(closure_state, 'open') AS closure_state, COALESCE(emotional_intensity, 0.0) AS emotional_intensity, "
                    "COALESCE(life_domain, 'general') AS life_domain, COALESCE(entity_tags, '') AS entity_tags, "
                    "COALESCE(evidence_count, 1) AS evidence_count, COALESCE(corrective_context, '') AS corrective_context "
                    "FROM memories "
                )
                if clean_source == "learned":
                    cursor.execute(
                        _COLLISION_SELECT
                        + "WHERE source = 'learned' AND persona_id = ? AND valid_to IS NULL "
                        "AND LOWER(TRIM(title)) = ? AND COALESCE(memory_type, 'semantic') = ? LIMIT 1",
                        (pid, clean_title.lower(), clean_memory_type),
                    )
                    colliding = cursor.fetchone()
                    if colliding is None and semantic_cand_id:
                        colliding = cursor.execute(
                            _COLLISION_SELECT
                            + "WHERE id = ? AND persona_id = ? AND valid_to IS NULL "
                            "AND COALESCE(memory_type, 'semantic') = ? LIMIT 1",
                            (semantic_cand_id, pid, clean_memory_type),
                        ).fetchone()

                if colliding is not None:
                    old_id = colliding["id"]
                    old_content = str(colliding["content"] or "")
                    old_content_norm = _strip_accents(old_content).lower().strip()
                    new_content_norm = _strip_accents(clean_content).lower().strip()
                    old_valid_from = float(colliding["valid_from"] or now)
                    same_title = (str(colliding["title"] or "").strip().lower() == clean_title.lower())
                    is_exact_dup = old_content_norm == new_content_norm
                    is_observation_merge = is_exact_dup or (
                        not _has_contradiction_signal(old_content, clean_content, same_title=same_title)
                    )
                    if is_observation_merge:
                        mem_id = old_id
                        new_conf = max(float(colliding["confidence"] or 0.0), clean_conf)
                        new_acc = int(colliding["access_count"] or 0) + 1
                        final_evidence = max(1, int(colliding["evidence_count"] or 1)) + 1
                        merged_kw = clean_keywords or colliding["keywords"] or ""
                        final_closure = clean_closure if explicit_closure else str(colliding["closure_state"] or "open")
                        final_intensity = max(
                            float(colliding["emotional_intensity"] or 0.0),
                            clean_intensity if explicit_intensity else 0.0,
                        )
                        old_domain = _normalize_life_domain(colliding["life_domain"])
                        final_domain = clean_domain if (explicit_domain and clean_domain != "general") else old_domain
                        merged_tags = normalize_entity_tags(
                            [*normalize_entity_tags(colliding["entity_tags"]), *clean_tags_list],
                            max_tags=MAX_ENTITY_TAGS_PER_MEMORY,
                        )
                        final_tags_str = _serialize_entity_tags(merged_tags)
                        final_corrective = _merge_corrective_context(
                            str(colliding["corrective_context"] or ""),
                            clean_corrective,
                        )
                        # Preserve richer elaboration without discarding existing detail on shorter paraphrases
                        if is_exact_dup or (len(clean_content) >= len(old_content) and clean_conf >= float(colliding["confidence"] or 0.0)):
                            final_content = clean_content
                            final_title = clean_title
                        else:
                            final_content = old_content
                            final_title = str(colliding["title"] or clean_title)
                        cursor.execute(
                            """
                            UPDATE memories
                            SET category = ?, title = ?, content = ?, emotional_weight = ?, confidence = ?,
                                access_count = ?, last_accessed_at = ?, keywords = ?,
                                closure_state = ?, emotional_intensity = ?,
                                life_domain = ?, entity_tags = ?, evidence_count = ?, corrective_context = ?
                            WHERE id = ?
                            """,
                            (
                                clean_category, final_title, final_content, clean_emotion, new_conf,
                                new_acc, now, merged_kw, final_closure, final_intensity,
                                final_domain, final_tags_str, final_evidence, final_corrective, mem_id,
                            ),
                        )
                        self._sync_fts_row(conn, mem_id, clean_source, final_title, final_content, merged_kw)
                        valid_from_out = old_valid_from
                        final_conf = new_conf
                        final_acc = new_acc
                        clean_title = final_title
                        clean_content = final_content
                        clean_domain = final_domain
                        clean_tags_list = merged_tags
                        clean_corrective = final_corrective
                        reinforced = True
                    else:
                        # Non-destructive bitemporal close of previous version; keep monotonic timestamps in tight loops
                        now = max(now, old_valid_from + 1e-4)
                        mem_id = f"mem_{clean_source}_{int(now)}_{os.urandom(3).hex()}"
                        final_closure = clean_closure
                        final_intensity = clean_intensity
                        final_evidence = 1
                        final_domain = clean_domain
                        final_corrective = clean_corrective
                        cursor.execute(
                            "UPDATE memories SET valid_to = ?, superseded_by = ? WHERE id = ?",
                            (now, mem_id, old_id),
                        )
                        self._delete_fts_ids(conn, [old_id])
                        delete_memory_vecs(conn, [old_id])
                        cursor.execute(
                            """
                            INSERT INTO memories (
                                id, category, title, content, emotional_weight, source,
                                created_at, confidence, valid_from, valid_to, superseded_by,
                                access_count, last_accessed_at, keywords, persona_id,
                                memory_type, closure_state, emotional_intensity,
                                life_domain, entity_tags, evidence_count, corrective_context
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                mem_id, clean_category, clean_title, clean_content, clean_emotion,
                                clean_source, now, clean_conf, now, now, clean_keywords, pid,
                                clean_memory_type, final_closure, final_intensity,
                                final_domain, clean_tags_str, final_evidence, final_corrective,
                            ),
                        )
                        cursor.execute(
                            """
                            INSERT INTO memory_edges (src_id, dst_id, rel_type, weight, created_at)
                            VALUES (?, ?, 'contradicts', 1.0, ?)
                            ON CONFLICT(src_id, dst_id, rel_type) DO UPDATE SET
                                weight = excluded.weight,
                                created_at = excluded.created_at
                            """,
                            (mem_id, old_id, now),
                        )
                        self._sync_fts_row(conn, mem_id, clean_source, clean_title, clean_content, clean_keywords)
                        superseded_id = old_id
                        valid_from_out = now
                        final_conf = clean_conf
                        final_acc = 0
                else:
                    mem_id = f"mem_{clean_source}_{int(now)}_{os.urandom(3).hex()}"
                    final_closure = clean_closure
                    final_intensity = clean_intensity
                    final_evidence = 1
                    final_domain = clean_domain
                    final_corrective = clean_corrective
                    cursor.execute(
                        """
                        INSERT INTO memories (
                            id, category, title, content, emotional_weight, source,
                            created_at, confidence, valid_from, valid_to, superseded_by,
                            access_count, last_accessed_at, keywords, persona_id,
                            memory_type, closure_state, emotional_intensity,
                            life_domain, entity_tags, evidence_count, corrective_context
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mem_id, clean_category, clean_title, clean_content, clean_emotion,
                            clean_source, now, clean_conf, now, now, clean_keywords, pid,
                            clean_memory_type, final_closure, final_intensity,
                            final_domain, clean_tags_str, final_evidence, final_corrective,
                        ),
                    )
                    self._sync_fts_row(conn, mem_id, clean_source, clean_title, clean_content, clean_keywords)
                    valid_from_out = now
                    final_conf = clean_conf
                    final_acc = 0

                if doc_vec is not None and len(doc_vec) == get_stored_embedding_dim(conn):
                    upsert_memory_vec(conn, mem_id, pid, clean_source, serialize_f32(doc_vec))
                bump_memory_graph_revision(conn)
                conn.commit()
        self._memory_graph.mark_dirty(pid)

        out: Dict[str, Any] = {
            "id": mem_id,
            "personaId": pid,
            "category": clean_category,
            "title": clean_title,
            "content": clean_content,
            "emotionalWeight": clean_emotion,
            "source": clean_source,
            "createdAt": now,
            "confidence": round(final_conf, 4),
            "validFrom": valid_from_out,
            "validTo": None,
            "validUntil": None,
            "supersededBy": None,
            "accessCount": final_acc,
            "memoryType": clean_memory_type,
            "closureState": final_closure,
            "emotionalIntensity": round(final_intensity, 4),
            "lifeDomain": final_domain,
            "entityTags": clean_tags_list,
            "evidenceCount": final_evidence,
            "correctiveContext": final_corrective,
        }
        if superseded_id:
            out["supersedes"] = superseded_id
        if reinforced:
            out["reinforced"] = True
        return out

    def search_active_learned_for_contradiction(
        self,
        query: str,
        *,
        persona_id: Optional[str] = None,
        semantic_k: int = 12,
        recent_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Combines top-N semantically close active learned beliefs + M most recent (deduplicated)."""
        pid = resolve_persona_id(persona_id)
        sem_limit = max(0, int(semantic_k))
        rec_limit = max(0, int(recent_k))
        seen: set[str] = set()
        results: List[Dict[str, Any]] = []

        clean_query = (query or "").strip()
        if clean_query and sem_limit > 0:
            sem_max_dist = min(1.25, self.get_memory_max_distance() * 1.25)
            sem_hits = self._query_memory_group(
                clean_query,
                is_learned=True,
                group_limit=sem_limit,
                max_distance=sem_max_dist,
                persona_id=pid,
                query_embedding=self._embed_query(clean_query),
            )
            for item in sem_hits:
                mid = str(item.get("id") or "")
                if mid and mid not in seen:
                    seen.add(mid)
                    results.append(item)

        if rec_limit > 0:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE source = 'learned' AND persona_id = ? AND valid_to IS NULL
                    ORDER BY COALESCE(valid_from, created_at) DESC
                    LIMIT ?
                    """,
                    (pid, rec_limit),
                ).fetchall()
            for row in rows:
                rec = self._memory_row_to_dict(row)
                mid = str(rec.get("id") or "")
                if mid and mid not in seen:
                    seen.add(mid)
                    results.append(rec)

        return results[: sem_limit + rec_limit]

    def add_memory_edge(
        self,
        src_id: str,
        dst_id: str,
        rel_type: str,
        weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Creates or updates a typed directed edge in memory_edges and atomically bumps graph revision."""
        clean_src = str(src_id or "").strip()
        clean_dst = str(dst_id or "").strip()
        if not clean_src or not clean_dst:
            raise ValueError("src_id and dst_id must be non-empty.")
        if clean_src == clean_dst:
            raise ValueError("Self-loop edges are not allowed.")
        clean_rel = _normalize_edge_rel_type(rel_type)
        if isinstance(weight, bool):
            raise ValueError("weight must be numeric.")
        clean_weight = float(weight)
        if not math.isfinite(clean_weight) or clean_weight <= 0.0:
            raise ValueError("weight must be a finite positive number.")
        clean_weight = min(10.0, clean_weight)

        now = time.time()
        affected_personas: List[str] = []
        with self._write_lock:
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT id, COALESCE(persona_id, 'amadeus_kurisu') FROM memories WHERE id IN (?, ?)",
                    (clean_src, clean_dst),
                ).fetchall()
                found_ids = {str(r[0]) for r in rows}
                if clean_src not in found_ids or clean_dst not in found_ids:
                    raise ValueError("Both src_id and dst_id must reference existing memories.")
                affected_personas = list({resolve_persona_id(str(r[1])) for r in rows})
                conn.execute(
                    """
                    INSERT INTO memory_edges (src_id, dst_id, rel_type, weight, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(src_id, dst_id, rel_type) DO UPDATE SET
                        weight = excluded.weight,
                        created_at = excluded.created_at
                    """,
                    (clean_src, clean_dst, clean_rel, clean_weight, now),
                )
                bump_memory_graph_revision(conn)
                conn.commit()
        for pid in affected_personas:
            self._memory_graph.mark_dirty(pid)
        return {
            "srcId": clean_src,
            "dstId": clean_dst,
            "relType": clean_rel,
            "weight": round(clean_weight, 4),
            "createdAt": now,
        }

    def get_memory_edges(self, memory_id: str) -> List[Dict[str, Any]]:
        """Returns all incoming and outgoing memory_edges for a memory ID."""
        clean_id = str(memory_id or "").strip()
        if not clean_id:
            return []
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT src_id, dst_id, rel_type, weight, created_at
                FROM memory_edges
                WHERE src_id = ? OR dst_id = ?
                ORDER BY created_at DESC
                """,
                (clean_id, clean_id),
            ).fetchall()
        return [
            {
                "srcId": str(r["src_id"]),
                "dstId": str(r["dst_id"]),
                "relType": str(r["rel_type"]),
                "weight": round(float(r["weight"] or 1.0), 4),
                "createdAt": float(r["created_at"] or 0.0),
                "direction": "outgoing" if str(r["src_id"]) == clean_id else "incoming",
            }
            for r in rows
        ]

    def get_edges_for_memory_ids(
        self,
        memory_ids: Iterable[str],
        *,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Batch-fetches memory_edges touching given IDs; when persona_id is set, filters out cross-persona edges."""
        clean_ids = sorted({str(mid or "").strip() for mid in memory_ids if str(mid or "").strip()})
        if not clean_ids:
            return []
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        seen: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        chunk_size = 400
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            for start in range(0, len(clean_ids), chunk_size):
                chunk = clean_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                if eff_pid is not None:
                    rows = conn.execute(
                        f"""
                        SELECT e.src_id, e.dst_id, e.rel_type, e.weight, e.created_at
                        FROM memory_edges e
                        JOIN memories ms ON ms.id = e.src_id
                        JOIN memories md ON md.id = e.dst_id
                        WHERE (e.src_id IN ({placeholders}) OR e.dst_id IN ({placeholders}))
                          AND COALESCE(ms.persona_id, 'amadeus_kurisu') = ?
                          AND COALESCE(md.persona_id, 'amadeus_kurisu') = ?
                        """,
                        (*chunk, *chunk, eff_pid, eff_pid),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"""
                        SELECT src_id, dst_id, rel_type, weight, created_at
                        FROM memory_edges
                        WHERE src_id IN ({placeholders}) OR dst_id IN ({placeholders})
                        """,
                        (*chunk, *chunk),
                    ).fetchall()
                for r in rows:
                    key = (str(r["src_id"]), str(r["dst_id"]), str(r["rel_type"]))
                    if key not in seen:
                        seen[key] = {
                            "srcId": key[0],
                            "dstId": key[1],
                            "relType": key[2],
                            "weight": round(float(r["weight"] or 1.0), 4),
                            "createdAt": float(r["created_at"] or 0.0),
                        }
        return [seen[k] for k in sorted(seen.keys())]

    def clear_learned_memories(self, persona_id: Optional[str] = None) -> int:
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        all_ids: List[str] = []
        with self._write_lock:
            with self._conn() as conn:
                cursor = conn.cursor()
                if eff_pid:
                    active_count = int(
                        cursor.execute(
                            "SELECT COUNT(*) FROM memories WHERE source = 'learned' AND persona_id = ? AND valid_to IS NULL",
                            (eff_pid,),
                        ).fetchone()[0]
                    )
                    cursor.execute("SELECT id FROM memories WHERE source = 'learned' AND persona_id = ?", (eff_pid,))
                    all_ids = [r[0] for r in cursor.fetchall()]
                    if all_ids:
                        cursor.execute("DELETE FROM memories WHERE source = 'learned' AND persona_id = ?", (eff_pid,))
                        delete_memory_edges(conn, all_ids)
                        self._delete_fts_ids(conn, all_ids)
                        delete_memory_vecs(conn, all_ids)
                        bump_memory_graph_revision(conn)
                        conn.commit()
                else:
                    active_count = int(
                        cursor.execute(
                            "SELECT COUNT(*) FROM memories WHERE source = 'learned' AND valid_to IS NULL"
                        ).fetchone()[0]
                    )
                    cursor.execute("SELECT id FROM memories WHERE source = 'learned'")
                    all_ids = [r[0] for r in cursor.fetchall()]
                    if all_ids:
                        cursor.execute("DELETE FROM memories WHERE source = 'learned'")
                        delete_memory_edges(conn, all_ids)
                        self._delete_fts_ids(conn, all_ids)
                        delete_memory_vecs(conn, all_ids)
                        bump_memory_graph_revision(conn)
                        conn.commit()
        if all_ids:
            self._memory_graph.mark_dirty(eff_pid)
        return active_count

    def delete_memory(self, memory_id: str) -> bool:
        with self._write_lock:
            with self._conn() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                delete_memory_edges(conn, [memory_id])
                self._delete_fts_ids(conn, [memory_id])
                delete_memory_vecs(conn, [memory_id])
                bump_memory_graph_revision(conn)
                conn.commit()
        self._memory_graph.mark_dirty()
        return True

    def expire_learned_memories(
        self,
        persona_id: Optional[str],
        memory_ids: Sequence[str],
        *,
        max_expirations: int = MAX_CONTRADICTIONS_PER_CYCLE,
    ) -> List[str]:
        """Non-destructively expires contradicted learned beliefs (strictly blocks canonical memories).

        Sets `valid_to = now`, removes expired IDs from FTS5 (`unicode61` + `trigram`) and
        `memories_vec`, and atomically increments memory_graph_revision while keeping historical
        rows intact for point-in-time (`as_of`) queries.
        """
        cap = max(0, min(int(max_expirations), MAX_CONTRADICTIONS_PER_CYCLE))
        if cap == 0 or not memory_ids:
            return []

        pid = resolve_persona_id(persona_id)
        candidates: List[str] = []
        seen: set[str] = set()
        for raw_id in memory_ids:
            mid = str(raw_id or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            candidates.append(mid)
        if not candidates:
            return []

        now = time.time()
        expired: List[str] = []
        with self._write_lock:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                for mid in candidates:
                    if len(expired) >= cap:
                        break
                    # Trust boundary: only active 'learned' memories belonging to this persona may expire.
                    row = conn.execute(
                        "SELECT id, valid_from FROM memories "
                        "WHERE id = ? AND persona_id = ? AND source = 'learned' AND valid_to IS NULL LIMIT 1",
                        (mid, pid),
                    ).fetchone()
                    if row is None:
                        continue
                    valid_from = float(row["valid_from"] or now)
                    eff_valid_to = max(now, valid_from + 1e-4)
                    conn.execute(
                        "UPDATE memories SET valid_to = ? "
                        "WHERE id = ? AND persona_id = ? AND source = 'learned' AND valid_to IS NULL",
                        (eff_valid_to, mid, pid),
                    )
                    expired.append(mid)
                if expired:
                    self._delete_fts_ids(conn, expired)
                    delete_memory_vecs(conn, expired)
                    bump_memory_graph_revision(conn)
                conn.commit()
        if expired:
            self._memory_graph.mark_dirty(pid)
        return expired

    def get_counts(self) -> tuple[int, int]:
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL")
            total_memories = int(cursor.fetchone()[0])
            cursor.execute("SELECT COUNT(*) FROM sessions")
            total_sessions = int(cursor.fetchone()[0])
            return total_memories, total_sessions

    def get_all_memories(
        self,
        include_history: bool = False,
        as_of: Optional[float] = None,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            if as_of is not None:
                ts = float(as_of)
                if eff_pid:
                    cursor.execute(
                        "SELECT * FROM memories WHERE persona_id = ? AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?) "
                        "ORDER BY created_at ASC",
                        (eff_pid, ts, ts),
                    )
                else:
                    cursor.execute(
                        "SELECT * FROM memories WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?) "
                        "ORDER BY created_at ASC",
                        (ts, ts),
                    )
            elif include_history:
                if eff_pid:
                    cursor.execute("SELECT * FROM memories WHERE persona_id = ? ORDER BY created_at ASC", (eff_pid,))
                else:
                    cursor.execute("SELECT * FROM memories ORDER BY created_at ASC")
            else:
                if eff_pid:
                    cursor.execute(
                        "SELECT * FROM memories WHERE persona_id = ? AND valid_to IS NULL ORDER BY created_at ASC",
                        (eff_pid,),
                    )
                else:
                    cursor.execute("SELECT * FROM memories WHERE valid_to IS NULL ORDER BY created_at ASC")
            rows = cursor.fetchall()
            return [self._memory_row_to_dict(row) for row in rows]

    def get_memory_history(self, memory_id: str) -> List[Dict[str, Any]]:
        """Returns the full chronological bitemporal version chain for any node in it."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if not cur:
                return []

            head_id = cur["id"]
            seen = {head_id}
            while True:
                prev = conn.execute(
                    "SELECT id FROM memories WHERE superseded_by = ? LIMIT 1",
                    (head_id,),
                ).fetchone()
                if not prev or prev["id"] in seen:
                    break
                head_id = prev["id"]
                seen.add(head_id)

            chain: List[Dict[str, Any]] = []
            visited = set()
            next_id: Optional[str] = head_id
            while next_id and next_id not in visited:
                visited.add(next_id)
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (next_id,)).fetchone()
                if not row:
                    break
                chain.append(self._memory_row_to_dict(row))
                next_id = row["superseded_by"]
            return chain

    # --- External MCP Server Event Queue (v0.7.2, single SQLite WAL file) ---

    def enqueue_external_event(
        self,
        kind: str,
        payload: Dict[str, Any],
        *,
        max_queue: int = 100,
    ) -> int:
        """Persists an external MCP event (speak_alert / mood_updated) into SQLite WAL."""
        now = time.time()
        clean_kind = _sanitize_field(kind, 40)
        if not clean_kind:
            raise ValueError("External event kind must not be empty.")
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._write_lock:
            with self._conn() as conn:
                # Prune old consumed or expired events (> 5 min) so queue stays bounded
                conn.execute(
                    "DELETE FROM external_events WHERE created_at < ? OR (consumed_at IS NOT NULL AND consumed_at < ?)",
                    (now - 300.0, now - 60.0),
                )
                cur = conn.execute(
                    "INSERT INTO external_events (kind, payload_json, created_at, consumed_at) VALUES (?, ?, ?, NULL)",
                    (clean_kind, encoded, now),
                )
                # Enforce hard cap on unconsumed queue rows
                conn.execute(
                    """
                    DELETE FROM external_events
                    WHERE consumed_at IS NULL
                      AND id NOT IN (
                          SELECT id FROM external_events
                          WHERE consumed_at IS NULL
                          ORDER BY id DESC
                          LIMIT ?
                      )
                    """,
                    (max(1, int(max_queue)),),
                )
                return int(cur.lastrowid or 0)

    def count_recent_external_events(self, kind: str, window_sec: float = 60.0) -> Tuple[int, Optional[float]]:
        """Returns (count_in_window, latest_created_at) for rate-limiting external MCP actions."""
        cutoff = time.time() - max(1.0, float(window_sec))
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*), MAX(created_at) FROM external_events WHERE kind = ? AND created_at >= ?",
                (kind, cutoff),
            ).fetchone()
            if not row:
                return 0, None
            return int(row[0] or 0), (float(row[1]) if row[1] is not None else None)

    def pop_external_events(self, limit: int = 10, max_age_sec: float = 60.0) -> List[Dict[str, Any]]:
        """Atomically claims unconsumed recent external events for SSE delivery."""
        now = time.time()
        min_ts = now - max(5.0, float(max_age_sec))
        with self._write_lock:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT id, kind, payload_json, created_at
                    FROM external_events
                    WHERE consumed_at IS NULL AND created_at >= ?
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (min_ts, max(1, int(limit))),
                ).fetchall()
                if not rows:
                    return []
                ids = [int(r["id"]) for r in rows]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE external_events SET consumed_at = ? WHERE id IN ({placeholders})",
                    (now, *ids),
                )
                events: List[Dict[str, Any]] = []
                for r in rows:
                    try:
                        payload = json.loads(r["payload_json"])
                    except Exception:
                        payload = {}
                    events.append({
                        "id": int(r["id"]),
                        "kind": str(r["kind"]),
                        "payload": payload if isinstance(payload, dict) else {},
                        "createdAt": float(r["created_at"]),
                    })
                return events

    def refresh_affect_cache(self, persona_id: Optional[str] = None) -> None:
        """Reloads affect_state from SQLite WAL so cross-process MCP updates are reflected immediately."""
        with self._conn() as conn:
            self._hydrate_affect_cache(conn)


# Global singleton instance
memory_store = MemoryStore()
