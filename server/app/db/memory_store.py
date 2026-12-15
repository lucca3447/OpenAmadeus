from collections import OrderedDict
import hashlib
import logging
import os
import re
import json
import secrets
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from contextlib import contextmanager
from typing import List, Dict, Any, Optional

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
try:
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
except Exception:  # pragma: no cover - fallback if internal module layout changes
    ONNXMiniLM_L6_V2 = None
from app.core.config import (
    DEFAULT_PERSONA_ID,
    SQLITE_PATH,
    CHROMA_DIR,
    MEMORY_MAX_DISTANCE,
    EXEMPLAR_MAX_DISTANCE,
    UPSERT_MAX_DISTANCE,
    apply_pending_chroma_restore,
)
from app.services.persona_service import resolve_persona_id
from app.db.approval_store import ToolApprovalMixin
from app.db.cognitive_store import CognitiveStateMixin
from app.db.hybrid_search import (
    HybridSearchMixin,
    _compute_actr_boost,
    _count_term_hits,
    _extract_fts_terms,
    _strip_accents,
)
from app.db.schema import (
    delete_fts_ids,
    init_sqlite_schema,
    rebuild_fts,
    sync_fts_row,
)
from app.db.session_store import SessionStoreMixin

logger = logging.getLogger(__name__)


def _sanitize_field(value: Optional[str], max_len: int) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_len]


class _PersistentDefaultEF(DefaultEmbeddingFunction):
    """Keeps one ONNXMiniLM_L6_V2 session warm and avoids fixed-256 padding on single queries."""

    def __init__(self) -> None:
        super().__init__()
        self._onnx = ONNXMiniLM_L6_V2() if ONNXMiniLM_L6_V2 is not None else None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ready = False
        self._single_tokenizer: Optional[Any] = None

    def _ensure_ready(self) -> None:
        if self._ready or self._onnx is None:
            return
        with self._init_lock:
            if self._ready:
                return
            self._onnx._download_model_if_not_exists()
            _ = self._onnx.model
            try:
                tok_path = os.path.join(
                    self._onnx.DOWNLOAD_PATH,
                    self._onnx.EXTRACTED_FOLDER_NAME,
                    "tokenizer.json",
                )
                tok = self._onnx.Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=256)
                tok.no_padding()
                self._single_tokenizer = tok
            except Exception:
                self._single_tokenizer = None
            self._ready = True

    def __call__(self, input):
        if self._onnx is None:
            return super().__call__(input)
        self._ensure_ready()
        if len(input) == 1 and self._single_tokenizer is not None:
            with self._infer_lock:
                enc = self._single_tokenizer.encode(input[0])
                if enc.ids:
                    input_ids = np.array([enc.ids], dtype=np.int64)
                    attention_mask = np.array([enc.attention_mask], dtype=np.int64)
                    onnx_input = {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "token_type_ids": np.zeros_like(input_ids),
                    }
                    last_hidden = self._onnx.model.run(None, onnx_input)[0]
                    mask_exp = np.broadcast_to(np.expand_dims(attention_mask, -1), last_hidden.shape)
                    pooled = np.sum(last_hidden * mask_exp, 1) / np.clip(mask_exp.sum(1), a_min=1e-9, a_max=None)
                    return self._onnx._normalize(pooled).astype(np.float32)
        with self._infer_lock:
            return self._onnx(input)


class MemoryStore(HybridSearchMixin, SessionStoreMixin, CognitiveStateMixin, ToolApprovalMixin):
    def __init__(
        self,
        sqlite_path: Path = SQLITE_PATH,
        chroma_dir: Path = CHROMA_DIR,
        embedding_fn: Optional[Any] = None,
    ):
        self.sqlite_path = sqlite_path
        self.chroma_dir = chroma_dir
        self.embedding_fn = embedding_fn if embedding_fn is not None else _PersistentDefaultEF()
        self._canonical_keywords: Dict[str, List[str]] = {}
        self._local = threading.local()
        self._embed_lock = threading.Lock()
        self._embed_cache: OrderedDict[str, List[float]] = OrderedDict()
        self._core_memory_lock = threading.Lock()
        self._core_memory_cache: Dict[str, Dict[str, Any]] = {}
        self._persona_memory_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._affect_lock = threading.Lock()
        self._affect_cache: Dict[str, Dict[str, Any]] = {}
        self._write_lock = threading.Lock()
        self._init_sqlite()
        self._init_chroma()

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """Computes the ChromaDB query embedding once and reuses it across memory + exemplar queries."""
        key = (query or "").strip()
        if not key or self.embedding_fn is None:
            return None
        with self._embed_lock:
            cached = self._embed_cache.get(key)
            if cached is not None:
                self._embed_cache.move_to_end(key)
                return cached
        try:
            raw = self.embedding_fn([key])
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

    @contextmanager
    def connection_scope(self):
        """Reuses a single SQLite connection on the current thread across a turn (reentrant)."""
        existing = getattr(self._local, "conn", None)
        created_here = existing is None
        conn = sqlite3.connect(self.sqlite_path) if created_here else existing
        if created_here:
            self._local.conn = conn
        try:
            if created_here:
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute("PRAGMA synchronous=NORMAL;")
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

        conn = sqlite3.connect(self.sqlite_path)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_sqlite(self):
        with self._conn() as conn:
            init_sqlite_schema(conn)
            self._hydrate_core_memory_cache(conn)
            self._hydrate_affect_cache(conn)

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

    def _init_chroma(self):
        apply_pending_chroma_restore(self.chroma_dir.parent, self.chroma_dir)
        # Persistent ChromaDB client saving to local directory
        self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.chroma_client.get_or_create_collection(
            name="amadeus_cortex",
            embedding_function=self.embedding_fn,
            metadata={"description": "Makise Kurisu digitized memories and user-learned facts"}
        )
        self.exemplars_collection = self.chroma_client.get_or_create_collection(
            name="kurisu_exemplars",
            embedding_function=self.embedding_fn,
            metadata={"description": "Fine-tuning dialogue exemplars for Dynamic Few-Shot prompting"}
        )

    def _release_chroma_client(self) -> None:
        """Best-effort release of ChromaDB SQLite handles so Windows allows swapping memory_db."""
        client = getattr(self, "chroma_client", None)
        if client is None:
            return
        try:
            system = getattr(client, "_system", None)
            if system is not None and hasattr(system, "stop"):
                system.stop()
        except Exception as exc:
            logger.debug("ChromaDB system.stop() note: %s", exc)
        try:
            from chromadb.api.shared_system_client import SharedSystemClient

            ident = getattr(client, "_identifier", None)
            if ident is not None and hasattr(SharedSystemClient, "_identifier_to_system"):
                SharedSystemClient._identifier_to_system.pop(ident, None)
        except Exception as exc:
            logger.debug("ChromaDB SharedSystemClient cache eviction note: %s", exc)

    def reload_after_restore(
        self,
        extracted_db: Path,
        extracted_chroma: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Atomically swaps SQLite (cleaning WAL/SHM) and reloads ChromaDB/RAM caches."""
        restored: List[str] = []
        restart_required = False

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
            restored.append("amadeus.db")

            with self._embed_lock:
                self._embed_cache.clear()
            self._init_sqlite()

            if extracted_chroma is not None and extracted_chroma.is_dir():
                self._release_chroma_client()
                try:
                    if self.chroma_dir.is_dir():
                        shutil.rmtree(self.chroma_dir)
                    shutil.copytree(extracted_chroma, self.chroma_dir, dirs_exist_ok=True)
                    self._init_chroma()
                    restored.append("memory_db/")
                except OSError as exc:
                    # Windows can keep chroma.sqlite3 locked; stage for startup swap instead of failing restore.
                    logger.warning("Live ChromaDB swap locked (%s); staging pending restore.", exc)
                    pending = self.chroma_dir.parent / "memory_db.pending_restore"
                    if pending.is_dir():
                        shutil.rmtree(pending, ignore_errors=True)
                    shutil.copytree(extracted_chroma, pending, dirs_exist_ok=True)
                    restored.append("memory_db/ (pending restart)")
                    restart_required = True
                    try:
                        self._init_chroma()
                    except Exception:
                        pass

        return {"restored": restored, "restart_required": restart_required}

    def seed_exemplars(
        self,
        dataset_path: Path,
        persona_id: Optional[str] = None,
        source_tag: str = "default",
    ):
        """
        Seeds dialogue exemplars from a JSONL dataset into ChromaDB scoped by persona_id,
        source_tag ('curated' vs 'vn_local'), and intent so curated & mined VN packs coexist.
        """
        if not dataset_path.exists():
            return

        pid = resolve_persona_id(persona_id)
        tag = re.sub(r"[^a-zA-Z0-9_-]", "", source_tag or "default") or "default"
        raw_bytes = dataset_path.read_bytes()
        dataset_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        lines = [line.strip() for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
        total_lines = len(lines)

        try:
            existing = self.exemplars_collection.get(
                where={"$and": [{"persona_id": pid}, {"source_tag": tag}]},
                include=["metadatas"],
            ) or {}
        except Exception:
            existing = {}
        existing_ids = existing.get("ids") or []
        existing_metas = existing.get("metadatas") or []
        if len(existing_ids) == total_lines and total_lines > 0:
            first_meta = existing_metas[0] if existing_metas else {}
            if first_meta.get("dataset_hash") == dataset_hash and first_meta.get("lang"):
                return

        ids = []
        documents = []
        metadatas = []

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
                    ids.append(ex_id)
                    documents.append(user_text)
                    metadatas.append({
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

        if ids:
            new_id_set = set(ids)
            stale_ids = [eid for eid in existing_ids if eid not in new_id_set]
            if stale_ids:
                try:
                    self.exemplars_collection.delete(ids=stale_ids)
                except Exception as exc:
                    logger.warning("[Amadeus Core] Warning cleaning stale exemplars: %s", exc)
            self.exemplars_collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info(
                "[Amadeus Core] ChromaDB seeded with %d exemplars for persona '%s' (%s).",
                len(ids),
                pid,
                tag,
            )

    def _run_exemplar_query(
        self,
        query: str,
        query_vec: Optional[List[float]],
        limit: int,
        filters: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        q_kwargs: Dict[str, Any] = (
            {"query_embeddings": [query_vec], "n_results": limit}
            if query_vec is not None
            else {"query_texts": [query], "n_results": limit}
        )
        if len(filters) == 1:
            q_kwargs["where"] = filters[0]
        elif len(filters) > 1:
            q_kwargs["where"] = {"$and": filters}
        return self.exemplars_collection.query(**q_kwargs) or {}

    def search_exemplars(
        self,
        query: str,
        n_results: int = 2,
        max_distance: float = EXEMPLAR_MAX_DISTANCE,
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
        count = self.exemplars_collection.count()
        if count == 0:
            return []

        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        eff_lang = lang.strip().lower()[:2] if lang else None
        fetch_limit = min(max(n_results * 3, 6), count)
        query_vec = self._embed_query(query)

        def _collect(
            res: Dict[str, Any],
            dist_limit: float = max_distance,
            lang_bonus: float = 0.0,
        ) -> List[tuple[float, Dict[str, str]]]:
            out: List[tuple[float, Dict[str, str]]] = []
            metas = (res.get("metadatas") or [[]])[0]
            distances = (res.get("distances") or [[]])[0]
            for i, meta in enumerate(metas):
                dist = float(distances[i]) if i < len(distances) else 999.0
                if dist > dist_limit:
                    continue
                asst = meta.get("assistant", "")
                if require_ja and "<!--ja:" not in asst:
                    continue
                ex_intent = str(meta.get("intent") or "general")
                eff_dist = dist - lang_bonus - (0.08 if intent and ex_intent == intent else 0.0)
                out.append((
                    eff_dist,
                    {
                        "user": meta.get("user", ""),
                        "assistant": asst,
                        "lang": meta.get("lang", "pt"),
                        "personaId": meta.get("persona_id", DEFAULT_PERSONA_ID),
                        "intent": ex_intent,
                    },
                ))
            return out

        filters: List[Dict[str, Any]] = []
        if eff_pid:
            filters.append({"persona_id": eff_pid})
        if eff_lang:
            filters.append({"lang": eff_lang})
        if require_ja:
            filters.append({"has_ja": True})

        candidates: List[tuple[float, Dict[str, str]]] = []
        try:
            candidates.extend(_collect(self._run_exemplar_query(query, query_vec, fetch_limit, filters), max_distance, lang_bonus=0.25))
        except Exception:
            pass

        # Backfill remaining slots for the same persona (EN mined VN cadence exemplars or <!--ja:--> tagged ones)
        if len(candidates) < n_results and eff_pid:
            seen_asst = {c[1]["assistant"] for c in candidates}
            backfill_queries: List[Tuple[List[Dict[str, Any]], float]] = []
            if require_ja:
                if intent:
                    backfill_queries.append(([{"persona_id": eff_pid}, {"has_ja": True}, {"intent": intent}], max(max_distance, 1.95)))
                backfill_queries.append(([{"persona_id": eff_pid}, {"has_ja": True}], max(max_distance, 1.95)))
            elif eff_lang and eff_lang != "en":
                if intent:
                    backfill_queries.append(([{"persona_id": eff_pid}, {"lang": "en"}, {"intent": intent}], max(max_distance, 1.95)))
                backfill_queries.append(([{"persona_id": eff_pid}, {"lang": "en"}], max(max_distance, 1.85)))
            for fb_filters, fb_limit in backfill_queries:
                if len(candidates) >= n_results:
                    break
                try:
                    fb_res = self._run_exemplar_query(query, query_vec, fetch_limit, fb_filters)
                    for score, item in _collect(fb_res, dist_limit=fb_limit, lang_bonus=0.0):
                        if item["assistant"] not in seen_asst:
                            candidates.append((score, item))
                            seen_asst.add(item["assistant"])
                except Exception:
                    continue
        elif not candidates and not eff_pid:
            try:
                candidates.extend(_collect(self._run_exemplar_query(query, query_vec, fetch_limit, []), max_distance, lang_bonus=0.0))
            except Exception:
                pass

        candidates.sort(key=lambda pair: pair[0])
        return [item for _, item in candidates[:n_results]]

    def rebuild_index(self, canonical_memories: Optional[List[Dict[str, Any]]] = None) -> int:
        """
        Rebuilds the ChromaDB and FTS5 indexes from active SQLite memories (valid_to IS NULL).
        """
        if canonical_memories:
            for mem in canonical_memories:
                if mem.get("id") and mem.get("triggerKeywords"):
                    self._canonical_keywords[mem["id"]] = mem["triggerKeywords"]

        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, category, title, content, emotional_weight, source, COALESCE(keywords, '') AS keywords, "
                "COALESCE(persona_id, 'amadeus_kurisu') AS persona_id "
                "FROM memories WHERE valid_to IS NULL"
            )
            rows = cursor.fetchall()
            self._rebuild_fts(conn)
            conn.commit()

        existing_ids = (self.collection.get(include=[]) or {}).get("ids") or []
        if existing_ids:
            self.collection.delete(ids=existing_ids)

        if not rows:
            return 0

        ids = []
        documents = []
        metadatas = []
        for row in rows:
            mem_id = row["id"]
            title = row["title"]
            content = row["content"]
            doc_text = f"{title}: {content}"
            kw_list = self._canonical_keywords.get(mem_id, [])
            keywords = " ".join(kw_list) if kw_list else (row["keywords"] or "").strip()
            full_text = f"{doc_text} (keywords: {keywords})" if keywords else doc_text

            ids.append(mem_id)
            documents.append(full_text)
            metadatas.append({
                "title": title,
                "category": row["category"] or "biography",
                "emotional_weight": row["emotional_weight"] or "Factual",
                "source": row["source"] or "canonical",
                "persona_id": resolve_persona_id(row["persona_id"]),
                "raw_content": content,
            })

        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def seed_canonical_memories(
        self,
        memories: List[Dict[str, Any]],
        persona_id: Optional[str] = None,
    ):
        """
        Seeds canonical memories for a persona into SQLite if missing, and synchronizes ChromaDB
        via rebuild_index() whenever vector count diverges from SQLite count.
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
                cursor.execute(
                    "SELECT title, content, emotional_weight, COALESCE(keywords, ''), COALESCE(persona_id, 'amadeus_kurisu') "
                    "FROM memories WHERE id = ?",
                    (mem_id,),
                )
                row = cursor.fetchone()
                if not row:
                    cursor.execute(
                        "INSERT INTO memories "
                        "(id, category, title, content, emotional_weight, source, created_at, confidence, valid_from, valid_to, access_count, keywords, persona_id) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?)",
                        (
                            mem_id,
                            mem.get("category", "biography"),
                            mem["title"],
                            mem["content"],
                            emo_weight,
                            mem.get("source", "canonical"),
                            now,
                            1.0,
                            now,
                            kw_str,
                            pid,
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
            conn.commit()
            cursor.execute("SELECT COUNT(*) FROM memories WHERE valid_to IS NULL")
            sqlite_count = int(cursor.fetchone()[0])

        if self.collection.count() != sqlite_count:
            self.rebuild_index(memories)
        elif changed_memories:
            ids = [m["id"] for m in changed_memories]
            documents = [
                f"{m['title']}: {m['content']} (keywords: {' '.join(self._canonical_keywords.get(m['id'], []))})"
                if self._canonical_keywords.get(m["id"])
                else f"{m['title']}: {m['content']}"
                for m in changed_memories
            ]
            metadatas = [
                {
                    "title": m["title"],
                    "category": m.get("category", "biography"),
                    "emotional_weight": m.get("emotionalWeight", "Factual"),
                    "source": m.get("source", "canonical"),
                    "persona_id": pid,
                    "raw_content": m["content"],
                }
                for m in changed_memories
            ]
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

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
                    "SELECT id, category, title, content, emotional_weight, confidence, valid_from "
                    "FROM memories WHERE source = 'learned' AND valid_to IS NULL AND persona_id = ? "
                    "ORDER BY COALESCE(last_accessed_at, created_at) DESC LIMIT ?",
                    (eff_pid, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, category, title, content, emotional_weight, confidence, valid_from "
                    "FROM memories WHERE source = 'learned' AND valid_to IS NULL "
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
            }
            for r in rows
            if r["title"] and r["content"]
        ]
        seen = {m["id"] for m in recent}
        l_where: Dict[str, Any] = (
            {"$and": [{"persona_id": eff_pid}, {"source": "learned"}]}
            if eff_pid
            else {"source": "learned"}
        )
        semantic_learned = (
            precomputed_learned
            if precomputed_learned is not None
            else self._query_memory_group(query, l_where, 2, MEMORY_MAX_DISTANCE, query_embedding=self._embed_query(query))
        )
        extra = [m for m in semantic_learned if m["id"] not in seen]
        return recent + extra

    @staticmethod
    def _memory_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        row_keys = row.keys()
        pid = row["persona_id"] if "persona_id" in row_keys else DEFAULT_PERSONA_ID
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
            "supersededBy": row["superseded_by"],
            "accessCount": int(row["access_count"] or 0),
            "lastAccessedAt": row["last_accessed_at"],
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
    ) -> Dict[str, Any]:
        """
        Persists a persona-scoped memory or non-destructively supersedes a colliding learned belief
        in SQLite (bitemporal chain + FTS5) and ChromaDB. Reuses a single embedding call.
        """
        pid = resolve_persona_id(persona_id)
        clean_category = _sanitize_field(category, 40) or "user"
        clean_title = _sanitize_field(title, 80)
        clean_content = _sanitize_field(content, 280)
        clean_emotion = _sanitize_field(emotional_weight, 80) or "Factual"
        clean_source = _sanitize_field(source, 40) or "learned"
        clean_conf = max(0.0, min(1.0, float(confidence if confidence is not None else 0.85)))
        clean_keywords = _sanitize_field(keywords, 240)

        if not clean_title or not clean_content:
            raise ValueError("Memory title and content must not be empty.")

        now = time.time()
        doc_text = f"{clean_title}: {clean_content}"
        doc_vec = self._embed_query(doc_text)
        colliding: Optional[sqlite3.Row] = None
        superseded_id: Optional[str] = None
        reinforced = False

        with self._write_lock:
            semantic_cand_id: Optional[str] = None
            if clean_source == "learned":
                try:
                    q_kwargs: Dict[str, Any] = {
                        "n_results": 1,
                        "where": {"$and": [{"persona_id": pid}, {"source": "learned"}]},
                    }
                    if doc_vec is not None:
                        q_kwargs["query_embeddings"] = [doc_vec]
                    else:
                        q_kwargs["query_texts"] = [doc_text]
                    q = self.collection.query(**q_kwargs)
                    if (
                        q
                        and q.get("ids")
                        and q["ids"][0]
                        and q.get("distances")
                        and q["distances"][0][0] <= UPSERT_MAX_DISTANCE
                    ):
                        semantic_cand_id = q["ids"][0][0]
                except Exception:
                    semantic_cand_id = None

            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                if clean_source == "learned":
                    cursor.execute(
                        "SELECT id, category, title, content, emotional_weight, confidence, valid_from, access_count, COALESCE(keywords, '') AS keywords "
                        "FROM memories WHERE source = 'learned' AND persona_id = ? AND valid_to IS NULL AND LOWER(TRIM(title)) = ? LIMIT 1",
                        (pid, clean_title.lower()),
                    )
                    colliding = cursor.fetchone()
                    if colliding is None and semantic_cand_id:
                        colliding = cursor.execute(
                            "SELECT id, category, title, content, emotional_weight, confidence, valid_from, access_count, COALESCE(keywords, '') AS keywords "
                            "FROM memories WHERE id = ? AND persona_id = ? AND valid_to IS NULL LIMIT 1",
                            (semantic_cand_id, pid),
                        ).fetchone()

                if colliding is not None:
                    old_id = colliding["id"]
                    old_content_norm = _strip_accents(colliding["content"] or "").lower().strip()
                    new_content_norm = _strip_accents(clean_content).lower().strip()
                    old_valid_from = float(colliding["valid_from"] or now)
                    if old_content_norm == new_content_norm:
                        mem_id = old_id
                        new_conf = max(float(colliding["confidence"] or 0.0), clean_conf)
                        new_acc = int(colliding["access_count"] or 0) + 1
                        merged_kw = clean_keywords or colliding["keywords"] or ""
                        cursor.execute(
                            """
                            UPDATE memories
                            SET category = ?, title = ?, content = ?, emotional_weight = ?, confidence = ?,
                                access_count = ?, last_accessed_at = ?, keywords = ?
                            WHERE id = ?
                            """,
                            (clean_category, clean_title, clean_content, clean_emotion, new_conf, new_acc, now, merged_kw, mem_id),
                        )
                        self._sync_fts_row(conn, mem_id, clean_source, clean_title, clean_content, merged_kw)
                        valid_from_out = old_valid_from
                        final_conf = new_conf
                        final_acc = new_acc
                        reinforced = True
                    else:
                        # Non-destructive bitemporal close of previous version; keep monotonic timestamps in tight loops
                        now = max(now, old_valid_from + 1e-4)
                        mem_id = f"mem_{clean_source}_{int(now)}_{os.urandom(3).hex()}"
                        cursor.execute(
                            "UPDATE memories SET valid_to = ?, superseded_by = ? WHERE id = ?",
                            (now, mem_id, old_id),
                        )
                        self._delete_fts_ids(conn, [old_id])
                        cursor.execute(
                            """
                            INSERT INTO memories (
                                id, category, title, content, emotional_weight, source,
                                created_at, confidence, valid_from, valid_to, superseded_by,
                                access_count, last_accessed_at, keywords, persona_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?)
                            """,
                            (
                                mem_id, clean_category, clean_title, clean_content, clean_emotion,
                                clean_source, now, clean_conf, now, now, clean_keywords, pid,
                            ),
                        )
                        self._sync_fts_row(conn, mem_id, clean_source, clean_title, clean_content, clean_keywords)
                        superseded_id = old_id
                        valid_from_out = now
                        final_conf = clean_conf
                        final_acc = 0
                else:
                    mem_id = f"mem_{clean_source}_{int(now)}_{os.urandom(3).hex()}"
                    cursor.execute(
                        """
                        INSERT INTO memories (
                            id, category, title, content, emotional_weight, source,
                            created_at, confidence, valid_from, valid_to, superseded_by,
                            access_count, last_accessed_at, keywords, persona_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?)
                        """,
                        (
                            mem_id, clean_category, clean_title, clean_content, clean_emotion,
                            clean_source, now, clean_conf, now, now, clean_keywords, pid,
                        ),
                    )
                    self._sync_fts_row(conn, mem_id, clean_source, clean_title, clean_content, clean_keywords)
                    valid_from_out = now
                    final_conf = clean_conf
                    final_acc = 0
                conn.commit()

            if superseded_id:
                try:
                    self.collection.delete(ids=[superseded_id])
                except Exception as exc:
                    logger.warning("[Amadeus Core] Failed to delete superseded vector %s: %s", superseded_id, exc)

            upsert_kwargs: Dict[str, Any] = {
                "ids": [mem_id],
                "documents": [doc_text],
                "metadatas": [{
                    "title": clean_title,
                    "category": clean_category,
                    "emotional_weight": clean_emotion,
                    "source": clean_source,
                    "persona_id": pid,
                    "raw_content": clean_content,
                }],
            }
            if doc_vec is not None:
                upsert_kwargs["embeddings"] = [doc_vec]
            self.collection.upsert(**upsert_kwargs)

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
            "supersededBy": None,
            "accessCount": final_acc,
        }
        if superseded_id:
            out["supersedes"] = superseded_id
        if reinforced:
            out["reinforced"] = True
        return out

    def clear_learned_memories(self, persona_id: Optional[str] = None) -> int:
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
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
                    self._delete_fts_ids(conn, all_ids)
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
                    self._delete_fts_ids(conn, all_ids)
                    conn.commit()
        if all_ids:
            try:
                self.collection.delete(ids=all_ids)
            except Exception:
                pass
        return active_count

    def delete_memory(self, memory_id: str) -> bool:
        with self._conn() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._delete_fts_ids(conn, [memory_id])
            conn.commit()

        try:
            self.collection.delete(ids=[memory_id])
        except Exception:
            pass
        return True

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

# Global singleton instance
memory_store = MemoryStore()
