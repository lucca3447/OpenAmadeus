"""Hybrid RRF + FTS5 + ACT-R belief retrieval and point-in-time bitemporal search."""

import math
import re
import sqlite3
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import (
    BELIEF_HALF_LIFE_DAYS,
    FTS_STANDALONE_BM25_MAX,
    MEMORY_MAX_DISTANCE,
    RRF_K,
)
from app.db.embeddings import serialize_f32
from app.services.affect_engine import compute_mood_congruence_boost
from app.services.persona_service import resolve_persona_id

_FTS_STOPWORDS = frozenset({
    "qual", "quais", "como", "para", "onde", "quem", "que", "por", "porque", "com", "sem",
    "uma", "uns", "umas", "seu", "sua", "seus", "suas", "meu", "minha", "meus", "minhas",
    "isso", "isto", "esta", "este", "esse", "essa", "sobre", "fazer", "tudo", "bem", "voce",
    "voces", "bom", "boa", "dia", "noite", "tarde", "ola", "amanha", "hoje", "agora", "aqui",
    "ali", "melhor", "pior", "mais", "menos", "muito", "muita", "pouco", "explica", "explique",
    "descreva", "fale", "diga", "favor", "nao", "sim", "estao", "sao", "era", "foi", "ser",
    "ter", "tem", "pode", "entre", "costuma", "algum", "alguma", "quanto", "vai", "kurisu",
    "makise", "the", "and", "for", "with", "about", "what", "where", "when", "why", "how",
    "who", "which", "are", "was", "were", "you", "your", "this", "that", "from", "into",
})


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    )


def _extract_fts_terms(query: str) -> List[str]:
    folded = _strip_accents(query or "").lower()
    raw_tokens = re.findall(r"[a-z0-9]{3,}", folded)
    terms: List[str] = []
    for tok in raw_tokens:
        if tok in _FTS_STOPWORDS or tok.isdigit():
            continue
        if tok not in terms:
            terms.append(tok)
    return terms[:8]


def _count_term_hits(terms: List[str], haystack: str) -> int:
    folded = _strip_accents(haystack or "").lower()
    hits = 0
    for term in terms:
        pat = rf"\b{re.escape(term)}" if len(term) >= 5 else rf"\b{re.escape(term)}\b"
        if re.search(pat, folded):
            hits += 1
    return hits


def _compute_actr_boost(
    confidence: Optional[float],
    valid_from: Optional[float],
    access_count: Optional[int],
    now: float,
) -> float:
    """Bounded ACT-R activation tie-breaker blending belief confidence, recency, and reinforcement."""
    conf = max(0.0, min(1.0, float(confidence if confidence is not None else 0.85)))
    age_days = max(0.0, (now - float(valid_from or now)) / 86400.0)
    decay = 0.5 + 0.5 * (2.0 ** (-age_days / max(1.0, BELIEF_HALF_LIFE_DAYS)))
    rehearsal = 1.0 + 0.15 * math.log1p(max(0, int(access_count or 0)))
    return 0.004 * conf * decay * rehearsal


class HybridSearchMixin:
    """Mixin for MemoryStore implementing vector + FTS5 RRF + ACT-R and bitemporal search."""

    def _query_memory_group(
        self,
        query: str,
        is_learned: bool,
        group_limit: int,
        max_distance: float,
        persona_id: Optional[str] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        if group_limit <= 0:
            return []

        vec = query_embedding if query_embedding is not None else self._embed_query(query)
        if vec is None:
            return []
        vec_bytes = serialize_f32(vec)
        learned_flag = 1 if is_learned else 0

        if persona_id:
            sql = """
                WITH knn AS (
                    SELECT memory_id, distance
                    FROM memories_vec
                    WHERE embedding MATCH ?
                      AND k = ?
                      AND is_learned = ?
                      AND persona_id = ?
                )
                SELECT knn.memory_id, knn.distance,
                       m.title, m.category, m.content, m.emotional_weight, m.source,
                       m.confidence, m.valid_from, m.valid_to, m.access_count
                FROM knn
                JOIN memories m ON m.id = knn.memory_id
                WHERE m.valid_to IS NULL
                ORDER BY knn.distance ASC
            """
            params: Tuple[Any, ...] = (vec_bytes, int(group_limit), learned_flag, persona_id)
        else:
            sql = """
                WITH knn AS (
                    SELECT memory_id, distance
                    FROM memories_vec
                    WHERE embedding MATCH ?
                      AND k = ?
                      AND is_learned = ?
                )
                SELECT knn.memory_id, knn.distance,
                       m.title, m.category, m.content, m.emotional_weight, m.source,
                       m.confidence, m.valid_from, m.valid_to, m.access_count
                FROM knn
                JOIN memories m ON m.id = knn.memory_id
                WHERE m.valid_to IS NULL
                ORDER BY knn.distance ASC
            """
            params = (vec_bytes, int(group_limit), learned_flag)

        try:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.Error:
            return []

        matched: List[Dict[str, Any]] = []
        for r in rows:
            # Square Euclidean L2 from sqlite-vec to match ChromaDB squared-L2 thresholds exactly
            dist_sq = float(r["distance"]) ** 2
            if dist_sq > max_distance:
                continue
            matched.append({
                "id": r["memory_id"],
                "title": r["title"] or "",
                "category": r["category"] or "biography",
                "content": r["content"] or "",
                "emotionalWeight": r["emotional_weight"] or "Factual",
                "source": r["source"] or "canonical",
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "validFrom": r["valid_from"],
                "accessCount": int(r["access_count"] or 0),
                "distance": dist_sq,
            })
        return matched

    def _fts_search_group(
        self,
        terms: List[str],
        is_learned: bool,
        limit: int,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not terms or limit <= 0:
            return []

        match_expr = " OR ".join(f'"{t}"*' if len(t) >= 5 else f'"{t}"' for t in terms)
        src_clause = "m.source = 'learned'" if is_learned else "m.source != 'learned'"
        persona_clause = " AND m.persona_id = ?" if persona_id else ""
        fetch_limit = max(int(limit) * 3, 6)
        sql = f"""
            SELECT m.id, m.category, m.title, m.content, m.emotional_weight, m.source,
                   m.confidence, m.valid_from, m.access_count, COALESCE(m.keywords, '') AS keywords,
                   bm25(memories_fts, 0.0, 0.0, 3.0, 1.0, 2.5) AS bm25_score
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.memory_id
            WHERE memories_fts MATCH ? AND m.valid_to IS NULL AND {src_clause}{persona_clause}
            ORDER BY bm25_score ASC
            LIMIT ?
        """
        params: Tuple[Any, ...] = (
            (match_expr, persona_id, fetch_limit) if persona_id else (match_expr, fetch_limit)
        )
        try:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        out: List[Dict[str, Any]] = []
        for r in rows:
            title = r["title"] or ""
            content = r["content"] or ""
            keywords = r["keywords"] or ""
            bm25_val = float(r["bm25_score"] or 0.0)
            distinct_hits = _count_term_hits(terms, f"{title} {content} {keywords}")
            title_kw_hits = _count_term_hits(terms, f"{title} {keywords}")
            out.append({
                "id": r["id"],
                "title": title,
                "category": r["category"] or "biography",
                "content": content,
                "emotionalWeight": r["emotional_weight"] or "Factual",
                "source": r["source"] or "canonical",
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "validFrom": r["valid_from"],
                "accessCount": int(r["access_count"] or 0),
                "bm25": bm25_val,
                "distinctHits": distinct_hits,
                "titleKwHits": title_kw_hits,
                "distance": round(min(0.99, max(0.35, 0.85 + bm25_val * 0.03)), 4),
            })
        return out

    def _load_memory_meta_map(self, mem_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not mem_ids:
            return {}
        placeholders = ",".join("?" for _ in mem_ids)
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT id, confidence, valid_from, valid_to, access_count FROM memories WHERE id IN ({placeholders})",
                tuple(mem_ids),
            ).fetchall()
        return {
            r["id"]: {
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "valid_from": r["valid_from"],
                "valid_to": r["valid_to"],
                "access_count": int(r["access_count"] or 0),
            }
            for r in rows
        }

    def _fuse_hybrid_group(
        self,
        vec_matches: List[Dict[str, Any]],
        fts_matches: List[Dict[str, Any]],
        group_limit: int,
        meta_by_id: Dict[str, Dict[str, Any]],
        now: float,
        affect_state: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if group_limit <= 0:
            return []

        vec_rank: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        for idx, item in enumerate(vec_matches, start=1):
            mid = item["id"]
            meta = meta_by_id.get(mid)
            if meta is not None and meta.get("valid_to") is not None:
                continue
            vec_rank[mid] = (idx, item)

        fts_rank: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        for idx, item in enumerate(fts_matches, start=1):
            fts_rank[item["id"]] = (idx, item)

        fused: List[Dict[str, Any]] = []
        all_ids = list(dict.fromkeys([*vec_rank.keys(), *fts_rank.keys()]))
        for mid in all_ids:
            v_entry = vec_rank.get(mid)
            f_entry = fts_rank.get(mid)
            if v_entry is None and f_entry is not None:
                f_item = f_entry[1]
                # Gate standalone FTS hits so casual greetings/OOD never leak into prompt context
                if not (
                    f_item["distinctHits"] >= 2
                    or (f_item["titleKwHits"] >= 1 and f_item["bm25"] <= FTS_STANDALONE_BM25_MAX)
                ):
                    continue

            base = dict(v_entry[1]) if v_entry is not None else dict(f_entry[1])  # type: ignore[index]
            meta = meta_by_id.get(mid) or {}
            conf = float(base.get("confidence", meta.get("confidence", 0.85)))
            v_from = base.get("validFrom", meta.get("valid_from"))
            acc = int(base.get("accessCount", meta.get("access_count", 0)))

            rrf = 0.0
            if v_entry is not None:
                rrf += 1.0 / (RRF_K + v_entry[0])
            if f_entry is not None:
                rrf += 1.0 / (RRF_K + f_entry[0])
            rrf += _compute_actr_boost(conf, v_from, acc, now)
            if affect_state is not None:
                rrf += compute_mood_congruence_boost(affect_state, base.get("emotionalWeight"))

            if v_entry is not None and f_entry is not None:
                ret_src = "hybrid"
            elif v_entry is not None:
                ret_src = "vector"
            else:
                ret_src = "fts"

            base["confidence"] = round(conf, 4)
            base["validFrom"] = v_from
            base["accessCount"] = acc
            base["rrfScore"] = round(rrf, 6)
            base["retrievalSource"] = ret_src
            base.pop("bm25", None)
            base.pop("distinctHits", None)
            base.pop("titleKwHits", None)
            fused.append(base)

        fused.sort(key=lambda m: (-float(m.get("rrfScore") or 0.0), float(m.get("distance") or 999.0)))
        return fused[:group_limit]

    def _search_memories_as_of(
        self,
        query: str,
        max_kurisu: int,
        max_learned: int,
        as_of: float,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        terms = _extract_fts_terms(query)
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            if persona_id:
                rows = conn.execute(
                    """
                    SELECT id, category, title, content, emotional_weight, source, created_at,
                           confidence, valid_from, valid_to, superseded_by, access_count, COALESCE(keywords, '') AS keywords
                    FROM memories
                    WHERE persona_id = ? AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                    """,
                    (persona_id, as_of, as_of),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, category, title, content, emotional_weight, source, created_at,
                           confidence, valid_from, valid_to, superseded_by, access_count, COALESCE(keywords, '') AS keywords
                    FROM memories
                    WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                    """,
                    (as_of, as_of),
                ).fetchall()

        kurisu_cand: List[Dict[str, Any]] = []
        learned_cand: List[Dict[str, Any]] = []
        for r in rows:
            title = r["title"] or ""
            content = r["content"] or ""
            keywords = r["keywords"] or ""
            tk_hits = _count_term_hits(terms, f"{title} {keywords}") if terms else 0
            c_hits = _count_term_hits(terms, content) if terms else 0
            if terms and (tk_hits + c_hits) == 0:
                continue
            conf = float(r["confidence"] if r["confidence"] is not None else 0.85)
            score = (tk_hits * 2.0) + c_hits + _compute_actr_boost(conf, r["valid_from"], r["access_count"], as_of)
            item = {
                "id": r["id"],
                "title": title,
                "category": r["category"] or "biography",
                "content": content,
                "emotionalWeight": r["emotional_weight"] or "Factual",
                "source": r["source"] or "canonical",
                "distance": round(max(0.25, 0.9 - 0.15 * (tk_hits + c_hits)), 4),
                "confidence": round(conf, 4),
                "validFrom": r["valid_from"],
                "validTo": r["valid_to"],
                "supersededBy": r["superseded_by"],
                "rrfScore": round(score, 6),
                "retrievalSource": "bitemporal_as_of",
            }
            if (r["source"] or "") == "learned":
                learned_cand.append(item)
            else:
                kurisu_cand.append(item)

        kurisu_cand.sort(key=lambda m: (-m["rrfScore"], -(m["validFrom"] or 0.0)))
        learned_cand.sort(key=lambda m: (-m["rrfScore"], -(m["validFrom"] or 0.0)))
        combined = kurisu_cand[:max_kurisu] + learned_cand[:max_learned]
        combined.sort(key=lambda m: (-m["rrfScore"], m["distance"]))
        return combined

    def search_memories(
        self,
        query: str,
        max_kurisu: int = 2,
        max_learned: int = 2,
        max_distance: float = MEMORY_MAX_DISTANCE,
        n_results: Optional[int] = None,
        as_of: Optional[float] = None,
        affect_state: Optional[Dict[str, Any]] = None,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs stratified Hybrid RRF search combining sqlite-vec vector similarity,
        SQLite FTS5 BM25 lexical matching, and ACT-R belief weighting (active memories only,
        or point-in-time snapshot when `as_of` is supplied), optionally scoped by `persona_id`.
        """
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        if n_results is not None:
            max_kurisu = n_results
            max_learned = n_results

        if as_of is not None:
            return self._search_memories_as_of(query, max_kurisu, max_learned, float(as_of), persona_id=eff_pid)

        now = time.time()
        # Keep recall strictly read-only on hot path (access_count updates on reinforcement writes)
        query_vec = self._embed_query(query)
        terms = _extract_fts_terms(query)

        vec_k_limit = max(max_kurisu, 4) if max_kurisu > 0 else 0
        vec_l_limit = max(max_learned, 4) if max_learned > 0 else 0

        with self.connection_scope():
            if self.get_vector_count() == 0:
                return []

            kurisu_vec = self._query_memory_group(
                query, is_learned=False, group_limit=vec_k_limit, max_distance=max_distance,
                persona_id=eff_pid, query_embedding=query_vec,
            )
            learned_vec = self._query_memory_group(
                query, is_learned=True, group_limit=vec_l_limit, max_distance=max_distance,
                persona_id=eff_pid, query_embedding=query_vec,
            )
            kurisu_fts = self._fts_search_group(terms, is_learned=False, limit=max_kurisu, persona_id=eff_pid) if terms else []
            learned_fts = self._fts_search_group(terms, is_learned=True, limit=max_learned, persona_id=eff_pid) if terms else []

        kurisu_fused = self._fuse_hybrid_group(kurisu_vec, kurisu_fts, max_kurisu, {}, now, affect_state=affect_state)
        learned_fused = self._fuse_hybrid_group(learned_vec, learned_fts, max_learned, {}, now, affect_state=affect_state)

        combined = kurisu_fused + learned_fused
        combined.sort(key=lambda m: (-float(m.get("rrfScore") or 0.0), float(m.get("distance") or 999.0)))
        return combined
