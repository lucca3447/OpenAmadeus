"""Hybrid RRF + FTS5 (unicode61 + trigram + CJK short-token fallback) + ACT-R retrieval."""

from dataclasses import dataclass
import math
import re
import sqlite3
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.core.config import (
    BELIEF_HALF_LIFE_DAYS,
    FLASHBULB_INTENSITY_THRESHOLD,
    FLASHBULB_STABILITY_MULT,
    FLASHBULB_STRENGTH_MULT,
    FTS_STANDALONE_BM25_MAX,
    MEMORY_MAX_DISTANCE,
    PPR_DAMPING,
    PPR_ITERATIONS,
    RRF_K,
)
from app.db.embeddings import serialize_f32
from app.services.persona_service import resolve_persona_id
from app.services.reranker_service import apply_optional_rerank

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

# CJK unified ideographs + Hiragana + Katakana + Hangul syllables
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
# Common Japanese/Chinese single-character particles/delimiters used to split runs into lexical terms
_CJK_PARTICLE_SPLIT_RE = re.compile(r"[のはがをにでともへかや、。！？的了是在和有不我你他她它这那吗呢吧啊]+")
_CJK_SHORT_STOPWORDS = frozenset({
    "これ", "それ", "あれ", "この", "その", "あの", "ここ", "そこ", "です", "ます", "した",
    "して", "ある", "いる", "する", "なる", "こと", "もの", "ため", "よう", "から", "まで",
    "什么", "怎么", "为什么", "可以", "没有", "这个", "那个", "我们", "你们", "他们",
})


@dataclass(frozen=True)
class PrefetchedRagBundle:
    """Immutable snapshot of speculatively retrieved memories & exemplars for voice hot-path reuse."""

    query: str
    persona_id: str
    lang: str
    memories: List[Dict[str, Any]]
    exemplars: List[Dict[str, str]]
    created_at: float
    model_id: str
    require_ja: bool = False
    query_embedding: Optional[Tuple[float, ...]] = None


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


def _extract_bundle_terms(text: str) -> set[str]:
    terms = set(_extract_fts_terms(text))
    trigram_terms, short_terms = _extract_cjk_terms(text)
    for tok in trigram_terms:
        terms.add(tok)
    for tok in short_terms:
        terms.add(tok)
    if not terms:
        norm = _strip_accents((text or "").lower())
        for tok in re.findall(r"[a-z0-9]{2,}", norm):
            if tok not in _FTS_STOPWORDS:
                terms.add(tok)
    return terms


def is_rag_bundle_valid(
    bundle: Optional[PrefetchedRagBundle],
    final_query: str,
    *,
    persona_id: str,
    lang: str,
    model_id: Optional[str] = None,
    require_ja: Optional[bool] = None,
    max_age_sec: float = 12.0,
    min_overlap: float = 0.45,
    min_borderline_overlap: float = 0.25,
    min_cosine: float = 0.78,
    embed_fn: Optional[Callable[[str], Optional[Sequence[float]]]] = None,
    now_monotonic: Optional[float] = None,
) -> Tuple[bool, str]:
    """Validates whether a speculative PrefetchedRagBundle still matches the committed query."""
    if bundle is None:
        return False, "missing"
    eff_pid = resolve_persona_id(persona_id)
    norm_lang = (lang or "pt").strip().lower()[:2]
    if bundle.persona_id != eff_pid:
        return False, "persona_mismatch"
    if bundle.lang != norm_lang:
        return False, "lang_mismatch"
    if model_id is not None and bundle.model_id != model_id:
        return False, "model_mismatch"
    if require_ja is not None and bool(bundle.require_ja) != bool(require_ja):
        return False, "require_ja_mismatch"

    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    if (now - float(bundle.created_at)) > max(0.5, float(max_age_sec)):
        return False, "expired"

    q_bundle = re.sub(r"\s+", " ", (bundle.query or "").strip().lower())
    q_final = re.sub(r"\s+", " ", (final_query or "").strip().lower())
    if not q_bundle or not q_final:
        return False, "empty_query"
    if q_bundle == q_final:
        return True, "exact_match"

    terms_a = _extract_bundle_terms(q_bundle)
    terms_b = _extract_bundle_terms(q_final)
    overlap = (len(terms_a & terms_b) / float(len(terms_b))) if (terms_a and terms_b) else 0.0
    if terms_a and terms_b and len(terms_a & terms_b) >= 1 and overlap >= min_overlap:
        return True, "lexical_hit"

    if q_final.startswith(q_bundle) and len(q_bundle) >= 12 and (len(q_bundle) / float(len(q_final))) >= 0.65:
        return True, "prefix_hit"

    if overlap >= min_borderline_overlap and bundle.query_embedding and embed_fn is not None:
        try:
            final_vec = embed_fn(final_query)
            if final_vec is not None and _cosine_similarity(bundle.query_embedding, final_vec) >= min_cosine:
                return True, "vector_hit"
        except Exception:
            pass

    return False, "overlap_too_low"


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


def _extract_cjk_terms(query: str) -> Tuple[List[str], List[str]]:
    """Extracts CJK query segments split into FTS5-trigram terms (>=3 chars) and short CJK terms (<3 chars).

    FTS5 `trigram` requires >=3 characters per token, so 2-kanji/hanzi terms (e.g., 実験, 東京, 記憶)
    would otherwise produce zero lexical hits without the dedicated short-token fallback.
    """
    trigram_terms: List[str] = []
    short_terms: List[str] = []
    for run in _CJK_RUN_RE.findall(query or ""):
        segments = [seg for seg in _CJK_PARTICLE_SPLIT_RE.split(run) if seg]
        if not segments:
            segments = [run]
        for seg in segments:
            if seg in _CJK_SHORT_STOPWORDS:
                continue
            if len(seg) >= 3:
                if seg not in trigram_terms:
                    trigram_terms.append(seg)
            elif len(seg) == 2:
                if seg not in short_terms:
                    short_terms.append(seg)
        # Keep the intact >=3-char run as a trigram candidate too when splitting broke a compound phrase
        if len(run) >= 3 and run not in trigram_terms and run not in _CJK_SHORT_STOPWORDS:
            trigram_terms.append(run)

    return trigram_terms[:6], short_terms[:6]


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _count_term_hits(terms: List[str], haystack: str) -> int:
    folded = _strip_accents(haystack or "").lower()
    hits = 0
    for term in terms:
        pat = rf"\b{re.escape(term)}" if len(term) >= 5 else rf"\b{re.escape(term)}\b"
        if re.search(pat, folded):
            hits += 1
    return hits


def _count_cjk_hits(terms: List[str], haystack: str) -> int:
    if not terms or not haystack:
        return 0
    return sum(1 for t in terms if t in haystack)


def _parse_entity_tags_field(raw: Any) -> List[str]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(t).strip().lower() for t in raw if str(t).strip()]
    return [t.strip().lower() for t in str(raw).split(",") if t.strip()]


def _count_entity_tag_hits(tags: Sequence[str], query: str) -> int:
    """CJK-safe entity tag hit counter (substring for CJK tags, word-boundary for Latin tags)."""
    if not tags or not query:
        return 0
    q_folded = _strip_accents(query).lower()
    hits = 0
    for tag in tags:
        t = str(tag or "").strip().lower()
        if not t:
            continue
        if _CJK_RUN_RE.search(t):
            if t in query:
                hits += 1
        else:
            t_folded = _strip_accents(t)
            pat = rf"\b{re.escape(t_folded)}\b"
            if re.search(pat, q_folded):
                hits += 1
    return hits


def _compute_actr_activation(
    confidence: Optional[float],
    valid_from: Optional[float],
    access_count: Optional[int],
    now: float,
    emotional_intensity: Optional[float] = 0.0,
) -> float:
    """ACT-R base-level activation + Ebbinghaus retention + Flashbulb (>0.8) modulation."""
    conf = max(0.0, min(1.0, float(confidence if confidence is not None else 0.85)))
    intensity = max(0.0, min(1.0, float(emotional_intensity or 0.0)))
    n = max(1, int(access_count or 0) + 1)
    d = 0.5
    age_days = max(0.0, (float(now) - float(valid_from or now)) / 86400.0)
    t_floor = max(1.0 / 24.0, age_days)

    # B_i = ln(n / (1 - d)) - d * ln(T)
    base_level = math.log(n / (1.0 - d)) - d * math.log(t_floor)
    actr_sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, base_level))))

    base_stability = max(1.0, float(BELIEF_HALF_LIFE_DAYS)) * (1.0 + 0.35 * math.log(n))
    if intensity > FLASHBULB_INTENSITY_THRESHOLD:
        stability = base_stability * FLASHBULB_STABILITY_MULT
        strength_mult = FLASHBULB_STRENGTH_MULT
    else:
        stability = base_stability
        strength_mult = 1.0

    retention = math.exp(-age_days / max(1e-6, stability))
    return conf * strength_mult * actr_sig * (0.35 + 0.65 * retention)


def _compute_actr_boost(
    confidence: Optional[float],
    valid_from: Optional[float],
    access_count: Optional[int],
    now: float,
    emotional_intensity: Optional[float] = 0.0,
) -> float:
    """Bounded ACT-R + Ebbinghaus + Flashbulb tie-breaker (never pierces OOD gates)."""
    activation = _compute_actr_activation(confidence, valid_from, access_count, now, emotional_intensity)
    return min(0.012, 0.004 * activation)


def _attach_contract_fields(
    item: Dict[str, Any],
    *,
    ppr_score: float,
    actr_activation: float,
    actr_boost: float = 0.0,
    embedder_max_distance: Optional[float] = None,
) -> Dict[str, Any]:
    mem_type = str(item.get("memoryType") or item.get("memory_type") or "semantic")
    closure = str(item.get("closureState") or item.get("closure_state") or "open")
    intensity = round(float(item.get("emotionalIntensity", item.get("emotional_intensity", 0.0)) or 0.0), 4)
    valid_from = item.get("validFrom", item.get("valid_from"))
    valid_to = item.get("validTo", item.get("valid_until"))
    life_domain = str(item.get("lifeDomain") or item.get("life_domain") or "general")
    entity_tags = _parse_entity_tags_field(item.get("entityTags", item.get("entity_tags", ())))
    evidence_count = max(1, int(item.get("evidenceCount", item.get("evidence_count", 1)) or 1))
    corrective_ctx = str(item.get("correctiveContext") or item.get("corrective_context") or "")

    item["memoryType"] = mem_type
    item["closureState"] = closure
    item["emotionalIntensity"] = intensity
    item["validFrom"] = valid_from
    item["validTo"] = valid_to
    item["validUntil"] = valid_to
    item["lifeDomain"] = life_domain
    item["entityTags"] = entity_tags
    item["evidenceCount"] = evidence_count
    item["correctiveContext"] = corrective_ctx

    item["memory_type"] = mem_type
    item["closure_state"] = closure
    item["emotional_intensity"] = intensity
    item["valid_from"] = valid_from
    item["valid_until"] = valid_to
    item["life_domain"] = life_domain
    item["entity_tags"] = entity_tags
    item["evidence_count"] = evidence_count
    item["corrective_context"] = corrective_ctx
    item["ppr_score"] = round(float(ppr_score), 6)
    item["actr_activation"] = round(float(actr_activation), 4)
    item["actrBoost"] = round(float(actr_boost), 6)
    if embedder_max_distance is not None:
        item["embedderMaxDistance"] = round(float(embedder_max_distance), 4)
    return item


class HybridSearchMixin:
    """Mixin for MemoryStore implementing vector + FTS5 (unicode61/trigram/CJK) RRF + ACT-R search."""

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
        if hasattr(self, "is_vector_dimension_compatible") and not self.is_vector_dimension_compatible(vec):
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
                       m.confidence, m.valid_from, m.valid_to, m.access_count,
                       COALESCE(m.keywords, '') AS keywords,
                       COALESCE(m.memory_type, 'semantic') AS memory_type,
                       COALESCE(m.closure_state, 'open') AS closure_state,
                       COALESCE(m.emotional_intensity, 0.0) AS emotional_intensity,
                       COALESCE(m.life_domain, 'general') AS life_domain,
                       COALESCE(m.entity_tags, '') AS entity_tags,
                       COALESCE(m.evidence_count, 1) AS evidence_count,
                       COALESCE(m.corrective_context, '') AS corrective_context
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
                       m.confidence, m.valid_from, m.valid_to, m.access_count,
                       COALESCE(m.keywords, '') AS keywords,
                       COALESCE(m.memory_type, 'semantic') AS memory_type,
                       COALESCE(m.closure_state, 'open') AS closure_state,
                       COALESCE(m.emotional_intensity, 0.0) AS emotional_intensity,
                       COALESCE(m.life_domain, 'general') AS life_domain,
                       COALESCE(m.entity_tags, '') AS entity_tags,
                       COALESCE(m.evidence_count, 1) AS evidence_count,
                       COALESCE(m.corrective_context, '') AS corrective_context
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
            # Square Euclidean L2 from sqlite-vec to match squared-L2 thresholds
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
                "keywords": r["keywords"] or "",
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "validFrom": r["valid_from"],
                "validTo": r["valid_to"],
                "accessCount": int(r["access_count"] or 0),
                "memoryType": str(r["memory_type"] or "semantic"),
                "closureState": str(r["closure_state"] or "open"),
                "emotionalIntensity": float(r["emotional_intensity"] or 0.0),
                "lifeDomain": str(r["life_domain"] or "general"),
                "entityTags": _parse_entity_tags_field(r["entity_tags"]),
                "evidenceCount": max(1, int(r["evidence_count"] or 1)),
                "correctiveContext": str(r["corrective_context"] or ""),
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
                   m.confidence, m.valid_from, m.valid_to, m.access_count,
                   COALESCE(m.memory_type, 'semantic') AS memory_type,
                   COALESCE(m.closure_state, 'open') AS closure_state,
                   COALESCE(m.emotional_intensity, 0.0) AS emotional_intensity,
                   COALESCE(m.life_domain, 'general') AS life_domain,
                   COALESCE(m.entity_tags, '') AS entity_tags,
                   COALESCE(m.evidence_count, 1) AS evidence_count,
                   COALESCE(m.corrective_context, '') AS corrective_context,
                   COALESCE(m.keywords, '') AS keywords,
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
                "validTo": r["valid_to"],
                "accessCount": int(r["access_count"] or 0),
                "memoryType": str(r["memory_type"] or "semantic"),
                "closureState": str(r["closure_state"] or "open"),
                "emotionalIntensity": float(r["emotional_intensity"] or 0.0),
                "lifeDomain": str(r["life_domain"] or "general"),
                "entityTags": _parse_entity_tags_field(r["entity_tags"]),
                "evidenceCount": max(1, int(r["evidence_count"] or 1)),
                "correctiveContext": str(r["corrective_context"] or ""),
                "bm25": bm25_val,
                "distinctHits": distinct_hits,
                "titleKwHits": title_kw_hits,
                "cjkMatch": False,
                "distance": round(min(0.99, max(0.35, 0.85 + bm25_val * 0.03)), 4),
            })
        return out

    def _fts_trigram_search_group(
        self,
        trigram_terms: List[str],
        is_learned: bool,
        limit: int,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Searches memories_fts_trigram for CJK (>=3 chars) substrings with BM25 ranking."""
        safe_terms = [t.replace('"', "").strip() for t in trigram_terms if len(t.strip()) >= 3]
        if not safe_terms or limit <= 0:
            return []

        match_expr = " OR ".join(f'"{t}"' for t in safe_terms)
        src_clause = "m.source = 'learned'" if is_learned else "m.source != 'learned'"
        persona_clause = " AND m.persona_id = ?" if persona_id else ""
        fetch_limit = max(int(limit) * 3, 6)
        sql = f"""
            SELECT m.id, m.category, m.title, m.content, m.emotional_weight, m.source,
                   m.confidence, m.valid_from, m.valid_to, m.access_count,
                   COALESCE(m.memory_type, 'semantic') AS memory_type,
                   COALESCE(m.closure_state, 'open') AS closure_state,
                   COALESCE(m.emotional_intensity, 0.0) AS emotional_intensity,
                   COALESCE(m.life_domain, 'general') AS life_domain,
                   COALESCE(m.entity_tags, '') AS entity_tags,
                   COALESCE(m.evidence_count, 1) AS evidence_count,
                   COALESCE(m.corrective_context, '') AS corrective_context,
                   COALESCE(m.keywords, '') AS keywords,
                   bm25(memories_fts_trigram, 0.0, 0.0, 3.0, 1.0, 2.5) AS bm25_score
            FROM memories_fts_trigram
            JOIN memories m ON m.id = memories_fts_trigram.memory_id
            WHERE memories_fts_trigram MATCH ? AND m.valid_to IS NULL AND {src_clause}{persona_clause}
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
            distinct_hits = _count_cjk_hits(safe_terms, f"{title} {content} {keywords}")
            title_kw_hits = _count_cjk_hits(safe_terms, f"{title} {keywords}")
            out.append({
                "id": r["id"],
                "title": title,
                "category": r["category"] or "biography",
                "content": content,
                "emotionalWeight": r["emotional_weight"] or "Factual",
                "source": r["source"] or "canonical",
                "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                "validFrom": r["valid_from"],
                "validTo": r["valid_to"],
                "accessCount": int(r["access_count"] or 0),
                "memoryType": str(r["memory_type"] or "semantic"),
                "closureState": str(r["closure_state"] or "open"),
                "emotionalIntensity": float(r["emotional_intensity"] or 0.0),
                "lifeDomain": str(r["life_domain"] or "general"),
                "entityTags": _parse_entity_tags_field(r["entity_tags"]),
                "evidenceCount": max(1, int(r["evidence_count"] or 1)),
                "correctiveContext": str(r["corrective_context"] or ""),
                "bm25": bm25_val,
                "distinctHits": distinct_hits,
                "titleKwHits": title_kw_hits,
                "cjkMatch": True,
                "distance": round(min(0.95, max(0.30, 0.78 + bm25_val * 0.03)), 4),
            })
        return out

    def _cjk_short_search_group(
        self,
        short_terms: List[str],
        is_learned: bool,
        limit: int,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Safe parameterized LIKE fallback for 2-char CJK tokens (below FTS5 trigram's 3-char floor)."""
        clean_terms = [t.strip() for t in short_terms if len(t.strip()) == 2]
        if not clean_terms or limit <= 0:
            return []

        src_clause = "m.source = 'learned'" if is_learned else "m.source != 'learned'"
        persona_clause = " AND m.persona_id = ?" if persona_id else ""
        like_clauses: List[str] = []
        params: List[Any] = []
        if persona_id:
            params.append(persona_id)
        for term in clean_terms:
            pat = f"%{_escape_like(term)}%"
            like_clauses.append(
                "(m.title LIKE ? ESCAPE '\\' OR m.content LIKE ? ESCAPE '\\' OR COALESCE(m.keywords, '') LIKE ? ESCAPE '\\')"
            )
            params.extend((pat, pat, pat))

        fetch_limit = max(int(limit) * 4, 12)
        params.append(fetch_limit)

        sql = f"""
            SELECT m.id, m.category, m.title, m.content, m.emotional_weight, m.source,
                   m.confidence, m.valid_from, m.valid_to, m.access_count,
                   COALESCE(m.memory_type, 'semantic') AS memory_type,
                   COALESCE(m.closure_state, 'open') AS closure_state,
                   COALESCE(m.emotional_intensity, 0.0) AS emotional_intensity,
                   COALESCE(m.life_domain, 'general') AS life_domain,
                   COALESCE(m.entity_tags, '') AS entity_tags,
                   COALESCE(m.evidence_count, 1) AS evidence_count,
                   COALESCE(m.corrective_context, '') AS corrective_context,
                   COALESCE(m.keywords, '') AS keywords
            FROM memories m
            WHERE m.valid_to IS NULL AND {src_clause}{persona_clause}
              AND ({' OR '.join(like_clauses)})
            LIMIT ?
        """
        try:
            with self._conn() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(sql, tuple(params)).fetchall()
        except sqlite3.Error:
            return []

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for r in rows:
            title = r["title"] or ""
            content = r["content"] or ""
            keywords = r["keywords"] or ""
            distinct_hits = _count_cjk_hits(clean_terms, f"{title} {content} {keywords}")
            title_kw_hits = _count_cjk_hits(clean_terms, f"{title} {keywords}")
            if distinct_hits <= 0:
                continue
            rank_score = (title_kw_hits * 2.5) + distinct_hits
            scored.append((
                rank_score,
                {
                    "id": r["id"],
                    "title": title,
                    "category": r["category"] or "biography",
                    "content": content,
                    "emotionalWeight": r["emotional_weight"] or "Factual",
                    "source": r["source"] or "canonical",
                    "confidence": float(r["confidence"] if r["confidence"] is not None else 0.85),
                    "validFrom": r["valid_from"],
                    "validTo": r["valid_to"],
                    "accessCount": int(r["access_count"] or 0),
                    "memoryType": str(r["memory_type"] or "semantic"),
                    "closureState": str(r["closure_state"] or "open"),
                    "emotionalIntensity": float(r["emotional_intensity"] or 0.0),
                    "lifeDomain": str(r["life_domain"] or "general"),
                    "entityTags": _parse_entity_tags_field(r["entity_tags"]),
                    "evidenceCount": max(1, int(r["evidence_count"] or 1)),
                    "correctiveContext": str(r["corrective_context"] or ""),
                    "bm25": -1.5 * rank_score,
                    "distinctHits": distinct_hits,
                    "titleKwHits": title_kw_hits,
                    "cjkMatch": True,
                    "distance": round(max(0.32, 0.82 - 0.12 * rank_score), 4),
                },
            ))

        scored.sort(key=lambda pair: (-pair[0], -(pair[1]["validFrom"] or 0.0)))
        return [item for _, item in scored[: max(int(limit) * 2, 6)]]

    def _merge_lexical_groups(
        self,
        unicode_hits: List[Dict[str, Any]],
        trigram_hits: List[Dict[str, Any]],
        cjk_short_hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merges unicode61, trigram, and 2-char CJK lexical matches without duplicates."""
        merged: Dict[str, Dict[str, Any]] = {}
        order: List[str] = []
        for group in (unicode_hits, trigram_hits, cjk_short_hits):
            for item in group:
                mid = item["id"]
                if mid not in merged:
                    merged[mid] = dict(item)
                    order.append(mid)
                else:
                    cur = merged[mid]
                    cur["distinctHits"] = max(int(cur.get("distinctHits") or 0), int(item.get("distinctHits") or 0))
                    cur["titleKwHits"] = max(int(cur.get("titleKwHits") or 0), int(item.get("titleKwHits") or 0))
                    cur["bm25"] = min(float(cur.get("bm25") or 0.0), float(item.get("bm25") or 0.0))
                    cur["cjkMatch"] = bool(cur.get("cjkMatch")) or bool(item.get("cjkMatch"))
        return [merged[mid] for mid in order]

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
        *,
        query: str = "",
        query_terms: Optional[List[str]] = None,
        cjk_terms: Optional[List[str]] = None,
        embedder_max_distance: Optional[float] = None,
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

        q_terms = query_terms if query_terms is not None else (_extract_fts_terms(query) if query else [])
        q_cjk = cjk_terms if cjk_terms is not None else []
        fused: List[Dict[str, Any]] = []
        all_ids = list(dict.fromkeys([*vec_rank.keys(), *fts_rank.keys()]))
        for mid in all_ids:
            v_entry = vec_rank.get(mid)
            f_entry = fts_rank.get(mid)
            if v_entry is None and f_entry is not None:
                f_item = f_entry[1]
                # Gate standalone FTS hits so casual greetings/OOD never leak into prompt context.
                # Exact CJK compound/2-kanji matches in title/keywords or body (>=1 hit) pass the CJK gate.
                is_cjk_hit = bool(f_item.get("cjkMatch")) and int(f_item.get("distinctHits") or 0) >= 1
                if not (
                    is_cjk_hit
                    or f_item["distinctHits"] >= 2
                    or (f_item["titleKwHits"] >= 1 and f_item["bm25"] <= FTS_STANDALONE_BM25_MAX)
                ):
                    continue

            base = dict(v_entry[1]) if v_entry is not None else dict(f_entry[1])  # type: ignore[index]
            meta = meta_by_id.get(mid) or {}
            conf = float(base.get("confidence", meta.get("confidence", 0.85)))
            v_from = base.get("validFrom", meta.get("valid_from"))
            acc = int(base.get("accessCount", meta.get("access_count", 0)))
            intensity = float(base.get("emotionalIntensity", meta.get("emotional_intensity", 0.0)) or 0.0)

            rrf = 0.0
            if v_entry is not None:
                rrf += 1.0 / (RRF_K + v_entry[0])
            if f_entry is not None:
                rrf += 1.0 / (RRF_K + f_entry[0])
            actr_act = _compute_actr_activation(conf, v_from, acc, now, intensity)
            actr_boost = min(0.012, 0.004 * actr_act)
            rrf += actr_boost
            _ = affect_state  # Mood-congruence noise removed; affective salience is handled in Reconsider v2.

            if v_entry is not None and f_entry is not None:
                ret_src = "hybrid"
            elif v_entry is not None:
                ret_src = "vector"
            else:
                ret_src = "fts"

            # Preserve titleKwHits for direct-mention shield in Reconsider v2 (compute for vector-only hits too)
            title_kw_hits = int(f_entry[1].get("titleKwHits") or 0) if f_entry is not None else 0
            if title_kw_hits == 0 and (q_terms or q_cjk):
                title_kw_str = f"{base.get('title') or ''} {base.get('keywords') or ''}"
                title_kw_hits = (_count_term_hits(q_terms, title_kw_str) if q_terms else 0) + (
                    _count_cjk_hits(q_cjk, title_kw_str) if q_cjk else 0
                )
            entity_tags = _parse_entity_tags_field(base.get("entityTags", base.get("entity_tags", ())))
            entity_tag_hits = _count_entity_tag_hits(entity_tags, query) if query else 0

            base["confidence"] = round(conf, 4)
            base["validFrom"] = v_from
            base["accessCount"] = acc
            base["rrfScore"] = round(rrf, 6)
            base["retrievalSource"] = ret_src
            base["titleKwHits"] = title_kw_hits
            base["entityTagHits"] = entity_tag_hits
            _attach_contract_fields(
                base,
                ppr_score=0.0,
                actr_activation=actr_act,
                actr_boost=actr_boost,
                embedder_max_distance=embedder_max_distance,
            )
            base.pop("bm25", None)
            base.pop("distinctHits", None)
            base.pop("cjkMatch", None)
            base.pop("keywords", None)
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
        cjk_tri, cjk_short = _extract_cjk_terms(query)
        cjk_all = [*cjk_tri, *cjk_short]
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            if persona_id:
                rows = conn.execute(
                    """
                    SELECT id, category, title, content, emotional_weight, source, created_at,
                           confidence, valid_from, valid_to, superseded_by, access_count,
                           COALESCE(memory_type, 'semantic') AS memory_type,
                           COALESCE(closure_state, 'open') AS closure_state,
                           COALESCE(emotional_intensity, 0.0) AS emotional_intensity,
                           COALESCE(keywords, '') AS keywords
                    FROM memories
                    WHERE persona_id = ? AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                    """,
                    (persona_id, as_of, as_of),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, category, title, content, emotional_weight, source, created_at,
                           confidence, valid_from, valid_to, superseded_by, access_count,
                           COALESCE(memory_type, 'semantic') AS memory_type,
                           COALESCE(closure_state, 'open') AS closure_state,
                           COALESCE(emotional_intensity, 0.0) AS emotional_intensity,
                           COALESCE(keywords, '') AS keywords
                    FROM memories
                    WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
                    """,
                    (as_of, as_of),
                ).fetchall()

        kurisu_cand: List[Dict[str, Any]] = []
        learned_cand: List[Dict[str, Any]] = []
        has_terms = bool(terms or cjk_all)
        for r in rows:
            title = r["title"] or ""
            content = r["content"] or ""
            keywords = r["keywords"] or ""
            tk_hits = (_count_term_hits(terms, f"{title} {keywords}") if terms else 0) + (
                _count_cjk_hits(cjk_all, f"{title} {keywords}") if cjk_all else 0
            )
            c_hits = (_count_term_hits(terms, content) if terms else 0) + (
                _count_cjk_hits(cjk_all, content) if cjk_all else 0
            )
            if has_terms and (tk_hits + c_hits) == 0:
                continue
            conf = float(r["confidence"] if r["confidence"] is not None else 0.85)
            intensity = float(r["emotional_intensity"] or 0.0)
            actr_act = _compute_actr_activation(conf, r["valid_from"], r["access_count"], as_of, intensity)
            score = (tk_hits * 2.0) + c_hits + min(0.012, 0.004 * actr_act)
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
                "memoryType": str(r["memory_type"] or "semantic"),
                "closureState": str(r["closure_state"] or "open"),
                "emotionalIntensity": intensity,
                "rrfScore": round(score, 6),
                "retrievalSource": "bitemporal_as_of",
            }
            _attach_contract_fields(item, ppr_score=0.0, actr_activation=actr_act)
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
        max_distance: Optional[float] = None,
        n_results: Optional[int] = None,
        as_of: Optional[float] = None,
        affect_state: Optional[Dict[str, Any]] = None,
        persona_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs stratified Hybrid RRF search combining sqlite-vec vector similarity,
        SQLite FTS5 (`unicode61` + `trigram` + 2-char CJK fallback), and ACT-R belief weighting.
        """
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        if n_results is not None:
            max_kurisu = n_results
            max_learned = n_results

        if as_of is not None:
            return self._search_memories_as_of(query, max_kurisu, max_learned, float(as_of), persona_id=eff_pid)

        eff_max_dist = (
            float(max_distance)
            if max_distance is not None
            else (
                self.get_memory_max_distance()
                if hasattr(self, "get_memory_max_distance")
                else MEMORY_MAX_DISTANCE
            )
        )

        now = time.time()
        # Keep recall strictly read-only on hot path (access_count updates on reinforcement writes)
        query_vec = self._embed_query(query)
        terms = _extract_fts_terms(query)
        cjk_trigram, cjk_short = _extract_cjk_terms(query)

        vec_k_limit = max(max_kurisu, 4) if max_kurisu > 0 else 0
        vec_l_limit = max(max_learned, 4) if max_learned > 0 else 0

        with self.connection_scope():
            vec_dim_ok = (
                self.is_vector_dimension_compatible(query_vec)
                if (query_vec is not None and hasattr(self, "is_vector_dimension_compatible"))
                else True
            )
            has_vectors = vec_dim_ok and self.get_vector_count() > 0
            if not has_vectors and not terms and not cjk_trigram and not cjk_short:
                return []

            kurisu_vec = (
                self._query_memory_group(
                    query, is_learned=False, group_limit=vec_k_limit, max_distance=eff_max_dist,
                    persona_id=eff_pid, query_embedding=query_vec,
                )
                if has_vectors
                else []
            )
            learned_vec = (
                self._query_memory_group(
                    query, is_learned=True, group_limit=vec_l_limit, max_distance=eff_max_dist,
                    persona_id=eff_pid, query_embedding=query_vec,
                )
                if has_vectors
                else []
            )
            kurisu_lex = self._merge_lexical_groups(
                self._fts_search_group(terms, is_learned=False, limit=max_kurisu, persona_id=eff_pid) if terms else [],
                self._fts_trigram_search_group(cjk_trigram, is_learned=False, limit=max_kurisu, persona_id=eff_pid) if cjk_trigram else [],
                self._cjk_short_search_group(cjk_short, is_learned=False, limit=max_kurisu, persona_id=eff_pid) if cjk_short else [],
            )
            learned_lex = self._merge_lexical_groups(
                self._fts_search_group(terms, is_learned=True, limit=max_learned, persona_id=eff_pid) if terms else [],
                self._fts_trigram_search_group(cjk_trigram, is_learned=True, limit=max_learned, persona_id=eff_pid) if cjk_trigram else [],
                self._cjk_short_search_group(cjk_short, is_learned=True, limit=max_learned, persona_id=eff_pid) if cjk_short else [],
            )

            cjk_all = [*cjk_trigram, *cjk_short]
            kurisu_fused = self._fuse_hybrid_group(
                kurisu_vec, kurisu_lex, max_kurisu, {}, now, affect_state=affect_state,
                query=query, query_terms=terms, cjk_terms=cjk_all, embedder_max_distance=eff_max_dist,
            )
            learned_fused = self._fuse_hybrid_group(
                learned_vec, learned_lex, max_learned, {}, now, affect_state=affect_state,
                query=query, query_terms=terms, cjk_terms=cjk_all, embedder_max_distance=eff_max_dist,
            )

            # OOD gate: PPR runs only when at least 1 valid vector/FTS seed passed gating.
            if not kurisu_fused and not learned_fused:
                return []

            graph_index = getattr(self, "_memory_graph", None)
            if graph_index is not None:
                seed_items = [*kurisu_fused, *learned_fused]
                seed_weights = {
                    str(m["id"]): max(1e-6, float(m.get("rrfScore") or 0.0))
                    for m in seed_items
                }
                ppr_top_k = max(12, (max(0, int(max_kurisu)) + max(0, int(max_learned))) * 3)
                ppr_scores = graph_index.personalized_pagerank(
                    self._conn,
                    seed_weights,
                    persona_id=eff_pid,
                    damping=PPR_DAMPING,
                    iterations=PPR_ITERATIONS,
                    top_k=ppr_top_k,
                )
                if ppr_scores:
                    existing_ids = set(seed_weights.keys())
                    for item in seed_items:
                        ppr_sc = float(ppr_scores.get(str(item["id"]), 0.0))
                        if ppr_sc > 0.0:
                            item["rrfScore"] = round(float(item.get("rrfScore") or 0.0) + 0.015 * ppr_sc, 6)
                            item["ppr_score"] = round(ppr_sc, 6)

                    new_ids = [
                        mid for mid, sc in ppr_scores.items()
                        if mid not in existing_ids and sc > 1e-6
                    ]
                    if new_ids:
                        placeholders = ",".join("?" for _ in new_ids)
                        persona_clause = " AND persona_id = ?" if eff_pid else ""
                        params: Tuple[Any, ...] = (*new_ids, eff_pid) if eff_pid else tuple(new_ids)
                        with self._conn() as conn:
                            conn.row_factory = sqlite3.Row
                            rows = conn.execute(
                                f"""
                                SELECT id, category, title, content, emotional_weight, source,
                                       confidence, valid_from, valid_to, access_count,
                                       COALESCE(keywords, '') AS keywords,
                                       COALESCE(memory_type, 'semantic') AS memory_type,
                                       COALESCE(closure_state, 'open') AS closure_state,
                                       COALESCE(emotional_intensity, 0.0) AS emotional_intensity,
                                       COALESCE(life_domain, 'general') AS life_domain,
                                       COALESCE(entity_tags, '') AS entity_tags,
                                       COALESCE(evidence_count, 1) AS evidence_count,
                                       COALESCE(corrective_context, '') AS corrective_context
                                FROM memories
                                WHERE id IN ({placeholders}) AND valid_to IS NULL{persona_clause}
                                """,
                                params,
                            ).fetchall()
                        for r in rows:
                            mid = str(r["id"])
                            ppr_sc = float(ppr_scores.get(mid, 0.0))
                            conf = float(r["confidence"] if r["confidence"] is not None else 0.85)
                            v_from = r["valid_from"]
                            acc = int(r["access_count"] or 0)
                            intensity = float(r["emotional_intensity"] or 0.0)
                            actr_act = _compute_actr_activation(conf, v_from, acc, now, intensity)
                            actr_boost = min(0.012, 0.004 * actr_act)
                            rrf = 0.015 * ppr_sc + actr_boost
                            ppr_tags = _parse_entity_tags_field(r["entity_tags"])
                            ppr_tk_str = f"{r['title'] or ''} {r['keywords'] or ''}"
                            ppr_tk_hits = (_count_term_hits(terms, ppr_tk_str) if terms else 0) + (
                                _count_cjk_hits(cjk_all, ppr_tk_str) if cjk_all else 0
                            )
                            cand: Dict[str, Any] = {
                                "id": mid,
                                "title": r["title"] or "",
                                "category": r["category"] or "biography",
                                "content": r["content"] or "",
                                "emotionalWeight": r["emotional_weight"] or "Factual",
                                "source": r["source"] or "canonical",
                                "confidence": round(conf, 4),
                                "validFrom": v_from,
                                "validTo": r["valid_to"],
                                "accessCount": acc,
                                "memoryType": str(r["memory_type"] or "semantic"),
                                "closureState": str(r["closure_state"] or "open"),
                                "emotionalIntensity": intensity,
                                "lifeDomain": str(r["life_domain"] or "general"),
                                "entityTags": ppr_tags,
                                "evidenceCount": max(1, int(r["evidence_count"] or 1)),
                                "correctiveContext": str(r["corrective_context"] or ""),
                                "titleKwHits": ppr_tk_hits,
                                "entityTagHits": _count_entity_tag_hits(ppr_tags, query) if query else 0,
                                "distance": None,
                                "rrfScore": round(rrf, 6),
                                "retrievalSource": "ppr_graph",
                            }
                            _attach_contract_fields(
                                cand,
                                ppr_score=ppr_sc,
                                actr_activation=actr_act,
                                actr_boost=actr_boost,
                                embedder_max_distance=eff_max_dist,
                            )
                            if (r["source"] or "") == "learned":
                                learned_fused.append(cand)
                            else:
                                kurisu_fused.append(cand)

                    kurisu_fused.sort(key=lambda m: (-float(m.get("rrfScore") or 0.0), float(m.get("distance") or 999.0)))
                    learned_fused.sort(key=lambda m: (-float(m.get("rrfScore") or 0.0), float(m.get("distance") or 999.0)))
                    kurisu_fused = kurisu_fused[: max(0, int(max_kurisu))]
                    learned_fused = learned_fused[: max(0, int(max_learned))]

        combined = kurisu_fused + learned_fused
        combined.sort(key=lambda m: (-float(m.get("rrfScore") or 0.0), float(m.get("distance") or 999.0)))
        return apply_optional_rerank(query, combined)

    def prepare_rag_bundle(
        self,
        query: str,
        *,
        persona_id: str,
        lang: str,
        max_kurisu: int = 3,
        max_learned: int = 6,
        n_exemplars: int = 2,
        intent: Optional[str] = None,
        require_ja: bool = False,
        affect_state: Optional[Dict[str, Any]] = None,
    ) -> PrefetchedRagBundle:
        """Executes read-only memory + exemplar recall in one connection scope (reusable by speculative RAG)."""
        eff_pid = resolve_persona_id(persona_id)
        with self.connection_scope():
            memories = self.search_memories(
                query,
                max_kurisu=max_kurisu,
                max_learned=max_learned,
                affect_state=affect_state,
                persona_id=eff_pid,
            )
            exemplars = self.search_exemplars(
                query,
                n_results=n_exemplars,
                lang=lang,
                persona_id=eff_pid,
                intent=intent,
                require_ja=require_ja,
            )
        model_id = self.get_embedding_model_id() if hasattr(self, "get_embedding_model_id") else "default"
        q_emb: Optional[Tuple[float, ...]] = None
        if hasattr(self, "_embed_query"):
            try:
                vec = self._embed_query(query)
                if vec is not None:
                    q_emb = tuple(float(x) for x in vec)
            except Exception:
                q_emb = None
        return PrefetchedRagBundle(
            query=query,
            persona_id=eff_pid,
            lang=(lang or "pt").strip().lower()[:2],
            memories=memories,
            exemplars=exemplars,
            created_at=time.monotonic(),
            model_id=model_id,
            require_ja=bool(require_ja),
            query_embedding=q_emb,
        )

    def validate_rag_bundle(
        self,
        bundle: Optional[PrefetchedRagBundle],
        final_query: str,
        *,
        persona_id: str,
        lang: str,
        require_ja: Optional[bool] = None,
        max_age_sec: float = 12.0,
    ) -> Tuple[bool, str]:
        model_id = self.get_embedding_model_id() if hasattr(self, "get_embedding_model_id") else "default"
        embed_fn = self._embed_query if hasattr(self, "_embed_query") else None
        return is_rag_bundle_valid(
            bundle,
            final_query,
            persona_id=persona_id,
            lang=lang,
            model_id=model_id,
            require_ja=require_ja,
            max_age_sec=max_age_sec,
            embed_fn=embed_fn,
        )
