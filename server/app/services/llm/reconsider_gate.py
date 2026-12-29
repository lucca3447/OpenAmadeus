"""Deterministic 5-check Reconsider etiquette gate (4 visibility modes) between RAG recall and Zone 3."""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from app.services.persona_service import resolve_persona_id

VISIBILITY_IGNORE = "Ignore"
VISIBILITY_SCOPED_IMPLICIT = "Scoped-Implicit"
VISIBILITY_SCOPED_EXPLICIT = "Scoped-Explicit"
VISIBILITY_ASK_FIRST = "Ask-First"

VALID_VISIBILITY_MODES: Tuple[str, ...] = (
    VISIBILITY_IGNORE,
    VISIBILITY_SCOPED_IMPLICIT,
    VISIBILITY_SCOPED_EXPLICIT,
    VISIBILITY_ASK_FIRST,
)

_STOPWORDS = frozenset({
    "sobre", "para", "como", "onde", "quem", "qual", "quais", "porque", "isso", "isto",
    "esta", "este", "esse", "essa", "voce", "voces", "tudo", "muito", "muita", "pouco",
    "agora", "hoje", "ontem", "amanha", "operador", "usuario", "pessoa", "coisa",
    "about", "with", "from", "that", "this", "what", "when", "where", "which", "would",
    "could", "should", "have", "been", "were", "your", "their", "there", "operator",
})

_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]{2,}")

# Explicit user consent/opening cues allowing a sensitive_ask_first memory to surface explicitly
_SENSITIVE_OPENING_RE = re.compile(
    r"(?:\b(?:pode\s+falar|quero\s+falar|vamos\s+falar|me\s+lembre|pode\s+tocar\s+no\s+assunto|"
    r"we\s+can\s+talk\s+about|tell\s+me\s+about|feel\s+free\s+to\s+bring\s+up|you\s+can\s+mention)\b|"
    r"話してもいい|話していい|触れていい|詳しく話そう|"
    r"可以聊|可以说|想聊聊|可以提|跟我说说|没关系你可以提)",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    )


def _extract_terms(text: str) -> Set[str]:
    terms: Set[str] = set()
    folded = _strip_accents(text or "").lower()
    for tok in re.findall(r"[a-z0-9]{4,}", folded):
        if tok not in _STOPWORDS and not tok.isdigit():
            terms.add(tok)
    for run in _CJK_RUN_RE.findall(text or ""):
        terms.add(run)
        if len(run) >= 2:
            for idx in range(0, len(run) - 1):
                terms.add(run[idx : idx + 2])
    return terms


def _overlap_ratio(mem_terms: Set[str], ref_terms: Set[str]) -> float:
    if not mem_terms or not ref_terms:
        return 0.0
    return len(mem_terms & ref_terms) / float(len(mem_terms))


def _build_core_terms(core_memory_snapshot: Optional[Dict[str, Dict[str, Any]]]) -> Set[str]:
    if not core_memory_snapshot:
        return set()
    chunks = [
        str(block.get("content") or "")
        for block in core_memory_snapshot.values()
        if isinstance(block, dict) and block.get("content")
    ]
    return _extract_terms(" ".join(chunks)) if chunks else set()


def _build_recent_turn_terms(history_turns: Optional[Sequence[Dict[str, Any]]]) -> Set[str]:
    if not history_turns:
        return set()
    # Last 2 exchanges (up to 4 messages)
    recent = list(history_turns)[-4:]
    chunks = [str(turn.get("content") or "") for turn in recent if isinstance(turn, dict)]
    return _extract_terms(" ".join(chunks)) if chunks else set()


def classify_memory_reconsider(
    mem: Dict[str, Any],
    *,
    query: str = "",
    query_terms: Optional[Set[str]] = None,
    persona_id: Optional[str] = None,
    core_terms: Optional[Set[str]] = None,
    recent_terms: Optional[Set[str]] = None,
    system_event: str = "",
    now: Optional[float] = None,
) -> Tuple[str, str]:
    """Runs the 5 deterministic Reconsider checks and returns (visibility_mode, reconsider_reason)."""
    ts = float(now if now is not None else time.time())

    # 1. Bitemporal validity: reject expired (valid_to/valid_until) or future-dated (valid_from > now)
    valid_to = mem.get("valid_to")
    if valid_to is None:
        valid_to = mem.get("validTo")
    if valid_to is None:
        valid_to = mem.get("valid_until")
    if valid_to is None:
        valid_to = mem.get("validUntil")
    if valid_to is not None:
        return VISIBILITY_IGNORE, "expired_valid_to"

    valid_from = mem.get("valid_from")
    if valid_from is None:
        valid_from = mem.get("validFrom")
    if valid_from is not None:
        try:
            if float(valid_from) > ts + 1.0:
                return VISIBILITY_IGNORE, "future_valid_from"
        except (TypeError, ValueError):
            pass

    # 2. Boundary & permission (closure_state)
    closure = str(mem.get("closure_state") or mem.get("closureState") or "open").strip().lower()
    if closure == "closed":
        return VISIBILITY_IGNORE, "closure_closed"
    is_sensitive_ask_first = closure == "sensitive_ask_first"

    # 5a. Persona scope guard (checked early so cross-persona items never slip through)
    mem_pid = mem.get("persona_id") or mem.get("personaId")
    if persona_id and mem_pid:
        if resolve_persona_id(str(mem_pid)) != resolve_persona_id(str(persona_id)):
            return VISIBILITY_IGNORE, "persona_scope_mismatch"

    title = str(mem.get("title") or "")
    content = str(mem.get("content") or "")
    content_terms = _extract_terms(content)
    mem_terms = _extract_terms(f"{title} {content}")

    # 3. Marginal value: suppress facts whose content is already covered in Core Memory or last 2 turns
    redundancy_terms = content_terms if len(content_terms) >= 3 else mem_terms
    if len(redundancy_terms) >= 3:
        if core_terms and _overlap_ratio(redundancy_terms, core_terms) >= 0.80:
            return VISIBILITY_IGNORE, "redundant_core_memory"
        if recent_terms and _overlap_ratio(redundancy_terms, recent_terms) >= 0.80:
            return VISIBILITY_IGNORE, "redundant_recent_turns"

    # 4. Present justification: require concrete lexical, vector, PPR, or lorebook trigger evidence
    q_terms = query_terms if query_terms is not None else _extract_terms(query)
    lexical_hits = len(mem_terms & q_terms) if (mem_terms and q_terms) else 0
    retrieval_src = str(mem.get("retrievalSource") or "").strip().lower()
    source = str(mem.get("source") or "").strip().lower()
    is_lore = source == "lorebook" or str(mem.get("id") or "").startswith("lore_")

    ppr_score = float(mem.get("ppr_score") or 0.0)
    rrf_score = float(mem.get("rrfScore") or 0.0)
    raw_dist = mem.get("distance")
    dist_val: Optional[float] = None
    if raw_dist is not None:
        try:
            dist_val = float(raw_dist)
        except (TypeError, ValueError):
            dist_val = None

    has_strong_justification = (
        is_lore
        or lexical_hits >= 1
        or ppr_score >= 0.015
        or rrf_score >= 0.014
        or (dist_val is not None and dist_val <= 0.85)
    )
    has_weak_justification = (ppr_score >= 0.005) or (rrf_score >= 0.008)

    if not has_strong_justification:
        if has_weak_justification and not is_sensitive_ask_first:
            return VISIBILITY_SCOPED_IMPLICIT, "weak_justification_implicit"
        return VISIBILITY_IGNORE, "insufficient_justification"

    # 5b. Scope & etiquette mode (sensitive_ask_first, system_event, memory_type, indirect PPR)
    if is_sensitive_ask_first:
        if query and _SENSITIVE_OPENING_RE.search(query):
            return VISIBILITY_SCOPED_EXPLICIT, "sensitive_opened_by_user"
        return VISIBILITY_ASK_FIRST, "closure_sensitive_ask_first"

    sys_ev = (system_event or "").strip().lower()
    if sys_ev and not is_lore:
        return VISIBILITY_SCOPED_IMPLICIT, "system_event_implicit"

    mem_type = str(mem.get("memory_type") or mem.get("memoryType") or "semantic").strip().lower()
    try:
        conf = float(mem.get("confidence", 0.85) if mem.get("confidence") is not None else 0.85)
    except (TypeError, ValueError):
        conf = 0.85

    if mem_type == "opinion":
        return VISIBILITY_SCOPED_IMPLICIT, "opinion_implicit"

    if retrieval_src == "ppr_graph" and lexical_hits == 0:
        return VISIBILITY_SCOPED_IMPLICIT, "ppr_indirect_implicit"

    if mem_type == "episodic" and lexical_hits < 2 and conf < 0.90:
        return VISIBILITY_SCOPED_IMPLICIT, "episodic_moderate_implicit"

    if is_lore or mem_type in ("semantic", "procedural", "episodic"):
        if conf < 0.60 and not is_lore:
            return VISIBILITY_SCOPED_IMPLICIT, "low_confidence_implicit"
        return VISIBILITY_SCOPED_EXPLICIT, "direct_scoped_explicit"

    return VISIBILITY_SCOPED_IMPLICIT, "default_implicit"


def evaluate_reconsider_gate(
    candidates: Sequence[Dict[str, Any]],
    *,
    query: str = "",
    persona_id: Optional[str] = None,
    core_memory_snapshot: Optional[Dict[str, Dict[str, Any]]] = None,
    history_turns: Optional[Sequence[Dict[str, Any]]] = None,
    system_event: str = "",
    now: Optional[float] = None,
    include_ignored: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluates recalled memories through the 5-check Reconsider gate, dropping Ignore by default."""
    if not candidates:
        return []

    ts = float(now if now is not None else time.time())
    q_terms = _extract_terms(query)
    core_terms = _build_core_terms(core_memory_snapshot)
    recent_terms = _build_recent_turn_terms(history_turns)

    evaluated: List[Dict[str, Any]] = []
    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        mode, reason = classify_memory_reconsider(
            raw,
            query=query,
            query_terms=q_terms,
            persona_id=persona_id,
            core_terms=core_terms,
            recent_terms=recent_terms,
            system_event=system_event,
            now=ts,
        )
        if mode == VISIBILITY_IGNORE and not include_ignored:
            continue
        annotated = dict(raw)
        annotated["visibility_mode"] = mode
        annotated["reconsider_reason"] = reason
        evaluated.append(annotated)
    return evaluated
