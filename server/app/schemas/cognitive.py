"""Strict Pydantic v2 schemas acting as the trust boundary for background cognitive LLM outputs."""

import math
import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from app.core.config import (
    CORE_MEMORY_BLOCK_KEYS,
    CORE_MEMORY_MAX_BLOCK_CHARS,
    MAX_CONTRADICTIONS_PER_CYCLE,
    MAX_CORRECTIVE_CONTEXT_CHARS,
    MAX_ENTITY_TAGS_PER_MEMORY,
    PERSONA_MEMORY_BLOCK_KEYS,
    VALID_CLOSURE_STATES,
    VALID_LIFE_DOMAINS,
    VALID_MEMORY_TYPES,
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any, max_len: int) -> str:
    if value is None or max_len <= 0:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = _CONTROL_CHAR_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_len]


class CoreMemoryPatch(BaseModel):
    """Fixed-field patch for RAM-resident Core Memory blocks (Gemini responseSchema safe)."""

    model_config = ConfigDict(extra="ignore")

    operator_profile: Optional[str] = Field(
        default=None,
        description="Identity, role, background, and stable personal facts about the operator.",
    )
    current_projects: Optional[str] = Field(
        default=None,
        description="Active coding, research, study, or work projects the operator is focused on.",
    )
    preferences: Optional[str] = Field(
        default=None,
        description="Communication style, language, tools, and recurring preferences or dislikes.",
    )
    open_loops: Optional[str] = Field(
        default=None,
        description="Unresolved tasks, upcoming deadlines, or follow-ups to revisit later.",
    )

    @field_validator("operator_profile", "current_projects", "preferences", "open_loops", mode="before")
    @classmethod
    def _sanitize_block(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = _clean_text(value, CORE_MEMORY_MAX_BLOCK_CHARS)
        return cleaned or None

    def to_non_empty_dict(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for key in CORE_MEMORY_BLOCK_KEYS:
            val = getattr(self, key, None)
            if val:
                out[key] = val
        return out


class PersonaMemoryPatch(BaseModel):
    """Per-persona diary, reflections, and open curiosities (Gemini responseSchema safe)."""

    model_config = ConfigDict(extra="ignore")

    relationship_notes: Optional[str] = Field(
        default=None,
        description="How the rapport, tone, and shared dynamic with this specific persona are evolving.",
    )
    current_threads: Optional[str] = Field(
        default=None,
        description="Active topics or ongoing conversations specifically shared with this persona.",
    )
    open_curiosities: Optional[str] = Field(
        default=None,
        description="1-3 genuine questions or follow-ups this persona is curious to bring up next time.",
    )
    last_reflection: Optional[str] = Field(
        default=None,
        description="Brief 1-2 sentence first-person diary impression from this persona's perspective.",
    )
    user_mental_model: Optional[str] = Field(
        default=None,
        description=(
            "Compact BDI Theory-of-Mind state of the operator as observed by THIS persona "
            "(current goals, preferred reasoning style, emotional boundaries, and communication cues; <= 400 chars)."
        ),
    )

    @field_validator(
        "relationship_notes",
        "current_threads",
        "open_curiosities",
        "last_reflection",
        "user_mental_model",
        mode="before",
    )
    @classmethod
    def _sanitize_persona_block(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        cleaned = _clean_text(value, CORE_MEMORY_MAX_BLOCK_CHARS)
        return cleaned or None

    def to_non_empty_dict(self) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for key in PERSONA_MEMORY_BLOCK_KEYS:
            val = getattr(self, key, None)
            if val:
                out[key] = val
        return out


class ExtractedFact(BaseModel):
    """Individual durable fact distilled from a conversation session."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    title: str = Field(..., min_length=1, max_length=80)
    content: str = Field(..., min_length=1, max_length=280)
    category: Literal["user", "research", "relationship", "anecdote", "biography"] = "user"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    emotional_weight: str = Field(default="Factual", max_length=80)
    memory_type: Optional[Literal["semantic", "episodic", "procedural", "opinion"]] = Field(
        default=None,
        validation_alias=AliasChoices("memory_type", "memoryType"),
    )
    closure_state: Literal["open", "closed", "sensitive_ask_first"] = Field(
        default="open",
        validation_alias=AliasChoices("closure_state", "closureState"),
    )
    emotional_intensity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("emotional_intensity", "emotionalIntensity"),
    )
    life_domain: Literal[
        "work_code",
        "personal_emotions",
        "hobbies_media",
        "relationships",
        "routine_health",
        "general",
    ] = Field(
        default="general",
        validation_alias=AliasChoices("life_domain", "lifeDomain"),
    )
    entity_tags: List[str] = Field(
        default_factory=list,
        max_length=MAX_ENTITY_TAGS_PER_MEMORY,
        validation_alias=AliasChoices("entity_tags", "entityTags"),
    )
    corrective_context: str = Field(
        default="",
        max_length=MAX_CORRECTIVE_CONTEXT_CHARS,
        validation_alias=AliasChoices("corrective_context", "correctiveContext"),
    )

    @field_validator("title", mode="before")
    @classmethod
    def _sanitize_title(cls, value: Any) -> str:
        return _clean_text(value, 80)

    @field_validator("content", mode="before")
    @classmethod
    def _sanitize_content(cls, value: Any) -> str:
        return _clean_text(value, 280)

    @field_validator("emotional_weight", mode="before")
    @classmethod
    def _sanitize_emotional_weight(cls, value: Any) -> str:
        return _clean_text(value, 80) or "Factual"

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, value: Any) -> float:
        if value is None:
            return 0.8
        if isinstance(value, bool):
            raise ValueError("confidence must be numeric")
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("confidence must be finite")
        return max(0.0, min(1.0, num))

    @field_validator("memory_type", mode="before")
    @classmethod
    def _normalize_memory_type(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        clean = _clean_text(value, 32).lower()
        return clean if clean in VALID_MEMORY_TYPES else None

    @field_validator("closure_state", mode="before")
    @classmethod
    def _normalize_closure_state(cls, value: Any) -> str:
        if value is None:
            return "open"
        clean = _clean_text(value, 32).lower()
        return clean if clean in VALID_CLOSURE_STATES else "open"

    @field_validator("emotional_intensity", mode="before")
    @classmethod
    def _clamp_emotional_intensity(cls, value: Any) -> float:
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError("emotional_intensity must be numeric")
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("emotional_intensity must be finite")
        return max(0.0, min(1.0, num))

    @field_validator("life_domain", mode="before")
    @classmethod
    def _normalize_life_domain(cls, value: Any) -> str:
        if value is None:
            return "general"
        clean = _clean_text(value, 32).lower()
        return clean if clean in VALID_LIFE_DOMAINS else "general"

    @field_validator("entity_tags", mode="before")
    @classmethod
    def _sanitize_entity_tags(cls, value: Any) -> List[str]:
        if value is None:
            return []
        raw = [value] if isinstance(value, str) else (list(value) if isinstance(value, (list, tuple, set)) else [])
        out: List[str] = []
        seen = set()
        for item in raw:
            clean = _clean_text(item, 40).lower()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            out.append(clean)
            if len(out) >= MAX_ENTITY_TAGS_PER_MEMORY:
                break
        return out

    @field_validator("corrective_context", mode="before")
    @classmethod
    def _sanitize_corrective_context(cls, value: Any) -> str:
        return _clean_text(value, MAX_CORRECTIVE_CONTEXT_CHARS)


class AffectAppraisal(BaseModel):
    """Flat 4-field contextual affective appraisal emitted by background consolidation (4B-safe)."""

    model_config = ConfigDict(extra="ignore")

    user_tone: Literal["warm", "neutral", "playful", "frustrated", "sad", "hostile", "sarcastic"] = "neutral"
    valence_delta: float = Field(default=0.0, ge=-0.4, le=0.4)
    friction_delta: float = Field(default=0.0, ge=-0.3, le=0.3)
    sincerity_check: Literal["sincere", "ambiguous", "flattery", "sarcastic"] = "sincere"

    @field_validator("user_tone", mode="before")
    @classmethod
    def _norm_tone(cls, value: Any) -> str:
        clean = _clean_text(value, 24).lower()
        allowed = {"warm", "neutral", "playful", "frustrated", "sad", "hostile", "sarcastic"}
        return clean if clean in allowed else "neutral"

    @field_validator("sincerity_check", mode="before")
    @classmethod
    def _norm_sincerity(cls, value: Any) -> str:
        clean = _clean_text(value, 24).lower()
        allowed = {"sincere", "ambiguous", "flattery", "sarcastic"}
        return clean if clean in allowed else "sincere"

    @field_validator("valence_delta", mode="before")
    @classmethod
    def _clamp_valence(cls, value: Any) -> float:
        if value is None or isinstance(value, bool):
            return 0.0
        try:
            num = float(value)
            return max(-0.4, min(0.4, num)) if math.isfinite(num) else 0.0
        except (TypeError, ValueError):
            return 0.0

    @field_validator("friction_delta", mode="before")
    @classmethod
    def _clamp_friction(cls, value: Any) -> float:
        if value is None or isinstance(value, bool):
            return 0.0
        try:
            num = float(value)
            return max(-0.3, min(0.3, num)) if math.isfinite(num) else 0.0
        except (TypeError, ValueError):
            return 0.0


class FactLink(BaseModel):
    """Indexed causal/support link between facts extracted in the same consolidation cycle."""

    model_config = ConfigDict(extra="ignore")

    src_idx: int = Field(..., ge=0, le=7)
    dst_idx: int = Field(..., ge=0, le=7)
    rel_type: Literal["supports", "caused_by"] = "supports"

    @field_validator("rel_type", mode="before")
    @classmethod
    def _norm_rel(cls, value: Any) -> str:
        clean = _clean_text(value, 24).lower()
        return clean if clean in ("supports", "caused_by") else "supports"


class CheckpointConsolidation(BaseModel):
    """Lean mid-session checkpoint contract (1536 tok, zero core/persona memory mutation for KV-cache safety)."""

    model_config = ConfigDict(extra="ignore")

    session_summary: str = Field(default="", max_length=400)
    facts: List[ExtractedFact] = Field(default_factory=list, max_length=4)
    superseded_memory_ids: List[str] = Field(
        default_factory=list,
        max_length=MAX_CONTRADICTIONS_PER_CYCLE,
    )
    affect_appraisal: Optional[AffectAppraisal] = None

    @field_validator("session_summary", mode="before")
    @classmethod
    def _sanitize_summary(cls, value: Any) -> str:
        return _clean_text(value, 400)

    @field_validator("facts", mode="before")
    @classmethod
    def _bound_facts(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            return value[:4]
        return value

    @field_validator("superseded_memory_ids", mode="before")
    @classmethod
    def _sanitize_superseded_ids(cls, value: Any) -> List[str]:
        if value is None:
            return []
        raw = [value] if isinstance(value, str) else (value if isinstance(value, list) else [])
        out: List[str] = []
        seen = set()
        for item in raw:
            clean = _clean_text(item, 80)
            if not clean or clean in seen:
                continue
            seen.add(clean)
            out.append(clean)
            if len(out) >= MAX_CONTRADICTIONS_PER_CYCLE:
                break
        return out


class SleepTimeConsolidation(BaseModel):
    """Structured output contract for post-call / idle sleep-time consolidation."""

    model_config = ConfigDict(extra="ignore")

    session_summary: str = Field(default="", max_length=600)
    core_memory_updates: CoreMemoryPatch = Field(default_factory=CoreMemoryPatch)
    persona_memory_updates: PersonaMemoryPatch = Field(default_factory=PersonaMemoryPatch)
    facts: List[ExtractedFact] = Field(default_factory=list, max_length=8)
    causal_links: List[FactLink] = Field(default_factory=list, max_length=4)
    superseded_memory_ids: List[str] = Field(
        default_factory=list,
        max_length=MAX_CONTRADICTIONS_PER_CYCLE,
        description=(
            "IDs from ACTIVE LEARNED BELIEFS explicitly contradicted or invalidated by the Operator "
            "during this session (max 4; never include canonical memories)."
        ),
    )
    affect_appraisal: Optional[AffectAppraisal] = None

    @field_validator("causal_links", mode="before")
    @classmethod
    def _bound_links(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            return value[:4]
        return []

    @field_validator("session_summary", mode="before")
    @classmethod
    def _sanitize_summary(cls, value: Any) -> str:
        return _clean_text(value, 600)

    @field_validator("core_memory_updates", "persona_memory_updates", mode="before")
    @classmethod
    def _normalize_patch(cls, value: Any) -> Any:
        return {} if value is None else value

    @field_validator("facts", mode="before")
    @classmethod
    def _bound_facts(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, list):
            return value[:8]
        return value

    @field_validator("superseded_memory_ids", mode="before")
    @classmethod
    def _sanitize_superseded_ids(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = [value]
        elif isinstance(value, list):
            raw = value
        else:
            return []
        out: List[str] = []
        seen = set()
        for item in raw:
            clean = _clean_text(item, 80)
            if not clean or clean in seen:
                continue
            seen.add(clean)
            out.append(clean)
            if len(out) >= MAX_CONTRADICTIONS_PER_CYCLE:
                break
        return out


ANTI_DRIFT_DIRECTIVE_MAX_CHARS: int = 220


class DriftAuditResult(BaseModel):
    """Structured output contract for periodic anti-drift / anti-sycophancy persona audits."""

    model_config = ConfigDict(extra="ignore")

    drift_detected: bool = False
    sycophancy_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    directive: Optional[str] = Field(
        default=None,
        max_length=ANTI_DRIFT_DIRECTIVE_MAX_CHARS,
        description="Surgical 1-2 line Zone-3 calibration directive (<=220 chars) when drift_detected is true; null otherwise.",
    )

    @field_validator("sycophancy_risk", mode="before")
    @classmethod
    def _clamp_risk(cls, value: Any) -> float:
        if value is None:
            return 0.0
        if isinstance(value, bool):
            raise ValueError("sycophancy_risk must be numeric")
        num = float(value)
        if not math.isfinite(num):
            raise ValueError("sycophancy_risk must be finite")
        return max(0.0, min(1.0, num))

    @field_validator("directive", mode="before")
    @classmethod
    def _sanitize_directive(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        raw = value if isinstance(value, str) else str(value)
        lines = [_clean_text(line, ANTI_DRIFT_DIRECTIVE_MAX_CHARS) for line in raw.splitlines()]
        lines = [ln for ln in lines if ln][:2]
        cleaned = "\n".join(lines)[:ANTI_DRIFT_DIRECTIVE_MAX_CHARS].strip()
        return cleaned or None
