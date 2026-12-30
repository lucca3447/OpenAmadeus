"""ALMA 3-scale affective engine (OCEAN -> PAD, acute OCC, mood inertia, relational vector) with ZifaMem prompt hygiene."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


def ocean_to_baseline_pad(
    openness: float,
    conscientiousness: float,
    extraversion: float,
    agreeableness: float,
    neuroticism: float,
) -> Tuple[float, float, float]:
    """Mehrabian (1996) / Gebhard ALMA (2005) Big-Five OCEAN -> baseline PAD mapping (ES = -N)."""
    o = _clamp(float(openness), -1.0, 1.0)
    c = _clamp(float(conscientiousness), -1.0, 1.0)
    e = _clamp(float(extraversion), -1.0, 1.0)
    a = _clamp(float(agreeableness), -1.0, 1.0)
    es = -_clamp(float(neuroticism), -1.0, 1.0)
    p0 = _clamp(0.21 * e + 0.59 * a + 0.19 * es, -1.0, 1.0)
    a0 = _clamp(0.15 * o + 0.30 * a - 0.57 * es, -1.0, 1.0)
    d0 = _clamp(0.25 * o + 0.17 * c + 0.60 * e - 0.32 * a, -1.0, 1.0)
    return (round(p0, 4), round(a0, 4), round(d0, 4))


# Makise Kurisu OCEAN: O=0.85, C=0.75, E=-0.10, A=-0.15, N=0.25 (ES=-0.25) -> PAD ~ (-0.16, +0.22, +0.33)
KURISU_OCEAN: Tuple[float, float, float, float, float] = (0.85, 0.75, -0.10, -0.15, 0.25)
BASELINE_PAD: Tuple[float, float, float] = ocean_to_baseline_pad(*KURISU_OCEAN)
BASELINE_PLEASURE: float = BASELINE_PAD[0]
BASELINE_AROUSAL: float = BASELINE_PAD[1]
BASELINE_DOMINANCE: float = BASELINE_PAD[2]

# ALMA 3-scale temporal constants
ACUTE_HALF_LIFE_HOURS: float = 0.25      # 15 min: acute OCC emotion decays toward current mood
MOOD_HALF_LIFE_HOURS: float = 6.0        # 6 h: mood decays toward OCEAN personality baseline
MOOD_INERTIA_ALPHA: float = 0.28         # Mood pull toward acute emotion per turn
PAD_HALF_LIFE_HOURS: float = MOOD_HALF_LIFE_HOURS  # Backwards-compatible alias

ACUTE_SURFACE_WEIGHT: float = 0.65       # Effective PAD projection weight on acute emotion
MOOD_SURFACE_WEIGHT: float = 0.35        # Effective PAD projection weight on underlying mood

FRICTION_HALF_LIFE_HOURS: float = 18.0   # Residual friction decays slowly across hours
FRICTION_GUARD_THRESHOLD: float = 0.35   # Anti-flattery guard threshold
ANTI_FLATTERY_GAIN_MULT: float = 0.25    # Dampens sudden praise gain when friction > threshold

RAPPORT_DECAY_GRACE_DAYS: float = 7.0
MOOD_CONGRUENCE_MAX_BOOST: float = 0.0015
TRAJECTORY_MAX_LEN: int = 3

# Neutral fallback for custom / CCv3 personas without explicit affectProfile
_NEUTRAL_OCEAN: Tuple[float, float, float, float, float] = (0.20, 0.20, 0.10, 0.20, 0.0)
_NEUTRAL_BASELINE_PAD: Tuple[float, float, float] = (0.05, 0.0, 0.10)
_NEUTRAL_AFFECT_PROFILE: Dict[str, Any] = {
    "ocean": _NEUTRAL_OCEAN,
    "baseline": _NEUTRAL_BASELINE_PAD,
    "teasing_scale": 0.40,
    "allow_ambivalence": False,
    "teasing_patterns": (),
    "teasing_re": None,
}

# Per-persona OCEAN profiles, PAD baselines, and teasing/ambivalence calibration
PERSONA_AFFECT_PROFILES: Dict[str, Dict[str, Any]] = {
    "amadeus_kurisu": {
        "ocean": KURISU_OCEAN,
        "baseline": BASELINE_PAD,
        "teasing_scale": 0.55,
        "allow_ambivalence": True,
    },
    "makise_kurisu": {
        "ocean": KURISU_OCEAN,
        "baseline": BASELINE_PAD,
        "teasing_scale": 0.70,
        "allow_ambivalence": True,
    },
    "amadeus_real": {
        "ocean": KURISU_OCEAN,
        "baseline": BASELINE_PAD,
        "teasing_scale": 0.60,
        "allow_ambivalence": True,
    },
    "kurisu": {
        "ocean": KURISU_OCEAN,
        "baseline": BASELINE_PAD,
        "teasing_scale": 0.70,
        "allow_ambivalence": True,
    },
}

_PERSONA_AFFECT_CACHE: Dict[str, Dict[str, Any]] = {}


def invalidate_persona_affect_cache(persona_id: Optional[str] = None) -> None:
    if persona_id is None:
        _PERSONA_AFFECT_CACHE.clear()
    else:
        _PERSONA_AFFECT_CACHE.pop(str(persona_id).strip(), None)


def _compile_teasing_patterns(patterns: Any) -> Tuple[Tuple[str, ...], Optional[re.Pattern[str]]]:
    if not isinstance(patterns, (list, tuple)):
        return (), None
    cleaned = tuple(str(p).strip() for p in patterns if isinstance(p, str) and str(p).strip())
    if not cleaned:
        return (), None
    try:
        return cleaned, re.compile("|".join(f"(?:{p})" for p in cleaned), re.IGNORECASE)
    except re.error:
        valid: List[str] = []
        for pat in cleaned:
            try:
                re.compile(pat, re.IGNORECASE)
                valid.append(pat)
            except re.error:
                continue
        if not valid:
            return (), None
        return tuple(valid), re.compile("|".join(f"(?:{p})" for p in valid), re.IGNORECASE)


def get_persona_affect_profile(persona_id: Optional[str] = None) -> Dict[str, Any]:
    pid = (persona_id or "kurisu").strip() or "kurisu"
    cached = _PERSONA_AFFECT_CACHE.get(pid)
    if cached is not None:
        return cached

    base_entry = PERSONA_AFFECT_PROFILES.get(pid)
    persona_data: Optional[Dict[str, Any]] = None
    try:
        from app.services.persona_service import load_persona, resolve_persona_id

        resolved_pid = resolve_persona_id(pid)
        if base_entry is None:
            base_entry = PERSONA_AFFECT_PROFILES.get(resolved_pid)
        persona_data = load_persona(resolved_pid)
    except Exception:
        persona_data = None

    raw_prof = (persona_data or {}).get("affectProfile")
    if not isinstance(raw_prof, dict):
        raw_prof = {}

    if base_entry is not None:
        ocean = base_entry["ocean"]
        baseline = base_entry["baseline"]
        default_teasing = float(base_entry["teasing_scale"])
        default_ambiv = bool(base_entry["allow_ambivalence"])
    else:
        ocean = _NEUTRAL_OCEAN
        baseline = _NEUTRAL_BASELINE_PAD
        default_teasing = float(_NEUTRAL_AFFECT_PROFILE["teasing_scale"])
        default_ambiv = bool(_NEUTRAL_AFFECT_PROFILE["allow_ambivalence"])
        raw_ocean = raw_prof.get("ocean")
        if isinstance(raw_ocean, (list, tuple)) and len(raw_ocean) == 5:
            try:
                ocean = tuple(float(x) for x in raw_ocean)  # type: ignore[assignment]
                baseline = ocean_to_baseline_pad(*ocean)
            except (TypeError, ValueError):
                pass
        elif isinstance(raw_prof.get("baseline"), dict):
            bdict = raw_prof["baseline"]
            try:
                baseline = (
                    round(_clamp(float(bdict.get("pleasure", _NEUTRAL_BASELINE_PAD[0])), -1.0, 1.0), 4),
                    round(_clamp(float(bdict.get("arousal", _NEUTRAL_BASELINE_PAD[1])), -1.0, 1.0), 4),
                    round(_clamp(float(bdict.get("dominance", _NEUTRAL_BASELINE_PAD[2])), -1.0, 1.0), 4),
                )
            except (TypeError, ValueError):
                pass

    try:
        teasing_scale = _clamp(float(raw_prof.get("teasingSensitivity", default_teasing)), 0.0, 1.5)
    except (TypeError, ValueError):
        teasing_scale = default_teasing
    allow_ambiv = bool(raw_prof.get("allowAmbivalence", default_ambiv))
    t_patterns, t_regex = _compile_teasing_patterns(raw_prof.get("teasingPatterns"))

    profile = {
        "ocean": ocean,
        "baseline": baseline,
        "teasing_scale": teasing_scale,
        "allow_ambivalence": allow_ambiv,
        "teasing_patterns": t_patterns,
        "teasing_re": t_regex,
    }
    if len(_PERSONA_AFFECT_CACHE) >= 64:
        _PERSONA_AFFECT_CACHE.clear()
    _PERSONA_AFFECT_CACHE[pid] = profile
    return profile


# Calibrated (Pleasure, Arousal, Dominance) anchors for all 22 VALID_EMOTIONS
EMOTION_PAD_VECTORS: Dict[str, Tuple[float, float, float]] = {
    "neutral": (0.05, -0.10, 0.25),
    "wink": (0.60, 0.30, 0.50),
    "annoyed": (-0.45, 0.60, 0.50),
    "worried": (-0.40, 0.45, -0.35),
    "sad": (-0.70, -0.35, -0.45),
    "happy": (0.75, 0.35, 0.30),
    "stern": (-0.25, 0.25, 0.70),
    "blushing": (0.45, 0.65, -0.35),
    "thinking": (0.10, -0.25, 0.35),
    "eyes_closed": (0.15, -0.55, 0.30),
    "surprised": (0.10, 0.85, -0.20),
    "holding_back_tears": (-0.80, 0.30, -0.60),
    "disdain": (-0.35, 0.05, 0.65),
    "analytical": (0.20, -0.15, 0.55),
    "smile": (0.55, 0.10, 0.25),
    "serious": (-0.05, 0.00, 0.45),
    "tsundere": (0.38, 0.55, 0.15),
    "smug": (0.45, 0.20, 0.75),
    "flustered": (0.25, 0.80, -0.45),
    "puzzled": (0.00, 0.25, 0.05),
    "desperate": (-0.65, 0.85, -0.55),
    "look_side": (0.15, 0.20, -0.15),
}

_EMOTION_TO_TONE_KEY: Dict[str, str] = {
    "analytical": "analytical",
    "thinking": "analytical",
    "serious": "analytical",
    "puzzled": "analytical",
    "happy": "amused",
    "smile": "warm",
    "wink": "amused",
    "smug": "amused",
    "blushing": "guarded",
    "flustered": "guarded",
    "tsundere": "guarded",
    "look_side": "guarded",
    "annoyed": "mildly_defensive",
    "stern": "mildly_defensive",
    "disdain": "mildly_defensive",
    "worried": "empathetic",
    "sad": "empathetic",
    "holding_back_tears": "empathetic",
    "desperate": "empathetic",
    "surprised": "alert",
    "eyes_closed": "composed",
    "neutral": "composed",
}

_TONE_LABELS: Dict[str, Dict[str, str]] = {
    "pt": {
        "analytical": "analítico",
        "amused": "divertido",
        "warm": "cordial",
        "guarded": "contido",
        "mildly_defensive": "defensivo",
        "empathetic": "empático",
        "alert": "atento",
        "composed": "composto",
    },
    "en": {
        "analytical": "analytical",
        "amused": "amused",
        "warm": "warm",
        "guarded": "guarded",
        "mildly_defensive": "mildly defensive",
        "empathetic": "empathetic",
        "alert": "alert",
        "composed": "composed",
    },
    "ja": {
        "analytical": "分析的",
        "amused": "軽やか",
        "warm": "穏やか",
        "guarded": "控えめ",
        "mildly_defensive": "警戒気味",
        "empathetic": "共感的",
        "alert": "注目",
        "composed": "落ち着き",
    },
    "zh": {
        "analytical": "分析性",
        "amused": "轻松",
        "warm": "温和",
        "guarded": "克制",
        "mildly_defensive": "略带防备",
        "empathetic": "共情",
        "alert": "警觉",
        "composed": "沉稳",
    },
}

# Generic non-persona teasing cue; persona-specific terms (e.g. S;G) live in affectProfile.teasingPatterns.
_TEASING_RE = re.compile(
    r"(?:\b(?:provocando|zoando|teasing)\b|からか|打趣)",
    re.IGNORECASE,
)
_AFFECTION_RE = re.compile(
    r"(?:\b(?:linda|fofa|bonita|maravilhosa|incr[íi]vel|gosto\s+de\s+voc[eê]|te\s+amo|obrigad[oa]|valeu|cute|pretty|beautiful|love\s+you|thank\s+you|thanks|amazing|proud\s+of\s+you)\b|かわいい|可愛い|綺麗|好き|ありがとう|すごい|可爱|漂亮|喜欢你|谢谢|厉害|真棒)",
    re.IGNORECASE,
)
_SCIENCE_RE = re.compile(
    r"(?:\b(?:f[íi]sica|neuroci[êe]ncia|teoria|hip[óo]tese|c[óo]digo|python|experimento|kerr|entropia|amadeus|sinapse|physics|neuroscience|theory|hypothesis|code|experiment|entropy)\b|物理|神経科学|理論|仮説|実験|コード|神经科学|理论|假设|实验|代码|熵|突触)",
    re.IGNORECASE,
)
_HOSTILE_RE = re.compile(
    r"(?:\b(?:cala\s+a\s+boca|in[úu]til|lixo|odeio|burra|shut\s+up|useless|trash|hate\s+you|stupid)\b|黙れ|使えない|嫌い|バカ野郎|闭嘴|没用|垃圾|讨厌你|蠢货)",
    re.IGNORECASE,
)
_SAD_USER_RE = re.compile(
    r"(?:\b(?:triste|cansad[oa]|exaust[oa]|sozinh[oa]|medo|ansios[oa]|mal\s+hoje|sad|tired|exhausted|lonely|anxious|stressed)\b|悲しい|疲れた|寂しい|不安|难过|好累|疲惫|孤独|焦虑|压力大)",
    re.IGNORECASE,
)
_EXISTENTIAL_RE = re.compile(
    r"(?:\b(?:consci[êe]ncia|real\s+ou\s+ia|sentir|existir|mem[óo]ria\s+digital|voc[êe]\s+[ée]\s+uma\s+ia|consciousness|alive|real\s+person|being\s+an\s+ai)\b|意識|人工知能|存在|記憶|意识|人工智能|数字记忆|真实存在)",
    re.IGNORECASE,
)
_HUMOR_RE = re.compile(
    r"(?:\b(?:haha+|kkkk+|rsrs+|piada|brincadeira|engra[çc]ad[oa]|lol|lmao|joke|funny)\b|笑|冗談|面白|哈哈|笑死|玩笑|搞笑)",
    re.IGNORECASE,
)

# Immediate negation guards (pt/en/ja/zh) preventing false triggers like "não estou triste" or "I'm not sad or anxious"
_NEGATION_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:n[ãa]o|nem|nunca|jamais|nada|sem)(?:\s+(?:estou|t[ôo]|sou|[ée]|fiquei|me\s+sinto|sinto|achei|acho|te|me|muito|t[ãa]o|nada|mais)){0,2}\s+$"
    r"|\b(?:n[ãa]o|nem|nunca|jamais)(?:\s+\w+){1,4}\s+(?:nem|ou)\s+$"
    r"|\b(?:not|never|no|neither|don'?t|doesn'?t|didn'?t|ain'?t|isn'?t|aren'?t|wasn'?t|weren'?t|hardly|barely|without)(?:\s+(?:really|very|so|at\s+all|being|feeling|that|even)){0,2}\s+$"
    r"|\b(?:not|never|neither|don'?t|doesn'?t|didn'?t|isn'?t|aren'?t)(?:\s+\w+){1,4}\s+(?:or|nor)\s+$"
    r"|(?:別に|全然|まったく|全く|あまり|あんまり|そうでも)\s*$"
    r"|(?:一点也不|一点都不|不再|并非|并不|没有|才不|不算|不是|别|不要|不|没)(?:很|太|算|那么|觉得|感到|怎么)?\s*$"
    r")",
    re.IGNORECASE,
)
_NEGATION_SUFFIX_RE = re.compile(
    r"^\s*(?:じゃ\s*ない|では\s*ない|く\s*ない|て\s*ない|て\s*いない|ない|ません|わけじゃ\s*ない)"
)


def _has_unnegated_match(pattern: Optional[re.Pattern[str]], text: str) -> bool:
    """Returns True if at least one regex hit in `text` is not immediately negated (pt/en/ja/zh)."""
    if pattern is None or not text:
        return False
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 32) : match.start()]
        suffix = text[match.end() : min(len(text), match.end() + 12)]
        if _NEGATION_PREFIX_RE.search(prefix):
            continue
        if _NEGATION_SUFFIX_RE.search(suffix):
            continue
        return True
    return False

_POS_VALENCE_RE = re.compile(
    r"(?:entusiasmo|alegri|acolhimento|afeto|gratid[ãa]o|simpatia|curiosidade|carinho|feliz|orgulho|positivo|amig[áa]vel|warm|happy|joy|curious|affection|fond|gratitude|proud|喜|嬉|好意|感謝|开心|温暖|好奇|感谢|自豪)",
    re.IGNORECASE,
)
_NEG_VALENCE_RE = re.compile(
    r"(?:triste|melancoli|p[âa]nico|raiva|rancor|medo|ang[úu]stia|tenso|tens[ãa]o|irrit|m[áa]goa|culpa|l[áa]grima|sad|fear|panic|anger|grief|melancholy|tense|annoy|悲|怒|不安|恐怖|难过|焦虑|恐惧|愤怒|失落)",
    re.IGNORECASE,
)


def compute_rapport_from_relational(trust: float, intimacy: float, friction: float) -> float:
    """Projects relational vector (trust, intimacy, friction) onto legacy rapport [0, 1]."""
    t = _clamp(float(trust), 0.0, 1.0)
    i = _clamp(float(intimacy), 0.0, 1.0)
    f = _clamp(float(friction), 0.0, 1.0)
    return round(_clamp(0.50 * t + 0.50 * i - 0.45 * f, 0.0, 1.0), 4)


def _extract_pad_tuple(
    raw: Any,
    fallback: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    if isinstance(raw, dict):
        return (
            _clamp(float(raw.get("pleasure", fallback[0])), -1.0, 1.0),
            _clamp(float(raw.get("arousal", fallback[1])), -1.0, 1.0),
            _clamp(float(raw.get("dominance", fallback[2])), -1.0, 1.0),
        )
    return fallback


def _sanitize_trajectory(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, str]] = []
    for item in raw[-TRAJECTORY_MAX_LEN:]:
        if not isinstance(item, dict):
            continue
        tone = str(item.get("tone") or "").strip()[:32]
        emotion = str(item.get("emotion") or "").strip()[:32]
        trigger = str(item.get("trigger") or "").strip()[:32]
        if tone or emotion:
            out.append({
                "tone": tone or _EMOTION_TO_TONE_KEY.get(emotion, "composed"),
                "emotion": emotion or "neutral",
                "trigger": trigger or "conversation",
            })
    return out[-TRAJECTORY_MAX_LEN:]


def _extract_relational(state: Dict[str, Any]) -> Tuple[float, float, float]:
    base_r = _clamp(float(state.get("rapport", 0.15)), 0.0, 1.0)
    has_rel = ("trust" in state) or ("intimacy" in state) or ("friction" in state)
    if has_rel:
        t = _clamp(float(state.get("trust", min(1.0, base_r + 0.05))), 0.0, 1.0)
        i = _clamp(float(state.get("intimacy", max(0.0, base_r - 0.05))), 0.0, 1.0)
        f = _clamp(float(state.get("friction", 0.0)), 0.0, 1.0)
        return (t, i, f)
    # Legacy fallback: derive (trust, intimacy, friction=0) matching rapport exactly
    t = _clamp(base_r + 0.05, 0.0, 1.0)
    i = _clamp(base_r - 0.05, 0.0, 1.0)
    return (t, i, 0.0)


def rapport_tier(rapport: float) -> int:
    """Maps continuous rapport [0, 1] into the 3 behavioral tiers (1=Low, 2=Medium, 3=High)."""
    r = _clamp(float(rapport), 0.0, 1.0)
    if r >= 0.75:
        return 3
    if r >= 0.35:
        return 2
    return 1


def rapport_stage(rapport: float, lang: str = "pt") -> Tuple[str, str]:
    r = _clamp(float(rapport), 0.0, 1.0)
    lc = (lang or "pt").strip().lower()[:2]
    if r >= 0.75:
        labels = {
            "en": "High Rapport",
            "ja": "高信頼・同調",
            "zh": "高度默契",
            "pt": "Alta Sintonia",
        }
        return "high_rapport", labels.get(lc, labels["pt"])
    if r >= 0.50:
        labels = {
            "en": "Established Trust",
            "ja": "信頼形成",
            "zh": "稳固信任",
            "pt": "Confiança Estabelecida",
        }
        return "established_trust", labels.get(lc, labels["pt"])
    if r >= 0.25:
        labels = {
            "en": "Active Engagement",
            "ja": "対話適応",
            "zh": "积极磨合",
            "pt": "Engajamento Ativo",
        }
        return "active_engagement", labels.get(lc, labels["pt"])
    labels = {
        "en": "Initial Contact",
        "ja": "初期段階",
        "zh": "初次接触",
        "pt": "Contato Inicial",
    }
    return "initial", labels.get(lc, labels["pt"])


def pad_distance_from_baseline(
    pleasure: float,
    arousal: float,
    dominance: float,
    persona_id: Optional[str] = None,
) -> float:
    bp, ba, bd = get_persona_affect_profile(persona_id)["baseline"]
    dp = pleasure - bp
    da = arousal - ba
    dd = dominance - bd
    return math.sqrt(dp * dp + da * da + dd * dd)


def resolve_dominant_emotion(
    pleasure: float,
    arousal: float,
    dominance: float,
    rapport: float,
    tsundere_active: bool = False,
) -> str:
    if tsundere_active:
        if dominance <= -0.25 and arousal >= 0.65:
            return "flustered"
        if dominance <= -0.10:
            return "blushing"
        return "tsundere"

    best_emo = "neutral"
    best_dist = float("inf")
    for emo, (ep, ea, ed) in EMOTION_PAD_VECTORS.items():
        # Slightly higher weight on pleasure and arousal so valence/energy lead surface expression
        dist = 1.25 * (pleasure - ep) ** 2 + 1.15 * (arousal - ea) ** 2 + 0.85 * (dominance - ed) ** 2
        if emo == "tsundere" and rapport < 0.35:
            dist += 0.25
        if dist < best_dist:
            best_dist = dist
            best_emo = emo
    return best_emo


def _build_snapshot(
    persona_id: str,
    acute_pad: Tuple[float, float, float],
    mood_pad: Tuple[float, float, float],
    trust: float,
    intimacy: float,
    friction: float,
    last_emotion: str,
    tsundere_active: bool,
    updated_at: float,
    trajectory: Optional[List[Dict[str, str]]] = None,
    lang: str = "pt",
    rapport_override: Optional[float] = None,
) -> Dict[str, Any]:
    ap = round(_clamp(acute_pad[0], -1.0, 1.0), 4)
    aa = round(_clamp(acute_pad[1], -1.0, 1.0), 4)
    ad = round(_clamp(acute_pad[2], -1.0, 1.0), 4)

    mp = round(_clamp(mood_pad[0], -1.0, 1.0), 4)
    ma = round(_clamp(mood_pad[1], -1.0, 1.0), 4)
    md = round(_clamp(mood_pad[2], -1.0, 1.0), 4)

    p = round(_clamp(ACUTE_SURFACE_WEIGHT * ap + MOOD_SURFACE_WEIGHT * mp, -1.0, 1.0), 4)
    a = round(_clamp(ACUTE_SURFACE_WEIGHT * aa + MOOD_SURFACE_WEIGHT * ma, -1.0, 1.0), 4)
    d = round(_clamp(ACUTE_SURFACE_WEIGHT * ad + MOOD_SURFACE_WEIGHT * md, -1.0, 1.0), 4)

    t = round(_clamp(trust, 0.0, 1.0), 4)
    i = round(_clamp(intimacy, 0.0, 1.0), 4)
    f = round(_clamp(friction, 0.0, 1.0), 4)
    r = (
        round(_clamp(rapport_override, 0.0, 1.0), 4)
        if rapport_override is not None
        else compute_rapport_from_relational(t, i, f)
    )

    stage_key, stage_label = rapport_stage(r, lang=lang)
    dom = resolve_dominant_emotion(p, a, d, r, tsundere_active=tsundere_active)
    clean_traj = _sanitize_trajectory(trajectory)

    return {
        "personaId": persona_id or "kurisu",
        "pleasure": p,
        "arousal": a,
        "dominance": d,
        "rapport": r,
        "stage": stage_key,
        "stageLabel": stage_label,
        "dominantEmotion": dom,
        "lastEmotion": last_emotion or "neutral",
        "tsundereActive": bool(tsundere_active),
        "updatedAt": float(updated_at),
        # Additive ALMA 3-scale state (optional for legacy UI consumers)
        "acutePad": {"pleasure": ap, "arousal": aa, "dominance": ad},
        "moodPad": {"pleasure": mp, "arousal": ma, "dominance": md},
        "trust": t,
        "intimacy": i,
        "friction": f,
        "trajectory": clean_traj,
    }


def default_affect_state(
    learned_count: int = 0,
    now: Optional[float] = None,
    persona_id: str = "kurisu",
    lang: str = "pt",
) -> Dict[str, Any]:
    ts = float(now if now is not None else time.time())
    count = max(0, int(learned_count))
    init_rapport = min(0.45, round(0.15 + 0.04 * count, 4))
    init_trust = _clamp(init_rapport + 0.05, 0.0, 1.0)
    init_intimacy = _clamp(init_rapport - 0.05, 0.0, 1.0)
    baseline = get_persona_affect_profile(persona_id)["baseline"]
    return _build_snapshot(
        persona_id=persona_id,
        acute_pad=baseline,
        mood_pad=baseline,
        trust=init_trust,
        intimacy=init_intimacy,
        friction=0.0,
        last_emotion="neutral",
        tsundere_active=False,
        updated_at=ts,
        trajectory=[],
        lang=lang,
    )


def decay_affect(
    state: Dict[str, Any],
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Applies ALMA 3-scale exponential decay: acute (15m -> mood), mood (6h -> OCEAN baseline), relational."""
    ts = float(now if now is not None else time.time())
    prev_ts = float(state.get("updatedAt") or ts)
    dt_sec = max(0.0, ts - prev_ts)
    dt_hours = dt_sec / 3600.0

    pid = str(state.get("personaId") or "kurisu")
    profile = get_persona_affect_profile(pid)
    bp, ba, bd = profile["baseline"]

    surface_fallback = (
        _clamp(float(state.get("pleasure", bp)), -1.0, 1.0),
        _clamp(float(state.get("arousal", ba)), -1.0, 1.0),
        _clamp(float(state.get("dominance", bd)), -1.0, 1.0),
    )
    mp_prev, ma_prev, md_prev = _extract_pad_tuple(state.get("moodPad"), surface_fallback)
    ap_prev, aa_prev, ad_prev = _extract_pad_tuple(state.get("acutePad"), surface_fallback)

    # Scale 2: Mood decays toward OCEAN personality baseline with 6 h half-life
    mood_factor = 2.0 ** (-dt_hours / MOOD_HALF_LIFE_HOURS) if dt_hours > 0.0 else 1.0
    mp = bp + (mp_prev - bp) * mood_factor
    ma = ba + (ma_prev - ba) * mood_factor
    md = bd + (md_prev - bd) * mood_factor

    # Scale 1: Acute OCC emotion decays toward current mood with 15 min (0.25 h) half-life
    acute_factor = 2.0 ** (-dt_hours / ACUTE_HALF_LIFE_HOURS) if dt_hours > 0.0 else 1.0
    ap = mp + (ap_prev - mp) * acute_factor
    aa = ma + (aa_prev - ma) * acute_factor
    ad = md + (ad_prev - md) * acute_factor

    # Scale 3: Relational vector (trust, intimacy, friction) evolves slowly
    trust, intimacy, friction = _extract_relational(state)
    if dt_hours > 0.0 and friction > 0.0:
        friction = friction * (2.0 ** (-dt_hours / FRICTION_HALF_LIFE_HOURS))
        if friction < 1e-4:
            friction = 0.0

    dt_days = dt_sec / 86400.0
    if dt_days > RAPPORT_DECAY_GRACE_DAYS:
        excess_days = dt_days - RAPPORT_DECAY_GRACE_DAYS
        dip = 0.005 * excess_days
        # Keep cumulative relational floor corresponding to rapport >= 0.10
        trust = max(0.15, trust - dip)
        intimacy = max(0.05, intimacy - dip)

    eff_p = ACUTE_SURFACE_WEIGHT * ap + MOOD_SURFACE_WEIGHT * mp
    eff_a = ACUTE_SURFACE_WEIGHT * aa + MOOD_SURFACE_WEIGHT * ma
    eff_d = ACUTE_SURFACE_WEIGHT * ad + MOOD_SURFACE_WEIGHT * md
    r = compute_rapport_from_relational(trust, intimacy, friction)

    tsundere_active = bool(
        profile["allow_ambivalence"]
        and friction <= FRICTION_GUARD_THRESHOLD
        and r >= 0.45
        and eff_p >= 0.25
        and eff_a >= 0.35
        and eff_d <= 0.20
    )
    snap = _build_snapshot(
        persona_id=pid,
        acute_pad=(ap, aa, ad),
        mood_pad=(mp, ma, md),
        trust=trust,
        intimacy=intimacy,
        friction=friction,
        last_emotion=str(state.get("lastEmotion") or "neutral"),
        tsundere_active=tsundere_active,
        updated_at=ts,
        trajectory=_sanitize_trajectory(state.get("trajectory")),
        lang=lang,
    )
    if state.get("resetAt") is not None:
        snap["resetAt"] = float(state["resetAt"])
    return snap


def update_affect(
    state: Dict[str, Any],
    user_message: str,
    reply_emotion: str,
    is_system_event: bool = False,
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Updates ALMA 3-scale state (acute OCC, mood alpha=0.28, relational vector + anti-flattery guard)."""
    ts = float(now if now is not None else time.time())
    decayed = decay_affect(state, now=ts, lang=lang)

    ap, aa, ad = _extract_pad_tuple(decayed.get("acutePad"), BASELINE_PAD)
    mp, ma, md = _extract_pad_tuple(decayed.get("moodPad"), BASELINE_PAD)
    trust, intimacy, friction = _extract_relational(decayed)
    r_before = float(decayed["rapport"])

    pid = str(state.get("personaId") or "kurisu")
    profile = get_persona_affect_profile(pid)
    teasing_scale = float(profile["teasing_scale"])

    msg = (user_message or "").strip()
    affection_hit = False
    hostile_hit = False
    flattery_guarded = False
    trigger = "system" if is_system_event else "conversation"

    if msg and not is_system_event:
        persona_teasing_re = profile.get("teasing_re")
        if _has_unnegated_match(_HOSTILE_RE, msg):
            hostile_hit = True
            trigger = "hostile"
            ap -= 0.28
            aa += 0.22
            ad += 0.10
            friction = _clamp(friction + 0.28, 0.0, 1.0)
            trust = _clamp(trust - 0.08, 0.0, 1.0)
            intimacy = _clamp(intimacy - 0.03, 0.0, 1.0)
        if _has_unnegated_match(persona_teasing_re, msg) or _has_unnegated_match(_TEASING_RE, msg):
            if trigger == "conversation":
                trigger = "teasing"
            ap -= 0.08 * teasing_scale
            aa += 0.22 * teasing_scale
            ad += 0.06 * teasing_scale
            if r_before >= 0.35 or pid == "amadeus_real":
                intimacy = _clamp(intimacy + 0.02, 0.0, 1.0)
                trust = _clamp(trust + 0.01, 0.0, 1.0)
            else:
                trust = _clamp(trust - 0.015 * teasing_scale, 0.0, 1.0)
                friction = _clamp(friction + 0.04 * teasing_scale, 0.0, 1.0)
        if _has_unnegated_match(_AFFECTION_RE, msg):
            affection_hit = True
            if friction > FRICTION_GUARD_THRESHOLD:
                # Anti-flattery rule: residual friction blocks instant forgiveness / sycophantic swing
                flattery_guarded = True
                trigger = "flattery_guarded"
                ap += 0.22 * ANTI_FLATTERY_GAIN_MULT
                aa += 0.06
                trust = _clamp(trust + 0.035 * ANTI_FLATTERY_GAIN_MULT, 0.0, 1.0)
                intimacy = _clamp(intimacy + 0.030 * ANTI_FLATTERY_GAIN_MULT, 0.0, 1.0)
                friction = _clamp(friction - 0.06, 0.0, 1.0)
            else:
                if trigger == "conversation":
                    trigger = "affection"
                ap += 0.22
                aa += 0.20 if profile["allow_ambivalence"] else 0.10
                ad -= 0.22 if profile["allow_ambivalence"] else 0.05
                trust = _clamp(trust + 0.035, 0.0, 1.0)
                intimacy = _clamp(intimacy + 0.035, 0.0, 1.0)
                friction = _clamp(friction - 0.08, 0.0, 1.0)
        if _SCIENCE_RE.search(msg):
            if trigger == "conversation":
                trigger = "science"
            ap += 0.10
            aa += 0.06
            ad += 0.08
            trust = _clamp(trust + 0.025, 0.0, 1.0)
            intimacy = _clamp(intimacy + 0.015, 0.0, 1.0)
            friction = _clamp(friction - 0.04, 0.0, 1.0)
        if _has_unnegated_match(_SAD_USER_RE, msg):
            if trigger == "conversation":
                trigger = "empathy"
            ap -= 0.14
            aa -= 0.06
            ad -= 0.08
            trust = _clamp(trust + 0.025, 0.0, 1.0)
            intimacy = _clamp(intimacy + 0.025, 0.0, 1.0)
            friction = _clamp(friction - 0.03, 0.0, 1.0)
        if _EXISTENTIAL_RE.search(msg):
            if trigger == "conversation":
                trigger = "existential"
            aa -= 0.04
            ad += 0.04
            trust = _clamp(trust + 0.015, 0.0, 1.0)
            intimacy = _clamp(intimacy + 0.015, 0.0, 1.0)
        if _has_unnegated_match(_HUMOR_RE, msg):
            if trigger == "conversation":
                trigger = "humor"
            mult = 0.5 if friction > FRICTION_GUARD_THRESHOLD else 1.0
            ap += 0.08 * mult
            aa += 0.05 * mult
            trust = _clamp(trust + 0.010 * mult, 0.0, 1.0)
            intimacy = _clamp(intimacy + 0.015 * mult, 0.0, 1.0)
            friction = _clamp(friction - 0.03 * mult, 0.0, 1.0)
        # Small baseline conversational gain for genuine non-hostile engagement
        if not hostile_hit and len(msg) >= 12:
            if friction > FRICTION_GUARD_THRESHOLD:
                trust = _clamp(trust + 0.004, 0.0, 1.0)
                friction = _clamp(friction - 0.02, 0.0, 1.0)
            else:
                trust = _clamp(trust + 0.008, 0.0, 1.0)
                intimacy = _clamp(intimacy + 0.008, 0.0, 1.0)

    emo_key = (reply_emotion or "neutral").strip().lower()
    if emo_key not in EMOTION_PAD_VECTORS:
        emo_key = "neutral"
    ep, ea, ed = EMOTION_PAD_VECTORS[emo_key]

    # Prevent sincere compliments (without high friction) from spiraling into an "annoyed" mood
    if affection_hit and not hostile_hit and not flattery_guarded and emo_key in ("annoyed", "stern", "disdain"):
        ep, ea, ed = EMOTION_PAD_VECTORS["blushing"]
        emo_key = "blushing"

    # Scale 1: Acute OCC emotion blend (55% stimulated acute, 45% reply anchor)
    ap = _clamp(0.55 * ap + 0.45 * ep, -1.0, 1.0)
    aa = _clamp(0.55 * aa + 0.45 * ea, -1.0, 1.0)
    ad = _clamp(0.55 * ad + 0.45 * ed, -1.0, 1.0)

    # Scale 2: Mood inertia pull (alpha = 0.28 toward acute emotion)
    mp = _clamp((1.0 - MOOD_INERTIA_ALPHA) * mp + MOOD_INERTIA_ALPHA * ap, -1.0, 1.0)
    ma = _clamp((1.0 - MOOD_INERTIA_ALPHA) * ma + MOOD_INERTIA_ALPHA * aa, -1.0, 1.0)
    md = _clamp((1.0 - MOOD_INERTIA_ALPHA) * md + MOOD_INERTIA_ALPHA * ad, -1.0, 1.0)

    eff_p = ACUTE_SURFACE_WEIGHT * ap + MOOD_SURFACE_WEIGHT * mp
    eff_a = ACUTE_SURFACE_WEIGHT * aa + MOOD_SURFACE_WEIGHT * ma
    eff_d = ACUTE_SURFACE_WEIGHT * ad + MOOD_SURFACE_WEIGHT * md
    r = compute_rapport_from_relational(trust, intimacy, friction)

    tsundere_active = bool(
        profile["allow_ambivalence"]
        and friction <= FRICTION_GUARD_THRESHOLD
        and (
            (affection_hit and not hostile_hit and r >= 0.15 and eff_p >= 0.08)
            or (r >= 0.45 and eff_p >= 0.25 and eff_a >= 0.35 and eff_d <= 0.20)
        )
    )

    prev_traj = _sanitize_trajectory(decayed.get("trajectory"))
    tone_key = "mildly_defensive" if flattery_guarded else _EMOTION_TO_TONE_KEY.get(emo_key, "composed")
    new_traj = (prev_traj + [{"tone": tone_key, "emotion": emo_key, "trigger": trigger}])[-TRAJECTORY_MAX_LEN:]

    snap = _build_snapshot(
        persona_id=pid,
        acute_pad=(ap, aa, ad),
        mood_pad=(mp, ma, md),
        trust=trust,
        intimacy=intimacy,
        friction=friction,
        last_emotion=emo_key,
        tsundere_active=tsundere_active,
        updated_at=ts,
        trajectory=new_traj,
        lang=lang,
    )
    if decayed.get("resetAt") is not None:
        snap["resetAt"] = float(decayed["resetAt"])
    return snap


def apply_cognitive_appraisal(
    state: Dict[str, Any],
    appraisal: Any,
    *,
    staleness_turns: int = 0,
    captured_at: Optional[float] = None,
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """
    Applies background CognitiveWorker AffectAppraisal onto moodPad + relational vector only.
    Guarantees:
    - Monotonic updatedAt (never rewinds clock).
    - Never overwrites acutePad or lastEmotion directly.
    - Staleness guard: full alpha=0.35 (0 turns), dampened alpha=0.12 (1 turn), noop (>=2 turns or post-reset).
    - Anti-sycophancy / anti-flattery guard preserved when friction > FRICTION_GUARD_THRESHOLD.
    """
    if appraisal is None:
        return dict(state)

    if int(staleness_turns) >= 2:
        return dict(state)

    cur_updated = float(state.get("updatedAt") or 0.0)
    reset_at = state.get("resetAt")
    if captured_at is not None and reset_at is not None:
        try:
            if float(reset_at) > float(captured_at):
                return dict(state)
        except (TypeError, ValueError):
            pass

    req_now = float(now if now is not None else time.time())
    ts = max(req_now, cur_updated)
    decayed = decay_affect(state, now=ts, lang=lang)

    def _get(field: str, default: Any) -> Any:
        if isinstance(appraisal, dict):
            return appraisal.get(field, default)
        return getattr(appraisal, field, default)

    user_tone = str(_get("user_tone", "neutral") or "neutral").strip().lower()
    sincerity = str(_get("sincerity_check", "sincere") or "sincere").strip().lower()
    try:
        valence_delta = _clamp(float(_get("valence_delta", 0.0)), -0.4, 0.4)
    except (TypeError, ValueError):
        valence_delta = 0.0
    try:
        friction_delta = _clamp(float(_get("friction_delta", 0.0)), -0.3, 0.3)
    except (TypeError, ValueError):
        friction_delta = 0.0

    # Dampen if 1 user turn elapsed OR live state advanced significantly while background LLM ran
    concurrent_update = captured_at is not None and cur_updated > float(captured_at) + 0.5
    if int(staleness_turns) == 1 or concurrent_update:
        mood_alpha = 0.12
        rel_scale = 0.40
    else:
        mood_alpha = 0.35
        rel_scale = 1.0

    pid = str(decayed.get("personaId") or "kurisu")
    profile = get_persona_affect_profile(pid)
    baseline = profile["baseline"]
    acute_pad = _extract_pad_tuple(decayed.get("acutePad"), baseline)
    mp, ma, md = _extract_pad_tuple(decayed.get("moodPad"), baseline)
    trust, intimacy, friction = _extract_relational(decayed)
    last_emotion = str(decayed.get("lastEmotion") or "neutral")

    high_friction = friction > FRICTION_GUARD_THRESHOLD
    is_insincere = sincerity in ("flattery", "sarcastic")

    eff_valence = valence_delta
    if eff_valence > 0.0 and (high_friction or is_insincere):
        eff_valence *= ANTI_FLATTERY_GAIN_MULT

    # Mood-only shift (acutePad and lastEmotion are strictly preserved untouched)
    target_mp = _clamp(mp + eff_valence, -1.0, 1.0)
    arousal_shift = 0.0
    if user_tone in ("frustrated", "hostile"):
        arousal_shift = 0.12
    elif user_tone == "sad":
        arousal_shift = -0.10
    elif user_tone == "playful":
        arousal_shift = 0.08
    target_ma = _clamp(ma + arousal_shift, -1.0, 1.0)

    mp = _clamp((1.0 - mood_alpha) * mp + mood_alpha * target_mp, -1.0, 1.0)
    ma = _clamp((1.0 - mood_alpha) * ma + mood_alpha * target_ma, -1.0, 1.0)

    # Bounded relational adjustment respecting anti-flattery / friction guard
    eff_friction_delta = friction_delta * rel_scale
    if high_friction and eff_friction_delta < 0.0:
        if is_insincere:
            eff_friction_delta = 0.0
        else:
            eff_friction_delta = max(-0.06 * rel_scale, eff_friction_delta)
    friction = _clamp(friction + eff_friction_delta, 0.0, 1.0)

    if not is_insincere:
        rel_delta = eff_valence * 0.15 * rel_scale
        if high_friction and rel_delta > 0.0:
            rel_delta *= ANTI_FLATTERY_GAIN_MULT
        trust = _clamp(trust + rel_delta, 0.0, 1.0)
        intimacy = _clamp(intimacy + rel_delta * 0.85, 0.0, 1.0)
    elif sincerity == "sarcastic" and user_tone in ("hostile", "sarcastic"):
        friction = _clamp(friction + 0.04 * rel_scale, 0.0, 1.0)

    snap = _build_snapshot(
        persona_id=pid,
        acute_pad=acute_pad,
        mood_pad=(mp, ma, md),
        trust=trust,
        intimacy=intimacy,
        friction=friction,
        last_emotion=last_emotion,
        tsundere_active=bool(decayed.get("tsundereActive", False)) and friction <= FRICTION_GUARD_THRESHOLD,
        updated_at=ts,
        trajectory=_sanitize_trajectory(decayed.get("trajectory")),
        lang=lang,
    )
    if decayed.get("resetAt") is not None:
        snap["resetAt"] = float(decayed["resetAt"])
    return snap


def apply_external_mood_nudge(
    state: Dict[str, Any],
    emotion: str,
    intensity: float = 0.6,
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Applies a bounded external MCP mood nudge across acute PAD, mood inertia, and trajectory."""
    ts = float(now if now is not None else time.time())
    decayed = decay_affect(state, now=ts, lang=lang)
    emo_key = (emotion or "neutral").strip().lower()
    if emo_key not in EMOTION_PAD_VECTORS:
        emo_key = "neutral"

    alpha = _clamp(float(intensity), 0.1, 1.0)
    blend = alpha * 0.65
    tp, ta, td = EMOTION_PAD_VECTORS[emo_key]

    ap, aa, ad = _extract_pad_tuple(decayed.get("acutePad"), BASELINE_PAD)
    mp, ma, md = _extract_pad_tuple(decayed.get("moodPad"), BASELINE_PAD)
    trust, intimacy, friction = _extract_relational(decayed)

    ap = _clamp(ap * (1.0 - blend) + tp * blend, -1.0, 1.0)
    aa = _clamp(aa * (1.0 - blend) + ta * blend, -1.0, 1.0)
    ad = _clamp(ad * (1.0 - blend) + td * blend, -1.0, 1.0)

    mp = _clamp((1.0 - MOOD_INERTIA_ALPHA) * mp + MOOD_INERTIA_ALPHA * ap, -1.0, 1.0)
    ma = _clamp((1.0 - MOOD_INERTIA_ALPHA) * ma + MOOD_INERTIA_ALPHA * aa, -1.0, 1.0)
    md = _clamp((1.0 - MOOD_INERTIA_ALPHA) * md + MOOD_INERTIA_ALPHA * ad, -1.0, 1.0)

    prev_traj = _sanitize_trajectory(decayed.get("trajectory"))
    tone_key = _EMOTION_TO_TONE_KEY.get(emo_key, "composed")
    new_traj = (prev_traj + [{"tone": tone_key, "emotion": emo_key, "trigger": "external_mood"}])[-TRAJECTORY_MAX_LEN:]

    return _build_snapshot(
        persona_id=str(decayed.get("personaId") or "kurisu"),
        acute_pad=(ap, aa, ad),
        mood_pad=(mp, ma, md),
        trust=trust,
        intimacy=intimacy,
        friction=friction,
        last_emotion=emo_key,
        tsundere_active=bool(decayed.get("tsundereActive", False)),
        updated_at=ts,
        trajectory=new_traj,
        lang=lang,
    )


def apply_consolidation_rapport(
    state: Dict[str, Any],
    facts_saved: int,
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Applies a gentle sleep-time emotional consolidation boost when durable facts were saved."""
    count = min(3, max(0, int(facts_saved)))
    if count == 0:
        return decay_affect(state, now=now, lang=lang)
    ts = float(now if now is not None else time.time())
    decayed = decay_affect(state, now=ts, lang=lang)
    ap, aa, ad = _extract_pad_tuple(decayed.get("acutePad"), BASELINE_PAD)
    mp, ma, md = _extract_pad_tuple(decayed.get("moodPad"), BASELINE_PAD)
    trust, intimacy, friction = _extract_relational(decayed)
    delta = 0.015 * count
    trust = _clamp(trust + delta, 0.0, 1.0)
    intimacy = _clamp(intimacy + delta, 0.0, 1.0)
    return _build_snapshot(
        persona_id=str(decayed.get("personaId") or "kurisu"),
        acute_pad=(ap, aa, ad),
        mood_pad=(mp, ma, md),
        trust=trust,
        intimacy=intimacy,
        friction=friction,
        last_emotion=str(decayed.get("lastEmotion") or "neutral"),
        tsundere_active=bool(decayed.get("tsundereActive", False)),
        updated_at=ts,
        trajectory=_sanitize_trajectory(decayed.get("trajectory")),
        lang=lang,
    )


def compute_mood_congruence_boost(
    affect_state: Optional[Dict[str, Any]],
    emotional_weight: Optional[str],
) -> float:
    """Bounded Bower mood-congruent tie-breaker (<= 0.0015), never bypassing retrieval gates."""
    if not affect_state or not emotional_weight:
        return 0.0
    pleasure = float(affect_state.get("pleasure", 0.0))
    if not math.isfinite(pleasure) or abs(pleasure) < 0.15:
        return 0.0
    text = str(emotional_weight)
    is_pos = bool(_POS_VALENCE_RE.search(text))
    is_neg = bool(_NEG_VALENCE_RE.search(text))
    if is_pos == is_neg:
        return 0.0
    if (pleasure > 0 and is_pos) or (pleasure < 0 and is_neg):
        return round(MOOD_CONGRUENCE_MAX_BOOST * min(1.0, abs(pleasure)), 6)
    return 0.0


def _qualitative_trust_label(trust: float, lc: str) -> str:
    if trust >= 0.70:
        return {"en": "high trust", "ja": "高い信頼", "zh": "高度信任", "pt": "confiança alta"}.get(lc, "confiança alta")
    if trust >= 0.40:
        return {"en": "growing trust", "ja": "育ちつつある信頼", "zh": "逐步建立的信任", "pt": "confiança em construção"}.get(lc, "confiança em construção")
    return {"en": "measured distance", "ja": "慎重な距離感", "zh": "克制的距离感", "pt": "reserva inicial"}.get(lc, "reserva inicial")


def format_affect_prompt(state: Optional[Dict[str, Any]], lang: str = "pt") -> str:
    """ZifaMem-hygienic multilingual affective directive: qualitative 3-turn trajectory, ZERO raw PAD/Rapport floats."""
    if not state:
        return ""
    lc = (lang or "pt").strip().lower()[:2]
    if lc not in ("pt", "en", "ja", "zh"):
        lc = "pt"

    p = float(state.get("pleasure", BASELINE_PLEASURE))
    r = float(state.get("rapport", 0.15))
    trust, _intimacy, friction = _extract_relational(state)
    _, stage_lbl = rapport_stage(r, lang=lc)
    mood = str(state.get("dominantEmotion") or "neutral")
    tsundere = bool(state.get("tsundereActive", False))
    empathy_mode = p <= -0.25 or mood in ("worried", "sad", "holding_back_tears")

    tone_map = _TONE_LABELS[lc]
    traj = _sanitize_trajectory(state.get("trajectory"))
    if traj:
        traj_str = " → ".join(tone_map.get(item["tone"], tone_map["composed"]) for item in traj)
    else:
        traj_str = tone_map.get(_EMOTION_TO_TONE_KEY.get(mood, "composed"), tone_map["composed"])

    high_friction = friction > FRICTION_GUARD_THRESHOLD
    trust_lbl = _qualitative_trust_label(trust, lc)

    if lc == "en":
        cues: List[str] = []
        if high_friction:
            cues.append("Residual friction: keep dry reserve, no instant forgiveness")
        else:
            cues.append(f"Posture: {trust_lbl}")
        if empathy_mode:
            cues.append("Empathy mode: zero irony, calm practical presence")
        elif tsundere and not high_friction:
            cues.append("Subtle self-consciousness: brief dry composure with genuine warmth (no clichés)")
        return f"[AFFECTIVE STATE — TRAJECTORY]: {stage_lbl} | Trend: {traj_str} | {' | '.join(cues)}."

    if lc == "ja":
        cues = []
        if high_friction:
            cues.append("摩擦残存: 乾いた距離感を保ち、即座に許さない")
        else:
            cues.append(f"距離感: {trust_lbl}")
        if empathy_mode:
            cues.append("共感優先: 皮肉なし、落ち着いた実用的な寄り添い")
        elif tsundere and not high_friction:
            cues.append("控えめな照れ: 親愛と理知的な落ち着きを同居させる（誇張禁止）")
        return f"[感情状態 — 推移]: {stage_lbl} | 推移: {traj_str} | {' | '.join(cues)}。"

    if lc == "zh":
        cues = []
        if high_friction:
            cues.append("残留摩擦: 保持干脆的克制距离，不立刻妥协原谅")
        else:
            cues.append(f"姿态: {trust_lbl}")
        if empathy_mode:
            cues.append("共情优先: 零调侃，保持沉稳务实的陪伴")
        elif tsundere and not high_friction:
            cues.append("克制害羞: 保留真诚温度与理性沉着（避免脸谱化傲娇）")
        return f"[情感状态 — 轨迹]: {stage_lbl} | 趋势: {traj_str} | {' | '.join(cues)}。"

    cues = []
    if high_friction:
        cues.append("Atrito residual: manter reserva seca, sem perdão instantâneo")
    else:
        cues.append(f"Postura: {trust_lbl}")
    if empathy_mode:
        cues.append("Modo empático: zero ironia, presença calma e prática")
    elif tsundere and not high_friction:
        cues.append("Contenção afetiva sutil: carinho genuíno com ironia seca ou sobriedade (sem caricatura)")
    return f"[ESTADO AFETIVO — TRAJETÓRIA]: {stage_lbl} | Tendência: {traj_str} | {' | '.join(cues)}."
