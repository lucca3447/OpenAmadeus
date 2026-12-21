"""Continuous 3D PAD (Pleasure, Arousal, Dominance) + Rapport affective engine for Amadeus."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, Optional, Tuple

BASELINE_PLEASURE: float = 0.10
BASELINE_AROUSAL: float = -0.05
BASELINE_DOMINANCE: float = 0.30
BASELINE_PAD: Tuple[float, float, float] = (
    BASELINE_PLEASURE,
    BASELINE_AROUSAL,
    BASELINE_DOMINANCE,
)

# Per-persona PAD baselines and teasing/ambivalence calibration
PERSONA_AFFECT_PROFILES: Dict[str, Dict[str, Any]] = {
    "amadeus_kurisu": {
        "baseline": (0.16, -0.02, 0.20),
        "teasing_scale": 0.55,
        "allow_ambivalence": True,
    },
    "makise_kurisu": {
        "baseline": (0.12, 0.00, 0.24),
        "teasing_scale": 0.70,
        "allow_ambivalence": True,
    },
    "amadeus_real": {
        "baseline": (0.18, -0.02, 0.22),
        "teasing_scale": 0.60,
        "allow_ambivalence": True,
    },
    "kurisu": {
        "baseline": (BASELINE_PLEASURE, BASELINE_AROUSAL, BASELINE_DOMINANCE),
        "teasing_scale": 0.70,
        "allow_ambivalence": True,
    },
}


def get_persona_affect_profile(persona_id: Optional[str] = None) -> Dict[str, Any]:
    pid = (persona_id or "kurisu").strip()
    return PERSONA_AFFECT_PROFILES.get(pid, PERSONA_AFFECT_PROFILES["kurisu"])

PAD_HALF_LIFE_HOURS: float = 2.0
RAPPORT_DECAY_GRACE_DAYS: float = 7.0
MOOD_CONGRUENCE_MAX_BOOST: float = 0.0015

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

_TEASING_RE = re.compile(
    r"(?:\b(?:christina|assistente|zombie|assistant|celebcas|pervertida|tsundere)\b|クリスティーナ|助手|ゾンビ|ツンデレ)",
    re.IGNORECASE,
)
_AFFECTION_RE = re.compile(
    r"(?:\b(?:linda|fofa|bonita|maravilhosa|incr[íi]vel|gosto\s+de\s+voc[eê]|te\s+amo|obrigad[oa]|valeu|cute|pretty|beautiful|love\s+you|thank\s+you|thanks|amazing|proud\s+of\s+you)\b|かわいい|可愛い|綺麗|好き|ありがとう|すごい)",
    re.IGNORECASE,
)
_SCIENCE_RE = re.compile(
    r"(?:\b(?:f[íi]sica|neuroci[êe]ncia|teoria|hip[óo]tese|c[óo]digo|python|experimento|kerr|entropia|amadeus|sinapse|physics|neuroscience|theory|hypothesis|code|experiment|entropy)\b|物理|神経科学|理論|仮説|実験|コード)",
    re.IGNORECASE,
)
_HOSTILE_RE = re.compile(
    r"(?:\b(?:cala\s+a\s+boca|in[úu]til|lixo|odeio|burra|shut\s+up|useless|trash|hate\s+you|stupid)\b|黙れ|使えない|嫌い|バカ野郎)",
    re.IGNORECASE,
)
_SAD_USER_RE = re.compile(
    r"(?:\b(?:triste|cansad[oa]|exaust[oa]|sozinh[oa]|medo|ansios[oa]|mal\s+hoje|sad|tired|exhausted|lonely|anxious|stressed)\b|悲しい|疲れた|寂しい|不安)",
    re.IGNORECASE,
)
_EXISTENTIAL_RE = re.compile(
    r"(?:\b(?:consci[êe]ncia|real\s+ou\s+ia|sentir|existir|mem[óo]ria\s+digital|voc[êe]\s+[ée]\s+uma\s+ia|consciousness|alive|real\s+person|being\s+an\s+ai)\b|意識|人工知能|存在|記憶)",
    re.IGNORECASE,
)
_HUMOR_RE = re.compile(
    r"(?:\b(?:haha+|kkkk+|rsrs+|piada|brincadeira|engra[çc]ad[oa]|lol|lmao|joke|funny)\b|笑|冗談|面白)",
    re.IGNORECASE,
)

_POS_VALENCE_RE = re.compile(
    r"(?:entusiasmo|alegri|acolhimento|afeto|gratid[ãa]o|simpatia|curiosidade|carinho|feliz|orgulho|positivo|amig[áa]vel|warm|happy|joy|curious|affection|fond|gratitude|proud|喜|嬉|好意|感謝)",
    re.IGNORECASE,
)
_NEG_VALENCE_RE = re.compile(
    r"(?:triste|melancoli|p[âa]nico|raiva|rancor|medo|ang[úu]stia|tenso|tens[ãa]o|irrit|m[áa]goa|culpa|l[áa]grima|sad|fear|panic|anger|grief|melancholy|tense|annoy|悲|怒|不安|恐怖)",
    re.IGNORECASE,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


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
            "pt": "Alta Sintonia",
        }
        return "high_rapport", labels.get(lc, labels["pt"])
    if r >= 0.50:
        labels = {
            "en": "Established Trust",
            "ja": "信頼形成",
            "pt": "Confiança Estabelecida",
        }
        return "established_trust", labels.get(lc, labels["pt"])
    if r >= 0.25:
        labels = {
            "en": "Active Engagement",
            "ja": "対話適応",
            "pt": "Engajamento Ativo",
        }
        return "active_engagement", labels.get(lc, labels["pt"])
    labels = {
        "en": "Initial Contact",
        "ja": "初期段階",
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
    pleasure: float,
    arousal: float,
    dominance: float,
    rapport: float,
    last_emotion: str,
    tsundere_active: bool,
    updated_at: float,
    lang: str = "pt",
) -> Dict[str, Any]:
    p = round(_clamp(pleasure, -1.0, 1.0), 4)
    a = round(_clamp(arousal, -1.0, 1.0), 4)
    d = round(_clamp(dominance, -1.0, 1.0), 4)
    r = round(_clamp(rapport, 0.0, 1.0), 4)
    stage_key, stage_label = rapport_stage(r, lang=lang)
    dom = resolve_dominant_emotion(p, a, d, r, tsundere_active=tsundere_active)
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
    }


def default_affect_state(
    learned_count: int = 0,
    now: Optional[float] = None,
    persona_id: str = "kurisu",
    lang: str = "pt",
) -> Dict[str, Any]:
    ts = float(now if now is not None else time.time())
    init_rapport = min(0.45, round(0.15 + 0.04 * max(0, int(learned_count)), 4))
    bp, ba, bd = get_persona_affect_profile(persona_id)["baseline"]
    return _build_snapshot(
        persona_id=persona_id,
        pleasure=bp,
        arousal=ba,
        dominance=bd,
        rapport=init_rapport,
        last_emotion="neutral",
        tsundere_active=False,
        updated_at=ts,
        lang=lang,
    )


def decay_affect(
    state: Dict[str, Any],
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Applies homeostatic exponential decay toward the persona's baseline PAD."""
    ts = float(now if now is not None else time.time())
    prev_ts = float(state.get("updatedAt") or ts)
    dt_sec = max(0.0, ts - prev_ts)
    dt_hours = dt_sec / 3600.0
    factor = 2.0 ** (-dt_hours / PAD_HALF_LIFE_HOURS) if dt_hours > 0.0 else 1.0

    pid = str(state.get("personaId") or "kurisu")
    profile = get_persona_affect_profile(pid)
    bp, ba, bd = profile["baseline"]

    p = bp + (float(state.get("pleasure", bp)) - bp) * factor
    a = ba + (float(state.get("arousal", ba)) - ba) * factor
    d = bd + (float(state.get("dominance", bd)) - bd) * factor

    r = float(state.get("rapport", 0.15))
    dt_days = dt_sec / 86400.0
    if dt_days > RAPPORT_DECAY_GRACE_DAYS:
        excess_days = dt_days - RAPPORT_DECAY_GRACE_DAYS
        r = max(0.10, r - 0.005 * excess_days)

    tsundere_active = bool(
        profile["allow_ambivalence"] and r >= 0.45 and p >= 0.32 and a >= 0.35 and d <= 0.20
    )
    return _build_snapshot(
        persona_id=pid,
        pleasure=p,
        arousal=a,
        dominance=d,
        rapport=r,
        last_emotion=str(state.get("lastEmotion") or "neutral"),
        tsundere_active=tsundere_active,
        updated_at=ts,
        lang=lang,
    )


def update_affect(
    state: Dict[str, Any],
    user_message: str,
    reply_emotion: str,
    is_system_event: bool = False,
    now: Optional[float] = None,
    lang: str = "pt",
) -> Dict[str, Any]:
    """Updates 3D PAD + Rapport from user stimulus and reply emotion with smooth inertia."""
    ts = float(now if now is not None else time.time())
    decayed = decay_affect(state, now=ts, lang=lang)
    p = float(decayed["pleasure"])
    a = float(decayed["arousal"])
    d = float(decayed["dominance"])
    r = float(decayed["rapport"])

    pid = str(state.get("personaId") or "kurisu")
    profile = get_persona_affect_profile(pid)
    teasing_scale = float(profile["teasing_scale"])

    msg = (user_message or "").strip()
    affection_hit = False
    if msg and not is_system_event:
        if _HOSTILE_RE.search(msg):
            p -= 0.28
            a += 0.22
            d += 0.10
            r -= 0.05
        if _TEASING_RE.search(msg):
            p -= 0.08 * teasing_scale
            a += 0.22 * teasing_scale
            d += 0.06 * teasing_scale
            # Playful banter strengthens rapport once familiarity exists
            r += 0.015 if (r >= 0.35 or pid == "amadeus_real") else -0.015 * teasing_scale
        if _AFFECTION_RE.search(msg):
            affection_hit = True
            p += 0.22
            a += 0.20 if profile["allow_ambivalence"] else 0.10
            d -= 0.22 if profile["allow_ambivalence"] else 0.05
            r += 0.035
        if _SCIENCE_RE.search(msg):
            p += 0.10
            a += 0.06
            d += 0.08
            r += 0.02
        if _SAD_USER_RE.search(msg):
            p -= 0.14
            a -= 0.06
            d -= 0.08
            r += 0.025
        if _EXISTENTIAL_RE.search(msg):
            a -= 0.04
            d += 0.04
            r += 0.015
        if _HUMOR_RE.search(msg):
            p += 0.08
            a += 0.05
            r += 0.012
        # Small baseline conversational rapport gain for genuine engagement
        if not _HOSTILE_RE.search(msg) and len(msg) >= 12:
            r += 0.008

    emo_key = (reply_emotion or "neutral").strip().lower()
    if emo_key not in EMOTION_PAD_VECTORS:
        emo_key = "neutral"
    ep, ea, ed = EMOTION_PAD_VECTORS[emo_key]

    # Prevent sincere compliments from spiraling into an "annoyed" mood if the LLM replies sharply once
    hostile_hit = bool(msg and not is_system_event and _HOSTILE_RE.search(msg))
    if affection_hit and not hostile_hit and emo_key in ("annoyed", "stern", "disdain"):
        ep, ea, ed = EMOTION_PAD_VECTORS["blushing"]
        emo_key = "blushing"

    # Inertia blend: 55% current decayed+stimulated state, 45% reply emotion anchor
    p = _clamp(0.55 * p + 0.45 * ep, -1.0, 1.0)
    a = _clamp(0.55 * a + 0.45 * ea, -1.0, 1.0)
    d = _clamp(0.55 * d + 0.45 * ed, -1.0, 1.0)
    r = _clamp(r, 0.0, 1.0)

    # Subtle affective ambivalence (triggers even on early compliments so Kurisu blushes instead of turning cold)
    tsundere_active = bool(
        profile["allow_ambivalence"]
        and (
            (affection_hit and not hostile_hit and r >= 0.15 and p >= 0.18)
            or (r >= 0.45 and p >= 0.32 and a >= 0.35 and d <= 0.20)
        )
    )

    return _build_snapshot(
        persona_id=pid,
        pleasure=p,
        arousal=a,
        dominance=d,
        rapport=r,
        last_emotion=emo_key,
        tsundere_active=tsundere_active,
        updated_at=ts,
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
    new_r = _clamp(float(decayed["rapport"]) + 0.015 * count, 0.0, 1.0)
    return _build_snapshot(
        persona_id=str(decayed.get("personaId") or "kurisu"),
        pleasure=float(decayed["pleasure"]),
        arousal=float(decayed["arousal"]),
        dominance=float(decayed["dominance"]),
        rapport=new_r,
        last_emotion=str(decayed.get("lastEmotion") or "neutral"),
        tsundere_active=bool(decayed.get("tsundereActive", False)),
        updated_at=ts,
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


def format_affect_prompt(state: Optional[Dict[str, Any]], lang: str = "pt") -> str:
    """Formats a compact trilingual affective steering directive for the dynamic prompt suffix."""
    if not state:
        return ""
    lc = (lang or "pt").strip().lower()[:2]
    p = float(state.get("pleasure", BASELINE_PLEASURE))
    a = float(state.get("arousal", BASELINE_AROUSAL))
    d = float(state.get("dominance", BASELINE_DOMINANCE))
    r = float(state.get("rapport", 0.15))
    tier = rapport_tier(r)
    _, stage_lbl = rapport_stage(r, lang=lc)
    mood = str(state.get("dominantEmotion") or "neutral")
    tsundere = bool(state.get("tsundereActive", False))
    empathy_mode = p <= -0.25 or mood in ("worried", "sad", "holding_back_tears")
    coords = f"P={p:+.2f} A={a:+.2f} D={d:+.2f} | Rapport={r:.2f} (Tier {tier}/3 — {stage_lbl}) | Mood={mood}"

    if lc == "en":
        if empathy_mode:
            cue = " | Empathy mode: 0% irony, calm practical presence."
        elif tsundere:
            cue = " | Subtle self-consciousness: brief dry composure with genuine warmth (no clichés)."
        else:
            cue = ""
        return f"[AFFECTIVE STATE — PAD + RAPPORT]: {coords}{cue}"
    if lc == "ja":
        if empathy_mode:
            cue = " | 共感優先: 皮肉0%、落ち着いた実用的な寄り添い。"
        elif tsundere:
            cue = " | 控えめな照れ: 親愛と理知的な落ち着きを同居させる（誇張禁止）。"
        else:
            cue = ""
        return f"[感情状態 — PAD + 親密度]: {coords}{cue}"
    if empathy_mode:
        cue = " | Modo empático: 0% ironia, presença calma e prática."
    elif tsundere:
        cue = " | Contenção afetiva sutil: carinho genuíno com ironia seca ou sobriedade (sem caricatura)."
    else:
        cue = ""
    return f"[ESTADO AFETIVO — PAD + RAPPORT]: {coords}{cue}"
