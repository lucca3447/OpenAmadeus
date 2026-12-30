"""Deterministic Reconsider v2 etiquette gate (4 visibility modes + domain-aware utility) between RAG recall and Zone 3."""

from __future__ import annotations

import math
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
_HAS_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

# Explicit user consent/opening cues allowing a sensitive_ask_first memory to surface explicitly
_SENSITIVE_OPENING_RE = re.compile(
    r"(?:\b(?:pode\s+falar|quero\s+falar|vamos\s+falar|me\s+lembre|pode\s+tocar\s+no\s+assunto|"
    r"we\s+can\s+talk\s+about|tell\s+me\s+about|feel\s+free\s+to\s+bring\s+up|you\s+can\s+mention)\b|"
    r"話してもいい|話していい|触れていい|詳しく話そう|"
    r"可以聊|可以说|想聊聊|可以提|跟我说说|没关系你可以提)",
    re.IGNORECASE,
)

# Multi-label turn domain patterns (pt/en/ja/zh; CJK strictly outside \b; < 1 ms)
_TURN_DOMAIN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "work_code",
        re.compile(
            r"(?:\b(?:codigo|programa(?:r|cao)?|debug(?:gar)?|bug|erro|stacktrace|python|typescript|javascript|"
            r"rust|golang|java|cpp|sql|sqlite|postgres|docker|git|commit|branch|pull\s+request|deploy|api|"
            r"backend|frontend|servidor|server|arquitetura|projeto|refactor|testes?|unittest|pytest|npm|vite|"
            r"electron|fastapi|react|benchmark|latencia|latency|algoritmo|banco\s+de\s+dados|database|"
            r"trabalho|emprego|reuniao|sprint|deadline|prazo|cliente|code|coding|programming|architecture|"
            r"project|work|meeting|build|compile|endpoint|schema|migration|query|index|pipeline|repo)\b|"
            r"コード|プログラム|デバッグ|バグ|エラー|プロジェクト|仕事|会議|実装|設計|開発|テスト|サーバー|データベース|アルゴリズム|"
            r"代码|编程|调试|报错|项目|架构|开发|测试|服务器|数据库|算法|工作|开会|部署|接口|重构)",
            re.IGNORECASE,
        ),
    ),
    (
        "personal_emotions",
        re.compile(
            r"(?:\b(?:triste|tristeza|ansios[oa]|ansiedade|deprimid[oa]|depressao|sozinh[oa]|solidao|medo|"
            r"insegur[oa]|angustia|chorando|chorar|luto|perda|estressad[oa]|estresse|sobrecarregad[oa]|"
            r"desanimad[oa]|frustrad[oa]|culpa|saudade|sentindo|emocao|emocoes|terapia|burnout|"
            r"sad|sadness|anxious|anxiety|depressed|lonely|loneliness|scared|afraid|grief|stressed|stress|"
            r"overwhelmed|frustrated|guilty|crying|heartbroken|emotional|feelings?|therapy)\b|"
            r"悲しい|不安|寂しい|孤独|怖い|辛い|つらい|泣き|ストレス|落ち込|感情|気持ち|喪失|"
            r"难过|伤心|焦虑|孤独|寂寞|害怕|委屈|压力大|崩溃|情绪|心情|哭了|难受|沮丧)",
            re.IGNORECASE,
        ),
    ),
    (
        "hobbies_media",
        re.compile(
            r"(?:\b(?:anime|manga|filme|filmes|serie|series|jogo|jogos|game|games|gaming|musica|album|"
            r"banda|livro|livros|leitura|podcast|youtube|cinema|novela|rpg|jrpg|visual\s+novel|steins\s*;?\s*gate|"
            r"desenho|pintura|fotografia|guitarra|piano|violao|cozinhar|receita|hobby|hobbies|"
            r"movie|movies|film|show|series|book|books|reading|music|song|play(?:ing)?|watch(?:ing)?)\b|"
            r"アニメ|漫画|マンガ|映画|ゲーム|音楽|本|読書|趣味|小説|ドラマ|曲|ライブ|"
            r"动漫|动画|漫画|电影|剧集|游戏|音乐|歌曲|看书|小说|爱好|兴趣|追剧)",
            re.IGNORECASE,
        ),
    ),
    (
        "relationships",
        re.compile(
            r"(?:\b(?:amig[oa]s?|familia|mae|pai|irmao|irma|namorad[oa]|espos[oa]|parceir[oa]|colega|colegas|"
            r"chefe|vizinh[oa]|relacionamento|amizade|briguei|briga|termino|casamento|encontro|jantar\s+com|"
            r"friend|friends|family|mom|mother|dad|father|brother|sister|girlfriend|boyfriend|partner|"
            r"spouse|colleague|coworker|boss|relationship|friendship|breakup|date)\b|"
            r"友達|友人|家族|母|父|兄|姉|弟|妹|恋人|彼氏|彼女|同僚|上司|人間関係|喧嘩|結婚|"
            r"朋友|家人|妈妈|爸爸|母亲|父亲|兄弟|姐妹|恋人|男朋友|女朋友|同事|老板|关系|吵架|约会)",
            re.IGNORECASE,
        ),
    ),
    (
        "routine_health",
        re.compile(
            r"(?:\b(?:sono|dormir|dormi|insonia|acordar|acordei|cafe|almoco|jantar|comer|comida|dieta|"
            r"academia|treino|treinar|corrida|correr|exercicio|caminhada|medico|hospital|remedio|dor\s+de|"
            r"febre|gripe|saude|rotina|agua|hidratar|descanso|descansar|soneca|"
            r"sleep|slept|insomnia|wake\s+up|coffee|breakfast|lunch|dinner|eat(?:ing)?|diet|gym|workout|"
            r"exercise|running|doctor|hospital|medicine|headache|sick|health|routine|rest(?:ing)?)\b|"
            r"睡眠|寝た|眠い|不眠|朝ごはん|昼ごはん|晩ごはん|食事|運動|ジム|ランニング|病院|医者|薬|頭痛|健康|生活リズム|"
            r"睡觉|睡眠|失眠|熬夜|早饭|午饭|晚饭|吃饭|健身|锻炼|跑步|医院|医生|吃药|头疼|健康|作息|休息)",
            re.IGNORECASE,
        ),
    ),
    (
        "casual_venting",
        re.compile(
            r"(?:\b(?:desabafar|desabafo|que\s+dia|dia\s+longo|dia\s+puxado|cansad[oa]\s+demais|exausto|exausta|"
            r"nao\s+aguento|saco\s+cheio|que\s+preguica|so\s+quero\s+relaxar|preciso\s+esfriar\s+a\s+cabeca|"
            r"papo\s+aleatorio|jogar\s+conversa\s+fora|nada\s+demais|tédio|entediad[oa]|"
            r"vent(?:ing)?|long\s+day|rough\s+day|what\s+a\s+day|so\s+tired|exhausted|fed\s+up|bored|"
            r"just\s+want\s+to\s+chill|need\s+a\s+break|small\s+talk)\b|"
            r"愚痴|疲れた|長い一日|だるい|暇|退屈|息抜きしたい|ちょっと休みたい|雑談|"
            r"吐槽|倾诉|累死了|好累|漫长的一天|无聊|想放松|喘口气|闲聊|随便聊聊)",
            re.IGNORECASE,
        ),
    ),
    (
        "teasing_banter",
        re.compile(
            r"(?:\b(?:haha+|kkkk+|rsrs+|lol|lmao|piada|brincadeira|zoando|zoeira|provocando|tirando\s+onda|"
            r"engra[çc]ad[oa]|ironia|sarcasmo|christina|assistente|tsundere|zombie|joke|kidding|teasing|banter|funny)\b|"
            r"冗談|からか|笑|ツンデレ|クリスティーナ|助手|面白|"
            r"玩笑|开玩笑|打趣|调侃|哈哈|笑死|傲娇|克里斯蒂娜|搞笑)",
            re.IGNORECASE,
        ),
    ),
)

# Short continuation cues that inherit active turn_domains from the previous user turn in history_turns
_SHORT_CONTINUATION_RE = re.compile(
    r"^\s*(?:"
    r"(?:sim|isso|exato|exatamente|continua|continue|pode\s+seguir|segue|pode\s+ir|vai\s+la|manda\s+ver|beleza|entendi|faz\s+sentido|concordo|claro|certo|uhum|aha+m?)"
    r"|(?:yes|yeah|yep|yup|continue|go\s+on|keep\s+going|exactly|right|got\s+it|makes\s+sense|sure|proceed|agreed|uh-?huh)"
    r"|(?:はい|うん|続けて|続けてください|なるほど|そうそう|その通り|わかった|お願い)"
    r"|(?:是的|对|嗯|继续|接着说|没错|明白|好的|行|可以)"
    r")(?:\s*[,!?.。、！？」』…\s]+\s*(?:continua|continue|segue|pode\s+seguir|exato|go\s+on|keep\s+going|please|por\s+favor|続けて|接着说|继续))?[!?.。！…\s]*$",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
    )


def detect_turn_domains(query: str) -> Set[str]:
    """Multi-label deterministic domain detector (< 2 ms, 0 LLM, pt/en/ja/zh, CJK-safe)."""
    raw = (query or "").strip()
    if not raw:
        return set()
    folded = _strip_accents(raw)
    domains: Set[str] = set()
    for domain, pattern in _TURN_DOMAIN_PATTERNS:
        if pattern.search(folded) or (_HAS_CJK_RE.search(raw) and pattern.search(raw)):
            domains.add(domain)
    return domains


def _is_short_continuation(query: str) -> bool:
    raw = (query or "").strip()
    if not raw or len(raw) > 48:
        return False
    folded = _strip_accents(raw)
    return bool(_SHORT_CONTINUATION_RE.match(folded) or _SHORT_CONTINUATION_RE.match(raw))


def _resolve_turn_domains(
    query: str,
    history_turns: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Set[str], bool]:
    """Returns (active_turn_domains, inherited_from_history)."""
    direct = detect_turn_domains(query)
    if direct:
        return direct, False
    if history_turns and _is_short_continuation(query):
        for turn in reversed(history_turns):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("sender") or "").strip().lower()
            if role != "user":
                continue
            prev_text = str(turn.get("content") or "").strip()
            if not prev_text:
                continue
            inherited = detect_turn_domains(prev_text)
            if inherited:
                return inherited, True
            break
    return set(), False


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


def _count_inline_entity_tag_hits(mem: Dict[str, Any], query: str) -> int:
    if "entityTagHits" in mem and mem["entityTagHits"] is not None:
        try:
            return max(0, int(mem["entityTagHits"]))
        except (TypeError, ValueError):
            return 0
    raw_tags = mem.get("entityTags")
    if raw_tags is None:
        raw_tags = mem.get("entity_tags")
    if not raw_tags or not query:
        return 0
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, (list, tuple, set)):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        return 0
    q_raw = query.lower()
    q_folded = _strip_accents(query).lower()
    hits = 0
    for tag in tags:
        t_low = tag.lower()
        if _HAS_CJK_RE.search(t_low):
            if t_low in q_raw:
                hits += 1
        else:
            t_fold = _strip_accents(t_low)
            if t_fold and re.search(rf"(?<![a-z0-9]){re.escape(t_fold)}(?![a-z0-9])", q_folded):
                hits += 1
    return hits


def _compute_retrieval_benefit(
    mem: Dict[str, Any],
    *,
    lexical_hits: int,
    title_kw_hits: int,
    entity_tag_hits: int,
    is_lore: bool,
    max_distance: Optional[float] = None,
) -> float:
    """Decoupled retrieval benefit in [0.0, 1.0]; uses rerankScore directly when present (v0.10.5 hook)."""
    raw_rerank = mem.get("rerankScore")
    if raw_rerank is not None:
        try:
            val = float(raw_rerank)
            if math.isfinite(val):
                return max(0.0, min(1.0, val))
        except (TypeError, ValueError):
            pass

    rrf_score = float(mem.get("rrfScore") or 0.0)
    actr_boost = float(mem.get("actrBoost") or 0.0)
    base_rrf = max(0.0, rrf_score - actr_boost)
    ppr_score = float(mem.get("ppr_score") or 0.0)

    raw_eff_max = max_distance if max_distance is not None else mem.get("embedderMaxDistance")
    try:
        eff_max_dist = float(raw_eff_max) if raw_eff_max is not None else 1.0
        if not math.isfinite(eff_max_dist) or eff_max_dist <= 0.0:
            eff_max_dist = 1.0
    except (TypeError, ValueError):
        eff_max_dist = 1.0

    raw_dist = mem.get("distance")
    dist_val: Optional[float] = None
    if raw_dist is not None:
        try:
            parsed_dist = float(raw_dist)
            if math.isfinite(parsed_dist):
                dist_val = parsed_dist
        except (TypeError, ValueError):
            dist_val = None

    dist_benefit = 0.0
    if dist_val is not None:
        if dist_val <= eff_max_dist * 0.88:
            dist_benefit = max(0.0, min(1.0, 1.0 - (dist_val / eff_max_dist)))
        else:
            dist_benefit = 0.0

    retrieval_src = str(mem.get("retrievalSource") or "").strip().lower()
    rrf_benefit = max(0.0, min(1.0, base_rrf / 0.032))
    lex_benefit = max(0.0, min(1.0, 0.32 * lexical_hits + 0.30 * title_kw_hits + 0.35 * entity_tag_hits))
    # Only treat ppr_score as primary benefit for graph-discovered neighbors (avoid seed restart mass inflating OOD vector hits)
    ppr_benefit = max(0.0, min(0.75, ppr_score / 0.12)) if retrieval_src == "ppr_graph" else 0.0

    if dist_val is not None and lexical_hits == 0 and title_kw_hits == 0 and entity_tag_hits == 0:
        # Pure vector hit with zero lexical/entity overlap: govern benefit by normalized distance, not rank-1 RRF constant
        benefit = dist_benefit
    else:
        benefit = max(rrf_benefit, dist_benefit, ppr_benefit, lex_benefit)
        if (rrf_benefit >= 0.40 or dist_benefit >= 0.40) and lex_benefit >= 0.30:
            benefit = min(1.0, benefit + 0.10)
    if is_lore:
        benefit = max(benefit, 0.75)
    return round(max(0.0, min(1.0, benefit)), 4)


def _compute_domain_cost(
    mem_domain: str,
    turn_domains: Set[str],
    *,
    has_direct_mention: bool,
    is_lore: bool,
) -> float:
    """Direct Mention Shield (cost=0.0), phatic mild cost (0.25), and asymmetric cross-domain penalty."""
    if has_direct_mention or is_lore:
        return 0.0
    if not turn_domains:
        # Short greeting/phatic turn without direct mention (continuations already inherited turn_domains)
        return 0.25
    if mem_domain in ("", "general") or mem_domain in turn_domains:
        return 0.0
    if mem_domain == "work_code" and ("casual_venting" in turn_domains or "teasing_banter" in turn_domains):
        return 0.60
    return 0.40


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
    turn_domains: Optional[Set[str]] = None,
    max_distance: Optional[float] = None,
) -> Tuple[str, str]:
    """Runs the deterministic Reconsider v2 checks and returns (visibility_mode, reconsider_reason)."""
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

    # 4. Present justification & decoupled retrieval benefit
    q_terms = query_terms if query_terms is not None else _extract_terms(query)
    lexical_hits = len(mem_terms & q_terms) if (mem_terms and q_terms) else 0
    retrieval_src = str(mem.get("retrievalSource") or "").strip().lower()
    source = str(mem.get("source") or "").strip().lower()
    is_lore = source == "lorebook" or str(mem.get("id") or "").startswith("lore_")

    if "titleKwHits" in mem and mem["titleKwHits"] is not None:
        try:
            title_kw_hits = max(0, int(mem["titleKwHits"]))
        except (TypeError, ValueError):
            title_kw_hits = 0
    else:
        title_terms = _extract_terms(title)
        title_kw_hits = len(title_terms & q_terms) if (title_terms and q_terms) else 0

    entity_tag_hits = _count_inline_entity_tag_hits(mem, query)
    has_direct_mention = (title_kw_hits >= 1) or (entity_tag_hits >= 1) or (lexical_hits >= 2)

    ppr_score = float(mem.get("ppr_score") or 0.0)
    rrf_score = float(mem.get("rrfScore") or 0.0)
    actr_boost = float(mem.get("actrBoost") or 0.0)
    base_rrf = max(0.0, rrf_score - actr_boost)

    raw_eff_max = max_distance if max_distance is not None else mem.get("embedderMaxDistance")
    try:
        eff_max_dist = float(raw_eff_max) if raw_eff_max is not None else 1.0
        if not math.isfinite(eff_max_dist) or eff_max_dist <= 0.0:
            eff_max_dist = 1.0
    except (TypeError, ValueError):
        eff_max_dist = 1.0

    raw_dist = mem.get("distance")
    dist_val: Optional[float] = None
    if raw_dist is not None:
        try:
            parsed_dist = float(raw_dist)
            if math.isfinite(parsed_dist):
                dist_val = parsed_dist
        except (TypeError, ValueError):
            dist_val = None

    has_strong_justification = (
        is_lore
        or has_direct_mention
        or lexical_hits >= 1
        or ppr_score >= 0.015
        or base_rrf >= 0.014
        or (dist_val is not None and dist_val <= eff_max_dist * 0.88)
        or (mem.get("rerankScore") is not None and float(mem["rerankScore"]) >= 0.55)
    )
    has_weak_justification = (ppr_score >= 0.005) or (base_rrf >= 0.008)

    if not has_strong_justification:
        if has_weak_justification and not is_sensitive_ask_first:
            base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "weak_justification_implicit"
        else:
            return VISIBILITY_IGNORE, "insufficient_justification"
    else:
        # 5b. Scope & etiquette mode (sensitive_ask_first, system_event, memory_type, indirect PPR)
        if is_sensitive_ask_first:
            if query and _SENSITIVE_OPENING_RE.search(query):
                return VISIBILITY_SCOPED_EXPLICIT, "sensitive_opened_by_user"
            return VISIBILITY_ASK_FIRST, "closure_sensitive_ask_first"

        sys_ev = (system_event or "").strip().lower()
        if sys_ev and not is_lore:
            base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "system_event_implicit"
        else:
            mem_type = str(mem.get("memory_type") or mem.get("memoryType") or "semantic").strip().lower()
            try:
                conf = float(mem.get("confidence", 0.85) if mem.get("confidence") is not None else 0.85)
            except (TypeError, ValueError):
                conf = 0.85

            if mem_type == "opinion":
                base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "opinion_implicit"
            elif retrieval_src == "ppr_graph" and lexical_hits == 0:
                base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "ppr_indirect_implicit"
            elif mem_type == "episodic" and lexical_hits < 2 and conf < 0.90:
                base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "episodic_moderate_implicit"
            elif is_lore or mem_type in ("semantic", "procedural", "episodic"):
                if conf < 0.60 and not is_lore:
                    base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "low_confidence_implicit"
                else:
                    base_mode, base_reason = VISIBILITY_SCOPED_EXPLICIT, "direct_scoped_explicit"
            else:
                base_mode, base_reason = VISIBILITY_SCOPED_IMPLICIT, "default_implicit"

    # 6. Reconsider v2: Domain-aware utility gate (Direct Mention Shield + asymmetric cross-domain cost)
    active_domains = turn_domains if turn_domains is not None else detect_turn_domains(query)
    mem_domain = str(mem.get("lifeDomain") or mem.get("life_domain") or "general").strip().lower()
    domain_cost = _compute_domain_cost(
        mem_domain,
        active_domains,
        has_direct_mention=has_direct_mention,
        is_lore=is_lore,
    )

    if domain_cost > 0.0:
        benefit = _compute_retrieval_benefit(
            mem,
            lexical_hits=lexical_hits,
            title_kw_hits=title_kw_hits,
            entity_tag_hits=entity_tag_hits,
            is_lore=is_lore,
            max_distance=max_distance,
        )
        try:
            evidence_count = max(1, int(mem.get("evidenceCount") or mem.get("evidence_count") or 1))
        except (TypeError, ValueError):
            evidence_count = 1
        persistence_bonus = min(0.12, 0.04 * (evidence_count - 1))

        try:
            emo_intensity = float(mem.get("emotionalIntensity") or mem.get("emotional_intensity") or 0.0)
            emo_intensity = max(0.0, min(1.0, emo_intensity)) if math.isfinite(emo_intensity) else 0.0
        except (TypeError, ValueError):
            emo_intensity = 0.0
        salience_bonus = (0.15 * emo_intensity) if ("personal_emotions" in active_domains) else 0.0

        utility = benefit + persistence_bonus + salience_bonus - domain_cost

        # Cross-domain penalty (>= 0.40): demote out-of-domain Scoped-Implicit without strong evidence,
        # and block cross-domain leakage when utility falls below gate threshold.
        if domain_cost >= 0.40:
            if base_mode == VISIBILITY_SCOPED_IMPLICIT and benefit < 0.85:
                return VISIBILITY_IGNORE, "gate_cross_domain_cost"
            if utility < 0.45:
                return VISIBILITY_IGNORE, "gate_cross_domain_cost"
            if utility < 0.65:
                return VISIBILITY_SCOPED_IMPLICIT, "gate_cross_domain_implicit"
        else:
            # Mild cost (0.25) on short phatic/greeting turns without direct mention
            if base_mode == VISIBILITY_SCOPED_IMPLICIT and utility < 0.55:
                return VISIBILITY_IGNORE, "gate_cross_domain_cost"
            if utility < 0.45:
                return VISIBILITY_IGNORE, "gate_cross_domain_cost"

    return base_mode, base_reason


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
    max_distance: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Evaluates recalled memories through the Reconsider v2 gate, dropping Ignore by default."""
    if not candidates:
        return []

    ts = float(now if now is not None else time.time())
    q_terms = _extract_terms(query)
    core_terms = _build_core_terms(core_memory_snapshot)
    recent_terms = _build_recent_turn_terms(history_turns)
    turn_domains, _inherited = _resolve_turn_domains(query, history_turns=history_turns)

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
            turn_domains=turn_domains,
            max_distance=max_distance,
        )
        if mode == VISIBILITY_IGNORE and not include_ignored:
            continue
        annotated = dict(raw)
        annotated["visibility_mode"] = mode
        annotated["reconsider_reason"] = reason
        evaluated.append(annotated)
    return evaluated
