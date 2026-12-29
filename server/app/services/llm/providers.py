"""Unified LLM provider payload builders, vision filtering, discovery and completion."""

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
import httpx

from app.core.config import (
    GROQ_VISION_FALLBACK_MODELS,
    LLM_MAX_CANDIDATES_PER_PROVIDER,
)
from app.services.emotion_service import is_scratchpad_or_reasoning, sanitize_repetitive_openers, strip_thinking_tags
from app.services.llm.sentence_stream import strip_thinking_blocks
from app.services.llm.catalog import discover_connection_models, get_candidate_ids_for_turn
from app.services.llm.codecs import (
    apply_groq_latency_params,
    gemini_complete_turn,
    openai_complete_turn,
)
from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    clear_model_cooldown,
    gemini_request,
    is_gemini_retryable_400,
    is_provider_cooled,
    is_target_cooled,
    mark_model_cooldown,
    partition_cooled_models,
)
from app.services.llm.targets import (
    ProviderTarget,
    build_cloud_target,
    parse_api_key_list,
    resolve_env_api_keys,
    strip_local_model_prefix,
)

ImageInput = Union[str, Dict[str, Any], Any]
_NO_COMMENT_RE = re.compile(r"^\s*(?:<!--[\s\S]*?-->\s*)*(?:\[\s*NO_COMMENT\s*\]|NO_COMMENT)\s*$", re.I)
_PROACTIVE_TAG_RE = re.compile(
    r"^\s*(?:<!--[\s\S]*?-->\s*)*\[\s*PROACTIVE\s*:\s*(SILENCE|STANDBY|RESPONSE)(?:\s+topic\s*=\s*(?:\"([^\"]{1,80})\"|'([^']{1,80})'|([^\s\]]{1,80})))?\s*\]\s*([\s\S]*)$",
    re.I,
)
_VISION_RE = re.compile(
    r"(vision|llama-4|scout|maverick|pixtral|gpt-4o|claude-3|gemini|gemma[-_]?[34]|qwen.*vl|\bvl\b|llava|minicpm|moondream|internvl|molmo)",
    re.I,
)


@dataclass
class ProactiveDecision:
    state: Literal["SILENCE", "STANDBY", "RESPONSE"]
    topic_key: str = ""
    reply_text: str = ""


def parse_proactive_decision(raw_text: Optional[str]) -> ProactiveDecision:
    """
    Parses 3-state proactive vision output (SILENCE / STANDBY / RESPONSE + optional topic_key),
    always stripping <think>/<thought>/<internal> blocks first and remaining backward-compatible with [NO_COMMENT].
    """
    visible = strip_thinking_blocks(raw_text or "").strip()
    if not visible or _NO_COMMENT_RE.match(visible):
        return ProactiveDecision(state="SILENCE", topic_key="", reply_text="")

    m = _PROACTIVE_TAG_RE.match(visible)
    if m:
        st = m.group(1).upper()
        topic = (m.group(2) or m.group(3) or m.group(4) or "").strip()
        rest = (m.group(5) or "").strip()
        if st == "SILENCE":
            return ProactiveDecision(state="SILENCE", topic_key=topic, reply_text="")
        if st == "STANDBY":
            return ProactiveDecision(state="STANDBY", topic_key=topic or "general", reply_text="")
        if not rest or _NO_COMMENT_RE.match(rest):
            return ProactiveDecision(state="SILENCE", topic_key=topic, reply_text="")
        return ProactiveDecision(state="RESPONSE", topic_key=topic or "general", reply_text=rest)

    # Optional structured JSON fallback: {"state": "STANDBY", "topic_key": "...", "reply": "..."}
    if visible.startswith("{") and visible.endswith("}"):
        try:
            obj = json.loads(visible)
            if isinstance(obj, dict) and str(obj.get("state") or "").upper() in ("SILENCE", "STANDBY", "RESPONSE"):
                st = str(obj["state"]).upper()
                topic = str(obj.get("topic_key") or obj.get("topic") or "").strip()[:80]
                reply = str(obj.get("reply") or obj.get("response") or "").strip()
                if st == "RESPONSE" and reply:
                    return ProactiveDecision(state="RESPONSE", topic_key=topic or "general", reply_text=reply)
                return ProactiveDecision(
                    state="STANDBY" if st == "STANDBY" else "SILENCE",
                    topic_key=topic,
                    reply_text="",
                )
        except Exception:
            pass

    return ProactiveDecision(state="RESPONSE", topic_key="general", reply_text=visible)


def is_vision_capable_model(provider: str, model: str) -> bool:
    clean = (model or "").strip().lower()
    if not clean:
        return False
    if provider == "gemini":
        return "embedding" not in clean and "aqa" not in clean
    return bool(_VISION_RE.search(clean))


def detect_provider(api_key: str) -> str:
    if api_key.startswith("gsk_"):
        return "groq"
    if api_key.startswith("sk-or-"):
        return "openrouter"
    return "gemini"


def resolve_api_keys(req: Any) -> List[str]:
    sel = (getattr(req, "selectedModel", None) or "").strip().lower()
    if sel == "offline":
        return []
    explicit_primary = (getattr(req, "apiKey", None) or "").strip()
    explicit_extra = parse_api_key_list(getattr(req, "apiKeys", None) or [])
    explicit = parse_api_key_list(([explicit_primary] if explicit_primary else []) + explicit_extra)
    if explicit:
        if len(explicit) > 1 and getattr(req, "allowModelFallback", True) is not False:
            healthy = [k for k in explicit if not is_target_cooled(detect_provider(k), build_cloud_target(k).cooldown_key)]
            cooled = [k for k in explicit if is_target_cooled(detect_provider(k), build_cloud_target(k).cooldown_key)]
            return healthy + cooled
        return explicit
    prov_order = ["groq", "openrouter", "gemini"]
    if sel.startswith("gemini"):
        prov_order = ["gemini", "groq", "openrouter"]
    elif ":free" in sel or "/" in sel and not sel.startswith(("openai/gpt-oss", "qwen/", "meta-llama/")):
        prov_order = ["openrouter", "groq", "gemini"]
    present: List[str] = []
    for prov in prov_order:
        present.extend(resolve_env_api_keys(prov))
    present = parse_api_key_list(present)
    if len(present) > 1 and getattr(req, "allowModelFallback", True) is not False:
        healthy = [k for k in present if not is_target_cooled(detect_provider(k), build_cloud_target(k).cooldown_key)]
        cooled = [k for k in present if is_target_cooled(detect_provider(k), build_cloud_target(k).cooldown_key)]
        return healthy + cooled
    return present


def resolve_api_key(req: Any) -> str:
    keys = resolve_api_keys(req)
    return keys[0] if keys else ""


def is_auth_or_invalid_key_error(err: GeminiError) -> bool:
    if err.code in (401, 403):
        return True
    if err.code == 400:
        low = (err.message or "").lower()
        return any(
            tok in low
            for tok in (
                "api key not valid",
                "api_key_invalid",
                "invalid api key",
                "invalid_api_key",
                "incorrect api key",
                "invalid authentication",
            )
        )
    return False


def is_provider_failover_error(err: GeminiError) -> bool:
    return (
        err.code in (0, 404, 429, 502, 503, 504)
        or is_auth_or_invalid_key_error(err)
        or is_gemini_retryable_400(err.code, err.message)
    )


def is_no_comment_reply(raw_text: Optional[str]) -> bool:
    return parse_proactive_decision(raw_text).state in ("SILENCE", "STANDBY")


def order_candidates(candidates: List[str], cached: Optional[str], preferred: str) -> List[str]:
    out = list(candidates)
    for first in (cached, preferred):
        if first:
            if first in out:
                out.remove(first)
            out.insert(0, first)
    return out


def filter_vision_candidates(
    provider: str,
    candidates: Sequence[str],
    require_vision: bool = False,
    *,
    strict_vision: bool = False,
) -> List[str]:
    ordered = list(candidates)
    if not require_vision:
        return ordered
    if provider == "gemini":
        # Exclude text-only/non-chat utility models if any appear in discovery
        filtered = [m for m in ordered if "embedding" not in m.lower() and "aqa" not in m.lower()]
    else:
        filtered = [m for m in ordered if _VISION_RE.search(m)]
        if provider == "groq" and not filtered:
            filtered = list(GROQ_VISION_FALLBACK_MODELS)
    if filtered:
        return filtered
    return [] if strict_vision else ordered


def _normalize_image(img: ImageInput) -> Tuple[str, str, str]:
    """Returns (mime_type, raw_base64, data_url) for a base64 image dict, Pydantic model, or data URL."""
    if not isinstance(img, (str, dict)) and hasattr(img, "data"):
        mime = str(getattr(img, "mimeType", None) or getattr(img, "mime_type", None) or "image/jpeg").strip()
        raw_data = str(getattr(img, "data", "") or "").strip()
        if raw_data.startswith("data:"):
            head, _, b64 = raw_data.partition(",")
            m = re.match(r"data:([^;]+);", head, re.I)
            if m:
                mime = m.group(1)
            return mime, b64, raw_data
        return mime, raw_data, f"data:{mime};base64,{raw_data}"

    if isinstance(img, dict):
        mime = str(img.get("mimeType") or img.get("mime_type") or "image/png").strip()
        raw_data = str(img.get("data") or img.get("url") or "").strip()
        if raw_data.startswith("data:"):
            head, _, b64 = raw_data.partition(",")
            m = re.match(r"data:([^;]+);", head, re.I)
            if m:
                mime = m.group(1)
            return mime, b64, raw_data
        return mime, raw_data, f"data:{mime};base64,{raw_data}"

    raw_str = str(img).strip()
    if raw_str.startswith("data:"):
        head, _, b64 = raw_str.partition(",")
        m = re.match(r"data:([^;]+);", head, re.I)
        mime = m.group(1) if m else "image/png"
        return mime, b64, raw_str
    return "image/png", raw_str, f"data:image/png;base64,{raw_str}"


def _history_text_only(content: Any) -> str:
    """Zone-2 invariant: prior history turns are strictly text-only (never re-send image blobs)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
        ]
        return "\n".join(texts).strip()
    return str(content or "")


def build_openai_messages(
    system_prompt: str,
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    images: Optional[Sequence[ImageInput]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for turn in history_turns:
        role = "user" if turn["role"] == "user" else "assistant"
        raw_text = _history_text_only(turn.get("content", ""))
        content = sanitize_repetitive_openers(raw_text) if role == "assistant" else raw_text
        messages.append({"role": role, "content": content})

    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": effective_user_prompt}]
        for img in images:
            _, _, data_url = _normalize_image(img)
            img_url_obj: Dict[str, Any] = {"url": data_url}
            res = (
                getattr(img, "mediaResolution", None)
                if not isinstance(img, dict)
                else img.get("mediaResolution")
            )
            if res == "low":
                img_url_obj["detail"] = "low"
            elif res == "high":
                img_url_obj["detail"] = "high"
            elif res == "medium":
                img_url_obj["detail"] = "auto"
            parts.append({"type": "image_url", "image_url": img_url_obj})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": effective_user_prompt})
    return messages


def build_gemini_contents(
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    images: Optional[Sequence[ImageInput]] = None,
) -> List[Dict[str, Any]]:
    contents: List[Dict[str, Any]] = []
    for turn in history_turns:
        role = "model" if turn["role"] in ("model", "assistant") else "user"
        raw_text = _history_text_only(turn.get("content", ""))
        text = sanitize_repetitive_openers(raw_text) if role == "model" else raw_text
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n" + text
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    while contents and contents[0]["role"] == "model":
        contents.pop(0)

    user_parts: List[Dict[str, Any]] = [{"text": effective_user_prompt}]
    if images:
        for img in images:
            mime, b64, _ = _normalize_image(img)
            if b64:
                part_dict: Dict[str, Any] = {"inlineData": {"mimeType": mime, "data": b64}}
                res = (
                    getattr(img, "mediaResolution", None)
                    if not isinstance(img, dict)
                    else img.get("mediaResolution")
                )
                if res in ("low", "medium", "high"):
                    part_dict["mediaResolution"] = res
                user_parts.append(part_dict)

    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"].extend(user_parts)
    else:
        contents.append({"role": "user", "parts": user_parts})
    return contents


async def discover_candidates(
    client: httpx.AsyncClient,
    provider: str,
    api_key: str,
    model_cache: Dict[str, str],
    allow_fallback: bool,
    preferred: str,
    *,
    require_vision: bool = False,
    strict_vision: bool = False,
    target: Optional[ProviderTarget] = None,
) -> Tuple[List[str], float]:
    """Resolves ordered candidate models via unified backend catalog.py, honoring vision & cooldowns."""
    eff_target = target or build_cloud_target(api_key)
    eff_provider = eff_target.provider
    cache_fp = eff_target.cache_fp
    clean_preferred = strip_local_model_prefix(preferred) if eff_target.is_local else (preferred or "").strip()
    pinned_or_pref = clean_preferred or (eff_target.default_model or "").strip()

    if not allow_fallback and pinned_or_pref:
        if not require_vision or is_vision_capable_model(eff_provider, pinned_or_pref):
            return [pinned_or_pref], 0.0

    t0 = time.perf_counter()
    disc = await discover_connection_models(
        client,
        eff_target,
        force=False,
        timeout_sec=3.0 if eff_target.is_local else 10.0,
    )
    disc_ms = disc.latency_ms if disc.latency_ms > 0 else (time.perf_counter() - t0) * 1000.0
    cands = get_candidate_ids_for_turn(disc, eff_target, preferred=pinned_or_pref)
    if not cands:
        if pinned_or_pref:
            cands = [pinned_or_pref]
        else:
            raise GeminiError(
                disc.error_code or 503,
                disc.error or f"Nenhum modelo disponível em {eff_target.base_url}.",
            )

    cached = model_cache.get(cache_fp)
    ordered = order_candidates(cands, cached, pinned_or_pref)

    vision_filtered = filter_vision_candidates(
        eff_provider, ordered, require_vision=require_vision, strict_vision=strict_vision
    )
    partitioned = partition_cooled_models(vision_filtered)
    if allow_fallback and len(partitioned) > LLM_MAX_CANDIDATES_PER_PROVIDER:
        partitioned = partitioned[:LLM_MAX_CANDIDATES_PER_PROVIDER]
    return partitioned, disc_ms


async def _complete_openai_compat(
    client: httpx.AsyncClient,
    provider: str,
    api_key: str,
    candidates: List[str],
    messages: List[Dict[str, Any]],
    allow_fallback: bool,
    model_cache: Dict[str, str],
    timeout_sec: float,
    silent_no_comment: bool = False,
    max_tokens: int = 2048,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    fallback_hops_out: Optional[List[str]] = None,
    target: Optional[ProviderTarget] = None,
) -> Tuple[str, str, int, float]:
    eff_target = target or build_cloud_target(api_key)
    is_groq = eff_target.provider == "groq"
    retry_codes = (400, 404, 429, 502, 503, 504) if eff_target.provider in ("groq", "local", "openai_compat") else (404, 429, 502, 503, 504)
    label = eff_target.label
    suffix = eff_target.suffix
    fp = eff_target.cache_fp
    fallback_attempts = 0
    last_err: Optional[GeminiError] = None
    t0 = time.perf_counter()

    def _hop(reason: str) -> None:
        if fallback_hops_out is not None and len(fallback_hops_out) < 8:
            fallback_hops_out.append(reason)

    for idx, candidate in enumerate(candidates):
        has_more = allow_fallback and (idx + 1 < len(candidates))
        local_cap = 30.0 if eff_target.is_local else 12.0
        req_timeout = min(timeout_sec, local_cap) if (has_more and not enable_reasoning) else timeout_sec
        try:
            content_val, _ = await openai_complete_turn(
                client,
                eff_target,
                candidate,
                messages,
                max_tokens=max_tokens,
                enable_reasoning=enable_reasoning,
                reasoning_level=reasoning_level,
                timeout_sec=req_timeout,
            )
            clean_candidate = strip_thinking_tags(content_val if isinstance(content_val, str) else "")

            if silent_no_comment and is_no_comment_reply(clean_candidate):
                llm_total_ms = (time.perf_counter() - t0) * 1000.0
                used = f"{candidate if is_groq or eff_target.is_local else candidate.replace(':free', '')} {suffix}".strip()
                model_cache[fp] = candidate
                return "[NO_COMMENT]", used, fallback_attempts, llm_total_ms

            if not clean_candidate or is_scratchpad_or_reasoning(clean_candidate):
                if not allow_fallback:
                    raise GeminiError(502, f"[MODO FIXO {label} • {candidate}] Resposta vazia ou raciocínio interno sem diálogo.")
                mark_model_cooldown(candidate)
                last_err = GeminiError(502, f"[{label} • {candidate}] Resposta vazia ou raciocínio interno.")
                fallback_attempts += 1
                _hop(f"{candidate}:empty")
                print(f"[OpenAmadeus Core] {label} model {candidate} returned empty/reasoning, trying next candidate...")
                continue

            clear_model_cooldown(candidate)
            model_cache[fp] = candidate
            used = f"{candidate if is_groq or eff_target.is_local else candidate.replace(':free', '')} {suffix}".strip()
            llm_total_ms = (time.perf_counter() - t0) * 1000.0
            return clean_candidate, used, fallback_attempts, llm_total_ms
        except GeminiError as err:
            last_err = err
            if is_auth_or_invalid_key_error(err):
                raise
            if not allow_fallback:
                raise GeminiError(err.code, f"[MODO FIXO {label} • {candidate}] {err.message}")
            err_low = (err.message or "").lower()
            is_retryable = (
                err.code in retry_codes
                or err.code == 0
                or "decommissioned" in err_low
                or "unavailable for free" in err_low
                or "rate_limit" in err_low
                or "rate-limited" in err_low
                or "rate limit" in err_low
            )
            if is_retryable:
                mark_model_cooldown(candidate)
                fallback_attempts += 1
                _hop(f"{candidate}:{err.code or 'net'}")
                print(f"[OpenAmadeus Core] {label} model {candidate} returned {err.code}, trying next...")
                continue
            raise

    if last_err:
        raise last_err
    raise GeminiError(502, f"[{label}] Nenhum modelo candidato disponível.")


async def complete_chat(
    client: httpx.AsyncClient,
    provider: str,
    api_key: str,
    system_prompt: str,
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    candidates: List[str],
    allow_fallback: bool,
    model_cache: Dict[str, str],
    *,
    images: Optional[Sequence[ImageInput]] = None,
    timeout_sec: float = 35.0,
    silent_no_comment: bool = False,
    max_tokens: Optional[int] = None,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    fallback_hops_out: Optional[List[str]] = None,
    target: Optional[ProviderTarget] = None,
) -> Tuple[str, str, str, int, float]:
    """Executes non-streaming completion on Groq, OpenRouter, Local/OpenAI-compat, or Gemini via official SDK codecs."""
    eff_provider = target.provider if target is not None else provider
    eff_codec = target.codec if target is not None else ("gemini" if eff_provider == "gemini" else "openai")
    eff_key = target.api_key if target is not None else api_key
    cache_fp = target.cache_fp if target is not None else (eff_key[-8:] if eff_key else eff_provider)

    if eff_codec == "openai":
        messages = build_openai_messages(system_prompt, history_turns, effective_user_prompt, images=images)
        raw_reply, used_model, fallbacks, llm_ms = await _complete_openai_compat(
            client,
            eff_provider,
            eff_key,
            candidates,
            messages,
            allow_fallback,
            model_cache,
            timeout_sec,
            silent_no_comment=silent_no_comment,
            max_tokens=max_tokens or 2048,
            enable_reasoning=enable_reasoning,
            reasoning_level=reasoning_level,
            fallback_hops_out=fallback_hops_out,
            target=target,
        )
        return raw_reply, used_model, "", fallbacks, llm_ms

    contents = build_gemini_contents(history_turns, effective_user_prompt, images=images)
    fallback_attempts = 0
    last_err: Optional[GeminiError] = None
    t0 = time.perf_counter()

    def _hop(reason: str) -> None:
        if fallback_hops_out is not None and len(fallback_hops_out) < 8:
            fallback_hops_out.append(reason)

    for idx, candidate_model in enumerate(candidates):
        has_more = allow_fallback and (idx + 1 < len(candidates))
        req_timeout = min(timeout_sec, 12.0) if (has_more and not enable_reasoning) else timeout_sec
        try:
            if max_tokens is not None:
                gemini_max_tokens = (
                    max(max_tokens, 1024)
                    if "latest" in candidate_model.lower()
                    else max(max_tokens, 384)
                )
            else:
                gemini_max_tokens = 4096
            raw_reply, _ = await gemini_complete_turn(
                client,
                eff_key,
                candidate_model,
                system_prompt,
                contents,
                max_output_tokens=gemini_max_tokens,
                enable_reasoning=enable_reasoning,
                reasoning_level=reasoning_level,
                provider=target.provider if target is not None else "gemini",
                timeout_sec=req_timeout,
                base_url=target.base_url if target is not None else None,
            )
            raw_reply = strip_thinking_tags(raw_reply if isinstance(raw_reply, str) else "")
            if silent_no_comment and is_no_comment_reply(raw_reply):
                clear_model_cooldown(candidate_model)
                model_cache[cache_fp] = candidate_model
                llm_ms = (time.perf_counter() - t0) * 1000.0
                return "[NO_COMMENT]", candidate_model, candidate_model, fallback_attempts, llm_ms
            if not raw_reply or is_scratchpad_or_reasoning(raw_reply):
                if not allow_fallback:
                    raise GeminiError(502, f"[MODO FIXO GEMINI • {candidate_model}] Resposta vazia ou raciocínio interno sem diálogo.")
                mark_model_cooldown(candidate_model)
                last_err = GeminiError(502, f"[GEMINI • {candidate_model}] Resposta vazia ou raciocínio interno.")
                fallback_attempts += 1
                _hop(f"{candidate_model}:empty")
                continue
            clear_model_cooldown(candidate_model)
            model_cache[cache_fp] = candidate_model
            llm_ms = (time.perf_counter() - t0) * 1000.0
            return raw_reply, candidate_model, candidate_model, fallback_attempts, llm_ms
        except GeminiError as e:
            last_err = e
            if is_auth_or_invalid_key_error(e):
                raise
            if allow_fallback and (e.code in (0, 503, 429, 404, 504) or is_gemini_retryable_400(e.code, e.message)):
                mark_model_cooldown(candidate_model)
                fallback_attempts += 1
                _hop(f"{candidate_model}:{e.code or 'net'}")
                print(f"[OpenAmadeus Core] Model {candidate_model} returned {e.code}, trying next...")
                continue
            raise

    if last_err:
        raise last_err
    raise GeminiError(502, "[GEMINI] Nenhum modelo candidato disponível.")
