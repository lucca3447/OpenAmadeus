"""Unified LLM provider payload builders, vision filtering, discovery and completion."""

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import httpx

from app.core.config import (
    GROQ_VISION_FALLBACK_MODELS,
    LLM_MAX_CANDIDATES_PER_PROVIDER,
    OPENROUTER_FREE_MODELS,
)
from app.services.emotion_service import is_scratchpad_or_reasoning, sanitize_repetitive_openers, strip_thinking_tags
from app.services.llm.gemini import (
    GeminiError,
    build_gemini_generation_config,
    clear_model_cooldown,
    gemini_request,
    get_candidate_models,
    is_gemini_retryable_400,
    is_provider_cooled,
    mark_model_cooldown,
    partition_cooled_models,
)
from app.services.llm.groq import get_groq_candidate_models

ImageInput = Union[str, Dict[str, Any], Any]
_NO_COMMENT_RE = re.compile(r"^\s*(?:<!--[\s\S]*?-->\s*)*(?:\[\s*NO_COMMENT\s*\]|NO_COMMENT)\s*$", re.I)
_VISION_RE = re.compile(
    r"(vision|llama-4|scout|maverick|pixtral|gpt-4o|claude-3|gemini|gemma[-_]?[34]|qwen.*vl|\bvl\b|llava|minicpm|moondream|internvl|molmo)",
    re.I,
)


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
    explicit = (getattr(req, "apiKey", None) or "").strip()
    if explicit:
        return [explicit]
    env_order = ["GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"]
    if sel.startswith("gemini"):
        env_order = ["GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"]
    elif ":free" in sel or "/" in sel and not sel.startswith(("openai/gpt-oss", "qwen/", "meta-llama/")):
        env_order = ["OPENROUTER_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"]
    keys = [os.environ.get(env_name, "").strip() for env_name in env_order]
    present = [k for k in keys if k]
    if len(present) > 1 and getattr(req, "allowModelFallback", True) is not False:
        healthy = [k for k in present if not is_provider_cooled(detect_provider(k))]
        cooled = [k for k in present if is_provider_cooled(detect_provider(k))]
        return healthy + cooled
    return present


def resolve_api_key(req: Any) -> str:
    keys = resolve_api_keys(req)
    return keys[0] if keys else ""


def is_provider_failover_error(err: GeminiError) -> bool:
    return err.code in (0, 404, 429, 502, 503, 504) or is_gemini_retryable_400(err.code, err.message)


def is_no_comment_reply(raw_text: Optional[str]) -> bool:
    return bool(_NO_COMMENT_RE.match(raw_text or ""))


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


def build_openai_messages(
    system_prompt: str,
    history_turns: List[Dict[str, str]],
    effective_user_prompt: str,
    images: Optional[Sequence[ImageInput]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for turn in history_turns:
        role = "user" if turn["role"] == "user" else "assistant"
        content = sanitize_repetitive_openers(turn["content"]) if role == "assistant" else turn["content"]
        messages.append({"role": role, "content": content})

    if images:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": effective_user_prompt}]
        for img in images:
            _, _, data_url = _normalize_image(img)
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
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
        text = sanitize_repetitive_openers(turn["content"]) if role == "model" else turn["content"]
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
                user_parts.append({"inlineData": {"mimeType": mime, "data": b64}})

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
) -> Tuple[List[str], float]:
    """Resolves ordered candidate models for the active provider, honoring vision requirements."""
    if not allow_fallback and preferred:
        if not require_vision or is_vision_capable_model(provider, preferred):
            return [preferred], 0.0

    disc_ms = 0.0
    if provider == "groq":
        t0 = time.perf_counter()
        cands = await get_groq_candidate_models(client, api_key)
        disc_ms = (time.perf_counter() - t0) * 1000.0
        cached = model_cache.get(api_key[-8:])
        ordered = order_candidates(cands, cached, preferred)
    elif provider == "openrouter":
        cached = model_cache.get(api_key[-8:])
        ordered = order_candidates(list(OPENROUTER_FREE_MODELS), cached, preferred)
    else:
        t0 = time.perf_counter()
        cands = await get_candidate_models(client, api_key, model_cache)
        disc_ms = (time.perf_counter() - t0) * 1000.0
        ordered = order_candidates(cands, None, preferred)

    vision_filtered = filter_vision_candidates(
        provider, ordered, require_vision=require_vision, strict_vision=strict_vision
    )
    partitioned = partition_cooled_models(vision_filtered)
    if allow_fallback and len(partitioned) > LLM_MAX_CANDIDATES_PER_PROVIDER:
        partitioned = partitioned[:LLM_MAX_CANDIDATES_PER_PROVIDER]
    return partitioned, disc_ms


def apply_groq_latency_params(
    payload: Dict[str, Any],
    model: str,
    *,
    enable_reasoning: bool = False,
) -> Dict[str, Any]:
    """Disables or minimizes hidden chain-of-thought on Groq reasoning models unless deep reasoning is requested."""
    if enable_reasoning:
        return payload
    low = (model or "").lower()
    if "qwen3" in low:
        payload["reasoning_effort"] = "none"
    elif "gpt-oss" in low:
        payload["reasoning_effort"] = "low"
    return payload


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
    fallback_hops_out: Optional[List[str]] = None,
) -> Tuple[str, str, int, float]:
    is_groq = provider == "groq"
    url = "https://api.groq.com/openai/v1/chat/completions" if is_groq else "https://openrouter.ai/api/v1/chat/completions"
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if not is_groq:
        headers["HTTP-Referer"] = "http://localhost:5173"
        headers["X-Title"] = "OpenAmadeus"
    retry_codes = (400, 404, 429, 502, 503) if is_groq else (404, 429, 502, 503)
    label = "GROQ" if is_groq else "OPENROUTER"
    suffix = "(Groq LPU)" if is_groq else "(OpenRouter)"
    fp = api_key[-8:]
    fallback_attempts = 0
    last_err: Optional[GeminiError] = None
    t0 = time.perf_counter()

    def _hop(reason: str) -> None:
        if fallback_hops_out is not None and len(fallback_hops_out) < 8:
            fallback_hops_out.append(reason)

    for idx, candidate in enumerate(candidates):
        has_more = allow_fallback and (idx + 1 < len(candidates))
        req_timeout = min(timeout_sec, 12.0) if (has_more and not enable_reasoning) else timeout_sec
        try:
            payload: Dict[str, Any] = {
                "model": candidate,
                "messages": messages,
                "temperature": 0.85,
                "max_tokens": max_tokens,
                "presence_penalty": 0.4,
                "frequency_penalty": 0.4,
            }
            if is_groq:
                apply_groq_latency_params(payload, candidate, enable_reasoning=enable_reasoning)
            else:
                payload["include_reasoning"] = bool(enable_reasoning)
            res = await client.post(url, headers=headers, json=payload, timeout=req_timeout)

            if res.status_code != 200:
                err_body = res.text
                if not allow_fallback:
                    raise GeminiError(res.status_code, f"[MODO FIXO {label} • {candidate}] {err_body}")
                err_low = err_body.lower()
                is_retryable = (
                    res.status_code in retry_codes
                    or "decommissioned" in err_low
                    or "unavailable for free" in err_low
                    or "rate_limit" in err_low
                    or "rate-limited" in err_low
                    or "rate limit" in err_low
                )
                if is_retryable:
                    mark_model_cooldown(candidate)
                    last_err = GeminiError(res.status_code, err_body)
                    fallback_attempts += 1
                    _hop(f"{candidate}:{res.status_code}")
                    print(f"[OpenAmadeus Core] {label} model {candidate} returned {res.status_code}, trying next...")
                    continue
                raise GeminiError(res.status_code, err_body)

            try:
                data = res.json()
            except ValueError as json_err:
                raise GeminiError(502, f"[{label} • {candidate}] Resposta JSON inválida: {json_err}")

            choice_msg = (data.get("choices") or [{}])[0].get("message") or {}
            content_val = choice_msg.get("content")
            clean_candidate = strip_thinking_tags(content_val if isinstance(content_val, str) else "")

            if silent_no_comment and is_no_comment_reply(clean_candidate):
                llm_total_ms = (time.perf_counter() - t0) * 1000.0
                used = f"{candidate if is_groq else candidate.replace(':free', '')} {suffix}"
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
            used = f"{candidate if is_groq else candidate.replace(':free', '')} {suffix}"
            llm_total_ms = (time.perf_counter() - t0) * 1000.0
            return clean_candidate, used, fallback_attempts, llm_total_ms
        except httpx.HTTPError as http_err:
            last_err = GeminiError(0, f"Erro de conexão ({label}): {type(http_err).__name__}: {http_err}")
            if allow_fallback:
                mark_model_cooldown(candidate)
                fallback_attempts += 1
                _hop(f"{candidate}:network")
                continue
            raise last_err
        except GeminiError as err:
            last_err = err
            if allow_fallback and err.code in retry_codes:
                mark_model_cooldown(candidate)
                fallback_attempts += 1
                _hop(f"{candidate}:{err.code}")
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
    fallback_hops_out: Optional[List[str]] = None,
) -> Tuple[str, str, str, int, float]:
    """Executes non-streaming completion on Groq, OpenRouter, or Gemini."""
    if provider in ("groq", "openrouter"):
        messages = build_openai_messages(system_prompt, history_turns, effective_user_prompt, images=images)
        raw_reply, used_model, fallbacks, llm_ms = await _complete_openai_compat(
            client,
            provider,
            api_key,
            candidates,
            messages,
            allow_fallback,
            model_cache,
            timeout_sec,
            silent_no_comment=silent_no_comment,
            max_tokens=max_tokens or 2048,
            enable_reasoning=enable_reasoning,
            fallback_hops_out=fallback_hops_out,
        )
        return raw_reply, used_model, "", fallbacks, llm_ms

    contents = build_gemini_contents(history_turns, effective_user_prompt, images=images)
    base_payload: Dict[str, Any] = {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }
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
            # Rolling -latest Gemini aliases keep hidden thinking active; give proactive turns headroom so thinking never starves text output.
            if max_tokens is not None:
                gemini_max_tokens = (
                    max(max_tokens, 1024)
                    if "latest" in candidate_model.lower()
                    else max(max_tokens, 384)
                )
            else:
                gemini_max_tokens = 4096
            payload = {
                **base_payload,
                "generationConfig": build_gemini_generation_config(
                    candidate_model,
                    max_output_tokens=gemini_max_tokens,
                    enable_reasoning=enable_reasoning,
                ),
            }
            data = await gemini_request(
                client,
                "POST",
                f"models/{candidate_model}:generateContent",
                api_key,
                payload,
                timeout_sec=req_timeout,
            )
            candidate = (data.get("candidates") or [{}])[0]
            parts = (candidate.get("content") or {}).get("parts") or []
            raw_reply = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not raw_reply:
                if not allow_fallback:
                    raise GeminiError(502, f"[MODO FIXO GEMINI • {candidate_model}] Resposta vazia.")
                mark_model_cooldown(candidate_model)
                last_err = GeminiError(502, f"[GEMINI • {candidate_model}] Resposta vazia.")
                fallback_attempts += 1
                _hop(f"{candidate_model}:empty")
                continue
            clear_model_cooldown(candidate_model)
            model_cache[api_key[-8:]] = candidate_model
            llm_ms = (time.perf_counter() - t0) * 1000.0
            return raw_reply, candidate_model, candidate_model, fallback_attempts, llm_ms
        except httpx.HTTPError as http_err:
            last_err = GeminiError(0, f"Erro de conexão (GEMINI): {type(http_err).__name__}: {http_err}")
            if allow_fallback:
                mark_model_cooldown(candidate_model)
                fallback_attempts += 1
                _hop(f"{candidate_model}:network")
                continue
            raise last_err
        except GeminiError as e:
            last_err = e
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
