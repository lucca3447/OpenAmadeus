"""Background structured-output LLM runner with Connection Registry inheritance, JSON extraction, and VRAM guard."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Dict, Generic, List, Optional, Set, Tuple, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import (
    API_BASE_GEMINI,
    API_BASE_GROQ,
    API_BASE_OPENROUTER,
    GROQ_BG_MODELS,
    OPENROUTER_DEFAULT_MODEL,
    PREFERRED_BG_GEMINI_MODELS,
)
from app.services.llm.catalog import discover_connection_models, get_candidate_ids_for_turn
from app.services.llm.codecs import apply_groq_latency_params
from app.services.llm.gemini import get_candidate_models
from app.services.llm.groq import get_groq_candidate_models
from app.services.llm.registry import (
    PRESETS_BY_ID,
    ConnectionSpec,
    ProviderTarget,
    _sanitize_error_message,
    build_target_from_connection,
    connection_health,
    infer_local_runtime,
    is_local_host_url,
    resolve_env_api_keys,
    runtime_connections,
)
from app.services.llm.targets import validate_llm_base_url
from app.services.vram_profile import vram_coordinator

T = TypeVar("T", bound=BaseModel)

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_GROQ_CHAT_URL = f"{API_BASE_GROQ}/chat/completions"
_MD_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_CLOSED_THINK_RE = re.compile(
    r"<(think|thought|reasoning|reflection|internal|scratchpad)\b[^>]*>[\s\S]*?</\1>",
    re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(think|thought|reasoning|reflection|internal|scratchpad)\b[^>]*>[\s\S]*$",
    re.IGNORECASE,
)

_GEMINI_ALLOWED_KEYS = frozenset(
    {"type", "description", "enum", "nullable", "items", "properties", "required"}
)
_GEMINI_TYPE_MAP = {
    "object": "OBJECT",
    "array": "ARRAY",
    "string": "STRING",
    "number": "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
}

_bg_client: Optional[httpx.AsyncClient] = None
_bg_client_loop: Optional[asyncio.AbstractEventLoop] = None
_bg_client_timeout: float = 0.0


@dataclass
class BackgroundResult(Generic[T]):
    """Outcome of a single complete_background() invocation."""

    data: Optional[T]
    provider: str
    model: str
    latency_ms: float
    schema_retries: int
    failovers: int
    error: Optional[str] = None
    error_code: Optional[str] = None


def _resolve_ref(ref: str, defs: Dict[str, Any]) -> Dict[str, Any]:
    if ref.startswith("#/$defs/"):
        name = ref[len("#/$defs/"):]
        return dict(defs.get(name) or {})
    if ref.startswith("#/definitions/"):
        name = ref[len("#/definitions/"):]
        return dict(defs.get(name) or {})
    return {}


def _sanitize_node(
    node: Any,
    defs: Dict[str, Any],
    seen_refs: Set[str],
) -> Dict[str, Any]:
    if not isinstance(node, dict):
        return {}

    if "$ref" in node:
        ref = str(node["$ref"])
        if ref in seen_refs:
            return {"type": "STRING"}
        resolved = _resolve_ref(ref, defs)
        merged = {**resolved, **{k: v for k, v in node.items() if k != "$ref"}}
        return _sanitize_node(merged, defs, seen_refs | {ref})

    if "allOf" in node and isinstance(node["allOf"], list) and node["allOf"]:
        merged_all: Dict[str, Any] = {}
        for part in node["allOf"]:
            if isinstance(part, dict):
                merged_all.update(part)
        for k, v in node.items():
            if k != "allOf" and k not in merged_all:
                merged_all[k] = v
        return _sanitize_node(merged_all, defs, seen_refs)

    for union_key in ("anyOf", "oneOf"):
        if union_key in node and isinstance(node[union_key], list):
            branches = [b for b in node[union_key] if isinstance(b, dict)]
            is_nullable = any(b.get("type") == "null" for b in branches)
            non_null = [b for b in branches if b.get("type") != "null"]
            chosen = dict(non_null[0]) if non_null else {"type": "string"}
            if "description" in node and "description" not in chosen:
                chosen["description"] = node["description"]
            sanitized = _sanitize_node(chosen, defs, seen_refs)
            if is_nullable:
                sanitized["nullable"] = True
            return sanitized

    out: Dict[str, Any] = {}
    raw_type = node.get("type")
    if isinstance(raw_type, str):
        mapped = _GEMINI_TYPE_MAP.get(raw_type.lower())
        if mapped:
            out["type"] = mapped

    if "type" not in out:
        if "properties" in node:
            out["type"] = "OBJECT"
        elif "items" in node:
            out["type"] = "ARRAY"
        elif "enum" in node:
            out["type"] = "STRING"

    if isinstance(node.get("description"), str) and node["description"].strip():
        out["description"] = node["description"].strip()

    if isinstance(node.get("enum"), list) and node["enum"]:
        out["enum"] = list(node["enum"])

    if node.get("nullable") is True:
        out["nullable"] = True

    if "properties" in node and isinstance(node["properties"], dict):
        props: Dict[str, Any] = {}
        for key, prop_schema in node["properties"].items():
            clean_prop = _sanitize_node(prop_schema, defs, seen_refs)
            if clean_prop:
                props[key] = clean_prop
        if props:
            out["properties"] = props
            raw_req = node.get("required")
            if isinstance(raw_req, list):
                req = [r for r in raw_req if isinstance(r, str) and r in props]
                if req:
                    out["required"] = req

    if "items" in node and isinstance(node["items"], dict):
        clean_items = _sanitize_node(node["items"], defs, seen_refs)
        if clean_items:
            out["items"] = clean_items

    return {k: v for k, v in out.items() if k in _GEMINI_ALLOWED_KEYS}


def sanitize_gemini_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Flattens Pydantic JSON Schema ($defs/$ref/anyOf/additionalProperties/title) for Gemini v1beta responseSchema."""
    if not isinstance(schema, dict):
        return {}
    defs: Dict[str, Any] = {}
    for defs_key in ("$defs", "definitions"):
        raw_defs = schema.get(defs_key)
        if isinstance(raw_defs, dict):
            defs.update(raw_defs)
    return _sanitize_node(schema, defs, set())


def _find_first_json_object(text: str) -> Optional[str]:
    decoder = json.JSONDecoder()
    pos = 0
    length = len(text)
    while pos < length:
        brace = text.find("{", pos)
        if brace == -1:
            return None
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                return text[brace:end].strip()
            pos = end
        except json.JSONDecodeError:
            pos = brace + 1
    return None


def _extract_json_payload(raw: str) -> str:
    """Strips <think>/<thought> blocks, markdown fences, and surrounding prose to isolate a JSON object."""
    text = (raw or "").strip()
    if not text:
        return ""
    text = _CLOSED_THINK_RE.sub("", text)
    text = _UNCLOSED_THINK_RE.sub("", text).strip()
    if not text:
        return ""

    for match in _FENCED_BLOCK_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        found = _find_first_json_object(inner)
        if found:
            return found

    cleaned = _MD_FENCE_RE.sub("", text).strip()
    found = _find_first_json_object(cleaned)
    return found if found is not None else cleaned


def _strip_json_fences(raw: str) -> str:
    """Backwards-compatible alias for _extract_json_payload()."""
    return _extract_json_payload(raw)


@asynccontextmanager
async def _bg_http_client(timeout_sec: float, external_client: Optional[httpx.AsyncClient] = None):
    global _bg_client, _bg_client_loop, _bg_client_timeout
    if external_client is not None:
        yield external_client
        return
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec)) as client:
            yield client
        return
    loop = asyncio.get_running_loop()
    needs_new = (
        _bg_client is None
        or _bg_client.is_closed
        or _bg_client_loop is not loop
        or abs(_bg_client_timeout - timeout_sec) > 0.1
    )
    if needs_new:
        if _bg_client is not None and not _bg_client.is_closed and _bg_client_loop is loop:
            await _bg_client.aclose()
        _bg_client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_sec))
        _bg_client_loop = loop
        _bg_client_timeout = timeout_sec
    yield _bg_client


async def aclose_background_client() -> None:
    """Closes the shared background keep-alive HTTP client during server shutdown."""
    global _bg_client, _bg_client_loop, _bg_client_timeout
    if _bg_client is not None and not _bg_client.is_closed:
        try:
            await _bg_client.aclose()
        except RuntimeError:
            pass
    _bg_client = None
    _bg_client_loop = None
    _bg_client_timeout = 0.0


def _matches_bg_pref(target: ProviderTarget, pref: str) -> bool:
    if pref == "auto":
        return True
    if pref == "local":
        return target.is_local
    if pref == "gemini":
        return target.codec == "gemini"
    return pref in (target.provider, target.dialect, target.preset_id)


def _models_for_target(target: ProviderTarget) -> List[str]:
    if target.codec == "gemini":
        override = (os.environ.get("AMADEUS_BG_GEMINI_MODEL") or "").strip()
        if override:
            return [override]
        raw = [target.default_model, runtime_connections.get_working_model(target), *PREFERRED_BG_GEMINI_MODELS]
    elif target.dialect == "groq":
        override = (os.environ.get("AMADEUS_BG_GROQ_MODEL") or "").strip()
        if override:
            return [override]
        raw = [target.default_model, runtime_connections.get_working_model(target), *GROQ_BG_MODELS]
    elif target.dialect == "openrouter":
        override = (os.environ.get("AMADEUS_BG_OPENROUTER_MODEL") or "").strip()
        if override:
            return [override]
        raw = [target.default_model, runtime_connections.get_working_model(target), OPENROUTER_DEFAULT_MODEL]
    elif target.is_local:
        override = (os.environ.get("AMADEUS_BG_LOCAL_MODEL") or "").strip()
        if override:
            return [override]
        raw = [target.default_model, runtime_connections.get_working_model(target)]
    else:
        raw = [target.default_model, runtime_connections.get_working_model(target)]

    out: List[str] = []
    seen: Set[str] = set()
    for m in raw:
        clean = (m or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _build_env_bg_targets(pref: str, has_cloud_already: bool) -> List[ProviderTarget]:
    """Builds .env-sourced background targets in Gemini -> Groq -> OpenRouter -> DeepSeek -> Mistral -> Custom -> Local order."""
    targets: List[ProviderTarget] = []
    for pid in ("gemini", "groq", "openrouter", "deepseek", "mistral"):
        preset = PRESETS_BY_ID[pid]
        for idx, key in enumerate(resolve_env_api_keys(pid)):
            spec = ConnectionSpec(
                id=f"env-bg-{pid}-{idx + 1}",
                label=preset.label,
                codec=preset.codec,
                base_url=preset.base_url,
                api_key=key,
                model="",
                enabled=True,
                preset_id=pid,
                extra_headers=dict(preset.extra_headers),
            )
            t = build_target_from_connection(spec, preset.base_url)
            if _matches_bg_pref(t, pref):
                targets.append(t)

    compat_url = (os.environ.get("OPENAI_COMPAT_BASE_URL") or "").strip()
    compat_model = (os.environ.get("OPENAI_COMPAT_MODEL") or "").strip()
    compat_key = (os.environ.get("OPENAI_COMPAT_API_KEY") or "").strip()
    if compat_url and not is_local_host_url(compat_url):
        spec = ConnectionSpec(
            id="env-bg-compat-1",
            label="Custom OpenAI-Compat",
            codec="openai",
            base_url=compat_url,
            api_key=compat_key,
            model=compat_model,
            enabled=True,
            preset_id="custom",
        )
        t = build_target_from_connection(spec, compat_url.rstrip("/"))
        if _matches_bg_pref(t, pref):
            targets.append(t)

    local_url = (os.environ.get("AMADEUS_LOCAL_LLM_URL") or "").strip()
    local_model = (
        (os.environ.get("AMADEUS_BG_LOCAL_MODEL") or "").strip()
        or (os.environ.get("AMADEUS_LOCAL_LLM_MODEL") or "").strip()
    )
    has_any_cloud = has_cloud_already or any(not t.is_local for t in targets)
    if local_url and local_model and (pref == "local" or (pref == "auto" and not has_any_cloud)):
        rt = infer_local_runtime(local_url) if is_local_host_url(local_url) else "custom"
        pid = rt if rt in ("ollama", "lmstudio", "llamacpp") else "custom"
        spec = ConnectionSpec(
            id="env-bg-local-1",
            label=PRESETS_BY_ID[pid].label,
            codec="openai",
            base_url=local_url,
            api_key=compat_key,
            model=local_model,
            enabled=True,
            preset_id=pid,
        )
        t = build_target_from_connection(spec, local_url.rstrip("/"))
        if _matches_bg_pref(t, pref):
            targets.append(t)

    return targets


def _build_bg_targets() -> List[Tuple[ProviderTarget, List[str]]]:
    pref = (os.environ.get("AMADEUS_BG_PROVIDER") or "auto").strip().lower()
    if pref == "off":
        return []

    all_ui_targets = runtime_connections.get_targets()
    cog_id = (
        runtime_connections.get_cognitive_connection_id()
        or (os.environ.get("AMADEUS_BG_CONNECTION_ID") or "").strip()
        or None
    )
    pinned_cognitive: List[ProviderTarget] = [
        t for t in all_ui_targets if cog_id and t.connection_id == cog_id
    ]

    ui_targets = [t for t in all_ui_targets if _matches_bg_pref(t, pref)]
    ui_cloud = [t for t in ui_targets if not t.is_local]
    ui_local = [t for t in ui_targets if t.is_local]
    env_targets = _build_env_bg_targets(pref, has_cloud_already=bool(ui_cloud))

    # Dedicated cognitive slot takes priority when explicitly configured; remaining chain serves as fallback.
    env_cloud = [t for t in env_targets if not t.is_local]
    env_local = [t for t in env_targets if t.is_local]
    if pref == "local":
        ordered = pinned_cognitive + ui_local + env_local
    else:
        ordered = pinned_cognitive + ui_cloud + env_cloud + ui_local + env_local

    deduped: List[ProviderTarget] = []
    seen: Set[Tuple[str, str, str]] = set()
    for t in ordered:
        key = (t.codec, t.base_url.rstrip("/"), t.api_key)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(t)

    if len(deduped) > 1:
        healthy = [t for t in deduped if not connection_health.is_degraded(t.cooldown_key, t.provider)]
        degraded = [t for t in deduped if connection_health.is_degraded(t.cooldown_key, t.provider)]
        deduped = healthy + degraded

    return [(t, _models_for_target(t)) for t in deduped]


def get_active_bg_target_count() -> int:
    """Returns count of currently resolvable background LLM targets (runtime UI + .env)."""
    return len(_build_bg_targets())


def has_cloud_bg_target() -> bool:
    """Returns True when at least one non-local background LLM target is configured."""
    return any(not target.is_local for target, _models in _build_bg_targets())


def _build_candidates() -> List[Tuple[str, str, str]]:
    """Compatibility adapter returning (provider, key_or_url_token, model) tuples."""
    out: List[Tuple[str, str, str]] = []
    for target, models in _build_bg_targets():
        key_val = f"{target.base_url}|{target.api_key}" if target.is_local else target.api_key
        for model in models:
            out.append((target.provider, key_val, model))
    return out


async def _discover_bg_fallback_models(
    http_client: httpx.AsyncClient,
    target: ProviderTarget,
    tried: Set[str],
) -> List[str]:
    try:
        if target.codec == "gemini":
            discovered = await get_candidate_models(http_client, target.api_key, {})
            extra = [m for m in discovered if m not in tried]
            extra.sort(key=lambda m: ("lite" not in m, "flash" not in m))
            return extra[:2]
        if target.dialect == "groq":
            discovered = await get_groq_candidate_models(http_client, target.api_key)
            extra = [
                m
                for m in discovered
                if m not in tried
                and not re.search(r"orpheus|safeguard|prompt-guard", m, re.IGNORECASE)
            ]
            extra.sort(key=lambda m: ("20b" not in m and "8b" not in m, "27b" not in m))
            return extra[:2]
        disc = await discover_connection_models(
            http_client,
            target,
            timeout_sec=4.0 if target.is_local else 8.0,
        )
        cands = get_candidate_ids_for_turn(disc, target)
        return [m for m in cands if m not in tried][:2]
    except Exception:
        return []


async def _call_gemini(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    system_prompt: str,
    contents: List[Dict[str, Any]],
    gemini_schema: Dict[str, Any],
    timeout_sec: float,
    *,
    base_url: str = API_BASE_GEMINI,
    max_tokens: int = 2048,
) -> Tuple[int, str, str]:
    url = f"{(base_url or API_BASE_GEMINI).rstrip('/')}/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": max(256, int(max_tokens)),
            "responseMimeType": "application/json",
            "responseSchema": gemini_schema,
        },
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    res = await client.post(url, headers=headers, json=payload, timeout=timeout_sec)
    if res.status_code != 200:
        return res.status_code, "", res.text[:300]

    try:
        data = res.json()
    except ValueError:
        return 502, "", "Invalid JSON response"
    parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
    text = "".join(
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and not p.get("thought")
    )
    return 200, text, ""


async def _call_openai_compat_bg(
    client: httpx.AsyncClient,
    target: ProviderTarget,
    model: str,
    messages: List[Dict[str, str]],
    timeout_sec: float,
    *,
    max_tokens: int = 2048,
) -> Tuple[int, str, str]:
    base_url = target.base_url.rstrip("/")
    if target.is_local or not base_url.startswith("https://"):
        validated_url, err = await validate_llm_base_url(base_url, codec="openai")
        if not validated_url:
            return 400, "", err or "LLM URL rejected by SSRF guard"
        base_url = validated_url.rstrip("/")

    url = f"{base_url}/chat/completions"
    headers: Dict[str, str] = {"Content-Type": "application/json", **target.extra_headers}
    if target.api_key:
        headers["Authorization"] = f"Bearer {target.api_key}"

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max(256, int(max_tokens)),
        "response_format": {"type": "json_object"},
    }
    if target.dialect == "groq":
        apply_groq_latency_params(payload, model, enable_reasoning=False)
    elif target.dialect == "openrouter":
        payload["include_reasoning"] = False
    elif target.dialect == "ollama":
        payload["think"] = False

    res = await client.post(url, headers=headers, json=payload, timeout=timeout_sec)
    if res.status_code == 400:
        # Some OpenAI-compat/local/reasoning models reject response_format or dialect reasoning flags; retry plain.
        retry_payload = {
            k: v
            for k, v in payload.items()
            if k not in ("response_format", "reasoning_effort", "include_reasoning", "think")
        }
        if retry_payload != payload:
            res = await client.post(url, headers=headers, json=retry_payload, timeout=timeout_sec)
    if res.status_code != 200:
        return res.status_code, "", res.text[:300]

    try:
        data = res.json()
    except ValueError:
        return 502, "", "Invalid JSON response"
    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    return 200, str(content), ""


async def complete_background(
    prompt: str,
    response_model: Type[T],
    *,
    system_prompt: str = "",
    timeout_sec: float = 15.0,
    max_retries: int = 1,
    max_tokens: int = 2048,
    client: Optional[httpx.AsyncClient] = None,
) -> BackgroundResult[T]:
    """Executes a low-priority structured-output call with validation retry, provider failover, and VRAM guard."""
    t0 = time.perf_counter()
    target_entries = _build_bg_targets()
    if not target_entries:
        return BackgroundResult(
            data=None,
            provider="offline",
            model="",
            latency_ms=0.0,
            schema_retries=0,
            failovers=0,
            error="no_bg_provider",
            error_code="no_bg_provider",
        )

    raw_schema = response_model.model_json_schema()
    gemini_schema = sanitize_gemini_schema(raw_schema)
    compact_schema_str = json.dumps(gemini_schema, ensure_ascii=False, separators=(",", ":"))
    openai_system = (
        f"{system_prompt}\n\n" if system_prompt else ""
    ) + f"Return ONLY a valid JSON object matching this schema:\n{compact_schema_str}"

    schema_retries = 0
    failovers = 0
    last_error = "unknown"
    last_error_code = "unknown"
    last_provider = target_entries[0][0].provider
    last_model = target_entries[0][1][0] if target_entries[0][1] else ""
    vram_deferred_only = True
    attempted_any = False

    async with _bg_http_client(timeout_sec, client) as http_client:
        for t_idx, (target, initial_models) in enumerate(target_entries):
            if target.is_local:
                vram_dec = vram_coordinator.evaluate()
                if vram_dec.game_mode_active:
                    last_provider = target.provider
                    last_model = initial_models[0] if initial_models else ""
                    last_error = "Local background consolidation deferred during fullscreen game mode."
                    last_error_code = "vram_guard_game_mode"
                    continue

            vram_deferred_only = False
            models = list(initial_models)
            tried_models: Set[str] = set()
            discovered_fallback = False

            if not models:
                discovered_fallback = True
                models = await _discover_bg_fallback_models(http_client, target, tried_models)
                if not models:
                    last_provider = target.provider
                    last_model = ""
                    last_error = f"{target.provider}: no models available for background consolidation"
                    last_error_code = "no_models"
                    if t_idx + 1 < len(target_entries):
                        failovers += 1
                    continue

            if attempted_any:
                failovers += 1
            attempted_any = True

            m_idx = 0
            while m_idx < len(models):
                model = models[m_idx]
                tried_models.add(model)
                last_provider = target.provider
                last_model = model

                if target.is_local:
                    await vram_coordinator.prepare_for_local_llm(
                        model=model,
                        base_url=target.base_url,
                    )

                gemini_contents: List[Dict[str, Any]] = [
                    {"role": "user", "parts": [{"text": prompt}]}
                ]
                openai_messages: List[Dict[str, str]] = [
                    {"role": "system", "content": openai_system},
                    {"role": "user", "content": prompt},
                ]

                http_failed_code: Optional[int] = None
                schema_exhausted = False
                eff_timeout = max(timeout_sec, 30.0) if target.is_local else timeout_sec

                for attempt in range(max_retries + 1):
                    try:
                        if target.codec == "gemini":
                            status, raw_text, err_body = await _call_gemini(
                                http_client,
                                target.api_key,
                                model,
                                system_prompt,
                                gemini_contents,
                                gemini_schema,
                                eff_timeout,
                                base_url=target.base_url,
                                max_tokens=max_tokens,
                            )
                        else:
                            status, raw_text, err_body = await _call_openai_compat_bg(
                                http_client,
                                target,
                                model,
                                openai_messages,
                                eff_timeout,
                                max_tokens=max_tokens,
                            )
                    except Exception as exc:
                        last_error = _sanitize_error_message(f"{target.provider}:{model} request error: {exc}")
                        last_error_code = "request_error"
                        http_failed_code = 0
                        break

                    if status != 200:
                        last_error = _sanitize_error_message(f"{target.provider}:{model} HTTP {status}: {err_body}")
                        last_error_code = f"http_{status}"
                        http_failed_code = status
                        break

                    cleaned = _extract_json_payload(raw_text)
                    try:
                        parsed = response_model.model_validate_json(cleaned)
                        runtime_connections.record_working_model(target, model)
                        return BackgroundResult(
                            data=parsed,
                            provider=target.provider,
                            model=model,
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                            schema_retries=schema_retries,
                            failovers=failovers,
                        )
                    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                        err_summary = str(exc).replace("\n", " ")[:280]
                        last_error = _sanitize_error_message(
                            f"{target.provider}:{model} schema validation failed: {err_summary}"
                        )
                        last_error_code = "schema_validation_failed"
                        if attempt < max_retries:
                            schema_retries += 1
                            feedback = (
                                f"Your previous JSON failed validation ({err_summary}). "
                                "Return ONLY corrected valid JSON matching the required schema."
                            )
                            if target.codec == "gemini":
                                gemini_contents.append({"role": "model", "parts": [{"text": cleaned or "{}"}]})
                                gemini_contents.append({"role": "user", "parts": [{"text": feedback}]})
                            else:
                                openai_messages.append({"role": "assistant", "content": cleaned or "{}"})
                                openai_messages.append({"role": "user", "content": feedback})
                        else:
                            schema_exhausted = True

                # On quota/network/server failures or schema exhaustion, jump straight to next target.
                if (http_failed_code is not None and http_failed_code not in (400, 404)) or schema_exhausted:
                    break

                # On model-specific 400/404, try remaining models or discover fallbacks on this target.
                if http_failed_code in (400, 404) and not discovered_fallback and m_idx + 1 >= len(models):
                    discovered_fallback = True
                    extra_models = await _discover_bg_fallback_models(http_client, target, tried_models)
                    models.extend(extra_models)

                if m_idx + 1 < len(models):
                    failovers += 1
                m_idx += 1

    if vram_deferred_only and not attempted_any:
        return BackgroundResult(
            data=None,
            provider="offline",
            model=last_model,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            schema_retries=schema_retries,
            failovers=failovers,
            error=last_error,
            error_code=last_error_code,
        )

    return BackgroundResult(
        data=None,
        provider=last_provider,
        model=last_model,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        schema_retries=schema_retries,
        failovers=failovers,
        error=last_error,
        error_code=last_error_code,
    )
