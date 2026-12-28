import re
import time
from typing import Any, List, Dict, Optional, Tuple
import httpx
from app.core.config import API_BASE_GEMINI, PREFERRED_GEMINI_MODELS

MODEL_LIST_TTL_SEC = 600.0
MODEL_COOLDOWN_SEC = 180.0
PROVIDER_COOLDOWN_SEC = 120.0
_gemini_usable_cache: Dict[str, Tuple[float, List[str]]] = {}
_model_cooldown_until: Dict[str, float] = {}
_provider_cooldown_until: Dict[str, float] = {}
# RAM cache of runtime-discovered parameter incompatibilities keyed by (provider, model_id_lower)
_model_param_compat: Dict[Tuple[str, str], Dict[str, Any]] = {}

VALID_REASONING_LEVELS = ("auto", "off", "low", "medium", "high")


def clear_gemini_model_cache() -> None:
    _gemini_usable_cache.clear()
    _model_cooldown_until.clear()
    _provider_cooldown_until.clear()
    _model_param_compat.clear()
    try:
        from app.services.llm.catalog import clear_discovery_cache
        from app.services.llm.registry import connection_health
        clear_discovery_cache()
        connection_health.clear()
    except Exception:
        pass


def normalize_reasoning_level(level: Optional[str]) -> str:
    clean = str(level or "auto").strip().lower()
    return clean if clean in VALID_REASONING_LEVELS else "auto"


def resolve_reasoning_level(
    target_level: Optional[str] = None,
    request_level: Optional[str] = None,
    enable_reasoning: bool = False,
) -> str:
    """Resolves per-connection > per-request > legacy enableReasoning intent."""
    t_lvl = normalize_reasoning_level(target_level)
    if t_lvl != "auto":
        return t_lvl
    r_lvl = normalize_reasoning_level(request_level)
    if r_lvl != "auto":
        return r_lvl
    return "medium" if enable_reasoning else "auto"


def get_model_param_compat(provider: str, model: str) -> Dict[str, Any]:
    key = ((provider or "gemini").strip().lower(), (model or "").strip().lower())
    entry = _model_param_compat.get(key)
    return dict(entry) if entry else {}


def record_model_param_compat(provider: str, model: str, **updates: Any) -> Dict[str, Any]:
    key = ((provider or "gemini").strip().lower(), (model or "").strip().lower())
    entry = _model_param_compat.setdefault(key, {})
    entry.update(updates)
    return dict(entry)


def classify_param_400_error(code: int, message: str) -> Optional[str]:
    """Classifies HTTP 400 parameter-incompatibility errors eligible for silent auto-downgrade."""
    if code != 400:
        return None
    low = (message or "").lower()
    if "api key" in low or "api_key" in low:
        return None
    if any(tok in low for tok in ("media_resolution", "mediaresolution", "media resolution")):
        return "media_resolution"
    if any(tok in low for tok in ("thinkinglevel", "thinking_level", "thinking level")):
        return "thinking_level"
    if any(tok in low for tok in ("thinkingbudget", "thinking_budget", "thinking budget")):
        return "thinking_budget"
    if any(tok in low for tok in ("includethoughts", "include_thoughts", "include thoughts")):
        return "thinking"
    if any(tok in low for tok in ("reasoning_effort", "reasoning effort", "include_reasoning")):
        return "reasoning_effort"
    if any(tok in low for tok in ("thinkingconfig", "thinking_config", "thinking is not", "think")):
        if "not supported" in low or "not enabled" in low or "unknown" in low or "invalid" in low or "cannot" in low or "thinking" in low:
            return "thinking"
    return None


def next_thinking_level_downgrade(current: Optional[str]) -> Optional[str]:
    """Silent downgrade ladder: MINIMAL -> LOW -> None (omit); HIGH -> MEDIUM -> LOW -> None."""
    lvl = (current or "").strip().upper()
    if lvl == "MINIMAL":
        return "LOW"
    if lvl == "HIGH":
        return "MEDIUM"
    if lvl == "MEDIUM":
        return "LOW"
    return None


def mark_model_cooldown(model: str, ttl_sec: float = MODEL_COOLDOWN_SEC) -> None:
    if model:
        _model_cooldown_until[model] = time.monotonic() + ttl_sec


def clear_model_cooldown(model: str) -> None:
    if model:
        _model_cooldown_until.pop(model, None)


def is_model_cooled(model: str) -> bool:
    if not model:
        return False
    exp = _model_cooldown_until.get(model)
    if exp is None:
        return False
    if exp <= time.monotonic():
        _model_cooldown_until.pop(model, None)
        return False
    return True


def mark_provider_cooldown(provider: str, ttl_sec: float = PROVIDER_COOLDOWN_SEC) -> None:
    if provider:
        _provider_cooldown_until[provider] = time.monotonic() + ttl_sec


def clear_provider_cooldown(provider: str) -> None:
    if provider:
        _provider_cooldown_until.pop(provider, None)


def is_provider_cooled(provider: str) -> bool:
    if not provider:
        return False
    exp = _provider_cooldown_until.get(provider)
    if exp is None:
        return False
    if exp <= time.monotonic():
        _provider_cooldown_until.pop(provider, None)
        return False
    return True


def is_target_cooled(provider: str, cooldown_key: str = "") -> bool:
    """Checks both per-key/target cooldown and legacy provider-wide cooldown."""
    if cooldown_key and is_provider_cooled(cooldown_key):
        return True
    return is_provider_cooled(provider)


def get_active_cooldowns() -> Dict[str, Any]:
    """Returns non-sensitive telemetry of active model/target cooldowns (seconds remaining)."""
    now = time.monotonic()
    models = {m: round(exp - now, 1) for m, exp in list(_model_cooldown_until.items()) if exp > now}
    providers = {p: round(exp - now, 1) for p, exp in list(_provider_cooldown_until.items()) if exp > now}
    return {"models": models, "providers": providers}


def partition_cooled_models(candidates: List[str]) -> List[str]:
    """Moves models currently in failure cooldown to the tail so healthy models try first."""
    if not _model_cooldown_until or len(candidates) <= 1:
        return candidates
    now = time.monotonic()
    healthy: List[str] = []
    cooled: List[str] = []
    for m in candidates:
        exp = _model_cooldown_until.get(m)
        if exp is not None and exp > now:
            cooled.append(m)
        else:
            if exp is not None:
                _model_cooldown_until.pop(m, None)
            healthy.append(m)
    return healthy + cooled


def build_gemini_generation_config(
    model: str = "",
    *,
    temperature: float = 0.85,
    max_output_tokens: int = 4096,
    enable_reasoning: bool = False,
    reasoning_level: str = "auto",
    provider: str = "gemini",
    thinking_level_override: Optional[str] = None,
    omit_thinking_override: bool = False,
) -> Dict[str, Any]:
    # Active Gemini aliases (flash-latest / 3.x) reject presence/frequency penalties with HTTP 400.
    cfg: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    low = (model or "").lower()
    if not low or "latest" in low:
        return cfg

    compat = get_model_param_compat(provider, low)
    if omit_thinking_override or compat.get("omit_thinking_config"):
        return cfg

    if thinking_level_override is not None:
        cfg["thinkingConfig"] = {"thinkingLevel": thinking_level_override}
        return cfg

    req_level = normalize_reasoning_level(reasoning_level)
    is_pro = "pro" in low

    if re.search(r"gemini-2\.5", low):
        if compat.get("omit_thinking_budget"):
            return cfg
        if req_level == "off" or (req_level == "auto" and not enable_reasoning):
            if not is_pro:
                cfg["thinkingConfig"] = {"thinkingBudget": 0}
        elif req_level == "low":
            cfg["thinkingConfig"] = {"thinkingBudget": 1024}
        elif req_level == "medium":
            cfg["thinkingConfig"] = {"thinkingBudget": 4096}
        elif req_level == "high":
            cfg["thinkingConfig"] = {"thinkingBudget": 8192}
        return cfg

    if re.search(r"gemini-3(?:\.\d+)?", low):
        chosen: Optional[str] = None
        if req_level == "off":
            chosen = "LOW" if is_pro else "MINIMAL"
        elif req_level == "auto" and not enable_reasoning:
            if not is_pro:
                # Gemini 3.0/3.1 Flash supports MINIMAL; newer 3.x Flash models start at LOW.
                if re.search(r"gemini-3(?:\.[01])?-flash", low):
                    chosen = "MINIMAL"
                elif "flash" in low:
                    chosen = "LOW"
        elif req_level in ("low", "medium", "high"):
            chosen = req_level.upper()

        if chosen:
            if chosen == "MINIMAL" and compat.get("min_thinking_level") == "LOW":
                chosen = "LOW"
            max_cap = compat.get("max_thinking_level")
            order = ("MINIMAL", "LOW", "MEDIUM", "HIGH")
            if max_cap in order and chosen in order and order.index(chosen) > order.index(max_cap):
                chosen = max_cap
            cfg["thinkingConfig"] = {"thinkingLevel": chosen}

    return cfg


def is_gemini_retryable_400(code: int, message: str) -> bool:
    if code != 400:
        return False
    low = (message or "").lower()
    if "api key" in low or "api_key" in low:
        return False
    return any(
        tok in low
        for tok in (
            "penalty is not enabled",
            "not enabled for this model",
            "not supported for this model",
            "not supported",
            "is not found",
            "thinkingconfig",
            "thinking_config",
            "includethoughts",
            "include_thoughts",
            "include thoughts",
            "thinking_budget",
            "thinking budget",
            "thinkinglevel",
            "thinking_level",
            "thinking level",
            "thinking is not",
            "media_resolution",
            "mediaresolution",
            "media resolution",
            "reasoning_effort",
            "reasoning effort",
        )
    )

class GeminiError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"Gemini API error {code}: {message}")
        self.code = code
        self.message = message

def score_model(name: str) -> float:
    match = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    version = float(match.group(1)) if match else 0.0
    score = version * 100
    if "lite" in name:
        score -= 30
    if "preview" in name or "exp" in name:
        score -= 10
    return score

async def gemini_request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    api_key: str,
    body: Optional[dict] = None,
    timeout_sec: float = 30.0,
) -> dict:
    url = f"{API_BASE_GEMINI}/{path}"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    try:
        res = await client.request(method, url, headers=headers, json=body, timeout=timeout_sec)
    except Exception as e:
        detail = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        raise GeminiError(0, f"Sem conexão com a Google: {detail}")

    if res.status_code != 200:
        data: Dict[str, Any] = {}
        if res.headers.get("content-type", "").startswith("application/json"):
            try:
                parsed = res.json()
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                data = {}
        msg = (data.get("error") or {}).get("message") or res.text or "Erro desconhecido"
        raise GeminiError(res.status_code, msg)

    try:
        return res.json()
    except ValueError as exc:
        raise GeminiError(502, f"Resposta JSON inválida do Gemini: {exc}") from exc

async def get_candidate_models(client: httpx.AsyncClient, api_key: str, model_cache: Dict[str, str], force: bool = False) -> List[str]:
    fp = api_key[-8:]
    now = time.monotonic()
    usable: Optional[List[str]] = None
    if not force and fp in _gemini_usable_cache:
        cached_at, cached_usable = _gemini_usable_cache[fp]
        if now - cached_at < MODEL_LIST_TTL_SEC:
            usable = list(cached_usable)

    if usable is None:
        data = await gemini_request(client, "GET", "models?pageSize=1000", api_key)
        usable = [
            m["name"].replace("models/", "")
            for m in data.get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])
            and m["name"].replace("models/", "").startswith("gemini")
            and not re.search(r"tts|image|audio|live|embedding", m["name"])
        ]
        if usable:
            _gemini_usable_cache[fp] = (now, list(usable))

    if not usable:
        raise GeminiError(404, "Nenhum modelo de chat disponível para esta chave.")

    candidates: List[str] = []
    if not force and fp in model_cache and model_cache[fp] in usable:
        candidates.append(model_cache[fp])

    for pref in PREFERRED_GEMINI_MODELS:
        if pref in usable and pref not in candidates:
            candidates.append(pref)

    flash_models = [m for m in usable if "flash" in m and m not in candidates]
    flash_models.sort(key=score_model, reverse=True)
    candidates.extend(flash_models)

    remaining = [m for m in usable if m not in candidates]
    remaining.sort(key=score_model, reverse=True)
    candidates.extend(remaining)

    return candidates
