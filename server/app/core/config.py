import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dotenv import load_dotenv

from app.core.ssrf import validate_ssrf_url

logger = logging.getLogger(__name__)

# Base Directories
CORE_DIR = Path(__file__).resolve().parent
APP_DIR = CORE_DIR.parent
SERVER_DIR = APP_DIR.parent
REPO_ROOT = SERVER_DIR.parent
load_dotenv(SERVER_DIR / ".env")

DATA_DIR = Path((os.environ.get("AMADEUS_DATA_DIR") or "").strip() or str(SERVER_DIR / "data"))
SPRITES_DIR = DATA_DIR / "sprites"
VRM_AVATARS_DIR = DATA_DIR / "avatars" / "vrm"
LIVE2D_AVATARS_DIR = DATA_DIR / "avatars" / "live2d"
PUBLIC_SPRITES_DIR = REPO_ROOT / "public" / "assets" / "sprites"
PERSONAS_DIR = SERVER_DIR / "personas"
CUSTOM_PERSONAS_DIR = DATA_DIR / "personas"
TRAINING_DIR = SERVER_DIR / "training"
RUNTIME_DIR = Path((os.environ.get("AMADEUS_RUNTIME_DIR") or "").strip() or str(SERVER_DIR))
STORAGE_CONFIG_PATH = DATA_DIR / "storage_config.json"


def _read_storage_config() -> dict:
    try:
        if STORAGE_CONFIG_PATH.is_file():
            data = json.loads(STORAGE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def get_weights_dir() -> Path:
    """Resolves weights directory: AMADEUS_WEIGHTS_DIR > storage_config.json > DATA_DIR/weights (desktop) > server/weights."""
    env_dir = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    cfg_dir = str(_read_storage_config().get("weights_dir") or "").strip()
    if cfg_dir:
        return Path(cfg_dir)
    if os.environ.get("AMADEUS_DESKTOP", "0").strip().lower() in ("1", "true", "yes") and (
        os.environ.get("AMADEUS_DATA_DIR") or ""
    ).strip():
        return DATA_DIR / "weights"
    return SERVER_DIR / "weights"


def get_weights_search_roots() -> List[Path]:
    """Returns deduplicated roots to search for local model weights (active dir first, legacy fallback second)."""
    active = get_weights_dir()
    legacy = SERVER_DIR / "weights"
    roots: List[Path] = [active]
    try:
        if active.resolve() != legacy.resolve():
            roots.append(legacy)
    except OSError:
        if active != legacy:
            roots.append(legacy)
    return roots


def set_weights_dir(new_dir: Path) -> Path:
    """Persists a custom weights_dir into storage_config.json and updates runtime WEIGHTS_DIR."""
    global WEIGHTS_DIR
    resolved = new_dir.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    cfg = _read_storage_config()
    cfg["weights_dir"] = str(resolved)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    WEIGHTS_DIR = resolved
    return resolved


def validate_hf_mirror_endpoint(raw_url: Optional[str]) -> str:
    """Validates an optional Hugging Face mirror URL (fail-closed HTTPS + SSRF, no query/fragment)."""
    if not isinstance(raw_url, str):
        raise ValueError("HF_ENDPOINT mirror must be a valid https:// URL.")
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("HF_ENDPOINT mirror URL cannot be empty.")
    if not cleaned.lower().startswith("https://"):
        raise ValueError("HF_ENDPOINT mirror must use https://.")
    if "?" in cleaned or "#" in cleaned:
        raise ValueError("HF_ENDPOINT mirror cannot include query parameters or fragments.")
    ok, safe_mirror = validate_ssrf_url(
        cleaned,
        allow_http_local=False,
        allow_local_bridge=False,
    )
    if not ok:
        raise ValueError(f"HF_ENDPOINT blocked by SSRF policy: {safe_mirror}")
    return safe_mirror.rstrip("/")


def get_hf_endpoint_info() -> Tuple[Optional[str], str]:
    """Resolves HF mirror with fail-closed validation on read: env HF_ENDPOINT > storage_config.json > default."""
    env_raw = (os.environ.get("HF_ENDPOINT") or "").strip()
    if env_raw:
        try:
            return validate_hf_mirror_endpoint(env_raw), "env"
        except ValueError as exc:
            logger.warning("Ignoring invalid HF_ENDPOINT environment variable (%s).", exc)
            return None, "env_invalid"

    cfg_raw = _read_storage_config().get("hf_endpoint")
    if isinstance(cfg_raw, str) and cfg_raw.strip():
        try:
            return validate_hf_mirror_endpoint(cfg_raw), "config"
        except ValueError as exc:
            logger.warning("Ignoring unsafe hf_endpoint in storage_config.json (%s).", exc)
            return None, "default"
    return None, "default"


def get_hf_endpoint() -> Optional[str]:
    """Returns the active validated HTTPS Hugging Face mirror endpoint, or None for official huggingface.co."""
    endpoint, _ = get_hf_endpoint_info()
    return endpoint


def set_hf_endpoint(raw_url: Optional[str]) -> Optional[str]:
    """Validates and persists hf_endpoint in storage_config.json (or clears it when empty/None)."""
    cfg = _read_storage_config()
    if raw_url is None or (isinstance(raw_url, str) and not raw_url.strip()):
        cfg.pop("hf_endpoint", None)
        if STORAGE_CONFIG_PATH.is_file() or cfg:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            STORAGE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        return None

    normalized = validate_hf_mirror_endpoint(raw_url)
    cfg["hf_endpoint"] = normalized
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return normalized


WEIGHTS_DIR = get_weights_dir()

# Runtime Database Paths
SQLITE_PATH = DATA_DIR / "amadeus.db"
# Legacy ChromaDB directory (read-only one-time migration source; never written to in v0.7.1+)
CHROMA_DIR = DATA_DIR / "memory_db"
EMBEDDING_DIM: int = 384
DEFAULT_EMBEDDING_MODEL_ID: str = "all-minilm-l6-v2"
MULTILINGUAL_E5_MODEL_ID: str = "multilingual-e5-small-int8"
QWEN3_EMBEDDING_06B_MODEL_ID: str = "qwen3-embedding-0.6b"
QWEN3_EMBEDDING_4B_MODEL_ID: str = "qwen3-embedding-4b"
QWEN3_EMBEDDING_DIM: int = 1024
EMBEDDING_DIM_BY_MODEL: Dict[str, int] = {
    DEFAULT_EMBEDDING_MODEL_ID: EMBEDDING_DIM,
    MULTILINGUAL_E5_MODEL_ID: EMBEDDING_DIM,
    QWEN3_EMBEDDING_06B_MODEL_ID: QWEN3_EMBEDDING_DIM,
    QWEN3_EMBEDDING_4B_MODEL_ID: QWEN3_EMBEDDING_DIM,
}
# Qwen3-Embedding distance thresholds are NOT guessed; run server/scripts/calibrate_qwen3_embedding.py on a real GPU
# before setting calibrated values. Until calibrated, conservative fallbacks apply.
QWEN3_EMBEDDING_CALIBRATED: bool = False
CONSERVATIVE_UNKN_UPSERT_MAX_DISTANCE: float = 0.25
FTS_TRIGRAM_SCHEMA_VERSION: str = "1"
MEMORY_GRAPH_SCHEMA_VERSION: str = "3"
VALID_MEMORY_TYPES: Tuple[str, ...] = ("semantic", "episodic", "procedural", "opinion")
VALID_CLOSURE_STATES: Tuple[str, ...] = ("open", "closed", "sensitive_ask_first")
VALID_LIFE_DOMAINS: Tuple[str, ...] = (
    "work_code",
    "personal_emotions",
    "hobbies_media",
    "relationships",
    "routine_health",
    "general",
)
MAX_ENTITY_TAGS_PER_MEMORY: int = 6
MAX_CORRECTIVE_CONTEXT_CHARS: int = 160
ENTITY_TAG_STOPWORDS: frozenset = frozenset({
    "user",
    "operator",
    "operador",
    "usuario",
    "assistant",
    "persona",
    "general",
    "geral",
    "life",
    "work",
    "trabalho",
    "chat",
    "conversation",
    "conversa",
    "memory",
    "memoria",
    "fact",
    "fato",
    "ユーザー",
    "オペレーター",
    "用户",
    "操作者",
})
VALID_EDGE_REL_TYPES: Tuple[str, ...] = (
    "supports",
    "contradicts",
    "caused_by",
    "same_entity",
    "temporal_next",
)
PPR_DAMPING: float = 0.85
PPR_ITERATIONS: int = 15
FLASHBULB_INTENSITY_THRESHOLD: float = 0.8
FLASHBULB_STRENGTH_MULT: float = 2.0
FLASHBULB_STABILITY_MULT: float = 5.0

# Vector Retrieval Distance Thresholds (L2 squared parity with sqlite-vec dist**2; lower = closer)
MEMORY_MAX_DISTANCE: float = 1.00
EXEMPLAR_MAX_DISTANCE: float = 0.65
UPSERT_MAX_DISTANCE: float = 0.75
# Per-model calibrated squared-L2 cutoffs (E5-small cosine similarities are tightly compressed ~0.76-0.96).
MEMORY_MAX_DISTANCE_BY_MODEL: Dict[str, float] = {
    DEFAULT_EMBEDDING_MODEL_ID: MEMORY_MAX_DISTANCE,
    MULTILINGUAL_E5_MODEL_ID: 0.48,
}
EXEMPLAR_MAX_DISTANCE_BY_MODEL: Dict[str, float] = {
    DEFAULT_EMBEDDING_MODEL_ID: EXEMPLAR_MAX_DISTANCE,
    MULTILINGUAL_E5_MODEL_ID: 0.42,
}
UPSERT_MAX_DISTANCE_BY_MODEL: Dict[str, float] = {
    DEFAULT_EMBEDDING_MODEL_ID: UPSERT_MAX_DISTANCE,
    MULTILINGUAL_E5_MODEL_ID: 0.22,
}
# Hard cap on learned belief expirations per background consolidation cycle.
MAX_CONTRADICTIONS_PER_CYCLE: int = 4

# Hybrid Retrieval (FTS5 + Vector RRF) & Belief Activation (v0.4.0)
RRF_K: int = 60
FTS_STANDALONE_BM25_MAX: float = -0.8
BELIEF_HALF_LIFE_DAYS: float = 30.0
GRAPH_RECALL_TIMEOUT_SEC: float = float(os.environ.get("AMADEUS_GRAPH_TIMEOUT_SEC") or "0.35")

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
SPRITES_DIR.mkdir(parents=True, exist_ok=True)
VRM_AVATARS_DIR.mkdir(parents=True, exist_ok=True)
LIVE2D_AVATARS_DIR.mkdir(parents=True, exist_ok=True)
CUSTOM_PERSONAS_DIR.mkdir(parents=True, exist_ok=True)
for _readonly_dir in (PERSONAS_DIR, TRAINING_DIR):
    try:
        _readonly_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Install directory may be read-only (e.g. Program Files) when packaged
        pass
try:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    # Custom weights drive may be temporarily unmounted; created lazily when accessed.
    pass

# System Meta
APP_TITLE = "Amadeus System Core API"
APP_VERSION = "0.10.0"
APP_DESCRIPTION = "Cognitive memory with unified SQLite WAL + FTS5 + sqlite-vec, persona simulation, and neural speech synthesis for Amadeus."

# LLM Config
API_BASE_GEMINI = "https://generativelanguage.googleapis.com/v1beta"
API_BASE_GROQ = "https://api.groq.com/openai/v1"
API_BASE_OPENROUTER = "https://openrouter.ai/api/v1"
API_BASE_DEEPSEEK = "https://api.deepseek.com/v1"
API_BASE_MISTRAL = "https://api.mistral.ai/v1"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234/v1"
DEFAULT_LLAMACPP_URL = "http://127.0.0.1:8080/v1"
OPENROUTER_DEFAULT_MODEL = "openrouter/free"
MAX_HISTORY_MESSAGES = 20
LLM_STREAM_FIRST_TOKEN_TIMEOUT_SEC: float = float(os.environ.get("AMADEUS_LLM_TTFT_TIMEOUT_SEC") or "8.0")
LLM_LOCAL_TTFT_TIMEOUT_SEC: float = float(os.environ.get("AMADEUS_LOCAL_LLM_TTFT_TIMEOUT_SEC") or "15.0")
LLM_LOCAL_LAST_CANDIDATE_TIMEOUT_SEC: float = float(os.environ.get("AMADEUS_LOCAL_LLM_LAST_TIMEOUT_SEC") or "30.0")
LLM_MAX_CANDIDATES_PER_PROVIDER: int = max(1, int(os.environ.get("AMADEUS_LLM_MAX_CANDIDATES") or "4"))

# Emergency last-resort fallback lists (used ONLY when live /models discovery fails transiently)
PREFERRED_GEMINI_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]

OPENROUTER_FREE_MODELS: List[str] = [
    OPENROUTER_DEFAULT_MODEL,
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "liquid/lfm-2.5-2.6b:free",
    "nvidia/nemotron-3.5-lightning:free",
]

GROQ_FALLBACK_MODELS: List[str] = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant"
]

GROQ_VISION_FALLBACK_MODELS: List[str] = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]

# Cognitive Core & Sleep-Time Compute (v0.4.0)
PREFERRED_BG_GEMINI_MODELS: List[str] = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-3.5-flash",
]

GROQ_BG_MODELS: List[str] = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]

# Persona Registry & Hybrid Memory (v0.6.0)
DEFAULT_PERSONA_ID: str = "amadeus_kurisu"
PERSONA_ALIASES: dict = {
    "kurisu": "amadeus_kurisu",
}

CORE_MEMORY_BLOCK_KEYS: Tuple[str, ...] = (
    "operator_profile",
    "current_projects",
    "preferences",
    "open_loops",
)
SHARED_CORE_MEMORY_KEYS: Tuple[str, ...] = (
    "operator_profile",
    "preferences",
)
PERSONA_MEMORY_BLOCK_KEYS: Tuple[str, ...] = (
    "relationship_notes",
    "current_threads",
    "open_curiosities",
    "last_reflection",
    "user_mental_model",
)
CORE_MEMORY_MAX_BLOCK_CHARS: int = 400
COGNITIVE_QUEUE_MAXSIZE: int = 32
COGNITIVE_SWEEP_INTERVAL_SEC: float = 30.0


def get_cognitive_idle_sec() -> float:
    raw = (os.environ.get("AMADEUS_IDLE_CONSOLIDATE_SEC") or "").strip()
    if not raw:
        return 90.0
    try:
        return max(5.0, float(raw))
    except ValueError:
        return 90.0


# MCP Client & Agent Tool Execution (v0.4.0)
MCP_MAX_TOOL_STEPS: int = 3
MCP_TOOL_TIMEOUT_SEC: float = 10.0
MCP_MAX_OUTPUT_CHARS: int = 4000
MCP_APPROVAL_TTL_SEC: float = 300.0


def get_mcp_config_path() -> Path:
    raw = (os.environ.get("AMADEUS_MCP_CONFIG") or "").strip()
    if raw:
        return Path(raw)
    data_cfg = DATA_DIR / "mcp_servers.json"
    if data_cfg.is_file():
        return data_cfg
    return SERVER_DIR / "mcp_servers.json"


def is_mcp_enabled() -> bool:
    raw = (os.environ.get("AMADEUS_MCP_ENABLED") or "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


# Multimodal Vision, Token Budget & Privacy (v0.5.0)
VISION_MAX_IMAGES_PER_TURN: int = 4
VISION_MAX_IMAGE_BYTES: int = 2 * 1024 * 1024
VISION_ALLOWED_MIMES: Tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")
VISION_MAX_TEXT_ATTACHMENTS: int = 4
VISION_MAX_SINGLE_ATTACHMENT_CHARS: int = 12_000
VISION_MAX_TOTAL_ATTACHMENT_CHARS: int = 12_000
VISION_GEMINI_TOTAL_ATTACHMENT_CHARS: int = 24_000
VISION_PROACTIVE_HISTORY_TURNS: int = 4
VISION_PROACTIVE_MAX_TOKENS: int = 256
VISION_MAX_PDF_UPLOAD_BYTES: int = 10 * 1024 * 1024
VISION_MAX_DOCUMENT_UPLOAD_BYTES: int = VISION_MAX_PDF_UPLOAD_BYTES
DEFAULT_LOCAL_VISION_URL: str = "http://127.0.0.1:11434/v1"


def get_vision_allowed_hosts() -> List[str]:
    raw = (os.environ.get("AMADEUS_VISION_ALLOWED_HOSTS") or "").strip()
    if not raw:
        return []
    return [h.strip().lower() for h in raw.split(",") if h.strip()]


def get_llm_allowed_hosts() -> List[str]:
    raw = (os.environ.get("AMADEUS_LLM_ALLOWED_HOSTS") or "").strip()
    hosts = [h.strip().lower() for h in raw.split(",") if h.strip()] if raw else []
    for vh in get_vision_allowed_hosts():
        if vh not in hosts:
            hosts.append(vh)
    return hosts
