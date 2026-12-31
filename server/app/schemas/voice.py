from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, ConfigDict

class TTSRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    text: str
    lang: Optional[str] = "pt"
    engine: Optional[str] = "qwen3"  # "qwen3", "pocket", "kokoro", "edge_rvc", "edge"
    qwen_mode: Optional[str] = Field("remote", alias="qwenMode")  # "remote", "local", "auto"
    qwen_remote_url: Optional[str] = Field(None, alias="qwenRemoteUrl")
    emotion: Optional[str] = None
    instruct: Optional[str] = None
    voice: Optional[str] = "pt-BR-FranciscaNeural"
    rate: Optional[str] = "+5%"
    pitch: Optional[str] = "+15Hz"
    use_rvc: Optional[bool] = Field(False, alias="useRvc")
    rvc_model: Optional[str] = Field("KurisuRVCv147", alias="rvcModel")
    rvc_pitch: Optional[int] = Field(0, alias="rvcPitch")
    rvc_index_rate: Optional[float] = Field(0.75, alias="rvcIndexRate")
    rvc_protect: Optional[float] = Field(0.33, alias="rvcProtect")
    stream: Optional[bool] = False
    allow_fallback: Optional[bool] = Field(True, alias="allowTtsFallback")
    allowed_fallbacks: Optional[List[str]] = Field(
        default_factory=lambda: ["qwen_local", "pocket", "kokoro", "edge_rvc"],
        alias="allowedTtsFallbacks",
    )
    vram_profile: Optional[str] = Field(None, alias="vramProfile")
    auto_offload_local_tts: Optional[bool] = Field(None, alias="autoOffloadLocalTts")
    pocket_ref_voice: Optional[str] = Field(None, alias="pocketRefVoice")
    pocket_voice_consent: Optional[bool] = Field(False, alias="pocketVoiceConsent")


class QwenPingRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    remote_url: Optional[str] = Field(None, alias="remoteUrl")
    worker_token: Optional[str] = Field(None, alias="workerToken")


class GpuWorkerConfigRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    remote_url: Optional[str] = Field(None, alias="remoteUrl")
    token: Optional[str] = Field(None, alias="workerToken")
    clear_token: bool = Field(False, alias="clearToken")


class GpuWorkerConfigResponse(BaseModel):
    status: str = "ok"
    remote_url: str = ""
    token_configured: bool = False


class QwenWorkerStatus(BaseModel):
    status: str  # "ready", "warming_up", "initializing", "offline", "error"
    device: Optional[str] = None
    vram_allocated_mb: Optional[float] = None
    ping_ms: Optional[float] = None
    mode: str = "remote"  # "remote" or "local"
    url: Optional[str] = None
    error: Optional[str] = None
    modules: Optional[Dict[str, str]] = None
    model_id: Optional[str] = None
    warning: Optional[str] = None


class VoiceEngineStatus(BaseModel):
    qwen_remote: QwenWorkerStatus
    qwen_local: QwenWorkerStatus
    kokoro_available: bool
    pocket_available: bool = False
    rvc_available: bool
    rvc_models: List[str]
    active_engine: str
    smart_turn_available: bool = False
    turn_detector_backend: str = "heuristic_fallback"
    local_stt_engines: Optional[dict] = None
    wake_word_available: bool = False
    wake_word_backend: str = "fallback_text"


class TurnCheckResponse(BaseModel):
    complete: bool
    probability: float
    backend: str
    latency_ms: float
    threshold: float
    duration_ms: float = 0.0
    media_calibrated: bool = False
    recommended_hold_ms: int = 600


class FillerWarmRequest(BaseModel):
    engine: Optional[str] = "qwen3"
    qwen_mode: Optional[str] = "remote"
    qwen_remote_url: Optional[str] = None
    use_rvc: Optional[bool] = False
    rvc_model: Optional[str] = "KurisuRVCv147"
    rvc_pitch: Optional[int] = 0
    rvc_index_rate: Optional[float] = 0.75
    rvc_protect: Optional[float] = 0.33
    voice: Optional[str] = "pt-BR-FranciscaNeural"
    rate: Optional[str] = "+5%"
    pitch: Optional[str] = "+15Hz"
    lang: Optional[str] = "pt"
    variant: int = 0
