import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.config import (
    VISION_ALLOWED_MIMES,
    VISION_MAX_IMAGE_BYTES,
    VISION_MAX_IMAGES_PER_TURN,
    VISION_MAX_SINGLE_ATTACHMENT_CHARS,
    VISION_MAX_TEXT_ATTACHMENTS,
)

_DATA_URL_RE = re.compile(r"^data:([^;]+);base64,(.*)$", re.IGNORECASE | re.DOTALL)
_B64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


class HistoryTurn(BaseModel):
    role: str  # "user" or "model" / "assistant"
    content: str


class LearnedMemoryInfo(BaseModel):
    id: Optional[str] = None
    title: str
    content: str
    emotionalWeight: Optional[str] = None


class VisionImageAttachment(BaseModel):
    data: str
    mimeType: Literal["image/jpeg", "image/png", "image/webp"] = "image/jpeg"
    source: Literal["screen", "camera", "file", "clipboard"] = "file"
    label: Optional[str] = Field(default=None, max_length=120)
    mediaResolution: Optional[Literal["low", "medium", "high"]] = None

    @model_validator(mode="after")
    def _validate_image_payload(self) -> "VisionImageAttachment":
        raw = (self.data or "").strip()
        if not raw:
            raise ValueError("Image data cannot be empty.")

        b64_part = raw
        mime = self.mimeType
        match = _DATA_URL_RE.match(raw)
        if match:
            declared_mime = match.group(1).strip().lower()
            if declared_mime not in VISION_ALLOWED_MIMES:
                raise ValueError(f"Unsupported image MIME type: {declared_mime}")
            mime = declared_mime  # type: ignore[assignment]
            b64_part = match.group(2).strip()

        compact = "".join(b64_part.split())
        if not compact or not _B64_CHARS_RE.match(compact):
            raise ValueError("Invalid base64 image payload.")

        est_bytes = (len(compact) * 3) // 4
        if est_bytes > VISION_MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image exceeds maximum allowed size ({VISION_MAX_IMAGE_BYTES // (1024 * 1024)} MB)."
            )

        self.mimeType = mime
        self.data = compact
        return self


class TextAttachment(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    content: str = Field(default="", max_length=VISION_MAX_SINGLE_ATTACHMENT_CHARS * 2)
    kind: Literal["code", "text", "pdf"] = "text"

    @field_validator("name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", v).strip()
        if not cleaned:
            raise ValueError("Attachment name cannot be empty.")
        return cleaned


class VisionRequestConfig(BaseModel):
    mode: Literal["auto", "local", "dedicated_cloud"] = "auto"
    localBaseUrl: Optional[str] = Field(default=None, max_length=256)
    localModel: Optional[str] = Field(default=None, max_length=128)
    dedicatedApiKey: Optional[str] = Field(default=None, max_length=256)
    redactSecrets: bool = True
    cloudConsentGranted: Optional[bool] = None


ReasoningLevel = Literal["auto", "off", "low", "medium", "high"]


class LlmConnectionCapabilities(BaseModel):
    vision: Optional[bool] = None
    tools: Optional[bool] = None
    reasoning: Optional[bool] = None


class LlmConnectionInput(BaseModel):
    id: str = Field(default="conn-1", min_length=1, max_length=80)
    label: str = Field(default="", max_length=120)
    presetId: Optional[str] = Field(default=None, max_length=40)
    codec: Literal["openai", "gemini"] = "openai"
    baseUrl: str = Field(default="", max_length=320)
    apiKey: Optional[str] = Field(default=None, max_length=512)
    model: Optional[str] = Field(default=None, max_length=200)
    enabled: bool = True
    extraHeaders: Dict[str, str] = Field(default_factory=dict)
    capabilities: Optional[LlmConnectionCapabilities] = None
    reasoningLevel: Optional[ReasoningLevel] = None


VramProfileLiteral = Literal[
    "auto",
    "tier_6gb",
    "tier_8gb",
    "tier_12gb",
    "tier_16gb",
    "tier_24gb",
    "balanced_8gb",
    "gpu_abundant",
    "cloud_cpu",
    "manual",
    "e0",
    "e1_a",
    "e1_b",
    "e1_c",
    "e1_d",
]

OpenAniModeLiteral = Literal["auto", "cpu", "off"]


class LLMRequestConfig(BaseModel):
    mode: Literal["auto", "cloud", "local", "openai_compat"] = "auto"
    baseUrl: Optional[str] = Field(default=None, max_length=256)
    localModel: Optional[str] = Field(default=None, max_length=160)
    customApiKey: Optional[str] = Field(default=None, max_length=256)
    vramProfile: Optional[VramProfileLiteral] = None
    autoOffloadLocalTts: Optional[bool] = None
    autoOffloadLocalVision: Optional[bool] = None


class ChatRequest(BaseModel):
    message: str
    sessionId: Optional[str] = None
    personaId: Optional[str] = "amadeus_kurisu"
    lang: Optional[str] = "pt"
    clientTimezone: Optional[str] = Field(default=None, max_length=64)
    canonicalVoice: Optional[bool] = False
    enableSubtext: Optional[bool] = False
    enableReasoning: Optional[bool] = False
    reasoningLevel: Optional[ReasoningLevel] = None
    systemEvent: Optional[str] = None
    apiKey: Optional[str] = None
    apiKeys: List[str] = Field(default_factory=list, max_length=10)
    llmConfig: Optional[LLMRequestConfig] = None
    llmConnections: List[LlmConnectionInput] = Field(default_factory=list, max_length=20)
    selectedConnectionId: Optional[str] = Field(default=None, max_length=80)
    cognitiveConnectionId: Optional[str] = Field(default=None, max_length=80)
    history: List[HistoryTurn] = Field(default_factory=list)
    selectedModel: Optional[str] = None
    allowModelFallback: Optional[bool] = True
    allowOfflineSimulatorFallback: Optional[bool] = True
    allowAutoOpenMedia: Optional[bool] = False
    # Multimodal Vision & Attachments (v0.5.0)
    images: List[VisionImageAttachment] = Field(
        default_factory=list, max_length=VISION_MAX_IMAGES_PER_TURN
    )
    textAttachments: List[TextAttachment] = Field(
        default_factory=list, max_length=VISION_MAX_TEXT_ATTACHMENTS
    )
    visionConfig: Optional[VisionRequestConfig] = None
    requireVision: bool = False
    forceVisualRefresh: bool = False
    silentNoComment: bool = False
    proactiveStyle: Literal["companion", "focus"] = "focus"
    activeWindowTitle: Optional[str] = Field(default=None, max_length=200)
    nowPlaying: Optional[str] = Field(default=None, max_length=180)


class ChatResponse(BaseModel):
    response: str
    ttsResponse: Optional[str] = None
    thinking: Optional[str] = None
    emotion: str
    pose: Optional[str] = None
    camera: Optional[str] = None
    leadEmotion: Optional[str] = None
    leadPose: Optional[str] = None
    recalledMemories: List[str]
    sessionId: Optional[str] = None
    turnId: Optional[str] = None
    model: Optional[str] = None
    fallbackModel: Optional[str] = None
    visionModelUsed: Optional[str] = None
    secretsRedactedCount: int = 0
    noComment: bool = False
    proactiveState: Optional[Literal["SILENCE", "STANDBY", "RESPONSE"]] = None
    proactiveTopicKey: Optional[str] = None
    learnedMemory: Optional[LearnedMemoryInfo] = None
    error: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    affectState: Optional[Dict[str, Any]] = None
    toolEvents: List[Dict[str, Any]] = Field(default_factory=list)
    pendingApprovals: List[Dict[str, Any]] = Field(default_factory=list)


class ChatTruncateRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, max_length=120)
    turnId: str = Field(..., min_length=1, max_length=80)
    playedText: str = Field(default="", max_length=16_000)
    emotion: Optional[str] = Field(default=None, max_length=40)
    personaId: Optional[str] = Field(default=None, max_length=80)


class ChatTruncateResponse(BaseModel):
    ok: bool = True
    status: str
    sessionId: str
    turnId: str
    playedText: str
