from typing import List, Literal, Optional
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class AddMemoryRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    title: str = Field(..., min_length=1, max_length=80)
    category: str = Field(default="anecdote", max_length=40)
    content: str = Field(..., min_length=1, max_length=280)
    triggerKeywords: Optional[List[str]] = []
    emotionalWeight: Optional[str] = Field(default="Factual", max_length=80)
    source: Optional[str] = Field(default="custom", max_length=40)
    personaId: Optional[str] = Field(default=None, max_length=64)
    memoryType: Optional[Literal["semantic", "episodic", "procedural", "opinion"]] = Field(
        default=None,
        validation_alias=AliasChoices("memoryType", "memory_type"),
    )
    closureState: Optional[Literal["open", "closed", "sensitive_ask_first"]] = Field(
        default=None,
        validation_alias=AliasChoices("closureState", "closure_state"),
    )
    emotionalIntensity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("emotionalIntensity", "emotional_intensity"),
    )
