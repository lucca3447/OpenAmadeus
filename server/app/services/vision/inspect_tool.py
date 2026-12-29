"""Formal read-only built-in tool `inspect_visual_now` (ADR-10, v0.8.5).

Invariants:
- Registered deterministically as `inspect_visual_now` (Zone-1 KV-cache safe).
- Fail-closed if the requested channel is not opted-in, is paused, or active window is sensitive.
- Uses turn-scoped ContextVar (set in both handle_chat and stream_chat) to resolve VLM routing
  from visionConfig / Connection Registry while respecting vram_coordinator (no OOM on 6-8 GB).
- Always falls back cleanly to CPU UIA/OCR digest if VLM is unavailable or offloaded.
- Returns strictly compact text (never persists raw image blobs into Zone-2 history).
"""

from __future__ import annotations

import base64
import contextvars
from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from app.schemas.tools import ToolSpec
from app.services.emotion_service import strip_thinking_tags
from app.services.llm.codecs import gemini_complete_turn, openai_complete_turn
from app.services.llm.targets import ProviderTarget, build_cloud_target, build_local_target
from app.services.vision.native_capture import native_screen_capture
from app.services.vision.ocr_service import ocr_service
from app.services.vision.privacy import is_sensitive_window_title, redact_secrets
from app.services.vision.screen_worker import screen_perception_worker
from app.services.vision.uia_sensor import is_uia_available, uia_sensor
from app.services.vision.window_sensor import get_active_window_title
from app.services.vision.world_state import world_state_buffer
from app.services.vram_profile import vram_coordinator

logger = logging.getLogger(__name__)

INSPECT_VISUAL_TOOL_NAME = "inspect_visual_now"


@dataclass(frozen=True)
class TurnVisualContext:
    session_id: str = "_default"
    targets: Tuple[ProviderTarget, ...] = ()
    vision_mode: str = "auto"  # "auto" | "local" | "dedicated_cloud"
    local_base_url: str = ""
    local_model: str = ""
    dedicated_api_key: str = ""
    vram_profile: Optional[str] = None
    auto_offload_local_vision: Optional[bool] = None
    screen_enabled_override: Optional[bool] = None
    camera_enabled_override: Optional[bool] = None
    cloud_consent_granted: Optional[bool] = None
    lang: str = "pt"


_turn_visual_ctx: contextvars.ContextVar[Optional[TurnVisualContext]] = contextvars.ContextVar(
    "amadeus_turn_visual_ctx",
    default=None,
)


def set_turn_visual_context(ctx: TurnVisualContext) -> contextvars.Token[Optional[TurnVisualContext]]:
    return _turn_visual_ctx.set(ctx)


def reset_turn_visual_context(token: contextvars.Token[Optional[TurnVisualContext]]) -> None:
    _turn_visual_ctx.reset(token)


def build_turn_visual_context(
    req: Any,
    *,
    session_id: str,
    base_targets: Sequence[ProviderTarget],
) -> TurnVisualContext:
    vcfg = getattr(req, "visionConfig", None)
    lcfg = getattr(req, "llmConfig", None)
    return TurnVisualContext(
        session_id=session_id or "_default",
        targets=tuple(base_targets or ()),
        vision_mode=str(getattr(vcfg, "mode", "auto") or "auto") if vcfg else "auto",
        local_base_url=str(getattr(vcfg, "localBaseUrl", "") or "").strip() if vcfg else "",
        local_model=str(getattr(vcfg, "localModel", "") or "").strip() if vcfg else "",
        dedicated_api_key=str(getattr(vcfg, "dedicatedApiKey", "") or "").strip() if vcfg else "",
        vram_profile=getattr(lcfg, "vramProfile", None) if lcfg else None,
        auto_offload_local_vision=getattr(lcfg, "autoOffloadLocalVision", None) if lcfg else None,
        cloud_consent_granted=getattr(vcfg, "cloudConsentGranted", None) if vcfg else None,
        lang=str(getattr(req, "lang", "pt") or "pt").strip().lower()[:2],
    )


def _resolve_inspect_vlm_target(ctx: Optional[TurnVisualContext]) -> Tuple[Optional[ProviderTarget], str]:
    """Resolves the VLM target for on-demand HIGH inspection while respecting vram_coordinator."""
    if ctx is None:
        return None, "no_turn_context"

    mode = ctx.vision_mode
    if mode == "dedicated_cloud" and ctx.dedicated_api_key:
        return build_cloud_target(ctx.dedicated_api_key), "dedicated_cloud"

    if mode == "local":
        offload_vis, decision = vram_coordinator.should_offload_local_vision(
            profile_override=ctx.vram_profile,
            auto_offload_local_vision_override=ctx.auto_offload_local_vision,
        )
        if offload_vis:
            cloud_targets = [t for t in ctx.targets if not t.is_local]
            if cloud_targets:
                return cloud_targets[0], f"offloaded_cloud:{decision.reason_code}"
            return None, f"vram_paused:{decision.reason_code}"
        if ctx.local_base_url and ctx.local_model:
            return build_local_target(ctx.local_base_url, default_model=ctx.local_model), "local_vlm"
        local_targets = [t for t in ctx.targets if t.is_local]
        if local_targets:
            return local_targets[0], "local_vlm"
        return None, "local_vlm_unconfigured"

    # mode == "auto": prefer first vision-capable cloud target, then local target if VRAM allows
    cloud_targets = [t for t in ctx.targets if not t.is_local]
    if cloud_targets:
        return cloud_targets[0], "cloud_auto"
    local_targets = [t for t in ctx.targets if t.is_local]
    if local_targets:
        offload_vis, decision = vram_coordinator.should_offload_local_vision(
            profile_override=ctx.vram_profile,
            auto_offload_local_vision_override=ctx.auto_offload_local_vision,
        )
        if offload_vis:
            return None, f"vram_paused:{decision.reason_code}"
        return local_targets[0], "local_auto"
    return None, "no_vlm_target"


async def _synthesize_frame_with_vlm(
    target: ProviderTarget,
    jpeg_bytes: bytes,
    *,
    channel: str,
    focus: str,
    resolution: str,
    lang: str,
) -> Optional[str]:
    """Calls the resolved VLM once at requested media_resolution and returns a concise textual digest."""
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    prompt = (
        f"Inspect this fresh {channel} frame concisely in 2-3 factual sentences (max 380 chars). "
        f"Focus: {focus or 'main visible error, code, UI state, or subject'}. "
        f"No preamble, no speculation. Language: {lang}."
    )
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(18.0, connect=6.0)) as client:
            if target.codec == "gemini":
                model = target.default_model or "gemini-2.5-flash"
                contents = [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt},
                            {
                                "inlineData": {"mimeType": "image/jpeg", "data": b64},
                                "mediaResolution": resolution,
                            },
                        ],
                    }
                ]
                raw_text, _ = await gemini_complete_turn(
                    client,
                    target.api_key,
                    model,
                    "You are a concise visual perception sensor.",
                    contents,
                    temperature=0.2,
                    max_output_tokens=256,
                    enable_reasoning=False,
                    reasoning_level="off",
                    provider=target.provider or "gemini",
                    base_url=target.base_url,
                )
                text = strip_thinking_tags(raw_text or "").strip()
            else:
                model = target.default_model or "gpt-4o-mini"
                detail = "high" if resolution == "high" else "auto"
                messages = [
                    {"role": "system", "content": "You are a concise visual perception sensor."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail},
                            },
                        ],
                    },
                ]
                raw_text, _ = await openai_complete_turn(
                    client,
                    target,
                    model,
                    messages,
                    temperature=0.2,
                    max_tokens=256,
                    enable_reasoning=False,
                    reasoning_level="off",
                )
                text = strip_thinking_tags(raw_text or "").strip()
        if not text:
            return None
        clean, _ = redact_secrets(text)
        return clean[:420]
    except Exception as exc:
        logger.debug("[inspect_visual_now] VLM call failed (%s): %s", target.provider, exc)
        return None


def _get_camera_on_demand_frame() -> Optional[bytes]:
    try:
        from app.services.vision.camera_worker import camera_telemetry_worker

        return camera_telemetry_worker.get_latest_jpeg_bytes()
    except Exception:
        return None


def _is_camera_channel_active() -> bool:
    try:
        from app.services.vision.camera_worker import camera_telemetry_worker

        return bool(camera_telemetry_worker.enabled and not camera_telemetry_worker.paused)
    except Exception:
        return bool(world_state_buffer.get_camera_telemetry().get("active"))


async def handle_inspect_visual_now(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Executes on-demand HIGH visual inspection with fail-closed privacy and VRAM-safe routing."""
    ctx = _turn_visual_ctx.get()
    sid = ctx.session_id if ctx else "_default"
    channel = str(arguments.get("channel") or "screen").strip().lower()
    if channel not in ("screen", "camera"):
        return {"isError": True, "text": "Invalid channel. Expected 'screen' or 'camera'."}
    focus = str(arguments.get("focus") or "").strip()[:160]
    resolution = str(arguments.get("resolution") or "high").strip().lower()
    if resolution not in ("medium", "high"):
        resolution = "high"

    att = world_state_buffer.get_attention_gate()
    if att.get("user_paused"):
        return {"isError": False, "text": f"Visual channel '{channel}' is paused by the user."}

    if channel == "screen":
        win_title = get_active_window_title() or ""
        is_sens, matched_rule = is_sensitive_window_title(win_title)
        if is_sens:
            world_state_buffer.update_attention_gate(sensitive_window=True, sensitive_rule=matched_rule or "sensitive")
            return {
                "isError": False,
                "text": f"Blocked by privacy filter: active window matches sensitive rule '{matched_rule}'.",
            }

        screen_allowed = (
            ctx.screen_enabled_override
            if (ctx is not None and ctx.screen_enabled_override is not None)
            else screen_perception_worker.enabled
        )
        if not screen_allowed:
            return {
                "isError": False,
                "text": "Screen channel is currently disabled (opt-in required). Ask the user to enable screen sharing if needed.",
            }

        max_w = 1280 if resolution == "high" else 1024
        frame = await native_screen_capture.capture_async(max_width=max_w, quality=84)
        uia_text = ""
        if is_uia_available():
            uia_snap = await uia_sensor.read_foreground()
            if uia_snap.ok:
                uia_text = uia_snap.ax_summary

        ocr_text = ""
        if frame is not None:
            ocr_res = await ocr_service.recognize_async(frame.rgb)
            if ocr_res.ok:
                ocr_text = ocr_res.text

        vlm_digest = ""
        vlm_route = "cpu_only"
        if frame is not None:
            target, vlm_route = _resolve_inspect_vlm_target(ctx)
            if target is not None:
                vlm_digest = (
                    await _synthesize_frame_with_vlm(
                        target,
                        frame.jpeg_bytes,
                        channel="screen",
                        focus=focus,
                        resolution=resolution,
                        lang=ctx.lang if ctx else "pt",
                    )
                    or ""
                )

        if not (vlm_digest or uia_text or ocr_text):
            snap = world_state_buffer.get_snapshot(sid)
            prev = snap.get("screenDigest") or {}
            fallback = prev.get("vlm_digest") or prev.get("ax_summary") or prev.get("ocr_text") or win_title
            return {
                "isError": False,
                "text": f"[screen:{vlm_route}] Window='{win_title}'. Cached context: {fallback or 'unavailable'}",
            }

        world_state_buffer.update_screen_digest(
            sid,
            window_title=win_title or (frame.window_title if frame else ""),
            ax_summary=uia_text,
            ocr_text=ocr_text,
            vlm_digest=vlm_digest,
            dhash=frame.dhash if frame else None,
            source="vlm" if vlm_digest else ("uia" if uia_text else "winrt_ocr"),
            force=True,
        )
        parts: List[str] = [f"[screen:{resolution}:{vlm_route}]"]
        if win_title:
            parts.append(f"Window: {win_title}")
        if vlm_digest:
            parts.append(f"Visual: {vlm_digest}")
        if uia_text:
            parts.append(f"UI: {uia_text[:280]}")
        if ocr_text and not vlm_digest:
            parts.append(f"OCR: {ocr_text[:280]}")
        return {"isError": False, "text": " | ".join(parts)[:720]}

    # channel == "camera"
    cam_allowed = (
        ctx.camera_enabled_override
        if (ctx is not None and ctx.camera_enabled_override is not None)
        else _is_camera_channel_active()
    )
    if not cam_allowed:
        return {
            "isError": False,
            "text": "Camera channel is currently disabled (opt-in required).",
        }

    cam_tel = world_state_buffer.get_camera_telemetry()
    cam_jpeg = _get_camera_on_demand_frame()
    vlm_digest = ""
    vlm_route = "telemetry_only"
    if cam_jpeg:
        target, vlm_route = _resolve_inspect_vlm_target(ctx)
        if target is not None:
            if (not target.is_local) and not (ctx is not None and ctx.cloud_consent_granted is True):
                vlm_route = "telemetry_only:cloud_consent_required"
            else:
                vlm_digest = (
                    await _synthesize_frame_with_vlm(
                        target,
                        cam_jpeg,
                        channel="camera",
                        focus=focus,
                        resolution=resolution,
                        lang=ctx.lang if ctx else "pt",
                    )
                    or ""
                )
                if vlm_digest:
                    world_state_buffer.record_camera_digest(sid, vlm_digest)

    summary = (
        f"[camera:{resolution}:{vlm_route}] presence={cam_tel.get('presence')} "
        f"posture={cam_tel.get('posture')} affect_hint={cam_tel.get('affect_hint')}"
    )
    if vlm_digest:
        summary += f" | Visual: {vlm_digest}"
    return {"isError": False, "text": summary[:640]}


def build_inspect_visual_tool_spec() -> ToolSpec:
    return ToolSpec(
        full_name=INSPECT_VISUAL_TOOL_NAME,
        server_id="amadeus_builtin",
        mcp_name=INSPECT_VISUAL_TOOL_NAME,
        description=(
            "Capture and inspect a fresh high-detail view of the user's screen or camera on demand. "
            "Use only when the current <live_perception> digest is insufficient for the user's question."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "channel": {
                    "type": "string",
                    "enum": ["screen", "camera"],
                    "description": "Which opted-in visual channel to inspect.",
                },
                "focus": {
                    "type": "string",
                    "description": "Short description of what detail to look for (e.g., error traceback, object held).",
                },
                "resolution": {
                    "type": "string",
                    "enum": ["medium", "high"],
                    "description": "Detail level; defaults to high for explicit inspection.",
                },
            },
            "required": ["channel"],
        },
        risk_level="read_only",
    )


def register_vision_builtin_tools(registry: Any) -> None:
    registry.register_builtin_tool(build_inspect_visual_tool_spec(), handle_inspect_visual_now)
