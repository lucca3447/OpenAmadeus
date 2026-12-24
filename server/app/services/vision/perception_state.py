"""Backwards-compatible v0.8.1 facade over WorldStateBuffer (single RAM source of truth)."""

from app.services.vision.world_state import (  # noqa: F401
    CAMERA_DHASH_THRESHOLD,
    CLOSED_WINDOW_TTL_TURNS,
    MAX_SESSIONS,
    SCREEN_DHASH_THRESHOLD,
    WorldStateBuffer as SessionPerceptionStore,
    compute_ax_hash,
    compute_dhash,
    decode_image_bytes,
    detect_explicit_visual_request,
    hamming_distance,
    world_state_buffer as session_perception_store,
)
