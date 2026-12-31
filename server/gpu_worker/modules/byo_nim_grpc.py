"""Thin Apache-2.0 BYO-NIM gRPC client translating NVIDIA Audio2Face-3D NIM streams to OpenAmadeus `pose_frames`.

Isolated strictly inside `server/gpu_worker/` (requires `requirements-byo-nim.txt`; never imported
or depended upon by the desktop sidecar `server/requirements-desktop.txt`).
"""

from __future__ import annotations

import base64
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from gpu_worker.modules.face3d import (
    APPLE_ARKIT_52_ORDER,
    ARKIT_CHANNEL_COUNT,
    OUTPUT_FPS,
    downsample_24k_to_16k_fir,
    pcm16le_bytes_to_float32,
)

DEFAULT_NIM_TARGET = "127.0.0.1:52000"
_APPLE_IDX_BY_NAME: Dict[str, int] = {name: i for i, name in enumerate(APPLE_ARKIT_52_ORDER)}


def _normalize_nim_frame(frame: Any) -> Optional[List[float]]:
    """Normalizes a NIM response frame (named dict/map or 52-float sequence) into Apple ARKit-52 order."""
    if isinstance(frame, dict):
        if "blendshapes" in frame and isinstance(frame["blendshapes"], dict):
            return _normalize_nim_frame(frame["blendshapes"])
        if "arkit_52" in frame and isinstance(frame["arkit_52"], (list, tuple)):
            return _normalize_nim_frame(frame["arkit_52"])
        vec = [0.0] * ARKIT_CHANNEL_COUNT
        hit = False
        for k, v in frame.items():
            idx = _APPLE_IDX_BY_NAME.get(str(k))
            if idx is not None:
                vec[idx] = float(np.clip(float(v), 0.0, 1.0))
                hit = True
        return vec if hit else None

    if hasattr(frame, "blendshapes") and isinstance(getattr(frame, "blendshapes"), dict):
        return _normalize_nim_frame(getattr(frame, "blendshapes"))

    if isinstance(frame, (list, tuple, np.ndarray)) and len(frame) >= ARKIT_CHANNEL_COUNT:
        arr = np.clip(np.nan_to_num(np.asarray(frame[:ARKIT_CHANNEL_COUNT], dtype=np.float32), nan=0.0), 0.0, 1.0)
        return arr.tolist()
    return None


class ByoNimGrpcClient:
    """Thin gRPC client for user-provided Audio2Face-3D NIM `ProcessAudioStream` (`127.0.0.1:52000`)."""

    def __init__(
        self,
        target: Optional[str] = None,
        *,
        stream_callable: Optional[Callable[[Iterable[Dict[str, Any]]], Iterable[Any]]] = None,
        timeout_sec: float = 2.0,
    ) -> None:
        self.target = (target or os.environ.get("AMADEUS_BYO_NIM_TARGET") or DEFAULT_NIM_TARGET).strip()
        self._stream_callable = stream_callable
        self._timeout_sec = max(0.2, float(timeout_sec))
        self._channel: Any = None

    def _get_stream_callable(self) -> Callable[[Iterable[Dict[str, Any]]], Iterable[Any]]:
        if self._stream_callable is not None:
            return self._stream_callable
        try:
            import grpc  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "grpcio is not installed in this GPU worker venv. Install server/gpu_worker/requirements-byo-nim.txt."
            ) from exc

        if self._channel is None:
            self._channel = grpc.insecure_channel(self.target)
        # Generic bidi unary-bytes gRPC stream method for nvidia_ace.services.a2f_controller.v1.A2FControllerService/ProcessAudioStream
        return self._channel.stream_stream(
            "/nvidia_ace.services.a2f_controller.v1.A2FControllerService/ProcessAudioStream",
            request_serializer=lambda req: req if isinstance(req, bytes) else bytes(req.get("audio_bytes", b"")),
            response_deserializer=lambda raw: raw,
        )

    def process_audio_window(
        self,
        pcm24k_b64: str,
        *,
        turn_id: str = "",
        start_clock_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """Streams a 24 kHz PCM16 window to BYO-NIM and returns an OpenAmadeus `pose_frames` packet."""
        raw_24k = base64.b64decode(pcm24k_b64) if pcm24k_b64 else b""
        pcm_16k = downsample_24k_to_16k_fir(pcm16le_bytes_to_float32(raw_24k))
        pcm16_bytes = (np.clip(pcm_16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

        req_iter = iter([{"sample_rate": 16000, "audio_bytes": pcm16_bytes, "turn_id": turn_id}])
        rpc = self._get_stream_callable()
        frames: List[List[float]] = []
        for resp in rpc(req_iter):
            norm = _normalize_nim_frame(resp)
            if norm is not None:
                frames.append(norm)

        return {
            "type": "pose_frames",
            "provider": "byo_nim",
            "face_only": True,
            "turn_id": str(turn_id),
            "start_clock_ms": float(start_clock_ms),
            "fps": OUTPUT_FPS,
            "arkit_52": frames,
            "arkit_order": "apple",
        }

    def close(self) -> None:
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception:
                pass
            self._channel = None
