"""Canal B opt-in local-first Camera Telemetry Worker (CPU 1-2 Hz, 0 GB VRAM, zero pixels to LLM).

Architecture & Windows hardware invariants:
- Single owner of the physical webcam when active (`sidecar_local`). Never runs alongside browser getUserMedia.
- Two-stage CPU gate: OpenCV YuNet (230 KB .onnx) face detection -> MediaPipe FaceLandmarker (ARKit-52).
- Limits OpenCV to 1 thread (`cv2.setNumThreads(1)`) and downscales to 320x240 so 60 FPS avatar stays unaffected.
- Produces strictly symbolic telemetry (`presence`, `gaze_x`, `gaze_y`, `posture`, `fatigue_proxy`, `affect_hint`).
- Immediate `cap.release()` + bounded `thread.join(timeout=1.5)` on pause, stop, game-mode, or shutdown.
- Lazy/guarded imports so Linux CI and minimal desktop installs without opt-in packs never fail.
"""

from __future__ import annotations

from collections import deque
import importlib.util
import io
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from app.core import config
from app.services.vision.world_state import world_state_buffer

logger = logging.getLogger(__name__)

CAMERA_DEFAULT_HZ = 1.5
CAMERA_IDLE_HZ = 0.5
CAMERA_IDLE_AFTER_SEC = 10.0
CAMERA_CAPTURE_WIDTH = 640
CAMERA_CAPTURE_HEIGHT = 480
CAMERA_FRAME_WIDTH = 320
CAMERA_FRAME_HEIGHT = 240
CAMERA_YUNET_SCORE_THRESHOLD = 0.55
CAMERA_ABSENCE_MISS_FRAMES = 3
CAMERA_STOP_JOIN_TIMEOUT_SEC = 1.5

YUNET_REL_PATH = "camera_local_telemetry/face_detection_yunet_2023mar.onnx"
FACE_LANDMARKER_REL_PATH = "camera_local_telemetry/face_landmarker.task"


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def get_yunet_model_path() -> Optional[Path]:
    p = config.WEIGHTS_DIR / YUNET_REL_PATH
    return p if p.is_file() else None


def get_face_landmarker_model_path() -> Optional[Path]:
    p = config.WEIGHTS_DIR / FACE_LANDMARKER_REL_PATH
    return p if p.is_file() else None


def is_camera_worker_available() -> bool:
    return (
        _has_module("cv2")
        and _has_module("mediapipe")
        and get_yunet_model_path() is not None
        and get_face_landmarker_model_path() is not None
    )


def reset_camera_availability_cache() -> None:
    """Invalidates import caches so runtime-installed cv2/mediapipe become visible immediately."""
    importlib.invalidate_caches()
    if not camera_telemetry_worker.enabled:
        camera_telemetry_worker._last_error = None


def derive_symbolic_telemetry(
    blendshapes: Dict[str, float],
    *,
    face_bbox_norm: Optional[Tuple[float, float, float, float]] = None,
    blink_history: Optional[Deque[float]] = None,
) -> Dict[str, Any]:
    """
    Pure deterministic derivation of symbolic Canal B telemetry from ARKit-52 blendshapes & normalized face bbox.
    bbox_norm = (cx, cy, w, h) in [0..1] image coordinates.
    """
    bs = blendshapes or {}

    # 1. Gaze vector [-1, 1] from ocular blendshapes + subtle face-center offset
    look_left = max(float(bs.get("eyeLookOutLeft", 0.0)), float(bs.get("eyeLookInRight", 0.0)))
    look_right = max(float(bs.get("eyeLookInLeft", 0.0)), float(bs.get("eyeLookOutRight", 0.0)))
    look_up = 0.5 * (float(bs.get("eyeLookUpLeft", 0.0)) + float(bs.get("eyeLookUpRight", 0.0)))
    look_down = 0.5 * (float(bs.get("eyeLookDownLeft", 0.0)) + float(bs.get("eyeLookDownRight", 0.0)))

    eye_x = look_right - look_left
    eye_y = look_up - look_down
    cx_off = 0.0
    cy_off = 0.0
    if face_bbox_norm is not None:
        cx, cy, _, _ = face_bbox_norm
        # Mirror horizontal axis so user moving right corresponds to +x from avatar's POV
        cx_off = (0.5 - cx) * 1.1
        cy_off = (0.45 - cy) * 0.9

    gaze_x = max(-1.0, min(1.0, cx_off * 0.65 + eye_x * 0.55))
    gaze_y = max(-1.0, min(1.0, cy_off * 0.65 + eye_y * 0.55))

    # 2. Posture from normalized face size & vertical position
    posture = "upright"
    if face_bbox_norm is not None:
        _, cy, fw, fh = face_bbox_norm
        area = fw * fh
        if area >= 0.19:
            posture = "leaning_close"
        elif cy >= 0.64:
            posture = "slouched"

    # 3. Fatigue proxy (0..1) from blink intensity, eye squint, and jaw yawn proxy
    blink_avg = 0.5 * (float(bs.get("eyeBlinkLeft", 0.0)) + float(bs.get("eyeBlinkRight", 0.0)))
    squint_avg = 0.5 * (float(bs.get("eyeSquintLeft", 0.0)) + float(bs.get("eyeSquintRight", 0.0)))
    jaw_open = float(bs.get("jawOpen", 0.0))
    if blink_history is not None:
        blink_history.append(blink_avg)
        sustained_blink = sum(blink_history) / max(1, len(blink_history))
    else:
        sustained_blink = blink_avg

    fatigue = max(0.0, min(1.0, sustained_blink * 0.75 + squint_avg * 0.25 + (0.25 if jaw_open > 0.62 else 0.0)))

    # 4. Affect hint (strictly symbolic from ARKit-52; zero non-commercial emotion weights)
    smile = 0.5 * (float(bs.get("mouthSmileLeft", 0.0)) + float(bs.get("mouthSmileRight", 0.0)))
    brow_down = 0.5 * (float(bs.get("browDownLeft", 0.0)) + float(bs.get("browDownRight", 0.0)))
    brow_up = float(bs.get("browInnerUp", 0.0))
    eye_wide = 0.5 * (float(bs.get("eyeWideLeft", 0.0)) + float(bs.get("eyeWideRight", 0.0)))

    affect_hint = "neutral"
    if fatigue >= 0.58:
        affect_hint = "tired"
    elif smile >= 0.42:
        affect_hint = "smiling"
    elif eye_wide >= 0.45 and brow_up >= 0.35:
        affect_hint = "surprised"
    elif brow_down >= 0.48:
        affect_hint = "tense"
    elif brow_down >= 0.22 and abs(gaze_x) < 0.35:
        affect_hint = "focused"

    return {
        "presence": True,
        "gaze_x": round(gaze_x, 3),
        "gaze_y": round(gaze_y, 3),
        "gaze_confidence": 0.85,
        "posture": posture,
        "fatigue_proxy": round(fatigue, 3),
        "affect_hint": affect_hint,
    }


class CameraTelemetryWorker:
    """Single-owner 1-2 Hz CPU camera worker with immediate device release on stop/pause."""

    def __init__(self, target_hz: float = CAMERA_DEFAULT_HZ) -> None:
        self._target_hz = max(0.5, min(2.0, float(target_hz)))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._enabled: bool = False
        self._paused: bool = False
        self._preview_enabled: bool = False
        self._camera_index: int = 0
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_jpeg_at: float = 0.0
        self._last_error: Optional[str] = None
        self._frames_processed: int = 0
        self._consecutive_misses: int = 0
        self._blink_history: Deque[float] = deque(maxlen=10)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def preview_enabled(self) -> bool:
        return self._preview_enabled

    def status(self) -> Dict[str, Any]:
        return {
            "available": is_camera_worker_available(),
            "enabled": self._enabled,
            "paused": self._paused,
            "previewEnabled": self._preview_enabled,
            "cameraIndex": self._camera_index,
            "targetHz": self._target_hz,
            "framesProcessed": self._frames_processed,
            "lastError": self._last_error,
        }

    def get_latest_jpeg_bytes(self) -> Optional[bytes]:
        """Encodes a crisp on-demand 640x480 JPEG from the RAM BGR frame regardless of preview_enabled."""
        with self._lock:
            if not self._enabled or self._paused:
                return None
            frame_copy = self._latest_bgr.copy() if self._latest_bgr is not None else None
            fallback_jpeg = self._latest_jpeg
        if frame_copy is not None:
            rgb = np.ascontiguousarray(frame_copy[:, :, ::-1])
            buf = io.BytesIO()
            Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=82)
            return buf.getvalue()
        return fallback_jpeg

    def _handle_face_miss(self) -> bool:
        """Applies absence hysteresis so transient YuNet misses don't immediately flip presence to away."""
        self._consecutive_misses += 1
        if self._consecutive_misses >= CAMERA_ABSENCE_MISS_FRAMES:
            world_state_buffer.update_camera_telemetry(
                active=True,
                presence=False,
                gaze_confidence=0.0,
                posture="away",
                affect_hint="neutral",
            )
            return True
        return False

    def get_preview_jpeg_bytes(self) -> Optional[bytes]:
        """Returns the loopback opt-in thumbnail ONLY when previewEnabled is explicitly True."""
        with self._lock:
            if not (self._enabled and not self._paused and self._preview_enabled):
                return None
            return self._latest_jpeg

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        paused: Optional[bool] = None,
        preview_enabled: Optional[bool] = None,
        camera_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        if preview_enabled is not None:
            with self._lock:
                self._preview_enabled = bool(preview_enabled)
                if not self._preview_enabled:
                    self._latest_jpeg = None
        if camera_index is not None:
            self._camera_index = max(0, int(camera_index))
        if paused is not None:
            self._paused = bool(paused)
            if self._paused:
                with self._lock:
                    self._latest_bgr = None
                    self._latest_jpeg = None
                world_state_buffer.clear_camera_summary()
        if enabled is not None:
            want = bool(enabled)
            if want and not self._enabled:
                self.start()
            elif not want and self._enabled:
                self.stop()
        return self.status()

    def start(self) -> bool:
        if not is_camera_worker_available():
            self._last_error = "camera_pack_not_installed"
            return False
        with self._lock:
            if self._enabled and self._thread and self._thread.is_alive():
                return True
            self._enabled = True
            self._last_error = None
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="amadeus-cam-worker",
                daemon=True,
            )
            self._thread.start()
        world_state_buffer.update_camera_telemetry(active=True)
        return True

    def stop(self, timeout_sec: float = CAMERA_STOP_JOIN_TIMEOUT_SEC) -> None:
        """Stops the camera thread and guarantees physical webcam handle release before returning."""
        with self._lock:
            self._enabled = False
            self._latest_bgr = None
            self._latest_jpeg = None
            self._consecutive_misses = 0
            self._stop_event.set()
            thr = self._thread
            self._thread = None
        if thr is not None and thr.is_alive():
            thr.join(timeout=max(0.2, float(timeout_sec)))
        world_state_buffer.update_camera_telemetry(active=False, presence=False)
        world_state_buffer.clear_camera_summary()

    def _open_capture(self, cv2_mod: Any) -> Any:
        backends = [getattr(cv2_mod, "CAP_MSMF", 1400), getattr(cv2_mod, "CAP_DSHOW", 700), 0] if sys.platform == "win32" else [0]
        for be in backends:
            cap = cv2_mod.VideoCapture(self._camera_index, be) if be else cv2_mod.VideoCapture(self._camera_index)
            if cap is not None and cap.isOpened():
                cap.set(cv2_mod.CAP_PROP_FRAME_WIDTH, CAMERA_CAPTURE_WIDTH)
                cap.set(cv2_mod.CAP_PROP_FRAME_HEIGHT, CAMERA_CAPTURE_HEIGHT)
                return cap
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        return None

    def _run_loop(self) -> None:
        cap = None
        landmarker = None
        try:
            import cv2  # type: ignore[import-not-found]
            import mediapipe as mp  # type: ignore[import-not-found]

            try:
                cv2.setNumThreads(1)
            except Exception:
                pass

            yunet_path = get_yunet_model_path()
            fl_path = get_face_landmarker_model_path()
            if not yunet_path or not fl_path:
                self._last_error = "missing_camera_weights"
                return

            detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (CAMERA_FRAME_WIDTH, CAMERA_FRAME_HEIGHT),
                CAMERA_YUNET_SCORE_THRESHOLD,
                0.3,
                5,
            )

            base_opts = mp.tasks.BaseOptions(model_asset_path=str(fl_path))
            fl_opts = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(fl_opts)

            last_face_at = time.monotonic()

            while not self._stop_event.is_set():
                att = world_state_buffer.get_attention_gate()
                if self._paused or att.get("game_mode_active"):
                    # Release physical webcam handle immediately while paused or in fullscreen game!
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                    self._stop_event.wait(0.5)
                    continue

                if world_state_buffer.is_voice_busy():
                    # Cooperative yield: keep webcam handle open (no LED blink), skip YuNet/MediaPipe/JPEG CPU load
                    self._stop_event.wait(0.35)
                    continue

                if cap is None:
                    cap = self._open_capture(cv2)
                    if cap is None:
                        self._last_error = "camera_device_busy_or_unavailable"
                        self._stop_event.wait(2.0)
                        continue
                    self._last_error = None

                t0 = time.monotonic()
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    self._stop_event.wait(0.5)
                    continue

                if bgr.shape[1] > CAMERA_CAPTURE_WIDTH or bgr.shape[0] > CAMERA_CAPTURE_HEIGHT:
                    capture_bgr = cv2.resize(
                        bgr, (CAMERA_CAPTURE_WIDTH, CAMERA_CAPTURE_HEIGHT), interpolation=cv2.INTER_AREA
                    )
                else:
                    capture_bgr = bgr

                with self._lock:
                    self._latest_bgr = capture_bgr

                if capture_bgr.shape[1] != CAMERA_FRAME_WIDTH or capture_bgr.shape[0] != CAMERA_FRAME_HEIGHT:
                    small_bgr = cv2.resize(
                        capture_bgr, (CAMERA_FRAME_WIDTH, CAMERA_FRAME_HEIGHT), interpolation=cv2.INTER_AREA
                    )
                else:
                    small_bgr = capture_bgr

                detector.setInputSize((small_bgr.shape[1], small_bgr.shape[0]))
                _, faces = detector.detect(small_bgr)
                self._frames_processed += 1

                if self._preview_enabled:
                    rgb_prev = small_bgr[:, :, ::-1]
                    buf = io.BytesIO()
                    Image.fromarray(rgb_prev, mode="RGB").save(buf, format="JPEG", quality=68)
                    with self._lock:
                        self._latest_jpeg = buf.getvalue()
                        self._latest_jpeg_at = time.time()

                if faces is None or len(faces) == 0:
                    self._handle_face_miss()
                else:
                    self._consecutive_misses = 0
                    last_face_at = time.monotonic()
                    fx, fy, fw, fh = (float(faces[0][0]), float(faces[0][1]), float(faces[0][2]), float(faces[0][3]))
                    bbox_norm = (
                        (fx + fw * 0.5) / float(small_bgr.shape[1]),
                        (fy + fh * 0.5) / float(small_bgr.shape[0]),
                        fw / float(small_bgr.shape[1]),
                        fh / float(small_bgr.shape[0]),
                    )
                    rgb = np.ascontiguousarray(small_bgr[:, :, ::-1])
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = landmarker.detect(mp_img)
                    bs_map: Dict[str, float] = {}
                    if res.face_blendshapes:
                        for cat in res.face_blendshapes[0]:
                            bs_map[str(cat.category_name)] = float(cat.score)
                    tel = derive_symbolic_telemetry(
                        bs_map,
                        face_bbox_norm=bbox_norm,
                        blink_history=self._blink_history,
                    )
                    world_state_buffer.update_camera_telemetry(active=True, **tel)

                idle = (time.monotonic() - last_face_at) > CAMERA_IDLE_AFTER_SEC
                hz = CAMERA_IDLE_HZ if idle else self._target_hz
                interval = 1.0 / hz
                elapsed = time.monotonic() - t0
                self._stop_event.wait(max(0.05, interval - elapsed))
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.debug("[CanalB] camera worker exited with error: %s", exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            with self._lock:
                self._enabled = False
                self._latest_bgr = None
                self._latest_jpeg = None
                self._consecutive_misses = 0
            world_state_buffer.update_camera_telemetry(active=False, presence=False)
            world_state_buffer.clear_camera_summary()


camera_telemetry_worker = CameraTelemetryWorker()
