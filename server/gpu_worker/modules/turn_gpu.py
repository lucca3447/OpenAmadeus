"""Lazy-loaded local GPU Turn Detector module (DuplexTurn Small v2.1, Apache-2.0).

Strictly for local 16 GB / 24 GB+ GPUs (!is_remote_url). Exposed on POST /v1/turn/predict
with Bearer authentication and consumed by turn_detector.py under an 80 ms hard timeout
with instant fallback to DuplexTurn Nano CPU ONNX.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None

DUPLEX_TURN_SMALL_REPO = "neilonix88/DuplexTurn"
DUPLEX_TURN_SMALL_COMMIT = "9083f0c1e10cd5409970276155f318883be490cc"
DUPLEX_TURN_SMALL_FILENAME = "duplexturn_small_v21.safetensors"


def _sigmoid(val: float) -> float:
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(val, 60.0)))
    z = math.exp(max(val, -60.0))
    return z / (1.0 + z)


def _decode_pcm16_b64(audio_pcm16_b64: str) -> np.ndarray:
    raw = base64.b64decode(audio_pcm16_b64)
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0


def resolve_duplex_turn_small_weights() -> Optional[Path]:
    env_path = (os.environ.get("AMADEUS_DUPLEX_TURN_SMALL_PATH") or "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    weights_dir = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip()
    candidates = []
    if weights_dir:
        candidates.append(Path(weights_dir) / "duplex_turn_small" / DUPLEX_TURN_SMALL_FILENAME)
        candidates.append(Path(weights_dir) / "duplex_turn" / DUPLEX_TURN_SMALL_FILENAME)
    server_dir = Path(__file__).resolve().parents[2]
    candidates.append(server_dir / "weights" / "duplex_turn_small" / DUPLEX_TURN_SMALL_FILENAME)
    candidates.append(server_dir / "weights" / "duplex_turn" / DUPLEX_TURN_SMALL_FILENAME)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class TurnGPUModule:
    """Lazy-loaded GPU runner for DuplexTurn Small on local 16 GB+ workers."""

    def __init__(self, gpu_lock: threading.Lock, gpu_executor: ThreadPoolExecutor) -> None:
        self._gpu_lock = gpu_lock
        self._gpu_executor = gpu_executor
        self._state_lock = threading.Lock()
        self.status: str = "idle"  # idle | loading | ready | error
        self.load_error: Optional[str] = None
        self._runner: Any = None
        self._weights_path: Optional[Path] = None

    def _ensure_loaded(self) -> None:
        with self._state_lock:
            if self._runner is not None and self.status == "ready":
                return
            self.status = "loading"
            self.load_error = None

        try:
            if torch is None or not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for DuplexTurn Small.")
            weights_path = resolve_duplex_turn_small_weights()
            if weights_path is None:
                raise FileNotFoundError(
                    "DuplexTurn Small weights not found locally. Install the duplex_turn_small pack via Model Hub."
                )
            # Optional upstream duplexturn package when installed in the unified GPU worker venv.
            from duplexturn.core import DuplexTurnModel  # type: ignore[import-not-found]

            runner = DuplexTurnModel.from_pretrained(str(weights_path.parent), device="cuda")
            with self._state_lock:
                self._runner = runner
                self._weights_path = weights_path
                self.status = "ready"
        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.load_error = str(exc)
            raise

    def trigger_load_async(self) -> None:
        if self.status in ("loading", "ready"):
            return
        self._gpu_executor.submit(self._ensure_loaded)

    def predict_sync(
        self,
        audio_pcm16_b64: str,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_loaded()
        wav = _decode_pcm16_b64(audio_pcm16_b64)
        with self._gpu_lock:
            with torch.inference_mode():
                result = self._runner.predict(wav, sample_rate=int(sample_rate))
        if isinstance(result, dict):
            prob = float(result.get("probability", result.get("eou_prob", 0.5)))
        else:
            raw_val = float(result)
            prob = raw_val if 0.0 <= raw_val <= 1.0 else _sigmoid(raw_val)
        prob = max(0.0, min(1.0, prob))
        thresh = max(0.05, min(0.95, float(threshold)))
        return {
            "complete": prob >= thresh,
            "probability": round(prob, 4),
            "backend": "duplex_turn_small_gpu",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def unload(self) -> None:
        with self._state_lock:
            self._runner = None
            self._weights_path = None
            self.status = "idle"
            self.load_error = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
