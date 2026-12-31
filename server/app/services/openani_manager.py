"""Subprocess lifecycle manager for the isolated OpenANI-1 NDJSON stdio producer.

Zero PyTorch / zero openani_vendor imports in the FastAPI CPU sidecar.
Launches server/scripts/openani_producer.py inside DATA_DIR/venvs/openani,
latches the resolved GPU/CPU device per session/start (preventing mid-utterance
oscillation), falls back to CPU on CUDA startup error, and cleans up on shutdown.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from app.core import config
from app.services import model_hub
from app.services.vram_profile import VramPolicyDecision, vram_coordinator

logger = logging.getLogger(__name__)

OPENANI_STARTUP_TIMEOUT_SEC = 45.0
OPENANI_INFER_TIMEOUT_SEC = 10.0


class OpenANIManager:
    def __init__(self) -> None:
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._io_lock = asyncio.Lock()
        self._locked_device: Optional[str] = None  # "gpu" | "cpu"
        self._ready_meta: Dict[str, Any] = {}
        self._active_turn_id: Optional[str] = None
        self._in_flight_infer: bool = False

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def get_locked_device(self) -> Optional[str]:
        return self._locked_device if self.is_running() else None

    def status_snapshot(self) -> Dict[str, Any]:
        installed = model_hub.is_openani_installed()
        dec = vram_coordinator.evaluate()
        return {
            "installed": installed,
            "running": self.is_running(),
            "mode": dec.openani_mode,
            "recommended_device": dec.openani_device,
            "locked_device": self.get_locked_device(),
            "reason_code": dec.openani_reason_code,
            "fps": int(self._ready_meta.get("fps") or 30),
            "has_face": bool(self._ready_meta.get("has_face", False)),
        }

    def _build_launch_command(self, target_device: str) -> Optional[list[str]]:
        venv_py = model_hub.get_openani_venv_python()
        if target_device == "gpu":
            unified_py = model_hub.get_gpu_worker_venv_python()
            if unified_py.is_file() and model_hub.read_gpu_worker_ready_manifest() is not None:
                venv_py = unified_py
        weights = model_hub.get_openani_weight_paths()
        producer_script = config.SERVER_DIR / "scripts" / "openani_producer.py"
        if not venv_py.is_file() or weights is None or not producer_script.is_file():
            return None
        body_path, face_path = weights
        cli_device = "cuda" if target_device == "gpu" else "cpu"
        cmd = [
            str(venv_py),
            "-u",
            str(producer_script),
            "--body",
            str(body_path),
            "--device",
            cli_device,
        ]
        if face_path.is_file():
            cmd.extend(["--face", str(face_path)])
        return cmd

    async def _spawn_and_handshake(self, target_device: str) -> Dict[str, Any]:
        cmd = self._build_launch_command(target_device)
        if not cmd:
            raise RuntimeError("OpenANI-1 runtime or weights are not installed.")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
        assert proc.stdout is not None
        try:
            raw_line = await asyncio.wait_for(
                proc.stdout.readline(), timeout=OPENANI_STARTUP_TIMEOUT_SEC
            )
        except Exception:
            await self._terminate_proc(proc)
            raise

        if not raw_line:
            await self._terminate_proc(proc)
            raise RuntimeError("OpenANI-1 producer exited before ready handshake.")

        msg = json.loads(raw_line.decode("utf-8", errors="replace").strip())
        if msg.get("type") != "ready":
            await self._terminate_proc(proc)
            raise RuntimeError(f"Unexpected OpenANI-1 handshake payload: {msg}")

        self._proc = proc
        actual_dev = "gpu" if msg.get("device") == "cuda" else "cpu"
        self._locked_device = actual_dev
        self._ready_meta = msg
        vram_coordinator.set_openani_locked_device(actual_dev)
        logger.info("[OpenANI-1] Producer ready (device=%s, has_face=%s)", actual_dev, msg.get("has_face"))
        return msg

    async def ensure_started(self) -> Dict[str, Any]:
        """Starts the producer if not running, latching the resolved VRAM device for the session."""
        async with self._lock:
            if self.is_running():
                return self._ready_meta

            if not model_hub.is_openani_installed():
                raise RuntimeError("OpenANI-1 pack is not installed.")

            dec = vram_coordinator.evaluate()
            if dec.openani_mode == "off" or dec.openani_device == "disabled":
                raise RuntimeError("OpenANI-1 is disabled by user override.")

            target = "gpu" if dec.openani_device == "gpu" else "cpu"
            try:
                return await self._spawn_and_handshake(target)
            except Exception as exc:
                if target == "gpu":
                    logger.warning(
                        "[OpenANI-1] GPU startup failed (%s); falling back to CPU for this session.",
                        exc,
                    )
                    return await self._spawn_and_handshake("cpu")
                raise

    async def infer_audio_window(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        await self.ensure_started()
        async with self._io_lock:
            if not self.is_running() or not self._proc or not self._proc.stdin or not self._proc.stdout:
                raise RuntimeError("OpenANI-1 producer is not running.")
            self._in_flight_infer = True
            self._active_turn_id = str(payload.get("turn_id") or "")
            try:
                req = {
                    "type": "audio_window",
                    "turn_id": self._active_turn_id,
                    "audio_clock_ms": int(payload.get("audio_clock_ms") or 0),
                    "turn_state": str(payload.get("turn_state") or "SPEAKING"),
                    "pcm24k_b64": str(payload.get("pcm24k_b64") or ""),
                    "garment_profile_id": str(payload.get("garment_profile_id") or "labcoat_default"),
                }
                self._proc.stdin.write((json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))
                await self._proc.stdin.drain()
                raw = await asyncio.wait_for(
                    self._proc.stdout.readline(), timeout=OPENANI_INFER_TIMEOUT_SEC
                )
                if not raw:
                    raise RuntimeError("OpenANI-1 producer closed stdout during inference.")
                return json.loads(raw.decode("utf-8", errors="replace").strip())
            except Exception:
                await self._terminate_proc(self._proc)
                self._proc = None
                self._locked_device = None
                vram_coordinator.set_openani_locked_device(None)
                raise
            finally:
                self._in_flight_infer = False

    async def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        if not self.is_running() or not self._proc or not self._proc.stdin or not self._proc.stdout:
            return
        async with self._io_lock:
            if not self.is_running() or not self._proc or not self._proc.stdin or not self._proc.stdout:
                return
            try:
                req = {
                    "type": "cancel",
                    "turn_id": str(turn_id or ""),
                    "barge_in_nonce": int(barge_in_nonce or 0),
                }
                self._proc.stdin.write((json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))
                await self._proc.stdin.drain()
                await asyncio.wait_for(self._proc.stdout.readline(), timeout=2.0)
            except Exception as exc:
                logger.warning("[OpenANI-1] Cancel failed (%s); resetting worker.", exc)
                await self._terminate_proc(self._proc)
                self._proc = None
                self._locked_device = None
                vram_coordinator.set_openani_locked_device(None)

    async def apply_policy_change(self, decision: VramPolicyDecision) -> None:
        """Applies user override cleanly: stops immediately when disabled, or restarts between turns if device changed."""
        if decision.openani_mode == "off" or decision.openani_device == "disabled":
            await self.shutdown()
            return
        if not self.is_running():
            return
        # Never oscillate mid-utterance; only cycle when idle and user forced a different device
        if self._in_flight_infer:
            return
        if decision.openani_mode == "cpu" and self._locked_device == "gpu":
            await self.shutdown()

    async def _terminate_proc(self, proc: Optional[asyncio.subprocess.Process]) -> None:
        if proc is None:
            return
        try:
            if proc.returncode is None and proc.stdin is not None:
                proc.stdin.write(b'{"type":"stop"}\n')
                await proc.stdin.drain()
                proc.stdin.close()
        except Exception:
            pass
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    async def shutdown(self) -> None:
        async with self._lock:
            proc = self._proc
            self._proc = None
            self._locked_device = None
            self._ready_meta = {}
            self._active_turn_id = None
            vram_coordinator.set_openani_locked_device(None)
            await self._terminate_proc(proc)

    def shutdown_sync(self) -> None:
        proc = self._proc
        self._proc = None
        self._locked_device = None
        self._ready_meta = {}
        self._active_turn_id = None
        vram_coordinator.set_openani_locked_device(None)
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except Exception:
                pass


openani_manager = OpenANIManager()
