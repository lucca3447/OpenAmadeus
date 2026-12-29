"""Isolated NDJSON stdio producer for OpenANI-1 neural 3D motion & ARKit-52 face (Section 4.3).

Executed strictly inside DATA_DIR/venvs/openani (never imported by the CPU sidecar).
stdout carries ONLY NDJSON protocol messages; all diagnostics go to stderr.

Protocol (stdin -> stdout):
- stdin:
  {"type":"audio_window","turn_id":"...","audio_clock_ms":1240,"turn_state":"SPEAKING|PAUSE|TAIL|LISTENING","pcm24k_b64":"...","garment_profile_id":"labcoat_default"}
  {"type":"cancel","turn_id":"...","barge_in_nonce":3}
  {"type":"stop"}
- stdout:
  {"type":"ready","device":"cuda|cpu","fps":30,"has_face":true,"arkit_order":[...]}
  {"type":"pose_frames","turn_id":"...","start_clock_ms":1240,"fps":30,"joints_61":[...],"root_pos":[[x,y,z],...],"root_yaw":[...],"arkit_52":[[...52],...]}
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Reserve stdout strictly for NDJSON protocol; redirect stray print() calls to stderr.
_PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from app.services.openani_vendor import features, garment as cloth, model  # noqa: E402
from app.services.openani_vendor.checkpoint import load_checkpoint  # noqa: E402
from app.services.openani_vendor.data import (  # noqa: E402
    MEL_BEFORE,
    RATE,
    log_mel,
    turn_states,
)
from app.services.openani_vendor.live import tether  # noqa: E402
from app.services.openani_vendor.model import (  # noqa: E402
    FACE_DIM,
    HISTORY,
    LISTENING,
    MEL_BINS,
    MEL_FRAMES,
    PAUSE,
    SPEAKING,
    TAIL,
    WINDOW,
)

FPS = features.FPS  # 30
STEPS = 4  # 4-step distilled Euler flow matching
SAMPLES_PER_FRAME = RATE // FPS  # 800 samples @ 24 kHz

# Exact Apple ARKit-52 index order emitted by openani-1-face.safetensors
ARKIT_52_ORDER: Tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)

_TURN_STATE_MAP = {
    "SPEAKING": SPEAKING,
    "PAUSE": PAUSE,
    "TAIL": TAIL,
    "LISTENING": LISTENING,
}


def _emit(payload: Dict[str, Any]) -> None:
    _PROTOCOL_OUT.write(json.dumps(payload, separators=(",", ":")) + "\n")
    _PROTOCOL_OUT.flush()


def _build_garment_profile(profile_id: str, device: str) -> torch.Tensor:
    """Returns [1, 18, 8] garment collision profile tensor in hip frame."""
    clean = (profile_id or "").strip().lower()
    if clean in ("", "none", "bare"):
        return cloth.none(1, device=device)

    # labcoat_default: 18 height bands (4 cm each from -0.64 m below hips up to +0.04 m)
    # Gives arms ~17-22 cm lateral clearance along mid-thigh/hip so hands do not clip through lab coat panels.
    prof = cloth.none(1, device="cpu")
    if clean in ("labcoat_default", "coat", "skirt_narrow"):
        for band in range(3, 17):
            # Wider near hem (band 3), slightly tapered near waist (band 16)
            t = (band - 3) / 13.0
            half_x = 0.22 - 0.04 * t
            z_min = -0.17 + 0.03 * t
            z_max = 0.16 - 0.02 * t
            diag = 0.7071 * (half_x + z_max)
            prof[0, band] = torch.tensor(
                [-half_x, half_x, z_min, z_max, diag, diag, diag, diag],
                dtype=torch.float32,
            )
    return prof.to(device)


class OpenAniStreamingEngine:
    """Stateful 4-step flow-matching body + face streaming engine with rolling PCM context & rewind."""

    def __init__(
        self,
        body_path: Path,
        face_path: Optional[Path],
        device: str,
        style: int = 18,
        seed: int = 42,
    ) -> None:
        self.device = device
        self.style_id = int(style)
        self.rng = torch.Generator(device=device).manual_seed(int(seed))

        pack = load_checkpoint(body_path)
        self.ae = model.MotionAutoencoder(**pack["ae"]["options"]).to(device).eval()
        self.ae.load_state_dict(pack["ae"]["weights"])

        gestures = list(pack["body"].get("gestures", ()))
        self.flow = model.body_flow(gestures=max(len(gestures), 1), **pack["body"]["options"]).to(device).eval()
        self.flow.load_state_dict(pack["body"]["weights"])
        self.stats = {
            k: v.to(device) if torch.is_tensor(v) else v
            for k, v in pack["body"]["stats"].items()
        }
        self.offsets = pack["body"]["offsets"]
        self.rest = np.asarray(pack["rest"], dtype=np.float32)

        self.mel_mean = float(self.stats["mel_mean"])
        self.mel_std = float(self.stats["mel_std"])
        self.silence_mel = float((np.log(1e-5) - self.mel_mean) / self.mel_std)

        self.face_flow = None
        self.face_stats = None
        self.face_rest = None
        if face_path is not None and face_path.is_file():
            face_pack = load_checkpoint(face_path)
            fopts = dict(face_pack["options"])
            fopts["gestures"] = max(len(face_pack.get("gestures", ())), 1)
            fnet = model.face_flow(**fopts).to(device).eval()
            fnet.load_state_dict(face_pack["ema"], strict=False)
            self.face_flow = fnet
            self.face_stats = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in face_pack["stats"].items()
            }
            fmean = self.face_stats["face_mean"].detach().float().cpu().numpy()
            self.face_rest = np.repeat(fmean[None, :], HISTORY, axis=0).astype(np.float32)

        self._garment_cache: Dict[str, torch.Tensor] = {}
        self.shown: Optional[np.ndarray] = None
        self.face_shown: Optional[np.ndarray] = None
        # Rolling past PCM tail (0.5 s = 12000 samples) for seamless MEL_BEFORE context
        self._past_pcm = np.zeros(MEL_BEFORE * (RATE // (FPS * 2)), dtype=np.float32)
        self._active_turn_id: Optional[str] = None

    def _get_garment(self, profile_id: str) -> torch.Tensor:
        key = (profile_id or "labcoat_default").strip().lower()
        cached = self._garment_cache.get(key)
        if cached is None:
            cached = _build_garment_profile(key, self.device)
            self._garment_cache[key] = cached
        return cached

    def cancel(self) -> None:
        self._past_pcm.fill(0.0)
        self._active_turn_id = None
        # Keep shown pose smoothly anchored near rest on next speech onset
        self.shown = None
        self.face_shown = None

    @torch.no_grad()
    def infer_audio_window(
        self,
        *,
        turn_id: str,
        audio_clock_ms: int,
        turn_state_name: str,
        pcm_float32: np.ndarray,
        garment_profile_id: str,
    ) -> Dict[str, Any]:
        if turn_id != self._active_turn_id:
            self._past_pcm.fill(0.0)
            self._active_turn_id = turn_id

        n_samples = int(pcm_float32.size)
        n_frames_in = max(1, int(np.ceil(n_samples / SAMPLES_PER_FRAME)))
        n_windows = max(1, (n_frames_in + WINDOW - 1) // WINDOW)
        total_frames = n_windows * WINDOW

        # Build normalized log-mel covering [past_pcm | current_pcm | future_pad]
        mel_past_samples = len(self._past_pcm)
        future_pad_samples = (MEL_FRAMES - MEL_BEFORE) * (RATE // (FPS * 2))
        combined = np.concatenate(
            [
                self._past_pcm,
                pcm_float32,
                np.zeros(max(0, total_frames * SAMPLES_PER_FRAME - n_samples + future_pad_samples), dtype=np.float32),
            ]
        )
        total_mel_pose_frames = total_frames + (MEL_FRAMES // 2) + 2
        raw_mel = log_mel(combined, total_mel_pose_frames)
        norm_mel = (raw_mel - self.mel_mean) / self.mel_std

        # Update rolling past PCM tail for the next incoming chunk
        if n_samples >= mel_past_samples:
            self._past_pcm = pcm_float32[-mel_past_samples:].copy()
        elif n_samples > 0:
            self._past_pcm = np.concatenate([self._past_pcm[n_samples:], pcm_float32]).astype(np.float32)

        inferred_states, _ = turn_states(pcm_float32, total_frames)
        explicit_state = _TURN_STATE_MAP.get((turn_state_name or "").upper())
        if explicit_state == LISTENING:
            inferred_states[:] = LISTENING

        garment = self._get_garment(garment_profile_id)
        style_t = torch.full((1,), self.style_id, dtype=torch.long, device=self.device)
        gesture_t = torch.zeros((1,), dtype=torch.long, device=self.device)
        cue_t = torch.zeros((1, 2), dtype=torch.float32, device=self.device)
        anchor_t = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
        command_t = torch.zeros((1, 5), dtype=torch.float32, device=self.device)

        all_joints: List[List[List[float]]] = []
        all_root_pos: List[List[float]] = []
        all_root_yaw: List[float] = []
        all_arkit: List[List[float]] = []

        for w_idx in range(n_windows):
            f0 = w_idx * WINDOW
            mel_start = f0 * 2
            mel_slice = norm_mel[mel_start : mel_start + MEL_FRAMES]
            if len(mel_slice) < MEL_FRAMES:
                pad_rows = np.full((MEL_FRAMES - len(mel_slice), MEL_BINS), self.silence_mel, dtype=np.float32)
                mel_slice = np.concatenate([mel_slice, pad_rows], axis=0)
            mel_t = torch.from_numpy(mel_slice[None]).to(self.device)

            win_states = inferred_states[f0 : f0 + WINDOW]
            turn_t = torch.from_numpy(win_states[None]).to(self.device)
            rem_frames = max(0, total_frames - f0)
            rem_t = torch.full((1,), min(1.0, rem_frames / float(FPS * 4)), dtype=torch.float32, device=self.device)

            if self.shown is None:
                start_feat = self.rest
                root_xz = (0.0, 0.0)
                yaw = 0.0
            else:
                start_feat = features.encode(self.shown[-HISTORY:])[0]
                # Gentle leash toward rest pose to keep continuous speech centered
                start_feat = start_feat + 0.03 * (self.rest - start_feat)
                fwd = Rotation.from_quat(self.shown[-1, 183:187], scalar_first=True).apply([0.0, 0.0, 1.0])
                root_xz = (float(self.shown[-1, 0]), float(self.shown[-1, 2]))
                yaw = float(np.arctan2(fwd[0], fwd[2]))

            hist_t = (
                (torch.from_numpy(np.asarray(start_feat, dtype=np.float32)).to(self.device) - self.stats["mean"])
                / self.stats["std"]
            )[None]
            noise_t = torch.randn(
                1, model.LATENT_TOKENS, model.LATENT_DIM, device=self.device, generator=self.rng
            )

            latent = (
                self.flow.sample(
                    hist_t,
                    mel_t,
                    turn_t,
                    rem_t,
                    style_t,
                    gesture_t,
                    cue_t,
                    anchor_t,
                    steps=STEPS,
                    guidance=1.0,
                    noise=noise_t,
                    garment=garment,
                    command=command_t,
                )
                * self.stats["latent_std"]
            )
            made_feat = (
                self.ae.decode(hist_t, latent)[0].float() * self.stats["std"] + self.stats["mean"]
            ).cpu().numpy()

            decoded = features.decode(
                np.concatenate((np.asarray(start_feat, dtype=np.float32)[-1:], made_feat)),
                self.offsets,
                root_xz,
                yaw,
            )
            decoded = tether(decoded, (0.0, 0.0, 0.0), 1.0)
            self.shown = decoded[1:]

            # Extract 61 local quaternions [x, y, z, w], root_pos [x, y, z], and root_yaw per frame
            for fr in self.shown:
                quats_wxyz = fr[183:].reshape(features.BONES, 4)
                # Convert scalar-first (w, x, y, z) -> scalar-last [x, y, z, w] rounded for compact NDJSON
                joints_xyzw = [
                    [round(float(q[1]), 5), round(float(q[2]), 5), round(float(q[3]), 5), round(float(q[0]), 5)]
                    for q in quats_wxyz
                ]
                all_joints.append(joints_xyzw)
                all_root_pos.append([round(float(fr[0]), 5), round(float(fr[1]), 5), round(float(fr[2]), 5)])
                pelvis_fwd = Rotation.from_quat(fr[183:187], scalar_first=True).apply([0.0, 0.0, 1.0])
                all_root_yaw.append(round(float(np.arctan2(pelvis_fwd[0], pelvis_fwd[2])), 5))

            # Optional 52-channel ARKit face flow model
            if self.face_flow is not None and self.face_stats is not None and self.face_rest is not None:
                fstart = self.face_rest if self.face_shown is None else self.face_shown[-HISTORY:]
                fhist = (
                    (torch.from_numpy(np.asarray(fstart, dtype=np.float32)).to(self.device) - self.face_stats["face_mean"])
                    / self.face_stats["face_std"]
                )[None]
                fnoise = torch.randn(1, WINDOW, FACE_DIM, device=self.device, generator=self.rng)
                known = self.face_flow.condition.style.num_embeddings
                fstyle = style_t if self.style_id < known else torch.zeros_like(style_t)
                fmade = (
                    self.face_flow.sample(
                        fhist,
                        mel_t,
                        turn_t,
                        rem_t,
                        fstyle,
                        gesture_t,
                        cue_t,
                        anchor_t,
                        steps=STEPS,
                        guidance=1.0,
                        noise=fnoise,
                    )[0].float()
                    * self.face_stats["face_std"]
                    + self.face_stats["face_mean"]
                ).clamp(0.0, 1.0).cpu().numpy()
                self.face_shown = fmade
                for frow in fmade:
                    all_arkit.append([round(float(v), 4) for v in frow])
            else:
                for _ in range(WINDOW):
                    all_arkit.append([0.0] * FACE_DIM)

        # Trim emitted frames to requested window length + small tail cushion so rewind stays clean
        emit_count = min(len(all_joints), max(n_frames_in, WINDOW))
        return {
            "type": "pose_frames",
            "turn_id": turn_id,
            "start_clock_ms": int(audio_clock_ms),
            "fps": FPS,
            "joints_61": all_joints[:emit_count],
            "root_pos": all_root_pos[:emit_count],
            "root_yaw": all_root_yaw[:emit_count],
            "arkit_52": all_arkit[:emit_count],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenANI-1 NDJSON stdio motion producer")
    parser.add_argument("--body", required=True, help="Path to openani-1-body.safetensors")
    parser.add_argument("--face", default="", help="Optional path to openani-1-face.safetensors")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--style", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[OpenANI-1] CUDA requested but unavailable; falling back to CPU.", file=sys.stderr, flush=True)
        device = "cpu"
    if device == "cpu":
        cpu_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
        torch.set_num_threads(cpu_threads)

    body_path = Path(args.body)
    face_path = Path(args.face) if args.face else None

    engine = OpenAniStreamingEngine(
        body_path=body_path,
        face_path=face_path,
        device=device,
        style=args.style,
        seed=args.seed,
    )
    _emit(
        {
            "type": "ready",
            "device": device,
            "fps": FPS,
            "has_face": engine.face_flow is not None,
            "arkit_order": list(ARKIT_52_ORDER),
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            print(f"[OpenANI-1] Invalid JSON on stdin: {exc}", file=sys.stderr, flush=True)
            continue

        kind = msg.get("type")
        if kind == "stop":
            break
        if kind == "cancel":
            engine.cancel()
            _emit(
                {
                    "type": "cancelled",
                    "turn_id": str(msg.get("turn_id") or ""),
                    "barge_in_nonce": int(msg.get("barge_in_nonce") or 0),
                }
            )
            continue
        if kind == "audio_window":
            try:
                pcm_b64 = str(msg.get("pcm24k_b64") or "")
                raw_bytes = base64.b64decode(pcm_b64) if pcm_b64 else b""
                if len(raw_bytes) % 2 != 0:
                    raw_bytes = raw_bytes[:-1]
                pcm_f32 = (
                    np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
                    if raw_bytes
                    else np.zeros(SAMPLES_PER_FRAME * WINDOW, dtype=np.float32)
                )
                out = engine.infer_audio_window(
                    turn_id=str(msg.get("turn_id") or ""),
                    audio_clock_ms=int(msg.get("audio_clock_ms") or 0),
                    turn_state_name=str(msg.get("turn_state") or "SPEAKING"),
                    pcm_float32=pcm_f32,
                    garment_profile_id=str(msg.get("garment_profile_id") or "labcoat_default"),
                )
                _emit(out)
            except Exception as exc:
                print(f"[OpenANI-1] Inference error: {exc}", file=sys.stderr, flush=True)
                _emit({"type": "error", "detail": str(exc)[:240]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
