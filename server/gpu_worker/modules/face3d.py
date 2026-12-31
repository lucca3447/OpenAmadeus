"""Minimal Apache-2.0 GPU 3D Face module (`LAM_Audio2Expression`) for the Unified GPU Worker.

Ported minimal PyTorch inference backbone from Alibaba 3DAIGC `LAM_Audio2Expression`
(Apache License 2.0) without heavy training/demo dependencies (`gradio`, `opencv`, `librosa`,
`addict`, `yapf`).

Design invariants:
- Static embedded `Wav2Vec2Config` (zero runtime download of `facebook/wav2vec2-base-960h`,
  100% compatible with `HF_HUB_OFFLINE=1`).
- `transformers==5.15.1` compatible: keeps `sdpa` attention (never sets `output_attentions=True`),
  with automatic fallback to `eager` if `sdpa` is unavailable.
- Zero-pickle security (ADR-08): safe `.tar` extraction with anti-path-traversal / symlink checks
  and strict `torch.load(..., map_location="cpu", weights_only=True)` + optional `.safetensors`
  local cache conversion.
- Pure-NumPy 23-tap Hann-windowed sinc FIR anti-aliasing downsample (24 kHz -> 16 kHz) and
  per-`turn_id` fractional frame accumulator (`round(total_samples_16k * 30 / 16000)`) for
  zero A/V drift and instant barge-in reset.
- Explicit ARKit-52 permutation from LAM's alphabetical `ARKitBlendShape` channel order to
  canonical Apple ARKit-52 order (`arkit_order: "apple"`).
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import math
import os
from pathlib import Path
import tarfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

INPUT_SAMPLE_RATE = 24000
MODEL_SAMPLE_RATE = 16000
OUTPUT_FPS = 30
ARKIT_CHANNEL_COUNT = 52
STREAM_CONTEXT_FRAMES = 64
STREAM_CONTEXT_SAMPLES_16K = (MODEL_SAMPLE_RATE * STREAM_CONTEXT_FRAMES) // OUTPUT_FPS  # 34133

FACE3D_LAM_HF_REPO = "3DAIGC/LAM_audio2exp"
FACE3D_LAM_HF_REVISION = "0fe5f4dbb283ec7d9c01688681e6e4b6ac314858"
FACE3D_LAM_HF_FILENAME = "LAM_audio2exp_streaming.tar"
FACE3D_LAM_ARCHIVE_SHA256 = "0877f419b1b7b6856479b743b71625ad478f97434404e91288f9f0d6d516b97a"

# Exact 52-channel alphabetical order used by LAM_Audio2Expression (`models/utils.py:ARKitBlendShape`)
LAM_ARKIT_52_ORDER: Tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

# Canonical Apple ARKit-52 order expected by OpenAniRetargeter (`arkit_order: "apple"`)
APPLE_ARKIT_52_ORDER: Tuple[str, ...] = (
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

_LAM_INDEX_BY_NAME: Dict[str, int] = {name: idx for idx, name in enumerate(LAM_ARKIT_52_ORDER)}
LAM_TO_APPLE_INDEX: Tuple[int, ...] = tuple(_LAM_INDEX_BY_NAME[name] for name in APPLE_ARKIT_52_ORDER)

# Static Wav2Vec2-base-960h config (offline-safe, zero Hugging Face download at runtime)
WAV2VEC2_BASE_960H_CONFIG: Dict[str, Any] = {
    "activation_dropout": 0.1,
    "apply_spec_augment": True,
    "attention_dropout": 0.1,
    "bos_token_id": 1,
    "codevector_dim": 256,
    "contrastive_logits_temperature": 0.1,
    "conv_bias": False,
    "conv_dim": [512, 512, 512, 512, 512, 512, 512],
    "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
    "conv_stride": [5, 2, 2, 2, 2, 2, 2],
    "ctc_loss_reduction": "sum",
    "ctc_zero_infinity": False,
    "diversity_loss_weight": 0.1,
    "do_stable_layer_norm": False,
    "eos_token_id": 2,
    "feat_extract_activation": "gelu",
    "feat_extract_dropout": 0.0,
    "feat_extract_norm": "group",
    "feat_proj_dropout": 0.1,
    "feat_quantizer_dropout": 0.0,
    "final_dropout": 0.1,
    "gradient_checkpointing": False,
    "hidden_act": "gelu",
    "hidden_dropout": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-05,
    "layerdrop": 0.1,
    "mask_feature_length": 10,
    "mask_feature_prob": 0.0,
    "mask_time_length": 10,
    "mask_time_prob": 0.05,
    "model_type": "wav2vec2",
    "num_attention_heads": 12,
    "num_codevector_groups": 2,
    "num_codevectors_per_group": 320,
    "num_conv_pos_embedding_groups": 16,
    "num_conv_pos_embeddings": 128,
    "num_feat_extract_layers": 7,
    "num_hidden_layers": 12,
    "num_negatives": 100,
    "pad_token_id": 0,
    "proj_codevector_dim": 256,
    "vocab_size": 32,
}


def permute_lam_to_apple(frames: np.ndarray) -> np.ndarray:
    """Reorders LAM ARKit-52 frames [T, 52] into canonical Apple ARKit-52 order."""
    arr = np.asarray(frames, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or arr.shape[1] < ARKIT_CHANNEL_COUNT:
        raise ValueError(f"Expected ARKit-52 array [T, 52], got {tuple(arr.shape)}")
    reordered = arr[:, LAM_TO_APPLE_INDEX]
    return reordered[0] if single else reordered


def build_lowpass_fir_kernel(
    num_taps: int = 23,
    cutoff_hz: float = 7200.0,
    sample_rate_hz: float = float(INPUT_SAMPLE_RATE),
) -> np.ndarray:
    """Builds a normalized odd-length Hann-windowed sinc low-pass FIR kernel in pure NumPy."""
    taps = max(5, int(num_taps))
    if taps % 2 == 0:
        taps += 1
    fc = max(1e-4, min(0.49, float(cutoff_hz) / float(sample_rate_hz)))
    mid = (taps - 1) / 2.0
    n = np.arange(taps, dtype=np.float64) - mid
    kernel = (2.0 * fc * np.sinc(2.0 * fc * n)) * np.hanning(taps)
    total = float(np.sum(kernel))
    if abs(total) > 1e-12:
        kernel /= total
    return kernel.astype(np.float32)


_FIR_LPF_24K_TO_16K: np.ndarray = build_lowpass_fir_kernel(23, 7200.0, float(INPUT_SAMPLE_RATE))


def downsample_24k_to_16k_fir(pcm_24k: np.ndarray) -> np.ndarray:
    """Downsamples mono float32 audio from 24 kHz to 16 kHz (3:2) with 23-tap FIR anti-aliasing."""
    x = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    filtered = np.convolve(x, _FIR_LPF_24K_TO_16K, mode="same").astype(np.float32, copy=False) if n >= _FIR_LPF_24K_TO_16K.shape[0] else x
    out_len = max(1, (n * 2) // 3)
    out = np.empty((out_len,), dtype=np.float32)
    even_count = (out_len + 1) // 2
    out[0::2] = filtered[np.minimum(np.arange(even_count, dtype=np.int64) * 3, n - 1)]
    odd_count = out_len // 2
    if odd_count > 0:
        lo = np.minimum(np.arange(odd_count, dtype=np.int64) * 3 + 1, n - 1)
        hi = np.minimum(lo + 1, n - 1)
        out[1::2] = 0.5 * (filtered[lo] + filtered[hi])
    return out


def pcm16le_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Decodes signed 16-bit little-endian mono PCM bytes into [-1.0, 1.0] float32."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.zeros((0,), dtype=np.float32)
    return (np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0).clip(-1.0, 1.0)


def validate_tar_member_safe(member: tarfile.TarInfo) -> None:
    """Fail-closed validation against zip-slip / path traversal, symlinks, and special files."""
    raw = member.name or ""
    norm = raw.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/") or (parts and ":" in parts[0]) or ".." in parts:
        raise ValueError(f"Unsafe tar member path blocked (path traversal): {raw!r}")
    if member.issym() or member.islnk():
        raise ValueError(f"Unsafe tar link member blocked: {raw!r}")
    if not member.isdir() and not member.isfile():
        raise ValueError(f"Unsafe special tar member blocked: {raw!r}")


def extract_lam_tar_safe(
    tar_path: Path,
    dest_dir: Path,
    *,
    expected_sha256: Optional[str] = None,
    max_extracted_bytes: int = 600 * 1024 * 1024,
) -> Path:
    """Extracts a LAM `.tar` archive safely (anti-traversal, optional SHA-256 check) and returns the checkpoint path."""
    if expected_sha256 is not None:
        h = hashlib.sha256()
        with open(tar_path, "rb") as f:
            for chunk in iter(lambda: f.read(256 * 1024), b""):
                h.update(chunk)
        actual = h.hexdigest().lower()
        if actual != expected_sha256.strip().lower():
            raise ValueError(f"SHA-256 mismatch for {tar_path.name}: expected {expected_sha256.lower()}, got {actual}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    total_written = 0
    extracted_files: List[Path] = []

    with tarfile.open(tar_path, mode="r:*") as tf:
        members = tf.getmembers()
        for member in members:
            validate_tar_member_safe(member)
            if not member.isfile():
                continue
            target = (dest_resolved / member.name).resolve()
            if not target.is_relative_to(dest_resolved) or target == dest_resolved:
                raise ValueError(f"Tar extraction escaped target directory: {member.name!r}")
            total_written += int(member.size)
            if total_written > max_extracted_bytes:
                raise ValueError(f"Tar extracted size exceeds safety ceiling ({max_extracted_bytes} bytes).")

        for member in members:
            if not member.isfile():
                continue
            target = (dest_resolved / member.name).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(target, "wb") as dst:
                while True:
                    buf = src.read(256 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            extracted_files.append(target)

    for ext in (".safetensors", ".pth", ".pt", ".ckpt", ".bin", ".tar"):
        matches = [fp for fp in extracted_files if fp.suffix.lower() == ext]
        if matches:
            matches.sort(key=lambda p: (-p.stat().st_size, str(p)))
            return matches[0]
    if extracted_files:
        return max(extracted_files, key=lambda p: p.stat().st_size)
    raise FileNotFoundError(f"No weight file found inside {tar_path.name}")


def load_lam_state_dict_safe(
    weight_path: Path,
    *,
    safetensors_cache_path: Optional[Path] = None,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Loads LAM checkpoint weights strictly without pickle (`weights_only=True` or `.safetensors`)."""
    tmod = torch_module if torch_module is not None else torch
    if safetensors_cache_path is not None and safetensors_cache_path.is_file():
        from safetensors.torch import load_file as st_load_file

        return dict(st_load_file(str(safetensors_cache_path), device="cpu"))

    if weight_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file as st_load_file

        return dict(st_load_file(str(weight_path), device="cpu"))

    if tmod is None:
        raise RuntimeError("PyTorch is required to load LAM_Audio2Expression checkpoints.")

    # Strict ADR-08 zero-pickle load: never fall back to weights_only=False
    raw = tmod.load(str(weight_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError("Unsupported LAM checkpoint payload: expected state_dict mapping.")

    cleaned: Dict[str, Any] = OrderedDict()
    for k, v in raw.items():
        key = str(k)
        if key.startswith("module."):
            key = key[7:]
        if key.startswith("backbone."):
            key = key[9:]
        cleaned[key] = v

    if safetensors_cache_path is not None and cleaned:
        try:
            from safetensors.torch import save_file as st_save_file

            safetensors_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tensor_only = {k: v.contiguous() for k, v in cleaned.items() if hasattr(v, "contiguous")}
            if tensor_only:
                st_save_file(tensor_only, str(safetensors_cache_path))
        except Exception:
            pass
    return cleaned


# --- Minimal Apache-2.0 PyTorch Audio2Expression backbone (~150 lines) ---
if nn is not None:

    def _linear_interp(features: "torch.Tensor", output_len: int) -> "torch.Tensor":
        return F.interpolate(features.transpose(1, 2), size=max(1, int(output_len)), align_corners=True, mode="linear").transpose(1, 2)

    class _ConvNormRelu1D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, *, residual: bool = False, norm: str = "ln") -> None:
            super().__init__()
            self.residual = residual
            self.norm_type = norm
            if residual:
                self.residual_layer = (
                    nn.Identity() if in_ch == out_ch else nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=1, padding=1))
                )
            self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
            self.norm = nn.LayerNorm(out_ch) if norm == "ln" else nn.BatchNorm1d(out_ch)
            self.dropout = nn.Dropout(p=0.0)
            self.relu = nn.ReLU()

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if self.norm_type == "ln":
                out = self.norm(self.dropout(self.conv(x)).transpose(1, 2)).transpose(1, 2)
            else:
                out = self.norm(self.dropout(self.conv(x)))
            if self.residual:
                out = out + self.residual_layer(x)
            return self.relu(out)

    class _SeqTranslator1D(nn.Module):
        def __init__(self, c_in: int, c_out: int, min_layers: int = 3, norm: str = "ln") -> None:
            super().__init__()
            layers = [_ConvNormRelu1D(c_in, c_out, residual=True, norm=norm)]
            for _ in range(max(0, min_layers - 1)):
                layers.append(_ConvNormRelu1D(c_out, c_out, residual=True, norm=norm))
            self.conv_layers = nn.Sequential(*layers)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.conv_layers(x)

    class _AudioIdentityEncoder(nn.Module):
        def __init__(self, hidden_dim: int = 512, num_identity_classes: int = 12, identity_feat_dim: int = 64) -> None:
            super().__init__()
            self.id_mlp = nn.Conv1d(num_identity_classes, identity_feat_dim, 1, 1)
            self.first_net = _SeqTranslator1D(hidden_dim + identity_feat_dim, hidden_dim, min_layers=3, norm="ln")
            # Kept for strict checkpoint state_dict key compatibility with LAM_audio2exp_streaming.tar
            self.grus = nn.GRU(hidden_dim, hidden_dim, 1, batch_first=True)
            self.dropout = nn.Dropout(0.1)

        def forward(self, audio_features: "torch.Tensor", identity: "torch.Tensor") -> "torch.Tensor":
            x = self.dropout(audio_features)
            id_feat = self.id_mlp(identity.reshape(identity.shape[0], -1, 1).repeat(1, 1, x.shape[2]).to(x.dtype))
            return self.first_net(torch.cat([x, id_feat], dim=1))

    def _build_wav2vec2_encoder(config_dict: Dict[str, Any]) -> nn.Module:
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        class _LAMWav2Vec2Model(Wav2Vec2Model):
            def __init__(self, cfg: Wav2Vec2Config) -> None:
                super().__init__(cfg)
                self.lm_head = nn.Linear(1024, 32)

            def forward(self, input_values: "torch.Tensor", frame_num: Optional[int] = None) -> "torch.Tensor":
                # Keep sdpa compatible on transformers==5.15.1 (never force output_attentions=True)
                hidden = self.feature_extractor(input_values).transpose(1, 2)
                target_len = frame_num if frame_num is not None else max(1, int((hidden.shape[1] / 50.0) * OUTPUT_FPS))
                hidden = _linear_interp(hidden, target_len)
                hidden = self.feature_projection(hidden)[0]
                return self.encoder(hidden, output_attentions=False, output_hidden_states=False, return_dict=True).last_hidden_state

        cfg = Wav2Vec2Config(**config_dict)
        try:
            return _LAMWav2Vec2Model(cfg)
        except Exception:
            cfg._attn_implementation = "eager"
            return _LAMWav2Vec2Model(cfg)

    class Audio2Expression(nn.Module):
        """Minimal streaming Audio2Expression PyTorch network (97.9M params, Apache-2.0)."""

        def __init__(
            self,
            *,
            num_identity_classes: int = 12,
            identity_feat_dim: int = 64,
            hidden_dim: int = 512,
            expression_dim: int = ARKIT_CHANNEL_COUNT,
            decoder_depth: int = 3,
        ) -> None:
            super().__init__()
            self.num_identity_classes = num_identity_classes
            self.audio_encoder = _build_wav2vec2_encoder(WAV2VEC2_BASE_960H_CONFIG)
            self.feature_projection = nn.Linear(768, hidden_dim)
            self.identity_encoder = _AudioIdentityEncoder(hidden_dim, num_identity_classes, identity_feat_dim)
            self.decoder = nn.ModuleList([nn.Sequential(*[_ConvNormRelu1D(hidden_dim, hidden_dim, norm="ln") for _ in range(decoder_depth)])])
            self.output_proj = nn.Linear(hidden_dim, expression_dim)

        def forward(self, audio_16k: "torch.Tensor", id_idx: int = 0, time_steps: Optional[int] = None) -> "torch.Tensor":
            steps = time_steps if time_steps is not None else max(1, math.ceil(audio_16k.shape[1] / float(MODEL_SAMPLE_RATE) * OUTPUT_FPS))
            hidden = self.audio_encoder(audio_16k.flatten(start_dim=1), frame_num=steps)
            feats = self.feature_projection(hidden).transpose(1, 2)
            id_vec = F.one_hot(torch.tensor([id_idx], device=audio_16k.device), self.num_identity_classes).to(feats.dtype)
            feats = self.identity_encoder(feats, id_vec)
            feats = self.decoder[0](feats).permute(0, 2, 1)
            return torch.sigmoid(self.output_proj(feats))


class FractionalFrameAccumulator:
    """Zero-drift per-turn frame budget tracker (`round(total_samples_16k * 30 / 16000)`)."""

    def __init__(self, fps: int = OUTPUT_FPS, sample_rate: int = MODEL_SAMPLE_RATE) -> None:
        self._fps = int(fps)
        self._sr = int(sample_rate)
        self.turn_id: Optional[str] = None
        self.total_samples_16k: int = 0
        self.emitted_frames: int = 0

    def reset(self) -> None:
        self.turn_id = None
        self.total_samples_16k = 0
        self.emitted_frames = 0

    def next_frame_count(self, num_samples_16k: int, turn_id: Optional[str] = None) -> int:
        if turn_id is not None and turn_id != self.turn_id:
            self.turn_id = turn_id
            self.total_samples_16k = 0
            self.emitted_frames = 0
        self.total_samples_16k += max(0, int(num_samples_16k))
        target_total = max(self.emitted_frames + 1, int(round(self.total_samples_16k * self._fps / float(self._sr))))
        want = max(1, target_total - self.emitted_frames)
        self.emitted_frames += want
        return want


class Face3DModule:
    """Lazy-loaded GPU `face3d` module running `LAM_Audio2Expression` for `WS /v1/motion/ws`."""

    def __init__(
        self,
        gpu_lock: threading.Lock,
        gpu_executor: ThreadPoolExecutor,
        *,
        weights_resolver: Optional[Callable[[], Optional[Path]]] = None,
    ) -> None:
        self._gpu_lock = gpu_lock
        self._gpu_executor = gpu_executor
        self._weights_resolver = weights_resolver or self._default_weights_path
        self._state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.status: str = "idle"  # idle | loading | ready | error
        self.load_error: Optional[str] = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._cuda_stream: Any = None
        self._context_audio_16k: Optional[np.ndarray] = None
        self._accumulator = FractionalFrameAccumulator()
        self._cancelled_nonce: int = -1

    @staticmethod
    def _is_offline_mode() -> bool:
        return any(
            (os.environ.get(k) or "").strip().lower() in ("1", "true", "yes")
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "AMADEUS_OFFLINE", "AMADEUS_DESKTOP")
        )

    @staticmethod
    def _default_weights_path() -> Optional[Path]:
        explicit = (os.environ.get("AMADEUS_FACE3D_WEIGHTS") or "").strip()
        if explicit:
            p = Path(explicit)
            if p.exists():
                return p

        candidates: List[Path] = []
        env_weights = (os.environ.get("AMADEUS_WEIGHTS_DIR") or "").strip()
        if env_weights:
            candidates.append(Path(env_weights) / "face3d_lam")
        else:
            env_data = (os.environ.get("AMADEUS_DATA_DIR") or "").strip()
            if env_data:
                candidates.append(Path(env_data) / "weights" / "face3d_lam")
            server_root = Path(__file__).resolve().parents[2]
            candidates.append(server_root / "weights" / "face3d_lam")
            candidates.append(Path(".") / "face3d_lam")

        for weights_root in candidates:
            for name in ("lam_audio2exp_streaming.safetensors", FACE3D_LAM_HF_FILENAME, "lam_audio2exp_streaming.tar"):
                cand = weights_root / name
                if cand.is_file():
                    return cand
            for ext in ("*.safetensors", "*.pth", "*.pt", "*.tar"):
                found = sorted(weights_root.glob(ext)) if weights_root.is_dir() else []
                if found:
                    return found[0]

        # Check Hugging Face local cache first (zero network when cached), then fetch pinned commit on Colab/online
        try:
            from huggingface_hub import hf_hub_download

            try:
                cached = hf_hub_download(
                    repo_id=FACE3D_LAM_HF_REPO,
                    filename=FACE3D_LAM_HF_FILENAME,
                    revision=FACE3D_LAM_HF_REVISION,
                    local_files_only=True,
                )
                if cached and Path(cached).is_file():
                    return Path(cached)
            except Exception:
                pass

            if not Face3DModule._is_offline_mode():
                print(
                    f"[GPU Worker/Face3D] Downloading {FACE3D_LAM_HF_REPO}/{FACE3D_LAM_HF_FILENAME} "
                    f"@ {FACE3D_LAM_HF_REVISION[:12]}...",
                    flush=True,
                )
                downloaded = hf_hub_download(
                    repo_id=FACE3D_LAM_HF_REPO,
                    filename=FACE3D_LAM_HF_FILENAME,
                    revision=FACE3D_LAM_HF_REVISION,
                )
                if downloaded and Path(downloaded).is_file():
                    return Path(downloaded)
        except Exception as exc:
            print(f"[GPU Worker/Face3D] HF Hub lookup/download skipped ({exc}).", flush=True)
        return None

    @staticmethod
    def _resolve_cache_dir(weight_path: Path) -> Path:
        # Keep extracted checkpoint + safetensors cache out of HF Hub's internal snapshots/ symlink tree
        if "snapshots" in weight_path.parts:
            hf_home = (os.environ.get("HF_HOME") or "").strip()
            base = Path(hf_home) if hf_home else weight_path.parents[2]
            return base / "face3d_lam_cache"
        return weight_path.parent

    def _load_sync(self) -> None:
        with self._state_lock:
            if self._model is not None and self.status == "ready":
                return
            self.status = "loading"
            self.load_error = None
        try:
            if torch is None:
                raise RuntimeError("PyTorch is not installed in this GPU worker environment.")
            weight_path = self._weights_resolver()
            if weight_path is None or not weight_path.exists():
                raise FileNotFoundError("LAM_Audio2Expression weights not found (install face3d_lam pack in Model Hub).")
            cache_dir = self._resolve_cache_dir(weight_path)
            cache_st = cache_dir / "lam_audio2exp_streaming.safetensors"
            actual_weight = weight_path
            if weight_path.suffix.lower() == ".tar" and not cache_st.is_file():
                expected_sha = FACE3D_LAM_ARCHIVE_SHA256 if weight_path.name == FACE3D_LAM_HF_FILENAME else None
                actual_weight = extract_lam_tar_safe(
                    weight_path,
                    cache_dir / "_extracted",
                    expected_sha256=expected_sha,
                )
            state_dict = load_lam_state_dict_safe(actual_weight, safetensors_cache_path=cache_st)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":
                props = torch.cuda.get_device_properties(0)
                dtype = torch.bfloat16 if props.major >= 8 else torch.float16
                cuda_stream = torch.cuda.Stream()
            else:
                dtype = torch.float32
                cuda_stream = None
            model = Audio2Expression()
            model.load_state_dict(state_dict, strict=False)
            model.to(device=device, dtype=dtype).eval()
            with self._state_lock:
                self._model = model
                self._device = device
                self._dtype = dtype
                self._cuda_stream = cuda_stream
                self.status = "ready"
            print(f"[GPU Worker/Face3D] LAM_Audio2Expression ready on {device} ({dtype}).", flush=True)
        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.load_error = str(exc)
            print(f"[GPU Worker/Face3D] Load failed: {exc}", flush=True)
            raise

    def trigger_load_async(self) -> None:
        with self._state_lock:
            if self.status in ("loading", "ready"):
                return
            self.status = "loading"
            self.load_error = None

        def _bg():
            try:
                with self._gpu_lock:
                    self._load_sync()
            except Exception:
                pass

        self._gpu_executor.submit(_bg)

    def unload(self) -> None:
        with self._state_lock:
            self._model = None
            self._cuda_stream = None
            self._context_audio_16k = None
            self._accumulator.reset()
            self.status = "idle"
            self.load_error = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def cancel(self, turn_id: str = "", barge_in_nonce: int = 0) -> None:
        _ = turn_id
        with self._state_lock:
            self._cancelled_nonce = max(self._cancelled_nonce, int(barge_in_nonce or 0))
            self._context_audio_16k = None
            self._accumulator.reset()

    def infer_pcm_float32_sync(
        self,
        pcm: np.ndarray,
        *,
        sample_rate: int = INPUT_SAMPLE_RATE,
        turn_id: Optional[str] = None,
    ) -> List[List[float]]:
        """Runs streaming LAM inference -> Apple ARKit-52 frames [T, 52] with zero A/V drift."""
        audio_16k = downsample_24k_to_16k_fir(pcm) if int(sample_rate) == INPUT_SAMPLE_RATE else np.asarray(pcm, dtype=np.float32).reshape(-1)
        if audio_16k.shape[0] == 0:
            return []

        if self._model is None:
            with self._gpu_lock:
                self._load_sync()

        with self._state_lock:
            if turn_id is not None and turn_id != self._accumulator.turn_id:
                self._context_audio_16k = None
            want_frames = self._accumulator.next_frame_count(int(audio_16k.shape[0]), turn_id=turn_id)
            if audio_16k.shape[0] >= STREAM_CONTEXT_SAMPLES_16K:
                window_16k = audio_16k[-STREAM_CONTEXT_SAMPLES_16K:]
            else:
                pad_len = STREAM_CONTEXT_SAMPLES_16K - audio_16k.shape[0]
                prefix = (
                    self._context_audio_16k[-pad_len:]
                    if self._context_audio_16k is not None and self._context_audio_16k.shape[0] >= pad_len
                    else np.zeros((pad_len,), dtype=np.float32)
                )
                window_16k = np.concatenate([prefix, audio_16k], axis=0)
            self._context_audio_16k = window_16k
            model = self._model
            device = self._device
            dtype = self._dtype
            cuda_stream = self._cuda_stream

        # Use dedicated _infer_lock + CUDA stream so 15 ms face3d frames never starve behind multi-second TTS streams.
        with self._infer_lock, torch.inference_mode():
            if cuda_stream is not None and torch.cuda.is_available():
                with torch.cuda.stream(cuda_stream):
                    inp = torch.from_numpy(window_16k).unsqueeze(0).to(device=device, dtype=dtype)
                    raw_out = model(inp, id_idx=0, time_steps=STREAM_CONTEXT_FRAMES)
                cuda_stream.synchronize()
            else:
                inp = torch.from_numpy(window_16k).unsqueeze(0).to(device=device, dtype=dtype)
                raw_out = model(inp, id_idx=0, time_steps=STREAM_CONTEXT_FRAMES)
            arr = raw_out[0].detach().float().cpu().numpy()

        tail = arr[-want_frames:, :ARKIT_CHANNEL_COUNT]
        if tail.shape[0] < want_frames and tail.shape[0] > 0:
            tail = np.concatenate([tail, np.repeat(tail[-1:], want_frames - tail.shape[0], axis=0)], axis=0)
        tail = np.clip(np.nan_to_num(tail, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return permute_lam_to_apple(tail).tolist()

    def infer_pcm24k_b64_sync(self, pcm24k_b64: str, *, turn_id: Optional[str] = None) -> List[List[float]]:
        if not pcm24k_b64:
            return []
        pcm = pcm16le_bytes_to_float32(base64.b64decode(pcm24k_b64))
        if pcm.shape[0] == 0:
            return []
        return self.infer_pcm_float32_sync(pcm, sample_rate=INPUT_SAMPLE_RATE, turn_id=turn_id)
