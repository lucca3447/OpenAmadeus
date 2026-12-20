"""CPU-only monocular depth map generator (.depth.png) for Living 2.5D VN sprites.

Runs exclusively on onnxruntime (CPUExecutionProvider) + Pillow + numpy (zero PyTorch),
masking transparent sprite pixels (alpha <= 8) strictly to 0 and caching 8-bit grayscale
PNGs under DATA_DIR/sprites/<pack_id>/depth/<stem>.depth.png.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from app.services import model_hub

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int, int, str], None]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_PATCH_MULTIPLE = 14
_DEFAULT_MAX_DIM = 518
_ALPHA_MASK_THRESHOLD = 8

_session_lock = threading.Lock()
_session: Any = None
_session_path: Optional[Path] = None


def is_depth_model_available() -> bool:
    return model_hub.get_depth_anything_model_path() is not None


def unload_session() -> bool:
    """Releases the cached ONNX Runtime CPU session so Windows can delete weight files cleanly."""
    global _session, _session_path
    with _session_lock:
        had = _session is not None
        _session = None
        _session_path = None
        return had


def _get_session() -> Any:
    global _session, _session_path
    model_path = model_hub.get_depth_anything_model_path()
    if model_path is None:
        raise FileNotFoundError(
            "Depth-Anything-V2 Small model is not installed. Download it via Model Hub first."
        )

    with _session_lock:
        if _session is not None and _session_path == model_path:
            return _session

        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2)))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        _session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        _session_path = model_path
        return _session


def _compute_inference_size(
    orig_w: int,
    orig_h: int,
    fixed_hw: Optional[Tuple[int, int]] = None,
    max_dim: int = _DEFAULT_MAX_DIM,
) -> Tuple[int, int]:
    """Returns (width, height) in multiples of 14, preserving aspect ratio unless fixed_hw is required."""
    if fixed_hw is not None:
        fh, fw = fixed_hw
        return max(_PATCH_MULTIPLE, int(fw)), max(_PATCH_MULTIPLE, int(fh))

    longest = max(1, orig_w, orig_h)
    scale = min(1.0, float(max_dim) / float(longest))
    target_w = max(_PATCH_MULTIPLE, int(round((orig_w * scale) / _PATCH_MULTIPLE)) * _PATCH_MULTIPLE)
    target_h = max(_PATCH_MULTIPLE, int(round((orig_h * scale) / _PATCH_MULTIPLE)) * _PATCH_MULTIPLE)
    return target_w, target_h


def _resolve_fixed_hw(session: Any) -> Optional[Tuple[int, int]]:
    try:
        shape = session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            if shape[2] > 0 and shape[3] > 0:
                return (shape[2], shape[3])
    except Exception:
        pass
    return None


def preprocess_rgba_for_depth(
    rgba_img: Image.Image,
    fixed_hw: Optional[Tuple[int, int]] = None,
    max_dim: int = _DEFAULT_MAX_DIM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converts RGBA sprite to NCHW float32 ImageNet-normalized tensor and returns (tensor, alpha_u8)."""
    rgba = rgba_img.convert("RGBA")
    orig_w, orig_h = rgba.size
    alpha_u8 = np.asarray(rgba.getchannel("A"), dtype=np.uint8)

    # Composite onto black so hidden RGB values in transparent pixels never pollute depth estimates.
    bg = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 255))
    rgb = Image.alpha_composite(bg, rgba).convert("RGB")

    in_w, in_h = _compute_inference_size(orig_w, orig_h, fixed_hw=fixed_hw, max_dim=max_dim)
    if (in_w, in_h) != (orig_w, orig_h):
        rgb = rgb.resize((in_w, in_h), Image.Resampling.BICUBIC)

    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :]
    return np.ascontiguousarray(tensor, dtype=np.float32), alpha_u8


def postprocess_depth_to_grayscale(raw_depth: np.ndarray, alpha_u8: np.ndarray) -> Image.Image:
    """Resizes raw depth map to original sprite dimensions, normalizes foreground, and masks alpha -> 0."""
    orig_h, orig_w = alpha_u8.shape
    depth = np.asarray(raw_depth, dtype=np.float32)
    while depth.ndim > 2:
        depth = depth[0]
    if depth.ndim != 2 or depth.size == 0:
        return Image.new("L", (orig_w, orig_h), 0)

    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    if depth.shape != (orig_h, orig_w):
        depth_img = Image.fromarray(depth, mode="F").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        depth = np.asarray(depth_img, dtype=np.float32)

    out = np.zeros((orig_h, orig_w), dtype=np.uint8)
    fg_mask = alpha_u8 > _ALPHA_MASK_THRESHOLD
    if not np.any(fg_mask):
        return Image.fromarray(out, mode="L")

    fg_vals = depth[fg_mask]
    lo = float(np.percentile(fg_vals, 2))
    hi = float(np.percentile(fg_vals, 98))
    if hi - lo < 1e-6:
        lo = float(fg_vals.min())
        hi = float(fg_vals.max())

    if hi - lo < 1e-6:
        out[fg_mask] = 128
    else:
        norm = np.clip((fg_vals - lo) / (hi - lo), 0.0, 1.0)
        # Keep foreground strictly >= 24/255 so transparent background (0) stays cleanly separated.
        out[fg_mask] = np.round(24.0 + norm * 231.0).astype(np.uint8)

    return Image.fromarray(out, mode="L")


def generate_depth_map(src_png: Path, dst_depth_png: Path, session: Any = None) -> Path:
    """Runs Depth-Anything-V2 Small on a single sprite PNG and writes grayscale <stem>.depth.png atomically."""
    sess = session or _get_session()
    fixed_hw = _resolve_fixed_hw(sess)
    input_name = sess.get_inputs()[0].name

    with Image.open(src_png) as im:
        tensor, alpha_u8 = preprocess_rgba_for_depth(im, fixed_hw=fixed_hw)

    outputs = sess.run(None, {input_name: tensor})
    depth_img = postprocess_depth_to_grayscale(outputs[0], alpha_u8)

    dst_depth_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_depth_png.with_name(dst_depth_png.name + ".tmp")
    try:
        depth_img.save(tmp_path, format="PNG", optimize=True)
        os.replace(tmp_path, dst_depth_png)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_depth_png


def generate_depth_maps_for_files(
    sprite_files: Sequence[Path],
    depth_dir: Path,
    overwrite: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Generates cached .depth.png files for all sprites in a pack (skipping cached files unless overwrite)."""
    total = len(sprite_files)
    depth_dir.mkdir(parents=True, exist_ok=True)
    if total == 0:
        return {"generated": 0, "skipped": 0, "failed": 0, "total": 0}

    sess = _get_session()
    generated = 0
    skipped = 0
    failed = 0

    for idx, src in enumerate(sprite_files, 1):
        dst = depth_dir / f"{src.stem}.depth.png"
        if not overwrite and dst.is_file():
            skipped += 1
            if progress_cb:
                progress_cb("generating_depth", idx, total, src.name)
            continue
        try:
            generate_depth_map(src, dst, session=sess)
            generated += 1
        except Exception as exc:
            failed += 1
            logger.warning("Depth generation failed for %s: %s", src.name, exc)
        if progress_cb:
            progress_cb("generating_depth", idx, total, src.name)

    return {
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "total": total,
    }
