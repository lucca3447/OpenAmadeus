#!/usr/bin/env python3
"""OpenAmadeus v0.10.5 — Pre-implementation Colab Spike for LAM_Audio2Expression.

Run this standalone script in Google Colab (Tesla T4 16 GB and/or L4 24 GB) BEFORE
implementing `server/gpu_worker/modules/face3d.py`.

Measures:
  1. Dependency compatibility alongside `transformers==5.15.1` + `faster-qwen3-tts==0.5.4`.
  2. Peak VRAM standalone AND co-resident with Qwen3-TTS (0.6B on T4, 1.7B on L4+).
  3. Streaming chunk latency (P50 / P95 / max ms per 160 ms audio chunk, after 3 warmup chunks)
     for both 24 kHz and 16 kHz PCM input.
  4. Exact output FPS, tensor shape, value range (min / max / p99), exact 52 blendshape
     names/order (diff vs Apple ARKit-52 canonical order), and barge-in `reset()` behavior.

Usage in a Colab cell:
  !python spike_lam_audio2exp.py --install --with-qwen
  # Or without reinstalling deps on subsequent runs:
  !python spike_lam_audio2exp.py --with-qwen
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

LAM_REPO_URL = "https://github.com/aigc3d/LAM_Audio2Expression.git"
LAM_HF_REPO = "3DAIGC/LAM_audio2exp"
LAM_WORK_DIR = Path("/content/lam_spike_repo")
CHUNK_MS = 160
WARMUP_CHUNKS = 3
BENCH_DURATION_SEC = 5.0


def _run(cmd: List[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[spike] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def _install_dependencies() -> Dict[str, Any]:
    """Installs pinned Qwen3-TTS deps first, then clones LAM_Audio2Expression without downgrading transformers."""
    report: Dict[str, Any] = {"installed": True, "conflicts": []}
    _run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers==5.15.1",
            "faster-qwen3-tts==0.5.4",
            "huggingface-hub>=0.28.0",
            "safetensors>=0.4.5",
            "soundfile>=0.12.1",
            "einops",
            "omegaconf",
            "scipy",
        ]
    )
    if not LAM_WORK_DIR.exists():
        _run(["git", "clone", "--depth", "1", LAM_REPO_URL, str(LAM_WORK_DIR)])

    # Check if LAM requirements.txt pins conflicting transformers/torch versions
    req_file = LAM_WORK_DIR / "requirements.txt"
    if req_file.is_file():
        raw_reqs = [
            ln.strip() for ln in req_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        report["lam_requirements_raw"] = raw_reqs
        for ln in raw_reqs:
            low = ln.lower()
            if low.startswith(("transformers", "torch", "torchaudio")):
                report["conflicts"].append(f"LAM pins {ln} (kept OpenAmadeus pin instead)")

    # Verify transformers stayed pinned at 5.15.1
    import transformers  # type: ignore

    report["transformers_version"] = getattr(transformers, "__version__", "unknown")
    if report["transformers_version"] != "5.15.1":
        report["conflicts"].append(f"transformers drifted to {report['transformers_version']}!")
    return report


def _make_speech_like_signal(sample_rate: int, duration_sec: float) -> "np.ndarray":
    """Deterministic multi-formant speech-like waveform (avoids needing external WAV files)."""
    import numpy as np

    n = int(round(sample_rate * duration_sec))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    # Syllabic amplitude envelope (~4 Hz) + pitch (180 Hz) + F1/F2/F3 formants
    env = 0.5 * (1.0 + np.sin(2.0 * math.pi * 4.0 * t)) * 0.25
    sig = (
        0.50 * np.sin(2.0 * math.pi * 180.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 650.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1650.0 * t)
        + 0.05 * np.sin(2.0 * math.pi * 2700.0 * t)
    )
    return (env * sig).astype(np.float32)


def _gpu_info() -> Dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "name": "cpu", "vram_total_mb": 0, "capability": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "name": props.name,
        "vram_total_mb": round(props.total_memory / (1024**2), 1),
        "capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _vram_mb() -> Tuple[float, float]:
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() / (1024**2)
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    return round(alloc, 1), round(peak, 1)


def _download_lam_checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    local_dir = Path("/content/lam_weights")
    snapshot_download(
        repo_id=LAM_HF_REPO,
        local_dir=str(local_dir),
        allow_patterns=["*.tar", "*.safetensors", "*.json", "*.yaml", "*.yml", "*.txt", "*.bin"],
    )
    return local_dir


def _extract_arkit_names_from_repo(repo_dir: Path) -> List[str]:
    """Scans LAM repo files for explicit ARKit-52 blendshape name lists."""
    import re

    for py_file in sorted(repo_dir.rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8", errors="ignore")
        if "eyeBlinkLeft" in txt and "jawOpen" in txt:
            matches = re.findall(r"""['"]([a-zA-Z0-9_]+)['"]""", txt)
            found = [m for m in matches if m in APPLE_ARKIT_52_ORDER]
            if len(found) >= 50:
                # Preserve first-seen order without duplicates
                seen = set()
                ordered = []
                for m in found:
                    if m not in seen:
                        seen.add(m)
                        ordered.append(m)
                return ordered
    return []


def _load_lam_engine(repo_dir: Path, weights_dir: Path) -> Tuple[Any, str]:
    """Attempts to instantiate the official LAM_Audio2Expression streaming engine."""
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    # Official repo exposes engines/infer.py (InferEngine / Audio2ExpInfer) depending on commit
    candidates = [
        ("engines.infer", "InferEngine"),
        ("engines.infer", "Audio2ExpInfer"),
        ("inference", "InferEngine"),
    ]
    tar_files = list(weights_dir.rglob("*streaming*.tar")) or list(weights_dir.rglob("*.tar"))
    ckpt_path = str(tar_files[0]) if tar_files else str(weights_dir)

    last_err = None
    for mod_name, cls_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            try:
                engine = cls(ckpt_path)
            except TypeError:
                engine = cls(weight_path=ckpt_path)
            return engine, f"{mod_name}.{cls_name} (ckpt={Path(ckpt_path).name})"
        except Exception as exc:
            last_err = exc
    raise RuntimeError(
        f"Could not auto-instantiate LAM streaming engine from {repo_dir} "
        f"(last error: {last_err}). Inspect {repo_dir}/engines/ and adapt _load_lam_engine()."
    )


def _infer_chunk(engine: Any, pcm_chunk: "np.ndarray", sample_rate: int, context: Dict[str, Any]) -> Tuple["np.ndarray", Dict[str, Any]]:
    """Calls whichever streaming method the LAM engine exposes and returns (frames [T, 52], updated_context)."""
    import numpy as np

    if hasattr(engine, "infer_streaming_audio"):
        out = engine.infer_streaming_audio(audio=pcm_chunk, ssr=sample_rate, context=context)
        if isinstance(out, tuple) and len(out) == 2:
            res, context = out
        else:
            res = out
    elif hasattr(engine, "infer"):
        res = engine.infer(pcm_chunk, sample_rate)
    elif callable(engine):
        res = engine(pcm_chunk, sample_rate)
    else:
        raise RuntimeError(f"Unsupported LAM engine interface: {dir(engine)}")

    if isinstance(res, dict):
        for key in ("expression", "exp", "arkit", "blendshapes", "bs"):
            if key in res and res[key] is not None:
                res = res[key]
                break
    arr = np.asarray(res, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 3:
        arr = arr[0]
    return arr, context


def _bench_streaming(engine: Any, sample_rate: int) -> Dict[str, Any]:
    import numpy as np
    import torch

    wave = _make_speech_like_signal(sample_rate, BENCH_DURATION_SEC)
    chunk_samples = int(round(sample_rate * CHUNK_MS / 1000.0))
    chunks = [wave[i : i + chunk_samples] for i in range(0, len(wave), chunk_samples) if len(wave[i : i + chunk_samples]) == chunk_samples]

    latencies_ms: List[float] = []
    all_frames: List[np.ndarray] = []
    context: Dict[str, Any] = {}

    for idx, ch in enumerate(chunks):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        frames, context = _infer_chunk(engine, ch, sample_rate, context)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= WARMUP_CHUNKS:
            latencies_ms.append(dt_ms)
            all_frames.append(frames)

    # Test barge-in reset behavior
    reset_ok = False
    reset_note = ""
    try:
        fresh_ctx: Dict[str, Any] = {}
        if hasattr(engine, "reset"):
            engine.reset()
        f_reset, _ = _infer_chunk(engine, chunks[0], sample_rate, fresh_ctx)
        reset_ok = bool(np.isfinite(f_reset).all())
        reset_note = f"reset output shape={list(f_reset.shape)}"
    except Exception as exc:
        reset_note = f"reset failed: {exc}"

    stacked = np.concatenate(all_frames, axis=0) if all_frames else np.zeros((0, 0), dtype=np.float32)
    measured_audio_sec = max(1e-6, len(latencies_ms) * (CHUNK_MS / 1000.0))
    return {
        "sample_rate": sample_rate,
        "chunk_ms": CHUNK_MS,
        "chunks_measured": len(latencies_ms),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else None,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        "max_ms": round(float(np.max(latencies_ms)), 2) if latencies_ms else None,
        "effective_fps": round(float(stacked.shape[0] / measured_audio_sec), 2) if stacked.size else 0.0,
        "frame_shape": list(stacked.shape),
        "min": round(float(np.min(stacked)), 4) if stacked.size else None,
        "max": round(float(np.max(stacked)), 4) if stacked.size else None,
        "p99": round(float(np.percentile(stacked, 99)), 4) if stacked.size else None,
        "all_finite": bool(np.isfinite(stacked).all()) if stacked.size else False,
        "reset_ok": reset_ok,
        "reset_note": reset_note,
    }


def _load_qwen_for_coresidence(gpu_name: str) -> Dict[str, Any]:
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    is_t4 = "t4" in gpu_name.lower()
    model_id = "Qwen/Qwen3-TTS-12Hz-0.6B-Base" if is_t4 else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    major, _ = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    tts = FasterQwen3TTS.from_pretrained(model_id, device="cuda:0", dtype=dtype, attn_implementation="sdpa", max_seq_len=1024)
    tts.warmup(prefill_len=64)
    alloc, peak = _vram_mb()
    return {
        "qwen_model_id": model_id,
        "coresident_vram_alloc_mb": alloc,
        "coresident_vram_peak_mb": peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAmadeus v0.10.5 LAM_Audio2Expression Colab Spike")
    parser.add_argument("--install", action="store_true", help="Install pinned deps & clone LAM_Audio2Expression")
    parser.add_argument("--with-qwen", action="store_true", help="Also load Qwen3-TTS (0.6B on T4, 1.7B on L4+) to measure co-resident VRAM")
    parser.add_argument("--repo-dir", type=str, default=str(LAM_WORK_DIR), help="Path to cloned LAM_Audio2Expression repo")
    args = parser.parse_args()

    result: Dict[str, Any] = {"spike": "LAM_Audio2Expression", "chunk_ms": CHUNK_MS}
    if args.install:
        result["install"] = _install_dependencies()

    import torch

    result["gpu"] = _gpu_info()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    repo_dir = Path(args.repo_dir)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", LAM_REPO_URL, str(repo_dir)])

    weights_dir = _download_lam_checkpoint()
    arkit_names = _extract_arkit_names_from_repo(repo_dir)
    result["arkit_names_detected"] = arkit_names
    result["arkit_matches_apple_order"] = tuple(arkit_names) == APPLE_ARKIT_52_ORDER

    try:
        engine, engine_desc = _load_lam_engine(repo_dir, weights_dir)
        result["engine"] = engine_desc
        alloc_solo, peak_solo = _vram_mb()
        result["vram_solo_mb"] = {"alloc": alloc_solo, "peak": peak_solo}

        result["bench_24khz"] = _bench_streaming(engine, 24000)
        result["bench_16khz"] = _bench_streaming(engine, 16000)
        alloc_post, peak_post = _vram_mb()
        result["vram_post_bench_mb"] = {"alloc": alloc_post, "peak": peak_post}

        if args.with_qwen and torch.cuda.is_available():
            result["coresidence"] = _load_qwen_for_coresidence(result["gpu"]["name"])

        p95_24 = result["bench_24khz"].get("p95_ms")
        p95_16 = result["bench_16khz"].get("p95_ms")
        best_p95 = min(v for v in (p95_24, p95_16) if v is not None)
        result["go_nogo"] = {
            "pass_latency_under_80ms": bool(best_p95 < 80.0),
            "best_p95_ms": best_p95,
            "pass_finite_52ch": bool(
                result["bench_24khz"]["all_finite"]
                and len(result["bench_24khz"]["frame_shape"]) == 2
                and result["bench_24khz"]["frame_shape"][1] == 52
            ),
            "pass_reset": bool(result["bench_24khz"]["reset_ok"]),
        }
    except Exception as exc:
        result["error"] = str(exc)

    print("\n================ SPIKE_RESULT_JSON ================")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("===================================================")


if __name__ == "__main__":
    main()
