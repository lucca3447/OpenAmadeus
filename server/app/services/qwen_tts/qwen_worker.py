"""Backwards-compatible shim delegating to server/gpu_worker/ (v0.10.5+).

Preserves direct imports (`sanitize_for_qwen`, `sanitize_audio_chunk`, `_to_pcm16`,
`synthesize_stream`, `synthesize`, `_gpu_lock`, `model`, `active_backend`, etc.)
and legacy CLI invocation (`python qwen_worker.py`) while keeping a single source of truth
in `server/gpu_worker/`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SERVER_DIR = str(Path(__file__).resolve().parents[3])
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from gpu_worker import main as _gpu_main  # noqa: E402
from gpu_worker.main import (  # noqa: E402, F401
    DEFAULT_HOST,
    DEFAULT_PORT,
    SynthesizeRequest,
    _gpu_lock,
    app,
)
from gpu_worker.modules.tts import (  # noqa: E402, F401
    RAMP_LEN,
    _resolve_effective_instruct,
    _to_pcm16,
    apply_boundary_continuity,
    estimate_segment_max_tokens,
    prepare_worker_segments,
    sanitize_audio_chunk,
    sanitize_for_qwen,
)

# Backwards-compatible module globals synced to gpu_worker.main.tts_module
model = _gpu_main.tts_module.model
active_backend = _gpu_main.tts_module.active_backend


def _sync_legacy_globals() -> None:
    _gpu_main.tts_module.model = model
    _gpu_main.tts_module.active_backend = active_backend
    if model is not None:
        _gpu_main.tts_module.status = "ready"


async def synthesize_stream(req: SynthesizeRequest):
    _sync_legacy_globals()
    return await _gpu_main.synthesize_stream(req)


async def synthesize(req: SynthesizeRequest):
    _sync_legacy_globals()
    return await _gpu_main.synthesize(req)


if __name__ == "__main__":
    import uvicorn

    host = (os.environ.get("AMADEUS_WORKER_HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST
    port = int(os.environ.get("AMADEUS_WORKER_PORT") or os.environ.get("QWEN_WORKER_PORT") or str(DEFAULT_PORT))
    uvicorn.run(app, host=host, port=port)
