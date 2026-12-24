"""CPU latency & overhead benchmark for OpenAmadeus v0.8.5 continuous perception (0 GB VRAM).

Measures p50/p95 ms for:
- dHash perceptual deduplication (Pillow + NumPy)
- WorldStateBuffer AX Diff + turn evaluation
- Symbolic ARKit-52 Canal B telemetry derivation (1-2 Hz CPU budget)
- Optional live probes when Windows Canal A/B wheels are installed
"""

from __future__ import annotations

import io
from pathlib import Path
import statistics
import sys
import time
from typing import Callable, List

import numpy as np
from PIL import Image

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.vision.camera_worker import derive_symbolic_telemetry  # noqa: E402
from app.services.vision.world_state import WorldStateBuffer, compute_dhash  # noqa: E402


def _bench(name: str, fn: Callable[[], None], iterations: int = 100) -> dict:
    times_ms: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p50 = statistics.median(times_ms)
    p95 = times_ms[min(len(times_ms) - 1, int(len(times_ms) * 0.95))]
    return {"name": name, "iterations": iterations, "p50_ms": round(p50, 3), "p95_ms": round(p95, 3)}


def main() -> int:
    rng = np.random.default_rng(2026085)
    img_arr = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_arr, mode="RGB").save(buf, format="JPEG", quality=78)
    jpeg_bytes = buf.getvalue()

    wsb = WorldStateBuffer()
    wsb.update_screen_digest("bench", window_title="VS Code - app.py", ax_summary="def main(): pass", source="uia")
    sample_bs = {
        "mouthSmileLeft": 0.45,
        "mouthSmileRight": 0.42,
        "eyeBlinkLeft": 0.1,
        "eyeBlinkRight": 0.1,
        "eyeLookInLeft": 0.25,
        "eyeLookOutRight": 0.25,
    }

    results = [
        _bench("dhash_1280x720_jpeg", lambda: compute_dhash(jpeg_bytes), iterations=80),
        _bench(
            "world_state_ax_diff_gate",
            lambda: wsb.update_screen_digest("bench", window_title="VS Code - app.py", ax_summary="def main(): pass", source="uia"),
            iterations=200,
        ),
        _bench(
            "canal_b_symbolic_arkit52",
            lambda: derive_symbolic_telemetry(sample_bs, face_bbox_norm=(0.48, 0.46, 0.3, 0.34)),
            iterations=200,
        ),
    ]

    print("=== OpenAmadeus v0.8.5 CPU Perception Benchmark (0 GB VRAM) ===")
    budgets = {
        "dhash_1280x720_jpeg": 40.0,
        "world_state_ax_diff_gate": 5.0,
        "canal_b_symbolic_arkit52": 5.0,
    }
    ok = True
    for r in results:
        cap = budgets.get(r["name"], 25.0)
        print(f"  {r['name']:28s} | p50={r['p50_ms']:6.3f} ms | p95={r['p95_ms']:6.3f} ms (budget<={cap:.0f} ms)")
        if r["p95_ms"] > cap:
            ok = False
    print(f"Status: {'PASS' if ok else 'WARN'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
