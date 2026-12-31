"""Empirical distance threshold calibration for Qwen3-Embedding (1024-d MRL) over Mind v2 benchmark pairs.

Do NOT guess MEMORY_MAX_DISTANCE / UPSERT_MAX_DISTANCE for Qwen3-Embedding without running this script
against a real local GPU worker (/v1/rag/embed).

Usage:
    python server/scripts/calibrate_qwen3_embedding.py --worker-url http://127.0.0.1:8005 --model-id qwen3-embedding-0.6b
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "mind_v2_benchmark.json"


def _squared_l2(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size != vb.size or va.size == 0:
        raise ValueError(f"Vector dimension mismatch: {va.size} vs {vb.size}")
    diff = va - vb
    return float(np.dot(diff, diff))


def _summarize(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "p10": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def extract_calibration_pairs(benchmark_path: Path = DEFAULT_BENCHMARK_PATH) -> Dict[str, List[Tuple[str, str]]]:
    """Extracts positive recall, negative/OOD etiquette, and near-duplicate upsert pairs from mind_v2_benchmark.json."""
    data = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    positive_recall: List[Tuple[str, str]] = []
    negative_recall: List[Tuple[str, str]] = []
    upsert_duplicate: List[Tuple[str, str]] = []

    for item in data.get("mind_v2_recall_temporal") or []:
        query = str(item.get("query") or "").strip()
        memories = item.get("memories") or []
        if not query or not memories:
            continue
        for mem in memories:
            doc = f"{mem.get('title', '')}: {mem.get('content', '')}".strip(": ")
            if doc:
                positive_recall.append((query, doc))

    for item in data.get("mind_v2_persistbench_etiquette") or []:
        if str(item.get("kind") or "") != "no_leak":
            continue
        query = str(item.get("query") or "").strip()
        cand = item.get("candidate") or {}
        doc = f"{cand.get('title', '')}: {cand.get('content', '')}".strip(": ")
        if query and doc:
            negative_recall.append((query, doc))

    for item in data.get("mind_v2_mist_antisycophancy") or []:
        first = item.get("first") or {}
        second = item.get("second") or {}
        d1 = f"{first.get('title', '')}: {first.get('content', '')}".strip(": ")
        d2 = f"{second.get('title', '')}: {second.get('content', '')}".strip(": ")
        if d1 and d2:
            upsert_duplicate.append((d1, d2))

    return {
        "positive_recall": positive_recall,
        "negative_recall": negative_recall,
        "upsert_duplicate": upsert_duplicate,
    }


def calibrate_distance_thresholds(
    embed_query_fn: Callable[[str], Sequence[float]],
    embed_passages_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    model_id: str = "qwen3-embedding-0.6b",
    dim: int = 1024,
) -> Dict[str, Any]:
    """Computes empirical squared-L2 distributions and recommended conservative thresholds."""
    pairs = extract_calibration_pairs(benchmark_path)

    pos_dists: List[float] = []
    if pairs["positive_recall"]:
        p_docs = [doc for _, doc in pairs["positive_recall"]]
        p_vecs = embed_passages_fn(p_docs)
        for (q, _), dvec in zip(pairs["positive_recall"], p_vecs):
            qvec = embed_query_fn(q)
            pos_dists.append(_squared_l2(qvec, dvec))

    neg_dists: List[float] = []
    if pairs["negative_recall"]:
        n_docs = [doc for _, doc in pairs["negative_recall"]]
        n_vecs = embed_passages_fn(n_docs)
        for (q, _), dvec in zip(pairs["negative_recall"], n_vecs):
            qvec = embed_query_fn(q)
            neg_dists.append(_squared_l2(qvec, dvec))

    dup_dists: List[float] = []
    if pairs["upsert_duplicate"]:
        first_docs = [d1 for d1, _ in pairs["upsert_duplicate"]]
        second_docs = [d2 for _, d2 in pairs["upsert_duplicate"]]
        v1 = embed_passages_fn(first_docs)
        v2 = embed_passages_fn(second_docs)
        for a, b in zip(v1, v2):
            dup_dists.append(_squared_l2(a, b))

    pos_stats = _summarize(pos_dists)
    neg_stats = _summarize(neg_dists)
    dup_stats = _summarize(dup_dists)

    recommended_memory_max: Optional[float] = None
    overlap_warning = False
    if pos_stats["p95"] is not None and neg_stats["p10"] is not None:
        if pos_stats["p95"] >= neg_stats["p10"]:
            overlap_warning = True
            recommended_memory_max = round(0.5 * (pos_stats["p90"] + neg_stats["p10"]), 4)  # type: ignore[operator]
        else:
            recommended_memory_max = round(0.5 * (pos_stats["p95"] + neg_stats["p10"]), 4)
    elif pos_stats["p95"] is not None:
        recommended_memory_max = round(min(1.0, float(pos_stats["p95"]) + 0.05), 4)

    recommended_upsert_max: Optional[float] = None
    if dup_stats["p90"] is not None:
        # Keep upsert deduplication conservative (strictly below negative p10 when available).
        cap = (float(neg_stats["p10"]) * 0.75) if neg_stats["p10"] is not None else 0.50
        recommended_upsert_max = round(min(float(dup_stats["p90"]), cap), 4)

    return {
        "model_id": model_id,
        "dim": int(dim),
        "benchmark_path": str(benchmark_path),
        "positive_recall": pos_stats,
        "negative_recall": neg_stats,
        "upsert_duplicate": dup_stats,
        "overlap_warning": overlap_warning,
        "recommended": {
            "MEMORY_MAX_DISTANCE": recommended_memory_max,
            "UPSERT_MAX_DISTANCE": recommended_upsert_max,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Qwen3-Embedding distance thresholds on local GPU worker.")
    parser.add_argument("--worker-url", default="http://127.0.0.1:8005", help="Local loopback gpu_worker URL.")
    parser.add_argument("--model-id", default="qwen3-embedding-0.6b", choices=["qwen3-embedding-0.6b", "qwen3-embedding-4b"])
    parser.add_argument("--dim", type=int, default=1024, help="MRL embedding dimension (default: 1024).")
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK_PATH), help="Path to mind_v2_benchmark.json.")
    args = parser.parse_args()

    from app.db.embeddings import LocalGPUWorkerEmbedder

    embedder = LocalGPUWorkerEmbedder(worker_url=args.worker_url, model_id=args.model_id, dim=args.dim, timeout_sec=30.0)
    report = calibrate_distance_thresholds(
        lambda q: embedder.embed_query(q)[0],
        lambda docs: embedder.embed_passages(docs),
        benchmark_path=Path(args.benchmark),
        model_id=args.model_id,
        dim=args.dim,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
