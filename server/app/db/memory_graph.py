"""In-RAM CSR memory graph index with Personalized PageRank (pure NumPy) and cross-process WAL invalidation."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
import sqlite3
import threading
from types import MappingProxyType
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from app.core.config import PPR_DAMPING, PPR_ITERATIONS
from app.db.schema import MEMORY_GRAPH_REVISION_KEY

_ALL_PERSONAS_KEY = "*"


def _make_readonly(arr: np.ndarray) -> np.ndarray:
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class CSRGraphSnapshot:
    """Immutable CSR transition graph snapshot over active (valid_to IS NULL) memories."""

    persona_key: str
    revision_fingerprint: Tuple[int, int, int]
    num_nodes: int
    id_to_idx: Mapping[str, int]
    idx_to_id: Tuple[str, ...]
    indptr: np.ndarray        # int32, shape (N + 1,), read-only
    indices: np.ndarray       # int32, shape (E,), read-only (destination indices)
    weights: np.ndarray       # float32, shape (E,), read-only (row-normalized out-edge weights)
    src_indices: np.ndarray   # int32, shape (E,), read-only (source index per CSR edge)
    dangling_mask: np.ndarray  # bool, shape (N,), read-only (out-degree == 0)
    has_dangling: bool

    def personalized_pagerank(
        self,
        seed_weights: Mapping[str, float],
        *,
        damping: float = PPR_DAMPING,
        iterations: int = PPR_ITERATIONS,
        top_k: int = 12,
    ) -> Dict[str, float]:
        """Executes vectorized Personalized PageRank purely on this immutable snapshot (lock-free)."""
        if self.num_nodes == 0 or not seed_weights or top_k <= 0:
            return {}

        valid_seeds: list[Tuple[int, float]] = []
        total_seed = 0.0
        id_map = self.id_to_idx
        for raw_id, raw_w in seed_weights.items():
            idx = id_map.get(raw_id)
            if idx is None:
                continue
            w = float(raw_w)
            if w > 0.0 and np.isfinite(w):
                valid_seeds.append((idx, w))
                total_seed += w

        if not valid_seeds or total_seed <= 0.0:
            return {}

        # Fast-path: no edges in graph -> probability mass stays on normalized seeds
        if self.indices.size == 0:
            valid_seeds.sort(key=lambda pair: -pair[1])
            return {
                self.idx_to_id[idx]: round(w / total_seed, 6)
                for idx, w in valid_seeds[:top_k]
            }

        n = self.num_nodes
        alpha = max(0.0, min(0.9999, float(damping)))
        one_minus_alpha = 1.0 - alpha
        iters = max(1, int(iterations))

        s = np.zeros(n, dtype=np.float64)
        for idx, w in valid_seeds:
            s[idx] += w / total_seed

        p = s.copy()
        src = self.src_indices
        dst = self.indices
        w_edge = self.weights
        has_dangling = self.has_dangling
        dangling_mask = self.dangling_mask

        for _ in range(iters):
            pushed = np.bincount(dst, weights=p[src] * w_edge, minlength=n)
            if has_dangling:
                dangling_mass = float(p[dangling_mask].sum())
                teleport = one_minus_alpha + alpha * dangling_mass
            else:
                teleport = one_minus_alpha
            p = teleport * s + alpha * pushed

        k = min(int(top_k), n)
        if k < n:
            top_idx = np.argpartition(p, -k)[-k:]
            top_idx = top_idx[np.argsort(p[top_idx])[::-1]]
        else:
            top_idx = np.argsort(p)[::-1]

        out: Dict[str, float] = {}
        idx_to_id = self.idx_to_id
        for idx in top_idx:
            score = float(p[idx])
            if score <= 1e-12:
                continue
            out[idx_to_id[int(idx)]] = round(score, 6)
        return out


def build_csr_snapshot_from_edges(
    node_ids: Sequence[str],
    edges: Iterable[Tuple[str, str, float]],
    *,
    persona_key: str = _ALL_PERSONAS_KEY,
    revision_fingerprint: Tuple[int, int, int] = (0, 0, 0),
) -> CSRGraphSnapshot:
    """Builds an immutable row-normalized CSRGraphSnapshot from active node IDs and (src, dst, weight) edges."""
    idx_to_id = tuple(node_ids)
    n = len(idx_to_id)
    id_to_idx = MappingProxyType({nid: i for i, nid in enumerate(idx_to_id)})

    if n == 0:
        return CSRGraphSnapshot(
            persona_key=persona_key,
            revision_fingerprint=revision_fingerprint,
            num_nodes=0,
            id_to_idx=id_to_idx,
            idx_to_id=idx_to_id,
            indptr=_make_readonly(np.zeros(1, dtype=np.int32)),
            indices=_make_readonly(np.empty(0, dtype=np.int32)),
            weights=_make_readonly(np.empty(0, dtype=np.float32)),
            src_indices=_make_readonly(np.empty(0, dtype=np.int32)),
            dangling_mask=_make_readonly(np.empty(0, dtype=np.bool_)),
            has_dangling=False,
        )

    # Aggregate any duplicate (src_idx, dst_idx) pairs while filtering to active nodes & positive weights
    edge_map: Dict[Tuple[int, int], float] = {}
    for src_id, dst_id, raw_w in edges:
        si = id_to_idx.get(src_id)
        if si is None:
            continue
        di = id_to_idx.get(dst_id)
        if di is None:
            continue
        w = float(raw_w)
        if w <= 0.0 or not np.isfinite(w):
            continue
        key = (si, di)
        edge_map[key] = edge_map.get(key, 0.0) + w

    e_count = len(edge_map)
    if e_count == 0:
        dangling = np.ones(n, dtype=np.bool_)
        return CSRGraphSnapshot(
            persona_key=persona_key,
            revision_fingerprint=revision_fingerprint,
            num_nodes=n,
            id_to_idx=id_to_idx,
            idx_to_id=idx_to_id,
            indptr=_make_readonly(np.zeros(n + 1, dtype=np.int32)),
            indices=_make_readonly(np.empty(0, dtype=np.int32)),
            weights=_make_readonly(np.empty(0, dtype=np.float32)),
            src_indices=_make_readonly(np.empty(0, dtype=np.int32)),
            dangling_mask=_make_readonly(dangling),
            has_dangling=True,
        )

    raw_src = np.fromiter((k[0] for k in edge_map.keys()), dtype=np.int32, count=e_count)
    raw_dst = np.fromiter((k[1] for k in edge_map.keys()), dtype=np.int32, count=e_count)
    raw_w = np.fromiter(edge_map.values(), dtype=np.float64, count=e_count)

    # Sort by source index so CSR indptr slices are contiguous
    order = np.argsort(raw_src, kind="stable")
    src_sorted = raw_src[order]
    dst_sorted = raw_dst[order]
    w_sorted = raw_w[order]

    counts = np.bincount(src_sorted, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])

    out_sums = np.bincount(src_sorted, weights=w_sorted, minlength=n)
    norm_weights = (w_sorted / out_sums[src_sorted]).astype(np.float32)

    dangling = counts == 0
    has_dangling = bool(np.any(dangling))

    return CSRGraphSnapshot(
        persona_key=persona_key,
        revision_fingerprint=revision_fingerprint,
        num_nodes=n,
        id_to_idx=id_to_idx,
        idx_to_id=idx_to_id,
        indptr=_make_readonly(indptr),
        indices=_make_readonly(dst_sorted),
        weights=_make_readonly(norm_weights),
        src_indices=_make_readonly(src_sorted),
        dangling_mask=_make_readonly(dangling),
        has_dangling=has_dangling,
    )


class MemoryGraphIndex:
    """Thread-safe, cross-process WAL-aware cache of per-persona immutable CSRGraphSnapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshots: Dict[str, CSRGraphSnapshot] = {}
        self._dirty: Set[str] = set()
        self._all_dirty: bool = False

    def mark_dirty(self, persona_id: Optional[str] = None) -> None:
        with self._lock:
            if persona_id is None:
                self._all_dirty = True
                self._dirty.clear()
            else:
                self._dirty.add(str(persona_id))
                self._dirty.add(_ALL_PERSONAS_KEY)

    def clear(self) -> None:
        with self._lock:
            self._snapshots.clear()
            self._dirty.clear()
            self._all_dirty = False

    @staticmethod
    def _read_fingerprint(conn: sqlite3.Connection, persona_id: Optional[str]) -> Tuple[int, int, int]:
        if persona_id:
            row = conn.execute(
                """
                SELECT
                    COALESCE((SELECT CAST(value AS INTEGER) FROM schema_meta WHERE key = ?), 0),
                    (SELECT COUNT(*) FROM memory_edges),
                    (SELECT COUNT(*) FROM memories WHERE valid_to IS NULL AND persona_id = ?)
                """,
                (MEMORY_GRAPH_REVISION_KEY, persona_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT
                    COALESCE((SELECT CAST(value AS INTEGER) FROM schema_meta WHERE key = ?), 0),
                    (SELECT COUNT(*) FROM memory_edges),
                    (SELECT COUNT(*) FROM memories WHERE valid_to IS NULL)
                """,
                (MEMORY_GRAPH_REVISION_KEY,),
            ).fetchone()
        if not row:
            return (0, 0, 0)
        return (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0))

    @staticmethod
    def _build_from_conn(
        conn: sqlite3.Connection,
        persona_id: Optional[str],
        fingerprint: Tuple[int, int, int],
    ) -> CSRGraphSnapshot:
        persona_key = str(persona_id) if persona_id else _ALL_PERSONAS_KEY
        if persona_id:
            node_rows = conn.execute(
                "SELECT id FROM memories WHERE valid_to IS NULL AND persona_id = ? ORDER BY id ASC",
                (persona_id,),
            ).fetchall()
            edge_rows = conn.execute(
                """
                SELECT e.src_id, e.dst_id,
                       SUM(
                           e.weight * CASE e.rel_type
                               WHEN 'caused_by' THEN 1.0
                               WHEN 'supports' THEN 0.9
                               WHEN 'same_entity' THEN 0.85
                               WHEN 'temporal_next' THEN 0.65
                               ELSE 0.0
                           END
                       ) AS total_weight
                FROM memory_edges e
                JOIN memories ms ON ms.id = e.src_id AND ms.valid_to IS NULL AND ms.persona_id = ?
                JOIN memories md ON md.id = e.dst_id AND md.valid_to IS NULL AND md.persona_id = ?
                WHERE e.weight > 0 AND e.rel_type != 'contradicts'
                GROUP BY e.src_id, e.dst_id
                HAVING total_weight > 0
                """,
                (persona_id, persona_id),
            ).fetchall()
        else:
            node_rows = conn.execute(
                "SELECT id FROM memories WHERE valid_to IS NULL ORDER BY id ASC"
            ).fetchall()
            edge_rows = conn.execute(
                """
                SELECT e.src_id, e.dst_id,
                       SUM(
                           e.weight * CASE e.rel_type
                               WHEN 'caused_by' THEN 1.0
                               WHEN 'supports' THEN 0.9
                               WHEN 'same_entity' THEN 0.85
                               WHEN 'temporal_next' THEN 0.65
                               ELSE 0.0
                           END
                       ) AS total_weight
                FROM memory_edges e
                JOIN memories ms ON ms.id = e.src_id AND ms.valid_to IS NULL
                JOIN memories md ON md.id = e.dst_id AND md.valid_to IS NULL
                WHERE e.weight > 0 AND e.rel_type != 'contradicts'
                GROUP BY e.src_id, e.dst_id
                HAVING total_weight > 0
                """
            ).fetchall()

        node_ids = [str(r[0]) for r in node_rows]
        edges = ((str(r[0]), str(r[1]), float(r[2])) for r in edge_rows)
        return build_csr_snapshot_from_edges(
            node_ids,
            edges,
            persona_key=persona_key,
            revision_fingerprint=fingerprint,
        )

    def get_snapshot(
        self,
        conn_factory: Callable[[], AbstractContextManager[sqlite3.Connection]],
        persona_id: Optional[str] = None,
    ) -> CSRGraphSnapshot:
        """Returns an up-to-date immutable CSRGraphSnapshot, rebuilding only on local or cross-process changes."""
        persona_key = str(persona_id) if persona_id else _ALL_PERSONAS_KEY
        with self._lock:
            if self._all_dirty:
                self._snapshots.clear()
                self._dirty.clear()
                self._all_dirty = False

            cached = self._snapshots.get(persona_key)
            is_local_dirty = persona_key in self._dirty

            with conn_factory() as conn:
                fp = self._read_fingerprint(conn, persona_id)
                if cached is not None and not is_local_dirty and cached.revision_fingerprint == fp:
                    return cached
                snap = self._build_from_conn(conn, persona_id, fp)

            self._snapshots[persona_key] = snap
            self._dirty.discard(persona_key)
            return snap

    def personalized_pagerank(
        self,
        conn_factory: Callable[[], AbstractContextManager[sqlite3.Connection]],
        seed_weights: Mapping[str, float],
        *,
        persona_id: Optional[str] = None,
        damping: float = PPR_DAMPING,
        iterations: int = PPR_ITERATIONS,
        top_k: int = 12,
    ) -> Dict[str, float]:
        """Captures an immutable CSR snapshot under lock, then executes PPR 100% lock-free."""
        if not seed_weights or top_k <= 0:
            return {}
        snapshot = self.get_snapshot(conn_factory, persona_id=persona_id)
        return snapshot.personalized_pagerank(
            seed_weights,
            damping=damping,
            iterations=iterations,
            top_k=top_k,
        )
