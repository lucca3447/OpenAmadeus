"""Unit tests for bitemporal memory export (MEMORY.md, Obsidian .zip vault, Anki .tsv, JSON)."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import main as server_main
from app.api.v1.endpoints import memory as memory_ep
from app.core.config import EMBEDDING_DIM
from app.db.memory_store import MemoryStore
from app.services.memory_export import (
    export_memories_anki_tsv,
    export_memories_markdown,
    export_memories_obsidian_zip,
)


class _DeterministicEmbedder:
    dim = EMBEDDING_DIM
    model_id = "all-minilm-l6-v2"

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        for t in texts:
            digest = hashlib.sha256(str(t).encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
            v = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
            out.append(v / (float(np.linalg.norm(v)) or 1.0))
        return np.stack(out, axis=0) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


class TestMemoryExport(unittest.TestCase):
    def _build_store(self, tmp_path: Path) -> MemoryStore:
        return MemoryStore(
            sqlite_path=tmp_path / "export_test.db",
            chroma_dir=None,
            embedding_fn=_DeterministicEmbedder(),
        )

    def test_01_markdown_obsidian_anki_closure_and_bitemporal_rules(self) -> None:
        t0 = 1_700_000_000.0
        t1 = 1_700_003_600.0
        memories = [
            {
                "id": "mem/alpha",
                "personaId": "amadeus_kurisu",
                "category": "research",
                "title": "Time Leap Theory",
                "content": "Memory compression fits within 36 bytes.",
                "emotionalWeight": "Factual",
                "source": "learned",
                "createdAt": t0,
                "confidence": 0.92,
                "validFrom": t0,
                "validTo": None,
                "supersededBy": None,
                "memoryType": "semantic",
                "closureState": "open",
                "emotionalIntensity": 0.25,
            },
            {
                "id": "mem_alpha",
                "personaId": "amadeus_kurisu",
                "category": "anecdote",
                "title": "Sensitive Grief: ---\nbreakout",
                "content": "Closed topic that must stay marked in Markdown/Obsidian and excluded in Anki.",
                "emotionalWeight": "Heavy",
                "source": "learned",
                "createdAt": t0,
                "confidence": 0.88,
                "validFrom": t0,
                "validTo": None,
                "supersededBy": None,
                "memoryType": "episodic",
                "closureState": "closed",
                "emotionalIntensity": 0.91,
            },
            {
                "id": "mem_old",
                "personaId": "amadeus_kurisu",
                "category": "user",
                "title": "Old Coffee Preference",
                "content": "Used to drink tea.",
                "emotionalWeight": "Factual",
                "source": "learned",
                "createdAt": t0,
                "confidence": 0.70,
                "validFrom": t0,
                "validTo": t1,
                "supersededBy": "mem/alpha",
                "memoryType": "opinion",
                "closureState": "open",
                "emotionalIntensity": 0.1,
            },
        ]
        edges = [
            {"srcId": "mem/alpha", "dstId": "mem_alpha", "relType": "supports", "weight": 1.0},
            {"srcId": "mem/alpha", "dstId": "external_missing_id", "relType": "related_to", "weight": 0.8},
        ]

        # 1. MEMORY.md: UTC ISO timestamps, [CLOSED] visible, [SUPERSEDED] visible when present
        md = export_memories_markdown(memories, persona_id="amadeus_kurisu", include_history=True)
        self.assertIn("schema_version**: `2`", md)
        self.assertIn("2023-11-14T22:13:20Z", md)
        self.assertIn("[CLOSED] Sensitive Grief", md)
        self.assertIn("[SUPERSEDED] Old Coffee Preference", md)
        self.assertIn("superseded_by=mem/alpha", md)

        # 2. Obsidian .zip: unique collision-free slugs, YAML injection safe, zero broken wikilinks
        zip_bytes = export_memories_obsidian_zip(memories, edges, persona_id="amadeus_kurisu", include_history=True)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = sorted(zf.namelist())
            self.assertIn("INDEX.md", names)
            note_files = [n for n in names if n.startswith("memories/") and n.endswith(".md")]
            # Both mem/alpha and mem_alpha sanitize to mem_alpha -> deterministic hash suffixes avoid collision
            self.assertEqual(len(note_files), 3)

            index_text = zf.read("INDEX.md").decode("utf-8")
            self.assertIn("[CLOSED]", index_text)

            all_slugs = {Path(n).stem for n in note_files}
            alpha_note = next(zf.read(n).decode("utf-8") for n in note_files if '"mem/alpha"' in zf.read(n).decode("utf-8"))
            closed_note = next(zf.read(n).decode("utf-8") for n in note_files if '"mem_alpha"' in zf.read(n).decode("utf-8"))

            # YAML frontmatter escapes --- and newline safely inside JSON string
            self.assertIn('title: "Sensitive Grief: ---\\nbreakout"', closed_note)
            self.assertIn("openamadeus/closed", closed_note)
            self.assertIn("# [CLOSED]", closed_note)

            # External missing target must NOT become a broken [[wikilink]]
            self.assertNotIn("[[external_missing_id]]", alpha_note)
            self.assertIn("`external_missing_id` (external)", alpha_note)

            # Every [[wikilink]] in every note must resolve to an exported note slug
            import re
            for n in note_files:
                txt = zf.read(n).decode("utf-8")
                for target in re.findall(r"\[\[([^\]|]+)", txt):
                    self.assertIn(target, all_slugs)

        # 3. Anki .tsv: excludes closed and expired records; active open record remains
        tsv = export_memories_anki_tsv(memories)
        rows = [r for r in tsv.splitlines() if r.strip()]
        self.assertEqual(len(rows), 1)
        front, back, tags = rows[0].split("\t")
        self.assertEqual(front, "[semantic/research] Time Leap Theory")
        self.assertEqual(back, "Memory compression fits within 36 bytes.")
        self.assertIn("openamadeus::semantic", tags)

    def test_02_anki_tsv_neutralizes_formula_injection_and_tabs(self) -> None:
        memories = [
            {
                "id": "m_formula",
                "personaId": "amadeus_kurisu",
                "category": "user",
                "title": "Formula\tTest\nLine2",
                "content": "=HYPERLINK(\"http://evil\")\t+SUM(A1:A2)",
                "memoryType": "semantic",
                "closureState": "open",
                "validTo": None,
            },
            {
                "id": "m_at",
                "personaId": "amadeus_kurisu",
                "category": "user",
                "title": "AtSign",
                "content": "@cmd|' /C calc'!A0",
                "memoryType": "procedural",
                "closureState": "open",
                "validTo": None,
            },
        ]
        tsv = export_memories_anki_tsv(memories)
        rows = tsv.strip().splitlines()
        self.assertEqual(len(rows), 2)
        for row in rows:
            cols = row.split("\t")
            self.assertEqual(len(cols), 3)
        self.assertTrue(rows[0].split("\t")[1].startswith("'="))
        self.assertTrue(rows[1].split("\t")[1].startswith("'@"))

    def test_03_http_export_endpoint_persona_isolation_bitemporal_and_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = self._build_store(Path(tmp))
            m1 = store.add_memory(
                category="research",
                title="Active Kurisu Fact",
                content="Dr Pepper is an intellectual drink.",
                persona_id="amadeus_kurisu",
                memory_type="semantic",
                closure_state="open",
            )
            m2 = store.add_memory(
                category="anecdote",
                title="Closed Kurisu Episode",
                content="Private closed memory.",
                persona_id="amadeus_kurisu",
                memory_type="episodic",
                closure_state="closed",
            )
            store.add_memory_edge(m1["id"], m2["id"], "supports", weight=0.9)

            # Separate persona memory + cross-persona edge must stay isolated (never leak other persona IDs)
            m_other = store.add_memory(
                category="user",
                title="Other Persona Secret",
                content="Must not leak into amadeus_kurisu export.",
                persona_id="other_persona",
                memory_type="semantic",
                closure_state="open",
            )
            store.add_memory_edge(m1["id"], m_other["id"], "supports", weight=0.5)

            # Expire an older record manually to verify include_history=false vs true and as_of
            m_hist = store.add_memory(
                category="user",
                title="Historical Belief",
                content="Superseded belief.",
                persona_id="amadeus_kurisu",
                memory_type="opinion",
                closure_state="open",
            )
            t_expired = time.time() + 10.0
            with store._conn() as conn:
                conn.execute(
                    "UPDATE memories SET valid_to = ?, superseded_by = ? WHERE id = ?",
                    (t_expired, m1["id"], m_hist["id"]),
                )

            with patch.object(memory_ep, "memory_store", store):
                client = TestClient(server_main.app)

                # Default markdown (include_history=false) excludes expired m_hist and isolates persona
                res_md = client.get("/api/memories/export?format=markdown&persona_id=amadeus_kurisu")
                self.assertEqual(res_md.status_code, 200)
                self.assertIn("text/markdown", res_md.headers["content-type"])
                self.assertIn('filename="MEMORY_amadeus_kurisu.md"', res_md.headers["content-disposition"])
                self.assertIn("Active Kurisu Fact", res_md.text)
                self.assertIn("[CLOSED] Closed Kurisu Episode", res_md.text)
                self.assertNotIn("Historical Belief", res_md.text)
                self.assertNotIn("Other Persona Secret", res_md.text)

                # include_history=true includes m_hist
                res_md_hist = client.get(
                    "/api/memories/export?format=markdown&include_history=true&persona_id=amadeus_kurisu"
                )
                self.assertEqual(res_md_hist.status_code, 200)
                self.assertIn("[SUPERSEDED] Historical Belief", res_md_hist.text)

                # Obsidian .zip contains INDEX.md + linked memories, and never leaks cross-persona edge IDs
                res_zip = client.get("/api/memories/export?format=obsidian&persona_id=amadeus_kurisu")
                self.assertEqual(res_zip.status_code, 200)
                self.assertEqual(res_zip.headers["content-type"], "application/zip")
                with zipfile.ZipFile(io.BytesIO(res_zip.content), "r") as zf:
                    self.assertIn("INDEX.md", zf.namelist())
                    self.assertNotIn("Other Persona Secret", zf.read("INDEX.md").decode("utf-8"))
                    all_zip_text = "\n".join(zf.read(n).decode("utf-8") for n in zf.namelist())
                    self.assertNotIn(m_other["id"], all_zip_text)

                # Anki .tsv excludes closed and expired records
                res_anki = client.get("/api/memories/export?format=anki&include_history=true&persona_id=amadeus_kurisu")
                self.assertEqual(res_anki.status_code, 200)
                self.assertIn("text/tab-separated-values", res_anki.headers["content-type"])
                self.assertIn("Active Kurisu Fact", res_anki.text)
                self.assertNotIn("Closed Kurisu Episode", res_anki.text)
                self.assertNotIn("Historical Belief", res_anki.text)

                # JSON format returns a direct JSON array compatible with MemoryInspectorModal import
                res_json = client.get("/api/memories/export?format=json&persona_id=amadeus_kurisu")
                self.assertEqual(res_json.status_code, 200)
                parsed = res_json.json()
                self.assertIsInstance(parsed, list)
                self.assertTrue(any(item["title"] == "Active Kurisu Fact" for item in parsed))
                self.assertFalse(any(item["title"] == "Other Persona Secret" for item in parsed))


if __name__ == "__main__":
    unittest.main()
