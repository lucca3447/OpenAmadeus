"""Deterministic bitemporal memory export (MEMORY.md, Obsidian .zip vault, Anki .tsv, JSON).

Pure stdlib implementation — zero extra dependencies, zero SQLite schema changes.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_MEMORY_TYPE_ORDER: Tuple[str, ...] = ("semantic", "episodic", "procedural", "opinion")
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WS_CTRL_RE = re.compile(r"[\t\r\n]+")
_TAG_UNSAFE_RE = re.compile(r"[^a-zA-Z0-9_:-]+")
_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _safe_slug(raw: Optional[str], *, fallback: str = "memory", max_len: int = 64) -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", str(raw or "").strip()).strip("._-")
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def _format_utc_iso(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return str(value)
    return str(value)


def _yaml_scalar(value: Any) -> str:
    """Encodes a scalar as JSON-subset YAML (immune to YAML injection, colons, newlines, and '---')."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _sanitize_tsv_cell(value: Any) -> str:
    """Sanitizes tabs/newlines and neutralizes spreadsheet formula injection (=, +, -, @)."""
    text = _WS_CTRL_RE.sub(" ", str(value or "")).strip()
    if text and text[0] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def _sanitize_anki_tag(raw: Any) -> str:
    cleaned = _TAG_UNSAFE_RE.sub("_", str(raw or "").strip()).strip("_")
    return cleaned or "general"


def _group_by_memory_type(memories: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for mem in memories:
        mtype = str(mem.get("memoryType") or "semantic").strip().lower() or "semantic"
        buckets.setdefault(mtype, []).append(mem)

    ordered: List[Tuple[str, List[Dict[str, Any]]]] = []
    for key in _MEMORY_TYPE_ORDER:
        if key in buckets:
            ordered.append((key, buckets.pop(key)))
    for key in sorted(buckets.keys()):
        ordered.append((key, buckets[key]))
    return ordered


def _build_unique_note_slugs(memories: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Maps every memory ID to a deterministic, collision-free Obsidian note basename."""
    raw_slugs: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    for mem in memories:
        mid = str(mem.get("id") or "")
        base = _safe_slug(mid, fallback="mem", max_len=52)
        raw_slugs[mid] = base
        counts[base.lower()] = counts.get(base.lower(), 0) + 1

    resolved: Dict[str, str] = {}
    used_lower: set[str] = set()
    for mem in memories:
        mid = str(mem.get("id") or "")
        base = raw_slugs[mid]
        candidate = base
        if counts.get(base.lower(), 0) > 1 or candidate.lower() in used_lower:
            digest = hashlib.sha256(mid.encode("utf-8")).hexdigest()[:8]
            candidate = f"{base}_{digest}"
        used_lower.add(candidate.lower())
        resolved[mid] = candidate
    return resolved


def export_memories_markdown(
    memories: Sequence[Dict[str, Any]],
    *,
    persona_id: Optional[str] = None,
    include_history: bool = False,
    as_of: Optional[float] = None,
    exported_at: Optional[str] = None,
) -> str:
    """Exports memories into a single bitemporal MEMORY.md document."""
    ts_now = exported_at or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines: List[str] = [
        "# OpenAmadeus Bitemporal Memory Export (`MEMORY.md`)",
        "",
        f"- **schema_version**: `2`",
        f"- **exported_at**: `{ts_now}`",
        f"- **persona_id**: `{persona_id or 'all'}`",
        f"- **include_history**: `{str(bool(include_history)).lower()}`",
    ]
    if as_of is not None:
        lines.append(f"- **as_of**: `{_format_utc_iso(as_of)}`")
    lines.append(f"- **total_memories**: `{len(memories)}`")
    lines.append("")

    if not memories:
        lines.append("_No memories matched this export filter._")
        return "\n".join(lines) + "\n"

    for mtype, group in _group_by_memory_type(memories):
        lines.append(f"## {mtype.capitalize()} ({len(group)})")
        lines.append("")
        for mem in group:
            mid = str(mem.get("id") or "")
            title = str(mem.get("title") or mid or "Untitled").strip()
            closure = str(mem.get("closureState") or "open").strip().lower()
            valid_from = _format_utc_iso(mem.get("validFrom")) or "unknown"
            valid_to = _format_utc_iso(mem.get("validTo"))
            superseded_by = mem.get("supersededBy")
            confidence = float(mem.get("confidence") if mem.get("confidence") is not None else 0.85)
            intensity = float(mem.get("emotionalIntensity") or 0.0)

            badges: List[str] = []
            if closure == "closed":
                badges.append("[CLOSED]")
            if valid_to is not None:
                badges.append("[SUPERSEDED]")
            badge_prefix = (" ".join(badges) + " ") if badges else ""

            lines.append(f"### {badge_prefix}{title}")
            meta_parts = [
                f"`id={mid}`",
                f"`persona={mem.get('personaId') or 'default'}`",
                f"`category={mem.get('category') or 'user'}`",
                f"`source={mem.get('source') or 'learned'}`",
                f"`closure_state={closure}`",
                f"`valid_from={valid_from}`",
                f"`valid_to={valid_to or 'active'}`",
                f"`confidence={confidence:.2f}`",
                f"`emotional_intensity={intensity:.2f}`",
            ]
            if superseded_by:
                meta_parts.append(f"`superseded_by={superseded_by}`")
            lines.append("- " + " | ".join(meta_parts))
            lines.append("")
            lines.append(str(mem.get("content") or "").strip())
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_memories_obsidian_zip(
    memories: Sequence[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]] = (),
    *,
    persona_id: Optional[str] = None,
    include_history: bool = False,
    as_of: Optional[float] = None,
    exported_at: Optional[str] = None,
) -> bytes:
    """Exports memories and relations as an Obsidian-ready .zip vault (INDEX.md + memories/<slug>.md)."""
    ts_now = exported_at or datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    slug_by_id = _build_unique_note_slugs(memories)

    edges_by_mem: Dict[str, List[Tuple[str, str, str]]] = {}
    for edge in edges:
        src = str(edge.get("srcId") or "").strip()
        dst = str(edge.get("dstId") or "").strip()
        rel = str(edge.get("relType") or "related_to").strip()
        if not src or not dst:
            continue
        if src in slug_by_id:
            edges_by_mem.setdefault(src, []).append(("outgoing", rel, dst))
        if dst in slug_by_id:
            edges_by_mem.setdefault(dst, []).append(("incoming", rel, src))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        index_lines: List[str] = [
            "---",
            f"schema_version: 2",
            f"exported_at: {_yaml_scalar(ts_now)}",
            f"persona_id: {_yaml_scalar(persona_id or 'all')}",
            f"include_history: {_yaml_scalar(bool(include_history))}",
            f"as_of: {_yaml_scalar(_format_utc_iso(as_of))}",
            f"total_memories: {len(memories)}",
            "tags:",
            "  - openamadeus/index",
            "---",
            "",
            "# OpenAmadeus Memory Vault Index",
            "",
        ]

        if not memories:
            index_lines.append("_No memories matched this export filter._")
        else:
            for mtype, group in _group_by_memory_type(memories):
                index_lines.append(f"## {mtype.capitalize()} ({len(group)})")
                index_lines.append("")
                for mem in group:
                    mid = str(mem.get("id") or "")
                    slug = slug_by_id[mid]
                    title = str(mem.get("title") or mid or "Untitled").replace("|", "/").replace("\n", " ").strip()
                    closure = str(mem.get("closureState") or "open").strip().lower()
                    valid_to = _format_utc_iso(mem.get("validTo"))
                    suffix_tags: List[str] = []
                    if closure == "closed":
                        suffix_tags.append("[CLOSED]")
                    if valid_to is not None:
                        suffix_tags.append("[SUPERSEDED]")
                    suffix = (" " + " ".join(suffix_tags)) if suffix_tags else ""
                    index_lines.append(f"- [[{slug}|{title}]]{suffix}")
                index_lines.append("")

        zf.writestr("INDEX.md", ("\n".join(index_lines).rstrip() + "\n").encode("utf-8"))

        for mem in memories:
            mid = str(mem.get("id") or "")
            slug = slug_by_id[mid]
            mtype = str(mem.get("memoryType") or "semantic").strip().lower() or "semantic"
            closure = str(mem.get("closureState") or "open").strip().lower()
            valid_from = _format_utc_iso(mem.get("validFrom"))
            valid_to = _format_utc_iso(mem.get("validTo"))
            superseded_by = mem.get("supersededBy")
            title = str(mem.get("title") or mid or "Untitled").strip()
            confidence = round(float(mem.get("confidence") if mem.get("confidence") is not None else 0.85), 4)
            intensity = round(float(mem.get("emotionalIntensity") or 0.0), 4)

            tags = [f"openamadeus/{_sanitize_anki_tag(mtype)}"]
            if closure == "closed":
                tags.append("openamadeus/closed")
            if valid_to is not None:
                tags.append("openamadeus/superseded")

            note_lines: List[str] = [
                "---",
                f"id: {_yaml_scalar(mid)}",
                f"title: {_yaml_scalar(title)}",
                f"persona_id: {_yaml_scalar(mem.get('personaId') or 'default')}",
                f"memory_type: {_yaml_scalar(mtype)}",
                f"category: {_yaml_scalar(mem.get('category') or 'user')}",
                f"source: {_yaml_scalar(mem.get('source') or 'learned')}",
                f"closure_state: {_yaml_scalar(closure)}",
                f"valid_from: {_yaml_scalar(valid_from)}",
                f"valid_to: {_yaml_scalar(valid_to)}",
                f"superseded_by: {_yaml_scalar(superseded_by)}",
                f"confidence: {_yaml_scalar(confidence)}",
                f"emotional_intensity: {_yaml_scalar(intensity)}",
                "tags:",
            ]
            for tag in tags:
                note_lines.append(f"  - {_yaml_scalar(tag)}")
            note_lines.extend([
                "---",
                "",
                f"# {'[CLOSED] ' if closure == 'closed' else ''}{title}",
                "",
                str(mem.get("content") or "").strip(),
                "",
            ])

            rel_entries: List[str] = []
            seen_rels: set[Tuple[str, str, str]] = set()
            for direction, rel_type, target_id in sorted(edges_by_mem.get(mid, [])):
                sig = (direction, rel_type, target_id)
                if sig in seen_rels:
                    continue
                seen_rels.add(sig)
                if target_id in slug_by_id:
                    rel_entries.append(f"- {rel_type} ({direction}): [[{slug_by_id[target_id]}]]")
                else:
                    rel_entries.append(f"- {rel_type} ({direction}): `{target_id}` (external)")

            if superseded_by:
                sup_id = str(superseded_by)
                if sup_id in slug_by_id:
                    rel_entries.append(f"- superseded_by (outgoing): [[{slug_by_id[sup_id]}]]")
                else:
                    rel_entries.append(f"- superseded_by (outgoing): `{sup_id}` (external)")

            if rel_entries:
                note_lines.append("## Relations")
                note_lines.append("")
                note_lines.extend(rel_entries)
                note_lines.append("")

            zf.writestr(f"memories/{slug}.md", ("\n".join(note_lines).rstrip() + "\n").encode("utf-8"))

    return buf.getvalue()


def export_memories_anki_tsv(memories: Sequence[Dict[str, Any]]) -> str:
    """Exports active, open memories as Anki-ready 3-column TSV (Front, Back, Tags)."""
    rows: List[str] = []
    for mem in memories:
        closure = str(mem.get("closureState") or "open").strip().lower()
        if closure == "closed":
            continue
        if mem.get("validTo") is not None:
            continue

        mtype = _sanitize_anki_tag(str(mem.get("memoryType") or "semantic").lower())
        category = _sanitize_anki_tag(str(mem.get("category") or "user").lower())
        persona = _sanitize_anki_tag(str(mem.get("personaId") or "default").lower())
        title = str(mem.get("title") or mem.get("id") or "Memory").strip()
        content = str(mem.get("content") or "").strip()

        front = _sanitize_tsv_cell(f"[{mtype}/{category}] {title}")
        back = _sanitize_tsv_cell(content)
        tags = _sanitize_tsv_cell(f"openamadeus openamadeus::{mtype} openamadeus::{category} persona::{persona}")
        rows.append(f"{front}\t{back}\t{tags}")

    return ("\n".join(rows) + "\n") if rows else ""


def export_memories_json(memories: Sequence[Dict[str, Any]]) -> str:
    """Exports memories as a JSON array (100% compatible with MemoryInspectorModal re-import)."""
    return json.dumps(list(memories), indent=2, ensure_ascii=False) + "\n"


def build_memory_export(
    memories: Sequence[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]] = (),
    *,
    fmt: str = "markdown",
    persona_id: Optional[str] = None,
    include_history: bool = False,
    as_of: Optional[float] = None,
) -> Tuple[bytes, str, str]:
    """Builds export bytes, HTTP media_type, and sanitized filename for the requested format."""
    clean_fmt = (fmt or "markdown").strip().lower()
    slug = _safe_slug(persona_id, fallback="all", max_len=40)

    if clean_fmt == "markdown":
        text = export_memories_markdown(
            memories,
            persona_id=persona_id,
            include_history=include_history,
            as_of=as_of,
        )
        fname = f"MEMORY_{slug}.md" if persona_id else "MEMORY.md"
        return text.encode("utf-8"), "text/markdown; charset=utf-8", fname

    if clean_fmt == "obsidian":
        payload = export_memories_obsidian_zip(
            memories,
            edges,
            persona_id=persona_id,
            include_history=include_history,
            as_of=as_of,
        )
        return payload, "application/zip", f"openamadeus_obsidian_{slug}.zip"

    if clean_fmt == "anki":
        text = export_memories_anki_tsv(memories)
        return text.encode("utf-8"), "text/tab-separated-values; charset=utf-8", f"openamadeus_anki_{slug}.tsv"

    if clean_fmt == "json":
        text = export_memories_json(memories)
        return text.encode("utf-8"), "application/json; charset=utf-8", f"openamadeus_cortex_{slug}.json"

    raise ValueError(f"Unsupported export format '{fmt}'.")
