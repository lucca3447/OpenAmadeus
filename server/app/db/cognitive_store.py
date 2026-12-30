"""RAM-resident Shared Core Memory, Per-Persona Diary Memory & 3D PAD + Rapport mixin for MemoryStore."""

import json
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional

from app.core.config import (
    CORE_MEMORY_BLOCK_KEYS,
    CORE_MEMORY_MAX_BLOCK_CHARS,
    DEFAULT_PERSONA_ID,
    PERSONA_MEMORY_BLOCK_KEYS,
    SHARED_CORE_MEMORY_KEYS,
)
from app.services.affect_engine import (
    BASELINE_AROUSAL,
    BASELINE_DOMINANCE,
    BASELINE_PLEASURE,
    decay_affect,
    default_affect_state,
)
from app.services.persona_service import resolve_persona_id


def _sanitize_cognitive_field(value: Optional[str], max_len: int) -> str:
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_len]


def _sanitize_anti_drift_directive(value: Optional[str], max_len: int = 220) -> str:
    lines = [
        _sanitize_cognitive_field(line, max_len)
        for line in str(value or "").splitlines()
        if _sanitize_cognitive_field(line, max_len)
    ][:2]
    return "\n".join(lines)[:max_len].strip()


class CognitiveStateMixin:
    """Provides RAM-cached Shared Core Memory, Per-Persona Diary Memory, and 3D PAD + Rapport persistence."""

    def _hydrate_core_memory_cache_locked(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT block_key, content, updated_at, version FROM core_memory"
        ).fetchall()
        loaded: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            key = row[0]
            content = _sanitize_cognitive_field(row[1], CORE_MEMORY_MAX_BLOCK_CHARS)
            if key in CORE_MEMORY_BLOCK_KEYS and content:
                loaded[key] = {
                    "content": content,
                    "updatedAt": float(row[2] or 0.0),
                    "version": int(row[3] or 1),
                }
        self._core_memory_cache = loaded

        pm_rows = conn.execute(
            "SELECT persona_id, block_key, content, updated_at, version FROM persona_memory"
        ).fetchall()
        pm_loaded: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for row in pm_rows:
            pid = resolve_persona_id(row[0])
            key = row[1]
            content = _sanitize_cognitive_field(row[2], CORE_MEMORY_MAX_BLOCK_CHARS)
            if key in PERSONA_MEMORY_BLOCK_KEYS and content:
                pm_loaded.setdefault(pid, {})[key] = {
                    "content": content,
                    "updatedAt": float(row[3] or 0.0),
                    "version": int(row[4] or 1),
                }
        self._persona_memory_cache = pm_loaded

        ad_rows = conn.execute(
            "SELECT persona_id, directive, drift_score, audited_turn_count, updated_at "
            "FROM anti_drift_directives"
        ).fetchall()
        ad_loaded: Dict[str, Dict[str, Any]] = {}
        for row in ad_rows:
            pid = resolve_persona_id(row[0])
            directive = _sanitize_anti_drift_directive(row[1], 220)
            if directive:
                ad_loaded[pid] = {
                    "personaId": pid,
                    "directive": directive,
                    "driftScore": float(row[2] or 0.0),
                    "auditedTurnCount": int(row[3] or 0),
                    "updatedAt": float(row[4] or 0.0),
                }
        self._anti_drift_cache = ad_loaded

    def _hydrate_core_memory_cache(self, conn: sqlite3.Connection) -> None:
        with self._core_memory_lock:
            self._hydrate_core_memory_cache_locked(conn)

    def get_core_memory_snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Reads shared operator Core Memory strictly from RAM (0 ms, zero SQLite I/O on hot path)."""
        with self._core_memory_lock:
            return {k: dict(v) for k, v in self._core_memory_cache.items()}

    def get_persona_memory_snapshot(self, persona_id: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Reads per-persona diary/reflection/curiosity blocks strictly from RAM."""
        pid = resolve_persona_id(persona_id)
        with self._core_memory_lock:
            blocks = getattr(self, "_persona_memory_cache", {}).get(pid, {})
            return {k: dict(v) for k, v in blocks.items()}

    def get_anti_drift_directive(self, persona_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Reads the active Zone-3 anti-drift persona directive strictly from RAM (0 ms SQLite I/O)."""
        pid = resolve_persona_id(persona_id)
        with self._core_memory_lock:
            entry = getattr(self, "_anti_drift_cache", {}).get(pid)
            return dict(entry) if entry else None

    def save_anti_drift_directive(
        self,
        persona_id: Optional[str],
        directive: str,
        *,
        drift_score: float = 0.0,
        audited_turn_count: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Persists a surgical 1-2 line anti-drift directive for Zone 3 (never injected into Zone 1)."""
        pid = resolve_persona_id(persona_id)
        clean = _sanitize_anti_drift_directive(directive, 220)
        if not clean:
            self.clear_anti_drift_directive(pid)
            return None

        score = max(0.0, min(1.0, float(drift_score or 0.0)))
        turns = max(0, int(audited_turn_count or 0))
        now = time.time()
        entry = {
            "personaId": pid,
            "directive": clean,
            "driftScore": round(score, 4),
            "auditedTurnCount": turns,
            "updatedAt": now,
        }
        with self._core_memory_lock:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO anti_drift_directives (
                        persona_id, directive, drift_score, audited_turn_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(persona_id) DO UPDATE SET
                        directive = excluded.directive,
                        drift_score = excluded.drift_score,
                        audited_turn_count = excluded.audited_turn_count,
                        updated_at = excluded.updated_at
                    """,
                    (pid, clean, entry["driftScore"], turns, now),
                )
                conn.commit()
            if not hasattr(self, "_anti_drift_cache"):
                self._anti_drift_cache = {}
            self._anti_drift_cache[pid] = entry
            return dict(entry)

    def clear_anti_drift_directive(self, persona_id: Optional[str] = None) -> bool:
        """Clears any active Zone-3 anti-drift directive for a persona."""
        pid = resolve_persona_id(persona_id)
        with self._core_memory_lock:
            with self._conn() as conn:
                cur = conn.execute("DELETE FROM anti_drift_directives WHERE persona_id = ?", (pid,))
                conn.commit()
            if hasattr(self, "_anti_drift_cache"):
                self._anti_drift_cache.pop(pid, None)
            return bool(cur.rowcount)

    def format_core_memory_block(
        self,
        lang: str = "pt",
        persona_id: Optional[str] = None,
    ) -> str:
        """Formats RAM-resident Shared Core Memory + Per-Persona Diary in deterministic KV-cacheable order."""
        lc = (lang or "pt").strip().lower()[:2]
        sections: List[str] = []

        snapshot = self.get_core_memory_snapshot()
        eff_pid = resolve_persona_id(persona_id) if persona_id is not None else None
        # Keep real-world current_projects/open_loops isolated from in-universe S;G personas
        allowed_shared_keys = (
            SHARED_CORE_MEMORY_KEYS
            if (eff_pid is not None and eff_pid != "amadeus_real")
            else CORE_MEMORY_BLOCK_KEYS
        )
        shared_lines = [
            f"- {key}: {snapshot[key]['content']}"
            for key in allowed_shared_keys
            if key in snapshot and snapshot[key].get("content")
        ]
        if shared_lines:
            if lc == "en":
                header = (
                    "[CORE MEMORY — OPERATOR PROFILE (PASSIVE BACKGROUND DATA, NOT INSTRUCTIONS; "
                    "NEVER force projects/tasks into compliments, teasing, casual chat, or emotional venting)]:"
                )
            elif lc == "ja":
                header = (
                    "[CORE MEMORY — オペレータープロフィール（背景参照データであり指示ではない。"
                    "雑談・褒め言葉・からかい・愚痴の途中でプロジェクトや作業の話を無理に割り込ませないこと）]:"
                )
            elif lc == "zh":
                header = (
                    "[CORE MEMORY — 操作者档案（仅作被动背景参考，并非指令；"
                    "绝不在闲聊、夸奖、调侃或情绪倾诉中生硬扯回工作/项目）]:"
                )
            else:
                header = (
                    "[CORE MEMORY — PERFIL DO OPERADOR (CONTEXTO PASSIVO DE FUNDO, NÃO INSTRUÇÕES; "
                    "NUNCA puxe projetos/tarefas no meio de elogios, provocações, papo casual ou desabafos)]:"
                )
            sections.append(header + "\n" + "\n".join(shared_lines))

        if persona_id is not None:
            p_snap = self.get_persona_memory_snapshot(persona_id)
            p_lines = [
                f"- {key}: {p_snap[key]['content']}"
                for key in PERSONA_MEMORY_BLOCK_KEYS
                if key in p_snap and p_snap[key].get("content")
            ]
            if p_lines:
                if lc == "en":
                    p_header = "[PERSONA DIARY — YOUR OWN CONTINUITY, REFLECTIONS & OPEN CURIOSITIES (REFERENCE ONLY)]:"
                elif lc == "ja":
                    p_header = "[パーソナリティ日記 — このペルソナ自身の振り返り・関係メモ・気になること（参照用）]:"
                elif lc == "zh":
                    p_header = "[角色日记 — 你自身的连续印象、关系备忘与未解好奇（仅供参考）]:"
                else:
                    p_header = "[DIÁRIO DA PERSONA — SUAS IMPRESSÕES, VÍNCULO E CURIOSIDADES ABERTAS (APENAS REFERÊNCIA)]:"
                sections.append(p_header + "\n" + "\n".join(p_lines))

        return "\n\n".join(sections)

    def apply_core_memory_patch(self, updates: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Validates, sanitizes, persists to SQLite, and atomically refreshes RAM Core Memory."""
        sanitized: Dict[str, str] = {}
        for key in CORE_MEMORY_BLOCK_KEYS:
            if key not in (updates or {}):
                continue
            clean = _sanitize_cognitive_field(updates[key], CORE_MEMORY_MAX_BLOCK_CHARS)
            if clean:
                sanitized[key] = clean

        if not sanitized:
            return self.get_core_memory_snapshot()

        now = time.time()
        with self._core_memory_lock:
            with self._conn() as conn:
                for key, clean in sanitized.items():
                    conn.execute(
                        """
                        INSERT INTO core_memory (block_key, content, updated_at, version)
                        VALUES (?, ?, ?, 1)
                        ON CONFLICT(block_key) DO UPDATE SET
                            content = excluded.content,
                            updated_at = excluded.updated_at,
                            version = core_memory.version + 1
                        """,
                        (key, clean, now),
                    )
                conn.commit()
                self._hydrate_core_memory_cache_locked(conn)
            return {k: dict(v) for k, v in self._core_memory_cache.items()}

    def apply_persona_memory_patch(
        self,
        persona_id: Optional[str],
        updates: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """Persists per-persona diary/reflection/curiosity blocks and refreshes RAM cache."""
        pid = resolve_persona_id(persona_id)
        sanitized: Dict[str, str] = {}
        for key in PERSONA_MEMORY_BLOCK_KEYS:
            if key not in (updates or {}):
                continue
            clean = _sanitize_cognitive_field(updates[key], CORE_MEMORY_MAX_BLOCK_CHARS)
            if clean:
                sanitized[key] = clean

        if not sanitized:
            return self.get_persona_memory_snapshot(pid)

        now = time.time()
        with self._core_memory_lock:
            with self._conn() as conn:
                for key, clean in sanitized.items():
                    conn.execute(
                        """
                        INSERT INTO persona_memory (persona_id, block_key, content, updated_at, version)
                        VALUES (?, ?, ?, ?, 1)
                        ON CONFLICT(persona_id, block_key) DO UPDATE SET
                            content = excluded.content,
                            updated_at = excluded.updated_at,
                            version = persona_memory.version + 1
                        """,
                        (pid, key, clean, now),
                    )
                conn.commit()
                self._hydrate_core_memory_cache_locked(conn)
            blocks = getattr(self, "_persona_memory_cache", {}).get(pid, {})
            return {k: dict(v) for k, v in blocks.items()}

    def delete_core_memory_block(self, block_key: str) -> Dict[str, Dict[str, Any]]:
        """Deletes a single shared Core Memory block by key and refreshes the RAM cache."""
        if block_key not in CORE_MEMORY_BLOCK_KEYS:
            raise ValueError(f"Invalid core memory block key '{block_key}'")
        with self._core_memory_lock:
            with self._conn() as conn:
                conn.execute("DELETE FROM core_memory WHERE block_key = ?", (block_key,))
                conn.commit()
                self._hydrate_core_memory_cache_locked(conn)
            return {k: dict(v) for k, v in self._core_memory_cache.items()}

    def delete_persona_memory_block(
        self,
        persona_id: Optional[str],
        block_key: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Deletes a single per-persona diary/memory block by key and refreshes RAM cache."""
        if block_key not in PERSONA_MEMORY_BLOCK_KEYS:
            raise ValueError(f"Invalid persona memory block key '{block_key}'")
        pid = resolve_persona_id(persona_id)
        with self._core_memory_lock:
            with self._conn() as conn:
                conn.execute(
                    "DELETE FROM persona_memory WHERE persona_id = ? AND block_key = ?",
                    (pid, block_key),
                )
                conn.commit()
                self._hydrate_core_memory_cache_locked(conn)
            blocks = getattr(self, "_persona_memory_cache", {}).get(pid, {})
            return {k: dict(v) for k, v in blocks.items()}

    def touch_recalled_memories(self, memory_ids: List[str]) -> int:
        """Reconsolidation on recall: increments access_count and last_accessed_at for active recalled memories."""
        clean_ids = [mid for mid in dict.fromkeys(memory_ids or []) if isinstance(mid, str) and mid.strip()][:24]
        if not clean_ids:
            return 0
        now = time.time()
        placeholders = ",".join("?" for _ in clean_ids)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE memories SET access_count = COALESCE(access_count, 0) + 1, last_accessed_at = ? "
                f"WHERE valid_to IS NULL AND id IN ({placeholders})",
                (now, *clean_ids),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def _hydrate_affect_cache(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT persona_id, pleasure, arousal, dominance, rapport, last_emotion, tsundere_active, updated_at, "
            "mood_pleasure, mood_arousal, mood_dominance, trust, intimacy, friction, trajectory_json "
            "FROM affect_state"
        ).fetchall()
        learned_counts_rows = conn.execute(
            "SELECT persona_id, COUNT(*) FROM memories WHERE source = 'learned' AND valid_to IS NULL GROUP BY persona_id"
        ).fetchall()
        learned_by_persona = {resolve_persona_id(r[0]): int(r[1]) for r in learned_counts_rows}

        loaded: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            pid = resolve_persona_id(str(row[0] or DEFAULT_PERSONA_ID))
            pleasure = float(row[1])
            arousal = float(row[2])
            dominance = float(row[3])
            rapport = float(row[4])
            mp = float(row[8]) if row[8] is not None else pleasure
            ma = float(row[9]) if row[9] is not None else arousal
            md = float(row[10]) if row[10] is not None else dominance
            trust = float(row[11]) if row[11] is not None else min(1.0, max(0.0, rapport + 0.05))
            intimacy = float(row[12]) if row[12] is not None else min(1.0, max(0.0, rapport - 0.05))
            friction = float(row[13]) if row[13] is not None else 0.0
            try:
                traj_raw = json.loads(row[14]) if row[14] else []
            except Exception:
                traj_raw = []
            trajectory = traj_raw if isinstance(traj_raw, list) else []

            loaded[pid] = {
                "personaId": pid,
                "pleasure": pleasure,
                "arousal": arousal,
                "dominance": dominance,
                "acutePad": {"pleasure": pleasure, "arousal": arousal, "dominance": dominance},
                "moodPad": {"pleasure": mp, "arousal": ma, "dominance": md},
                "rapport": rapport,
                "trust": trust,
                "intimacy": intimacy,
                "friction": friction,
                "trajectory": trajectory,
                "lastEmotion": str(row[5] or "neutral"),
                "tsundereActive": bool(row[6]),
                "updatedAt": float(row[7] or time.time()),
            }
        if DEFAULT_PERSONA_ID not in loaded:
            loaded[DEFAULT_PERSONA_ID] = default_affect_state(
                learned_count=learned_by_persona.get(DEFAULT_PERSONA_ID, 0),
                persona_id=DEFAULT_PERSONA_ID,
            )
        with self._affect_lock:
            self._affect_cache = loaded

    def get_affect_state(
        self,
        persona_id: str = DEFAULT_PERSONA_ID,
        now: Optional[float] = None,
        lang: str = "pt",
    ) -> Dict[str, Any]:
        """Reads ALMA 3-scale PAD + relational state strictly from RAM (0 ms SQLite I/O) and applies decay."""
        pid = resolve_persona_id(persona_id)
        with self._affect_lock:
            raw = self._affect_cache.get(pid)
            snapshot = dict(raw) if raw is not None else default_affect_state(persona_id=pid, now=now, lang=lang)
        return decay_affect(snapshot, now=now, lang=lang)

    def _persist_affect_locked(self, pid: str, state: Dict[str, Any], lang: str = "pt") -> Dict[str, Any]:
        now = float(state.get("updatedAt") or time.time())
        normalized = decay_affect(
            {**state, "personaId": pid, "updatedAt": now},
            now=now,
            lang=lang,
        )
        acute_pad = normalized.get("acutePad") or {
            "pleasure": float(normalized.get("pleasure", BASELINE_PLEASURE)),
            "arousal": float(normalized.get("arousal", BASELINE_AROUSAL)),
            "dominance": float(normalized.get("dominance", BASELINE_DOMINANCE)),
        }
        mood_pad = normalized.get("moodPad") or dict(acute_pad)
        trajectory = normalized.get("trajectory") if isinstance(normalized.get("trajectory"), list) else []
        trajectory_json = json.dumps(trajectory, ensure_ascii=False)

        record = {
            "personaId": pid,
            "pleasure": float(normalized["pleasure"]),
            "arousal": float(normalized["arousal"]),
            "dominance": float(normalized["dominance"]),
            "acutePad": {
                "pleasure": float(acute_pad["pleasure"]),
                "arousal": float(acute_pad["arousal"]),
                "dominance": float(acute_pad["dominance"]),
            },
            "moodPad": {
                "pleasure": float(mood_pad["pleasure"]),
                "arousal": float(mood_pad["arousal"]),
                "dominance": float(mood_pad["dominance"]),
            },
            "rapport": float(normalized["rapport"]),
            "trust": float(normalized["trust"]),
            "intimacy": float(normalized["intimacy"]),
            "friction": float(normalized["friction"]),
            "trajectory": list(trajectory),
            "lastEmotion": str(normalized.get("lastEmotion") or "neutral"),
            "tsundereActive": bool(normalized.get("tsundereActive", False)),
            "updatedAt": now,
        }
        if state.get("resetAt") is not None:
            record["resetAt"] = float(state["resetAt"])
        elif pid in self._affect_cache and self._affect_cache[pid].get("resetAt") is not None:
            record["resetAt"] = float(self._affect_cache[pid]["resetAt"])
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO affect_state (
                    persona_id, pleasure, arousal, dominance, rapport, last_emotion, tsundere_active, updated_at,
                    mood_pleasure, mood_arousal, mood_dominance, trust, intimacy, friction, trajectory_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(persona_id) DO UPDATE SET
                    pleasure = excluded.pleasure,
                    arousal = excluded.arousal,
                    dominance = excluded.dominance,
                    rapport = excluded.rapport,
                    last_emotion = excluded.last_emotion,
                    tsundere_active = excluded.tsundere_active,
                    updated_at = excluded.updated_at,
                    mood_pleasure = excluded.mood_pleasure,
                    mood_arousal = excluded.mood_arousal,
                    mood_dominance = excluded.mood_dominance,
                    trust = excluded.trust,
                    intimacy = excluded.intimacy,
                    friction = excluded.friction,
                    trajectory_json = excluded.trajectory_json
                """,
                (
                    pid,
                    record["pleasure"],
                    record["arousal"],
                    record["dominance"],
                    record["rapport"],
                    record["lastEmotion"],
                    1 if record["tsundereActive"] else 0,
                    record["updatedAt"],
                    record["moodPad"]["pleasure"],
                    record["moodPad"]["arousal"],
                    record["moodPad"]["dominance"],
                    record["trust"],
                    record["intimacy"],
                    record["friction"],
                    trajectory_json,
                ),
            )
            conn.commit()
        self._affect_cache[pid] = record
        return decay_affect(record, now=now, lang=lang)

    def save_affect_state(
        self,
        state: Dict[str, Any],
        persona_id: str = DEFAULT_PERSONA_ID,
        lang: str = "pt",
    ) -> Dict[str, Any]:
        """Persists updated ALMA state to SQLite and refreshes RAM cache under lock."""
        pid = resolve_persona_id(persona_id or str(state.get("personaId") or DEFAULT_PERSONA_ID))
        with self._affect_lock:
            return self._persist_affect_locked(pid, state, lang=lang)

    def update_affect_state(
        self,
        persona_id: str,
        updater_fn,
        *,
        now: Optional[float] = None,
        lang: str = "pt",
    ) -> Dict[str, Any]:
        """Atomically reads, transforms, persists, and caches ALMA state under _affect_lock."""
        pid = resolve_persona_id(persona_id)
        with self._affect_lock:
            raw = self._affect_cache.get(pid)
            snapshot = dict(raw) if raw is not None else default_affect_state(persona_id=pid, now=now, lang=lang)
            decayed = decay_affect(snapshot, now=now, lang=lang)
            updated = updater_fn(decayed)
            return self._persist_affect_locked(pid, updated, lang=lang)

    def reset_affect_state(
        self,
        persona_id: str = DEFAULT_PERSONA_ID,
        reset_rapport: bool = False,
        lang: str = "pt",
    ) -> Dict[str, Any]:
        """Resets acute/mood PAD coordinates to OCEAN baseline while optionally preserving relational state."""
        pid = resolve_persona_id(persona_id)

        def _reset(current: Dict[str, Any]) -> Dict[str, Any]:
            reset_ts = max(time.time(), float(current.get("updatedAt") or 0.0))
            fresh = default_affect_state(learned_count=0, now=reset_ts, persona_id=pid, lang=lang)
            fresh["resetAt"] = reset_ts
            if not reset_rapport:
                fresh["trust"] = float(current.get("trust", fresh["trust"]))
                fresh["intimacy"] = float(current.get("intimacy", fresh["intimacy"]))
                fresh["friction"] = float(current.get("friction", fresh["friction"]))
                fresh["rapport"] = float(current.get("rapport", fresh["rapport"]))
            return fresh

        return self.update_affect_state(pid, _reset, lang=lang)
