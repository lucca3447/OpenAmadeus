#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenAmadeus Companion — Unified Latency & Functioning Benchmark Suite
=====================================================================
Modes:
  --offline : Deterministic local suite (zero API cost). Tests /api/health
              (sqlite-vec vectorCount & VRAM hardware envelope), isolated RAG
              latency & hit rate (with explicit memory_type), CSR/PPR 25k-node
              latency, DuplexTurn Nano CPU ONNX latency, /api/voice/ws loopback
              handshake + PCM + barge_in, VRAM E0/E1-A..D envelope policies,
              offline /api/chat & /api/chat/stream, SentenceStream, and /api/metrics.
  --live    : End-to-end live benchmark against a running backend (or --in-process ASGI)
              plus optional remote/local Qwen3-TTS worker (--qwen-url), GPU memory
              snapshot delta (Dedicated/Shared), and llama-server KV-cache log audit.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
SERVER_DIR = SCRIPT_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import httpx
import numpy as np
from app.services.metrics import percentile
from compare_local_remote import evaluate_single_result, get_audio_info

GOLDEN_DATASET_PATH = SERVER_DIR / "evals" / "golden_dataset.json"
KURISU_PERSONA_PATH = SERVER_DIR / "personas" / "kurisu.json"
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# Fallback probes if golden_dataset.json is unavailable
RAG_PROBES = [
    ("Como funciona a sua pesquisa de digitalizar memórias no Amadeus?", "mem_01"),
    ("Como é trabalhar com a Maho Hiyajo e o Professor Leskinen?", "mem_02"),
    ("Você costuma entrar no fórum @channel e responder Nullpo?", "mem_03"),
    ("Qual é a sua bebida favorita no laboratório?", "mem_07"),
    ("O que é o computador retrô IBN 5100?", "mem_19"),
    ("O que é o fenômeno Reading Steiner?", "mem_20"),
]

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_CACHE_N_RE = re.compile(r'"?cache_n"?\s*[:=]\s*(\d+)', re.IGNORECASE)
_PROMPT_N_RE = re.compile(r'"?prompt_n"?\s*[:=]\s*(\d+)', re.IGNORECASE)
_KV_REUSED_RE = re.compile(r"kv\s+cache\s+reused\s+(\d+)\s+tokens?", re.IGNORECASE)
_N_PAST_RE = re.compile(r"\bn_past\s*=\s*(\d+)", re.IGNORECASE)
_N_EVAL_RE = re.compile(r"\bn_eval\s*=\s*(\d+)", re.IGNORECASE)
_TASK_NEW_PROMPT_RE = re.compile(r"\btask\s+(\d+)\s*\|\s*new\s+prompt\b.*?\btask\.n_tokens\s*=\s*(\d+)", re.IGNORECASE)
_TASK_CACHED_N_RE = re.compile(r"\btask\s+(\d+)\s*\|\s*cached\s+n_tokens\s*=\s*(\d+)", re.IGNORECASE)

T1_SHARED_GPU_JITTER_TOLERANCE_MB = 2.0
T1_MIN_FPS = 58.0
T1_MAX_JANK_RATIO = 0.01
T1_MAX_RAM_GB = 13.5

T3_MIN_ALT_TAB_CYCLES = 10
T3_MIN_ALT_TAB_DURATION_S = 5.0
T3_MIN_VRM_SWAPS = 5
T3_VRMA_REQUIRED_STATES = ("idle", "listening", "thinking", "speaking")
T3_VRMA_CROSSFADE_MIN_SEC = 0.40
T3_VRMA_CROSSFADE_MAX_SEC = 0.50
T3_MAX_PELVIS_DRIFT_CM = 2.0
T3_MAX_SUBSTEP_DT_SEC = 0.05

T4_MAX_EYELID_LOAD = 1.0
T4_MAX_MANDIBLE_LOAD = 1.0
T4_MAX_AUDIO_SYNC_DELTA_MS = 50.0
T4_MAX_GENTLE_SMILE_EYELID_LOAD = 0.45
T4_REQUIRED_SCENARIOS = ("happy_blink_aa_gaze", "surprised_oh", "gentle_smile")
# Mirrors DEFAULT_ARKIT_SAFETY_CAPS in src/services/avatar/facialArbitrator.ts
T4_ARKIT_SAFETY_CAPS: Dict[str, float] = {
    "eyeBlinkLeft": 1.0,
    "eyeBlinkRight": 1.0,
    "eyeSquintLeft": 0.42,
    "eyeSquintRight": 0.42,
    "eyeWideLeft": 0.78,
    "eyeWideRight": 0.78,
    "browDownLeft": 0.70,
    "browDownRight": 0.70,
    "browInnerUp": 0.75,
    "browOuterUpLeft": 0.65,
    "browOuterUpRight": 0.65,
    "cheekPuff": 0.50,
    "cheekSquintLeft": 0.42,
    "cheekSquintRight": 0.42,
    "noseSneerLeft": 0.45,
    "noseSneerRight": 0.45,
    "jawOpen": 0.85,
    "jawForward": 0.45,
    "jawLeft": 0.45,
    "jawRight": 0.45,
    "mouthClose": 0.70,
    "mouthDimpleLeft": 0.60,
    "mouthDimpleRight": 0.60,
    "mouthFrownLeft": 0.55,
    "mouthFrownRight": 0.55,
    "mouthFunnel": 0.65,
    "mouthLeft": 0.55,
    "mouthRight": 0.55,
    "mouthLowerDownLeft": 0.60,
    "mouthLowerDownRight": 0.60,
    "mouthPressLeft": 0.60,
    "mouthPressRight": 0.60,
    "mouthPucker": 0.65,
    "mouthRollLower": 0.55,
    "mouthRollUpper": 0.55,
    "mouthShrugLower": 0.60,
    "mouthShrugUpper": 0.60,
    "mouthSmileLeft": 0.72,
    "mouthSmileRight": 0.72,
    "mouthStretchLeft": 0.55,
    "mouthStretchRight": 0.55,
    "mouthUpperUpLeft": 0.60,
    "mouthUpperUpRight": 0.60,
    "tongueOut": 0.60,
}

LIVE_LLM_TURNS = [
    {"label": "1_cold_pt", "lang": "pt", "canonical": False, "message": "Kurisu, explique em duas frases curtas o que é o sistema Amadeus."},
    {"label": "2_warm_pt", "lang": "pt", "canonical": False, "message": "E o que você acha de Dr. Pepper? Responda rápido em duas frases."},
    {"label": "3_warm_en", "lang": "en", "canonical": False, "message": "Briefly explain Kerr black holes in two short sentences."},
    {"label": "4_warm_ja", "lang": "ja", "canonical": False, "message": "タイムマシンの可能性について二文で短く答えて。"},
    {"label": "5_canonical_jp", "lang": "pt", "canonical": True, "message": "Christina, minha assistente! Responda em duas frases curtas."},
]

LIVE_TTS_CASES = [
    {
        "id": "pt_stream_short",
        "lang": "pt",
        "emotion": "tsundere",
        "stream": True,
        "text": "Quem você está chamando de assistente? Preste atenção nos dados do experimento.",
        "min_active_s": 2.5,
    },
    {
        "id": "en_stream_short",
        "lang": "en",
        "emotion": "analytical",
        "stream": True,
        "text": "Statistically speaking, your hypothesis lacks empirical evidence.",
        "min_active_s": 2.0,
    },
    {
        "id": "ja_stream_short",
        "lang": "ja",
        "emotion": "annoyed",
        "stream": True,
        "text": "誰が助手よ！実験データをちゃんと確認しなさい。",
        "min_active_s": 1.8,
    },
    {
        "id": "pt_wav_full",
        "lang": "pt",
        "emotion": "neutral",
        "stream": False,
        "text": "Verificação completa do módulo de síntese vocal em modo arquivo WAV.",
        "min_active_s": 2.5,
    },
]


def _summary_stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "min": None, "p50": None, "p95": None, "max": None, "avg": None}
    return {
        "count": len(vals),
        "min": round(min(vals), 1),
        "p50": percentile(vals, 50),
        "p95": percentile(vals, 95),
        "max": round(max(vals), 1),
        "avg": round(sum(vals) / len(vals), 1),
    }


def _read_sse_stream(client: Any, url: str, payload: dict) -> Dict[str, Any]:
    t0 = time.perf_counter()
    first_event_ms = None
    first_sentence_ms = None
    events: List[dict] = []
    status_code = 0
    with client.stream("POST", url, json=payload, timeout=60.0) as res:
        status_code = res.status_code
        if status_code != 200:
            body = res.read().decode("utf-8", errors="ignore")
            return {"ok": False, "status_code": status_code, "error": body[:200], "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        buf = ""
        for chunk in res.iter_text():
            buf += chunk
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                for line in block.splitlines():
                    if not line.startswith("data:"):
                        continue
                    ev = json.loads(line[5:])
                    now_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    if first_event_ms is None:
                        first_event_ms = now_ms
                    if ev.get("event") == "sentence" and first_sentence_ms is None:
                        first_sentence_ms = now_ms
                    events.append(ev)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    done_ev = next((e for e in reversed(events) if e.get("event") == "done"), None)
    done_resp = (done_ev or {}).get("response") or {}
    sent_evs = [e for e in events if e.get("event") == "sentence"]
    leaked_tags = any("<!--" in (e.get("text") or "") for e in sent_evs) or ("<!--" in (done_resp.get("response") or ""))
    return {
        "ok": status_code == 200 and not done_resp.get("error") and len(sent_evs) > 0,
        "status_code": status_code,
        "error": done_resp.get("error"),
        "events_count": len(events),
        "sentences_count": len(sent_evs),
        "ja_sentences": sum(1 for e in sent_evs if e.get("ttsText")),
        "leaked_tags": leaked_tags,
        "first_event_ms": first_event_ms,
        "first_sentence_ms": first_sentence_ms,
        "total_ms": total_ms,
        "model": done_resp.get("model"),
        "metrics": done_resp.get("metrics"),
    }


def _cleanup_sessions(memory_store: Any, created_ids: List[str]) -> None:
    if not created_ids:
        return
    with memory_store._conn() as conn:
        for sid in created_ids:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        conn.commit()


def _probe_windows_shared_gpu_mb() -> Optional[float]:
    """Best-effort WDDM Shared GPU Memory reading for the discrete GPU LUID (Dedicated Usage > 0)."""
    if sys.platform != "win32":
        return None
    ps_cmd = (
        "$ded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples; "
        "$shr = (Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples; "
        "if (-not $shr) { exit 0 }; "
        "$best = $ded | Where-Object { $_.CookedValue -gt 0 } | Sort-Object CookedValue -Descending | Select-Object -First 1; "
        "if ($best) { "
        "  $m = $shr | Where-Object { $_.InstanceName -eq $best.InstanceName } | Select-Object -First 1; "
        "  if ($m) { Write-Output $m.CookedValue; exit 0 } "
        "}; "
        "($shr | Measure-Object -Property CookedValue -Sum).Sum"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        raw = (res.stdout or "").strip()
        if res.returncode == 0 and raw:
            return round(float(raw) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def probe_gpu_memory_snapshot(*, include_shared: bool = True) -> Dict[str, Any]:
    """Captures dedicated VRAM via nvidia-smi and optional Windows WDDM Shared GPU Memory."""
    snap: Dict[str, Any] = {
        "available": False,
        "name": None,
        "vram_total_mb": None,
        "vram_used_mb": None,
        "vram_free_mb": None,
        "gpu_util_pct": None,
        "driver_version": None,
        "shared_gpu_mb": _probe_windows_shared_gpu_mb() if include_shared else None,
    }
    if not shutil.which("nvidia-smi"):
        return snap
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 6:
                snap["available"] = True
                snap["name"] = parts[0]
                snap["vram_total_mb"] = int(float(parts[1]))
                snap["vram_used_mb"] = int(float(parts[2]))
                snap["vram_free_mb"] = int(float(parts[3]))
                try:
                    snap["gpu_util_pct"] = int(float(parts[4]))
                except ValueError:
                    snap["gpu_util_pct"] = None
                snap["driver_version"] = parts[5]
    except Exception:
        pass
    return snap


def compute_gpu_memory_delta(
    before: Optional[Dict[str, Any]],
    after: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes Dedicated VRAM and Shared GPU Memory deltas between two snapshots."""
    b = before or {}
    a = after or {}
    ded_delta: Optional[int] = None
    if isinstance(b.get("vram_used_mb"), (int, float)) and isinstance(a.get("vram_used_mb"), (int, float)):
        ded_delta = int(a["vram_used_mb"]) - int(b["vram_used_mb"])
    shared_delta: Optional[float] = None
    if isinstance(b.get("shared_gpu_mb"), (int, float)) and isinstance(a.get("shared_gpu_mb"), (int, float)):
        shared_delta = round(float(a["shared_gpu_mb"]) - float(b["shared_gpu_mb"]), 1)
    return {
        "available": bool(b.get("available") or a.get("available")),
        "gpu_name": a.get("name") or b.get("name"),
        "before_used_mb": b.get("vram_used_mb"),
        "after_used_mb": a.get("vram_used_mb"),
        "dedicated_vram_delta_mb": ded_delta,
        "before_shared_mb": b.get("shared_gpu_mb"),
        "after_shared_mb": a.get("shared_gpu_mb"),
        "shared_gpu_delta_mb": shared_delta,
    }


def parse_llamacpp_log(log_text: str) -> Dict[str, Any]:
    """Audits llama-server logs for strict KV reprocess warnings and prefix reuse (legacy + llama-server 1.1.1-dev)."""
    from app.services.vram_profile import detect_llamacpp_kv_reprocess

    clean_text = _ANSI_ESCAPE_RE.sub("", log_text or "")
    lines = clean_text.splitlines()
    reprocess_lines: List[str] = []
    total_cached = 0
    total_prompt = 0
    turns_with_stats = 0

    # Track llama-server 1.1.1-dev per-task lines (first cached n_tokens per task = pre-turn cache hit)
    task_order: List[str] = []
    task_total_tokens: Dict[str, int] = {}
    task_first_cached: Dict[str, int] = {}

    for line in lines:
        if detect_llamacpp_kv_reprocess(line):
            reprocess_lines.append(line.strip()[:200])

        m_new = _TASK_NEW_PROMPT_RE.search(line)
        if m_new:
            tid, ntok = m_new.group(1), int(m_new.group(2))
            if tid not in task_total_tokens:
                task_order.append(tid)
            task_total_tokens[tid] = ntok
            continue

        m_tcached = _TASK_CACHED_N_RE.search(line)
        if m_tcached:
            tid, ctok = m_tcached.group(1), int(m_tcached.group(2))
            if tid not in task_first_cached:
                task_first_cached[tid] = ctok
            continue

        m_cache = _CACHE_N_RE.search(line)
        m_prompt = _PROMPT_N_RE.search(line)
        if m_cache and m_prompt:
            c_val = int(m_cache.group(1))
            p_val = int(m_prompt.group(1))
            if c_val + p_val > 0:
                total_cached += c_val
                total_prompt += p_val
                turns_with_stats += 1
            continue

        m_past = _N_PAST_RE.search(line)
        m_eval = _N_EVAL_RE.search(line)
        if m_past and m_eval:
            c_val = int(m_past.group(1))
            p_val = int(m_eval.group(1))
            if c_val + p_val > 0:
                total_cached += c_val
                total_prompt += p_val
                turns_with_stats += 1
            continue

        m_reused = _KV_REUSED_RE.search(line)
        if m_reused:
            total_cached += int(m_reused.group(1))
            turns_with_stats += 1

    zone1_prefix_reuse_ratio: Optional[float] = None
    zone1_baseline_tokens: Optional[int] = None

    # Prefer per-task llama-server 1.1.1-dev stats when present (they capture every turn accurately).
    task_pairs = [
        (task_first_cached[tid], task_total_tokens[tid])
        for tid in task_order
        if tid in task_first_cached and task_total_tokens[tid] > 0
    ]
    if task_pairs:
        # Skip initial cold turn when multiple tasks exist
        warm_pairs = task_pairs[1:] if len(task_pairs) > 1 else task_pairs
        total_cached = sum(c for c, _t in warm_pairs)
        total_prompt = sum(max(0, t - c) for c, t in warm_pairs)
        turns_with_stats = len(warm_pairs)

        # Zone 1 static prefix baseline: first warm cached prefix (or max if first warm was evicted)
        warm_cached_nonzero = [c for c, _t in warm_pairs if c > 0]
        if warm_cached_nonzero:
            # First warm turn with meaningful prefix establishes Zone 1 size; fallback to median
            baseline = warm_cached_nonzero[0]
            if baseline < 64 and len(warm_cached_nonzero) > 1:
                baseline = sorted(warm_cached_nonzero)[len(warm_cached_nonzero) // 2]
            if baseline > 0:
                zone1_baseline_tokens = baseline
                z1_ratios = [
                    min(c, min(baseline, t)) / float(min(baseline, t))
                    for c, t in warm_pairs
                    if min(baseline, t) > 0
                ]
                if z1_ratios:
                    zone1_prefix_reuse_ratio = round(sum(z1_ratios) / float(len(z1_ratios)), 4)

    denom = total_cached + total_prompt
    prefix_reuse_ratio: Optional[float] = None
    if denom > 0 and total_prompt > 0:
        prefix_reuse_ratio = round(total_cached / float(denom), 4)
    elif total_cached > 0 and total_prompt == 0 and turns_with_stats > 0:
        prefix_reuse_ratio = 1.0

    effective_reuse = zone1_prefix_reuse_ratio if zone1_prefix_reuse_ratio is not None else prefix_reuse_ratio
    kv_reprocess_count = len(reprocess_lines)
    passed = kv_reprocess_count == 0 and (effective_reuse is None or effective_reuse >= 0.95)
    return {
        "pass": passed,
        "kv_reprocess_count": kv_reprocess_count,
        "reprocess_samples": reprocess_lines[:5],
        "turns_with_kv_stats": turns_with_stats,
        "total_cached_tokens": total_cached,
        "total_prompt_tokens": total_prompt,
        "prefix_reuse_ratio": prefix_reuse_ratio,
        "zone1_prefix_reuse_ratio": zone1_prefix_reuse_ratio,
        "zone1_baseline_tokens": zone1_baseline_tokens,
    }


def _as_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def parse_vrm_telemetry(raw: Any) -> Dict[str, Any]:
    """Parses a VRM telemetry JSON string, file path, or dict (direct VrmTelemetrySnapshot or T3/T4 capture)."""
    if isinstance(raw, Path):
        data = json.loads(raw.read_text(encoding="utf-8", errors="ignore"))
    elif isinstance(raw, str):
        data = json.loads(raw)
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError("vrm_telemetry_must_be_json_object")

    if not isinstance(data, dict):
        raise ValueError("vrm_telemetry_root_must_be_object")
    return data


def _evaluate_t3_gate(
    vrm_telemetry: Optional[Dict[str, Any]],
    *,
    motion_profile: str = "default",
) -> Dict[str, Any]:
    """Evaluates T3: Alt-Tab 5s x10 shock, 5 VRM swaps (zero memory leak), continuous .vrma cycle, conditional pelvis-lock."""
    if vrm_telemetry is None:
        return {
            "gate": "t3",
            "pass": True,
            "skipped": True,
            "reason": "no_vrm_telemetry_provided",
            "motion_profile": motion_profile,
        }

    failures: List[str] = []
    t = vrm_telemetry

    # 1. Alt-Tab / minimization shock (5s x 10 during active speech)
    alt_tab = t.get("altTab") if isinstance(t.get("altTab"), dict) else {}
    alt_cycles = alt_tab.get("cycles", t.get("altTabCycles"))
    alt_dur_s = _as_float(alt_tab.get("durationSec", t.get("altTabDurationSec")))
    max_dt_s = _as_float(alt_tab.get("maxSubstepDtSec", t.get("maxSubstepDtSec")))
    tunneling = bool(alt_tab.get("hairTunnelingDetected", t.get("hairTunnelingDetected", False)))
    alt_tab_ok = (
        isinstance(alt_cycles, int)
        and alt_cycles >= T3_MIN_ALT_TAB_CYCLES
        and (alt_dur_s is None or alt_dur_s >= T3_MIN_ALT_TAB_DURATION_S)
        and (max_dt_s is None or max_dt_s <= T3_MAX_SUBSTEP_DT_SEC + 1e-6)
        and not tunneling
    )
    if not alt_tab_ok:
        failures.append(
            f"alt_tab_shock(cycles={alt_cycles},dur_s={alt_dur_s},max_dt_s={max_dt_s},tunneling={tunneling})"
        )

    # 2. 5 .vrm swaps with zero renderer.info.memory leak
    swaps = t.get("vrmSwaps")
    swap_count = 0
    memory_leak = False
    geo_delta: Optional[int] = None
    tex_delta: Optional[int] = None
    if isinstance(swaps, list):
        swap_count = len(swaps)
        if swap_count >= 2:
            first_mem = swaps[0].get("memory") if isinstance(swaps[0], dict) and isinstance(swaps[0].get("memory"), dict) else swaps[0]
            last_mem = swaps[-1].get("memory") if isinstance(swaps[-1], dict) and isinstance(swaps[-1].get("memory"), dict) else swaps[-1]
            if isinstance(first_mem, dict) and isinstance(last_mem, dict):
                g0, g1 = first_mem.get("geometries"), last_mem.get("geometries")
                t0, t1 = first_mem.get("textures"), last_mem.get("textures")
                if isinstance(g0, (int, float)) and isinstance(g1, (int, float)):
                    geo_delta = int(g1) - int(g0)
                if isinstance(t0, (int, float)) and isinstance(t1, (int, float)):
                    tex_delta = int(t1) - int(t0)
    elif isinstance(swaps, dict):
        swap_count = int(swaps.get("count") or 0)
        before_m = swaps.get("before") or {}
        after_m = swaps.get("after") or {}
        if isinstance(before_m, dict) and isinstance(after_m, dict):
            g0, g1 = before_m.get("geometries"), after_m.get("geometries")
            t0, t1 = before_m.get("textures"), after_m.get("textures")
            if isinstance(g0, (int, float)) and isinstance(g1, (int, float)):
                geo_delta = int(g1) - int(g0)
            if isinstance(t0, (int, float)) and isinstance(t1, (int, float)):
                tex_delta = int(t1) - int(t0)

    if (geo_delta is not None and geo_delta > 0) or (tex_delta is not None and tex_delta > 0):
        memory_leak = True
    vrm_swaps_ok = swap_count >= T3_MIN_VRM_SWAPS and not memory_leak and geo_delta is not None and tex_delta is not None
    if not vrm_swaps_ok:
        failures.append(f"vrm_swaps(count={swap_count},geo_delta={geo_delta},tex_delta={tex_delta})")

    # 3. Continuous .vrma state cycle (idle <-> listening <-> thinking <-> speaking, crossfade 0.40-0.50s)
    vrma = t.get("vrmaCycle") if isinstance(t.get("vrmaCycle"), dict) else {}
    visited_raw = vrma.get("visitedStates", t.get("visitedVrmaStates"))
    visited_states = [str(s).strip().lower() for s in visited_raw] if isinstance(visited_raw, list) else []
    missing_states = [s for s in T3_VRMA_REQUIRED_STATES if s not in visited_states]
    crossfade_s = _as_float(vrma.get("crossfadeSec", t.get("crossfadeSec")))
    popping = bool(vrma.get("poppingOrDriftDetected", t.get("poppingOrDriftDetected", False)))
    crossfade_ok = (
        crossfade_s is not None
        and T3_VRMA_CROSSFADE_MIN_SEC - 1e-6 <= crossfade_s <= T3_VRMA_CROSSFADE_MAX_SEC + 1e-6
    )
    vrma_cycle_ok = len(missing_states) == 0 and crossfade_ok and not popping
    if not vrma_cycle_ok:
        failures.append(
            f"vrma_cycle(missing={missing_states},crossfade_s={crossfade_s},popping={popping})"
        )

    # 4. Conditional pelvis-lock < 2 cm ONLY when experimental OpenANI-1 is active
    engine = str(t.get("motionEngine") or "").strip().lower()
    pelvis_enforced = motion_profile == "openani_experimental" or engine == "openani_experimental"
    max_pelvis_cm = _as_float(t.get("maxPelvisDriftCm", t.get("pelvisDriftCm")))
    pelvis_ok = True
    if pelvis_enforced:
        pelvis_ok = max_pelvis_cm is not None and max_pelvis_cm < T3_MAX_PELVIS_DRIFT_CM
        if not pelvis_ok:
            failures.append(f"openani_pelvis_lock(max_cm={max_pelvis_cm})")

    return {
        "gate": "t3",
        "pass": len(failures) == 0,
        "skipped": False,
        "motion_profile": "openani_experimental" if pelvis_enforced else "vrma_procedural_6l",
        "alt_tab_cycles": alt_cycles,
        "alt_tab_ok": alt_tab_ok,
        "vrm_swap_count": swap_count,
        "memory_geometries_delta": geo_delta,
        "memory_textures_delta": tex_delta,
        "vrm_swaps_ok": vrm_swaps_ok,
        "vrma_missing_states": missing_states,
        "vrma_crossfade_sec": crossfade_s,
        "vrma_cycle_ok": vrma_cycle_ok,
        "pelvis_lock_enforced": pelvis_enforced,
        "max_pelvis_drift_cm": max_pelvis_cm,
        "pelvis_lock_ok": pelvis_ok,
        "failures": failures,
    }


def _evaluate_t4_gate(vrm_telemetry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluates T4: VRM 0.0 (ARKIT-52) & VRM 1.0 extreme facial arbitration, ARKit caps, #1839 outline, AudioContext <= +-50ms."""
    if vrm_telemetry is None:
        return {
            "gate": "t4",
            "pass": True,
            "skipped": True,
            "reason": "no_vrm_telemetry_provided",
        }

    failures: List[str] = []
    t = vrm_telemetry
    entries: List[Dict[str, Any]] = []
    raw_models = t.get("models")
    if isinstance(raw_models, list) and raw_models:
        entries = [m for m in raw_models if isinstance(m, dict)]
    else:
        entries = [t]

    meta_versions: List[str] = []
    has_vrm0_arkit = False
    has_vrm1 = False
    worst_eyelid = 0.0
    worst_mandible = 0.0
    worst_audio_delta_ms = 0.0
    outline_1839_clean = True
    arkit_cap_violations: List[str] = []
    gentle_smile_ok = True
    missing_scenarios: List[str] = []

    for idx, item in enumerate(entries):
        label = str(item.get("label") or f"model_{idx}")
        mv = str(item.get("metaVersion") or "").strip()
        if mv:
            meta_versions.append(mv)
            if mv == "0" and bool(item.get("hasArkit")):
                has_vrm0_arkit = True
            if mv == "1":
                has_vrm1 = True

        eyelid = _as_float(item.get("peakEyelidLoad", item.get("eyelidLoad")))
        mandible = _as_float(item.get("peakMandibleLoad", item.get("mandibleLoad")))
        audio_ms = _as_float(item.get("maxAbsAudioContextDeltaMs"))
        if audio_ms is None:
            raw_delta = _as_float(item.get("audioContextDeltaMs"))
            audio_ms = abs(raw_delta) if raw_delta is not None else None

        if eyelid is None or eyelid > T4_MAX_EYELID_LOAD + 1e-4:
            failures.append(f"{label}:peak_eyelid_load={eyelid}")
        if eyelid is not None:
            worst_eyelid = max(worst_eyelid, eyelid)

        if mandible is None or mandible > T4_MAX_MANDIBLE_LOAD + 1e-4:
            failures.append(f"{label}:peak_mandible_load={mandible}")
        if mandible is not None:
            worst_mandible = max(worst_mandible, mandible)

        if audio_ms is None or audio_ms > T4_MAX_AUDIO_SYNC_DELTA_MS + 1e-4:
            failures.append(f"{label}:audio_sync_delta_ms={audio_ms}")
        if audio_ms is not None:
            worst_audio_delta_ms = max(worst_audio_delta_ms, audio_ms)

        if bool(item.get("outlineArtifact1839", False)):
            outline_1839_clean = False
            failures.append(f"{label}:outline_1839_black_fill")

        if item.get("arkitCapsRespected") is False:
            arkit_cap_violations.append(f"{label}:arkitCapsRespected=False")

        peaks = item.get("arkitChannelPeaks")
        if isinstance(peaks, dict):
            for ch, raw_v in peaks.items():
                cap = T4_ARKIT_SAFETY_CAPS.get(ch)
                val = _as_float(raw_v)
                if cap is not None and val is not None and val > cap + 1e-4:
                    arkit_cap_violations.append(f"{label}:{ch}={val:.3f}>{cap:.2f}")

        # Extreme scenarios & GENTLE SMILE non-sleepy eyelid check
        scenarios = item.get("scenarios")
        if isinstance(scenarios, dict):
            for req_sc in T4_REQUIRED_SCENARIOS:
                if req_sc not in scenarios:
                    missing_scenarios.append(f"{label}:{req_sc}")
            gs = scenarios.get("gentle_smile")
            if isinstance(gs, dict):
                gs_eye = _as_float(gs.get("peakEyelidLoad", gs.get("eyelidLoad")))
                if bool(gs.get("sleepyEyelids", False)) or (
                    gs_eye is not None and gs_eye > T4_MAX_GENTLE_SMILE_EYELID_LOAD + 1e-4
                ):
                    gentle_smile_ok = False
                    failures.append(f"{label}:gentle_smile_sleepy(eyelid={gs_eye})")
        else:
            gs_eye = _as_float(item.get("gentleSmileEyelidLoad"))
            if bool(item.get("sleepyEyelids", False)) or (
                gs_eye is not None and gs_eye > T4_MAX_GENTLE_SMILE_EYELID_LOAD + 1e-4
            ):
                gentle_smile_ok = False
                failures.append(f"{label}:gentle_smile_sleepy(eyelid={gs_eye})")

    if isinstance(raw_models, list) and raw_models:
        if not has_vrm0_arkit:
            failures.append("missing_vrm0_arkit52_model")
        if not has_vrm1:
            failures.append("missing_vrm1_model")

    if arkit_cap_violations:
        failures.extend(arkit_cap_violations)
    if missing_scenarios:
        failures.append(f"missing_scenarios={missing_scenarios}")

    return {
        "gate": "t4",
        "pass": len(failures) == 0,
        "skipped": False,
        "meta_versions": meta_versions,
        "has_vrm0_arkit52": has_vrm0_arkit,
        "has_vrm1": has_vrm1,
        "peak_eyelid_load": round(worst_eyelid, 4),
        "peak_mandible_load": round(worst_mandible, 4),
        "arkit_caps_ok": len(arkit_cap_violations) == 0,
        "arkit_cap_violations": arkit_cap_violations,
        "outline_1839_clean": outline_1839_clean,
        "max_abs_audio_sync_delta_ms": round(worst_audio_delta_ms, 2),
        "gentle_smile_ok": gentle_smile_ok,
        "failures": failures,
    }


def evaluate_hardware_gate(
    gate: str,
    *,
    checks: Dict[str, Any],
    gpu_delta: Optional[Dict[str, Any]] = None,
    llamacpp_audit: Optional[Dict[str, Any]] = None,
    vrm_telemetry: Optional[Dict[str, Any]] = None,
    motion_profile: str = "default",
) -> Dict[str, Any]:
    """Evaluates optional T1/T2/T3/T4/T5/T6 hardware gate summaries from benchmark artifacts."""
    g = (gate or "").strip().lower()
    if g == "t1":
        delta = gpu_delta or {}
        shared_delta = delta.get("shared_gpu_delta_mb")
        vram_ok = bool((checks.get("vram_envelopes") or {}).get("pass", True))
        shared_ok = shared_delta is None or shared_delta <= T1_SHARED_GPU_JITTER_TOLERANCE_MB
        is_exp_openani = motion_profile == "openani_experimental"
        fps_ok = True
        jank_ok = True
        ram_ok = True
        fps_val: Optional[float] = None
        jank_ratio: Optional[float] = None
        ram_peak_gb: Optional[float] = None
        if isinstance(vrm_telemetry, dict):
            fps_val = _as_float(vrm_telemetry.get("fps"))
            jank_ratio = _as_float(vrm_telemetry.get("jankRatio"))
            ram_peak_gb = _as_float(vrm_telemetry.get("ramPeakGb"))
            if fps_val is not None:
                fps_ok = fps_val >= T1_MIN_FPS
            if jank_ratio is not None:
                jank_ok = jank_ratio < T1_MAX_JANK_RATIO
            if ram_peak_gb is not None:
                ram_ok = ram_peak_gb < T1_MAX_RAM_GB
        return {
            "gate": "t1",
            "pass": vram_ok and shared_ok and fps_ok and jank_ok and ram_ok,
            "motion_profile": "openani_experimental" if is_exp_openani else "vrma_procedural_6l",
            "extra_neural_vram_mb": 154 if is_exp_openani else 0,
            "gpu_delta": delta,
            "shared_gpu_zero_growth": shared_ok,
            "shared_gpu_jitter_tolerance_mb": T1_SHARED_GPU_JITTER_TOLERANCE_MB,
            "vram_envelopes_pass": vram_ok,
            "fps": fps_val,
            "jank_ratio": jank_ratio,
            "ram_peak_gb": ram_peak_gb,
            "vrm_perf_ok": fps_ok and jank_ok and ram_ok,
        }
    if g == "t2":
        ws_ok = bool((checks.get("voice_ws_duplex") or {}).get("pass", False))
        barge_live = checks.get("barge_in_abort")
        live_ok = True if barge_live is None else bool(barge_live.get("pass"))
        return {
            "gate": "t2",
            "pass": ws_ok and live_ok,
            "voice_ws_duplex_pass": ws_ok,
            "barge_in_abort_pass": None if barge_live is None else bool(barge_live.get("pass")),
        }
    if g == "t3":
        return _evaluate_t3_gate(vrm_telemetry, motion_profile=motion_profile)
    if g == "t4":
        return _evaluate_t4_gate(vrm_telemetry)
    if g == "t5":
        ppr = checks.get("csr_ppr_ms") or {}
        rag = checks.get("rag") or {}
        ppr_ok = bool(ppr.get("pass", False))
        rag_ok = bool(rag.get("pass", False))
        return {
            "gate": "t5",
            "pass": ppr_ok and rag_ok,
            "csr_ppr_p95_ms": (ppr.get("latency_ms") or {}).get("p95"),
            "rag_hit_rate": rag.get("hit_rate"),
        }
    if g == "t6":
        if llamacpp_audit is None:
            return {
                "gate": "t6",
                "pass": True,
                "skipped": True,
                "reason": "no_llamacpp_log_provided",
            }
        return {
            "gate": "t6",
            "pass": bool(llamacpp_audit.get("pass")),
            "skipped": False,
            **llamacpp_audit,
        }
    return {"gate": g, "pass": False, "error": f"unknown_gate:{g}"}


def _bench_isolated_rag(embedding_fn: Any, warmup_ms: float) -> Dict[str, Any]:
    """Runs RAG probes against an isolated temp MemoryStore seeded with explicit memory_type."""
    from app.core.config import MEMORY_MAX_DISTANCE
    from app.db.memory_store import MemoryStore

    with tempfile.TemporaryDirectory(prefix="amadeus_bench_rag_", ignore_cleanup_errors=True) as tmp_dir:
        store = MemoryStore(
            sqlite_path=Path(tmp_dir) / "bench_rag.db",
            chroma_dir=None,
            embedding_fn=embedding_fn,
        )
        kurisu_data = json.loads(KURISU_PERSONA_PATH.read_text(encoding="utf-8"))
        store.seed_canonical_memories(kurisu_data["memories"])

        probes: List[Tuple[str, str]] = []
        if GOLDEN_DATASET_PATH.is_file():
            dataset = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
            learned_id_map: Dict[str, str] = {}
            for item in dataset.get("seeded_learned_memories", []):
                saved = store.add_memory(
                    category=item.get("category", "user"),
                    title=item["title"],
                    content=item["content"],
                    emotional_weight=item.get("emotional_weight", "Factual"),
                    source="learned",
                    memory_type=item.get("memory_type", "semantic"),
                )
                learned_id_map[item["key"]] = saved["id"]
            for case in dataset.get("rag_positive", []):
                exp_id = learned_id_map.get(case["expected_id"], case["expected_id"])
                probes.append((case["query"], exp_id))
        else:
            probes = list(RAG_PROBES)

        store._embed_cache.clear()
        cold_query_ms: List[float] = []
        hits = 0
        for query, expected_id in probes:
            t0 = time.perf_counter()
            matches = store.search_memories(
                query, max_kurisu=2, max_learned=2, max_distance=MEMORY_MAX_DISTANCE
            )
            cold_query_ms.append((time.perf_counter() - t0) * 1000.0)
            if matches and matches[0]["id"] == expected_id:
                hits += 1

        cached_ms: List[float] = []
        for query, _expected_id in probes:
            t0 = time.perf_counter()
            store.search_memories(
                query, max_kurisu=2, max_learned=2, max_distance=MEMORY_MAX_DISTANCE
            )
            cached_ms.append((time.perf_counter() - t0) * 1000.0)

        n_probes = max(1, len(probes))
        return {
            "pass": hits >= max(1, n_probes - 1),
            "isolated": True,
            "probes_count": len(probes),
            "top1_hits": f"{hits}/{len(probes)}",
            "hit_rate": round(hits / n_probes, 3),
            "onnx_warmup_ms": warmup_ms,
            "rag_cold_query_ms": _summary_stats(cold_query_ms),
            "rag_cached_ms": _summary_stats(cached_ms),
            "latency_ms": _summary_stats(cold_query_ms),
        }


def _bench_csr_ppr(
    *,
    num_nodes: int = 25_000,
    runs: int = 10,
    p95_budget_ms: float = 25.0,
) -> Dict[str, Any]:
    """Benchmarks in-memory CSR Personalized PageRank latency and probability mass conservation."""
    from app.core.config import PPR_DAMPING, PPR_ITERATIONS
    from app.db.memory_graph import build_csr_snapshot_from_edges

    n_nodes = max(100, int(num_nodes))
    n_edges = n_nodes * 3
    rng = np.random.default_rng(42)
    node_ids = [f"m_{i}" for i in range(n_nodes)]
    active_src = rng.integers(0, max(1, int(n_nodes * 0.9)), size=n_edges)
    dst = rng.integers(0, n_nodes, size=n_edges)
    edges = [(node_ids[int(s)], node_ids[int(d)], 1.0) for s, d in zip(active_src, dst) if s != d]

    t_build = time.perf_counter()
    snap = build_csr_snapshot_from_edges(node_ids, edges, persona_key="bench_csr")
    build_ms = round((time.perf_counter() - t_build) * 1000.0, 1)

    full_scores = snap.personalized_pagerank(
        {"m_0": 0.7, "m_1": 0.3},
        damping=PPR_DAMPING,
        iterations=PPR_ITERATIONS,
        top_k=n_nodes,
    )
    mass_sum = round(float(sum(full_scores.values())), 4)
    mass_ok = abs(mass_sum - 1.0) <= 0.02

    # Warmup + timed runs
    snap.personalized_pagerank({"m_0": 0.6, "m_10": 0.4}, damping=PPR_DAMPING, iterations=PPR_ITERATIONS, top_k=12)
    lat_ms: List[float] = []
    n_iters = max(5, int(runs))
    for i in range(n_iters):
        seeds = {f"m_{i % n_nodes}": 0.6, f"m_{(i + 17) % n_nodes}": 0.4}
        t0 = time.perf_counter()
        res = snap.personalized_pagerank(seeds, damping=PPR_DAMPING, iterations=PPR_ITERATIONS, top_k=12)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if not res:
            mass_ok = False

    stats = _summary_stats(lat_ms)
    p95 = stats.get("p95")
    passed = mass_ok and (p95 is not None and p95 < p95_budget_ms)
    return {
        "pass": passed,
        "num_nodes": n_nodes,
        "num_edges": len(edges),
        "build_ms": build_ms,
        "mass_sum": mass_sum,
        "p95_budget_ms": p95_budget_ms,
        "latency_ms": stats,
    }


def _bench_duplex_turn_nano(*, runs: int = 3) -> Dict[str, Any]:
    """Benchmarks CPU INT8 SmartTurnDetector / DuplexTurn Nano latency (or deterministic skip)."""
    from app.services.turn_detector import SAMPLE_RATE, smart_turn_detector

    if not smart_turn_detector.is_model_ready():
        return {
            "pass": True,
            "skipped": True,
            "reason": "duplex_turn_model_not_downloaded",
            "backend": smart_turn_detector.active_backend_name(),
            "latency_ms": None,
        }

    # Deterministic 1.5s synthetic 16 kHz speech-like envelope with trailing silence
    t_speech = np.linspace(0.0, 1.0, SAMPLE_RATE, dtype=np.float32)
    speech = (0.35 * np.sin(2.0 * np.pi * 220.0 * t_speech)).astype(np.float32)
    tail_silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
    wav = np.concatenate([speech, tail_silence])

    # Warmup
    warm = smart_turn_detector.predict(wav)
    lat_ms: List[float] = []
    last_pred = warm
    for _ in range(max(3, runs)):
        pred = smart_turn_detector.predict(wav)
        lat_ms.append(float(pred.latency_ms))
        last_pred = pred

    ok_backend = last_pred.backend in ("duplex_turn_nano_onnx", "smart_turn_onnx")
    ok_prob = 0.0 <= float(last_pred.probability) <= 1.0
    return {
        "pass": ok_backend and ok_prob,
        "skipped": False,
        "backend": last_pred.backend,
        "probability": last_pred.probability,
        "complete": last_pred.complete,
        "latency_ms": _summary_stats(lat_ms),
    }


def _bench_voice_ws_duplex(app: Any) -> Dict[str, Any]:
    """Exercises /api/voice/ws loopback handshake, PCM16LE frame, and barge_in cancellation."""
    from fastapi.testclient import TestClient
    from app.services.vision.world_state import world_state_buffer

    pcm = (np.sin(np.linspace(0, 60, 8000)) * 8000).astype("<i2").tobytes()  # 500 ms @ 16 kHz (16,000 B)
    world_state_buffer.clear()
    t_total0 = time.perf_counter()
    handshake_ms: Optional[float] = None
    barge_in_ms: Optional[float] = None
    cfg_ok = False
    busy_after_pcm = False
    barge_ok = False
    released_after_barge = False
    err_msg: Optional[str] = None

    try:
        with TestClient(app, client=("127.0.0.1", 50000)) as ws_client:
            with ws_client.websocket_connect("/api/voice/ws") as ws:
                t_hs = time.perf_counter()
                ws.send_json({"type": "session.config", "sessionId": "bench_ws_duplex", "lang": "pt"})
                cfg = ws.receive_json()
                handshake_ms = round((time.perf_counter() - t_hs) * 1000.0, 2)
                cfg_ok = cfg.get("type") == "session.configured"

                ws.send_json({"type": "vad.speech", "turnSeq": 1})
                ws.send_bytes(pcm)
                busy_after_pcm = world_state_buffer.is_voice_busy()

                t_bi = time.perf_counter()
                ws.send_json({"type": "barge_in", "turnSeq": 1})
                ack = ws.receive_json()
                barge_in_ms = round((time.perf_counter() - t_bi) * 1000.0, 2)
                barge_ok = ack.get("type") in ("turn.cancelled", "turn.truncated") and bool(ack.get("ok"))
                released_after_barge = not world_state_buffer.is_voice_busy()
    except Exception as exc:
        err_msg = str(exc)[:200]
    finally:
        # Guarantee voice_busy never leaks even on mid-flight failure
        world_state_buffer.clear()

    total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
    passed = cfg_ok and busy_after_pcm and barge_ok and released_after_barge and err_msg is None
    return {
        "pass": passed,
        "handshake_ms": handshake_ms,
        "barge_in_ms": barge_in_ms,
        "total_ms": total_ms,
        "busy_after_pcm": busy_after_pcm,
        "released_after_barge": released_after_barge,
        "error": err_msg,
    }


def _bench_vram_envelopes() -> Dict[str, Any]:
    """Validates E0/E1-A..D VRAM policies, 6 GB reserves, Qwen3.5 CUDA graph guard, and KV reprocess detection."""
    from app.services.vram_profile import (
        ANTI_SYSMEM_MARGIN_MB,
        DESKTOP_VRM_RESERVE_MB,
        ENVELOPE_SUBPROFILES,
        build_llamacpp_server_flags,
        detect_llamacpp_kv_reprocess,
        evaluate_vram_policy,
        sanitize_llamacpp_env,
    )

    reserves_ok = (
        DESKTOP_VRM_RESERVE_MB == 973
        and ANTI_SYSMEM_MARGIN_MB == 666
        and all(
            ENVELOPE_SUBPROFILES[k]["desktop_reserve_mb"] == DESKTOP_VRM_RESERVE_MB
            and ENVELOPE_SUBPROFILES[k]["expected_free_margin_mb"] >= ANTI_SYSMEM_MARGIN_MB
            for k in ("E1-A", "E1-B", "E1-C", "E1-D")
        )
    )

    gpu_6gb = {"available": True, "name": "RTX 3050 6GB", "vram_total_mb": 6144, "vram_free_mb": 5100}
    d_e0 = evaluate_vram_policy(profile="e0", gpu=gpu_6gb, local_llm_active=False)
    d_e1a = evaluate_vram_policy(profile="e1_a", gpu=gpu_6gb, local_llm_active=True, local_llm_model="qwen3.5-4b")
    d_e1b = evaluate_vram_policy(profile="e1_b", gpu=gpu_6gb, local_llm_active=False)
    d_e1c = evaluate_vram_policy(profile="e1_c", gpu=gpu_6gb, local_llm_active=False)
    d_e1d = evaluate_vram_policy(profile="e1_d", gpu=gpu_6gb, local_llm_active=False)

    subprofiles_ok = (
        d_e0.envelope == "E0" and d_e0.active_subprofile == "E0" and not d_e0.allow_local_qwen_tts and not d_e0.allow_local_vision
        and d_e1a.active_subprofile == "E1-A" and not d_e1a.allow_local_qwen_tts and not d_e1a.allow_local_vision
        and d_e1b.active_subprofile == "E1-B" and d_e1b.allow_local_qwen_tts and not d_e1b.allow_local_vision
        and d_e1c.active_subprofile == "E1-C" and not d_e1c.allow_local_qwen_tts and d_e1c.allow_local_vision
        and d_e1d.active_subprofile == "E1-D" and not d_e1d.allow_local_qwen_tts and not d_e1d.allow_local_vision
    )

    orig_env = {"GGML_CUDA_GRAPH_OPT": "1"}
    sanitized_qwen, warn_qwen = sanitize_llamacpp_env(orig_env, "Qwen3.5-4B-Q4_K_M")
    sanitized_other, warn_other = sanitize_llamacpp_env(orig_env, "llama3.1:8b")
    cuda_guard_ok = (
        orig_env["GGML_CUDA_GRAPH_OPT"] == "1"
        and sanitized_qwen.get("GGML_CUDA_GRAPH_OPT") == "0"
        and len(warn_qwen) == 1
        and sanitized_other.get("GGML_CUDA_GRAPH_OPT") == "1"
        and len(warn_other) == 0
    )

    flags_6gb = build_llamacpp_server_flags("Qwen3.5-4B", cpu_vision_active=True, vram_tier="6gb")
    flags_ok = "--no-mmproj" in flags_6gb and "q8_0" in flags_6gb and "--cache-prompt" in flags_6gb
    kv_detect_ok = (
        detect_llamacpp_kv_reprocess("WARN slot 0: Forcing Full Prompt Re-Processing due to prefix shift")
        and not detect_llamacpp_kv_reprocess("slot 0: kv cache reused 512 tokens")
    )

    # v0.9.5 default motion policy: .vrma + Procedural 6L (0 MB extra neural VRAM); OpenANI-1 opt-in only
    d_default_motion = evaluate_vram_policy(
        profile="auto",
        gpu=gpu_6gb,
        local_llm_active=False,
        qwen_mode="remote",
    )
    d_exp_gpu = evaluate_vram_policy(
        profile="auto",
        gpu=gpu_6gb,
        local_llm_active=False,
        qwen_mode="remote",
        openani_mode="auto",
    )
    d_exp_game = evaluate_vram_policy(
        profile="e1_d",
        gpu=gpu_6gb,
        local_llm_active=False,
        openani_mode="auto",
    )
    motion_policy_ok = (
        d_default_motion.openani_mode == "off"
        and d_default_motion.openani_device == "disabled"
        and d_exp_gpu.openani_device == "gpu"
        and d_exp_gpu.local_neural_committed_mb == 0
        and d_exp_game.openani_device == "cpu"
    )

    return {
        "pass": reserves_ok and subprofiles_ok and cuda_guard_ok and flags_ok and kv_detect_ok and motion_policy_ok,
        "desktop_reserve_mb": DESKTOP_VRM_RESERVE_MB,
        "anti_sysmem_margin_mb": ANTI_SYSMEM_MARGIN_MB,
        "default_motion_engine": "vrma_procedural_6l",
        "default_extra_neural_vram_mb": 0,
        "reserves_ok": reserves_ok,
        "subprofiles_ok": subprofiles_ok,
        "cuda_guard_ok": cuda_guard_ok,
        "flags_ok": flags_ok,
        "kv_detect_ok": kv_detect_ok,
        "motion_policy_ok": motion_policy_ok,
    }


def run_offline_suite(
    runs: int = 3,
    *,
    ppr_nodes: int = 25_000,
    ppr_p95_budget_ms: float = 25.0,
    hardware_gate: Optional[str] = None,
    llamacpp_log: Optional[Path] = None,
    vrm_telemetry: Optional[Path] = None,
    motion_profile: str = "default",
) -> Dict[str, Any]:
    from fastapi.testclient import TestClient
    from main import app
    from app.db.memory_store import memory_store
    from app.services.llm.sentence_stream import SentenceStream
    from app.services.metrics import metrics_registry
    from app.services.vram_profile import vram_coordinator

    created_sessions: List[str] = []
    report: Dict[str, Any] = {
        "mode": "offline",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checks": {},
    }

    with TestClient(app) as client:
        metrics_registry.reset()
        warmup_ms = memory_store.warmup_embeddings()
        try:
            # 1. Health latency & hardware envelope telemetry
            health_ms: List[float] = []
            health_data = {}
            for _ in range(runs):
                t0 = time.perf_counter()
                res = client.get("/api/health")
                health_ms.append((time.perf_counter() - t0) * 1000.0)
                assert res.status_code == 200
                health_data = res.json()
            vram_snap = vram_coordinator.snapshot()
            vec_count = health_data.get("vectorCount", health_data.get("chromaCount"))
            report["checks"]["health"] = {
                "pass": health_data.get("status") == "online",
                "latency_ms": _summary_stats(health_ms),
                "vectorCount": vec_count,
                "chromaCount": vec_count,
                "exemplarsCount": health_data.get("exemplarsCount"),
                "totalMemories": health_data.get("totalMemories"),
                "hardware_envelope": vram_snap.get("envelope"),
                "effective_profile": vram_snap.get("effective_profile") or health_data.get("vramProfile"),
                "active_subprofile": vram_snap.get("active_subprofile"),
            }

            # 2. Isolated RAG retrieval speed & top-1 hit rate (explicit memory_type, zero dev DB coupling)
            report["checks"]["rag"] = _bench_isolated_rag(memory_store.embedding_fn, warmup_ms)

            # 3. CSR/PPR in-memory graph latency (25k nodes default)
            report["checks"]["csr_ppr_ms"] = _bench_csr_ppr(
                num_nodes=ppr_nodes,
                runs=max(10, runs * 3),
                p95_budget_ms=ppr_p95_budget_ms,
            )

            # 4. DuplexTurn Nano / SmartTurn CPU INT8 latency (or deterministic skip if not downloaded)
            report["checks"]["duplex_turn_nano_ms"] = _bench_duplex_turn_nano(runs=runs)

            # 5. /api/voice/ws loopback handshake + PCM + barge_in
            report["checks"]["voice_ws_duplex"] = _bench_voice_ws_duplex(app)

            # 6. VRAM E0 / E1-A..D envelopes + Qwen3.5 CUDA graph guard + KV reprocess detector
            report["checks"]["vram_envelopes"] = _bench_vram_envelopes()

            # 7. Offline /api/chat and /api/chat/stream contract & latency (unique uncached utterances per run)
            chat_ms: List[float] = []
            stream_ms: List[float] = []
            stream_ok = True
            for i in range(runs):
                sid = memory_store.create_session()
                created_sessions.append(sid)

                memory_store._embed_cache.clear()
                chat_msg = f"Olá Kurisu, analise os registros do IBN 5100 na rodada {i + 1}."
                t0 = time.perf_counter()
                r = client.post("/api/chat", json={"message": chat_msg, "sessionId": sid, "selectedModel": "offline"})
                chat_ms.append((time.perf_counter() - t0) * 1000.0)
                body = r.json()
                if r.status_code != 200 or not isinstance(body.get("metrics"), dict):
                    stream_ok = False

                memory_store._embed_cache.clear()
                stream_msg = f"Explique a teoria de digitalização de memórias do laboratório no turno {i + 1}."
                sse_res = _read_sse_stream(
                    client,
                    "/api/chat/stream",
                    {"message": stream_msg, "sessionId": sid, "selectedModel": "offline", "canonicalVoice": True},
                )
                stream_ms.append(sse_res["total_ms"])
                if not sse_res["ok"] or sse_res["leaked_tags"] or not sse_res.get("metrics"):
                    stream_ok = False

            report["checks"]["chat_offline"] = {
                "pass": stream_ok,
                "chat_ms": _summary_stats(chat_ms),
                "stream_ms": _summary_stats(stream_ms),
            }

            # 8. SentenceStream trilingual + canonical JP check
            splitter = SentenceStream()
            sample = (
                "<!--emotion:annoyed,pose:crossed_arms--> "
                "<!--ja:私の名前は紅莉栖よ！助手じゃない！--> Meu nome é Kurisu! Não sou sua assistente! "
                "<!--ja:ちゃんと聞きなさい。--> Preste atenção agora."
            )
            evs = splitter.feed(sample) + splitter.flush()
            ja_count = sum(1 for k, _ in evs if k == "ja")
            sent_count = sum(1 for k, _ in evs if k == "sentence")
            dir_count = sum(1 for k, _ in evs if k == "directive")
            report["checks"]["sentence_stream"] = {
                "pass": dir_count == 1 and ja_count == 2 and sent_count == 2,
                "directives": dir_count,
                "ja_tags": ja_count,
                "sentences": sent_count,
            }

            # 9. /api/metrics endpoint check
            m_snap = client.get("/api/metrics").json()
            report["checks"]["metrics_api"] = {
                "pass": m_snap["counters"]["chat_total"] == runs * 2 and m_snap["chat"]["total_ms"]["p50"] is not None,
                "chat_total": m_snap["counters"]["chat_total"],
                "chat_p50_ms": m_snap["chat"]["total_ms"]["p50"],
                "rag_p50_ms": m_snap["chat"]["rag_ms"]["p50"],
            }
        finally:
            _cleanup_sessions(memory_store, created_sessions)

    if hardware_gate:
        llamacpp_audit = (
            parse_llamacpp_log(llamacpp_log.read_text(encoding="utf-8", errors="ignore"))
            if llamacpp_log and llamacpp_log.is_file()
            else None
        )
        vrm_tel_data = (
            parse_vrm_telemetry(vrm_telemetry)
            if vrm_telemetry and vrm_telemetry.is_file()
            else None
        )
        report["hardware_gate"] = evaluate_hardware_gate(
            hardware_gate,
            checks=report["checks"],
            llamacpp_audit=llamacpp_audit,
            vrm_telemetry=vrm_tel_data,
            motion_profile=motion_profile,
        )

    return report


def run_live_suite(
    base_url: str,
    qwen_url: Optional[str],
    api_key: Optional[str],
    in_process: bool = False,
    skip_llm: bool = False,
    skip_tts: bool = False,
    hardware_gate: Optional[str] = None,
    llamacpp_log: Optional[Path] = None,
    vrm_telemetry: Optional[Path] = None,
    motion_profile: str = "default",
) -> Dict[str, Any]:
    created_sessions: List[str] = []
    memory_store_ref = None
    ctx_manager = None
    gpu_before = probe_gpu_memory_snapshot()

    if in_process:
        from fastapi.testclient import TestClient
        from main import app
        from app.db.memory_store import memory_store
        ctx_manager = TestClient(app)
        client: Any = ctx_manager.__enter__()
        memory_store_ref = memory_store
        url_prefix = ""
    else:
        client = httpx.Client(timeout=90.0)
        url_prefix = base_url.rstrip("/")

    report: Dict[str, Any] = {
        "mode": "live",
        "target": "in-process" if in_process else base_url,
        "qwen_url": qwen_url,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checks": {},
    }

    try:
        # Reset metrics for clean baseline
        try:
            client.post(f"{url_prefix}/api/metrics/reset", timeout=5.0)
        except Exception:
            pass

        # 1. Subsystems health & Qwen ping
        t0 = time.perf_counter()
        h_res = client.get(f"{url_prefix}/api/health", timeout=6.0)
        health_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        health_json = h_res.json() if h_res.status_code == 200 else {}

        qwen_ping = None
        if qwen_url:
            p_res = client.post(f"{url_prefix}/api/voice/ping", json={"remoteUrl": qwen_url}, timeout=10.0)
            qwen_ping = p_res.json() if p_res.status_code == 200 else {"status": "error", "error": f"HTTP {p_res.status_code}"}

        vec_count = health_json.get("vectorCount", health_json.get("chromaCount"))
        report["checks"]["subsystems"] = {
            "pass": h_res.status_code == 200 and (qwen_ping is None or qwen_ping.get("status") == "ready"),
            "health_ms": health_ms,
            "system": health_json.get("system"),
            "vectorCount": vec_count,
            "chromaCount": vec_count,
            "effective_profile": health_json.get("vramProfile"),
            "qwen_ping": qwen_ping,
        }

        # 2. LLM Cold vs Warm Benchmark
        if not skip_llm:
            s_res = client.post(f"{url_prefix}/api/sessions/new", timeout=6.0)
            sid = s_res.json().get("sessionId") if s_res.status_code == 200 else None
            if sid:
                created_sessions.append(sid)

            llm_rows = []
            for turn in LIVE_LLM_TURNS:
                payload: Dict[str, Any] = {
                    "message": turn["message"],
                    "sessionId": sid,
                    "lang": turn["lang"],
                    "canonicalVoice": turn["canonical"],
                }
                if api_key:
                    payload["apiKey"] = api_key
                res = _read_sse_stream(client, f"{url_prefix}/api/chat/stream", payload)
                m = res.get("metrics") or {}
                llm_rows.append({
                    "label": turn["label"],
                    "lang": turn["lang"],
                    "canonical": turn["canonical"],
                    "ok": res["ok"],
                    "error": res.get("error"),
                    "model": res.get("model"),
                    "cold_start": m.get("cold_start"),
                    "rag_ms": m.get("rag_ms"),
                    "model_discovery_ms": m.get("model_discovery_ms"),
                    "llm_fallback_attempts": m.get("llm_fallback_attempts"),
                    "llm_ttft_ms": m.get("llm_ttft_ms"),
                    "llm_first_sentence_ms": m.get("llm_first_sentence_ms"),
                    "llm_total_ms": m.get("llm_total_ms"),
                    "client_first_sentence_ms": res.get("first_sentence_ms"),
                    "total_ms": res.get("total_ms"),
                    "sentences": res.get("sentences_count"),
                    "ja_sentences": res.get("ja_sentences"),
                    "leaked_tags": res.get("leaked_tags"),
                })

            cold_rows = [r for r in llm_rows if r.get("cold_start")]
            warm_rows = [r for r in llm_rows if r.get("cold_start") is False and r["ok"]]
            report["checks"]["llm_cold_vs_warm"] = {
                "pass": all(r["ok"] and not r["leaked_tags"] for r in llm_rows),
                "turns": llm_rows,
                "cold_total_ms": cold_rows[0]["total_ms"] if cold_rows else None,
                "cold_discovery_ms": cold_rows[0]["model_discovery_ms"] if cold_rows else None,
                "warm_first_sentence_ms": _summary_stats([r["llm_first_sentence_ms"] for r in warm_rows if r.get("llm_first_sentence_ms") is not None]),
                "warm_discovery_ms": _summary_stats([r["model_discovery_ms"] for r in warm_rows if r.get("model_discovery_ms") is not None]),
                "warm_total_ms": _summary_stats([r["total_ms"] for r in warm_rows if r.get("total_ms") is not None]),
            }

        # 3. TTS Streaming & WAV + DSP Acoustic Benchmark
        if not skip_tts:
            tts_rows = []
            for case in LIVE_TTS_CASES:
                payload = {
                    "text": case["text"],
                    "lang": case["lang"],
                    "engine": "qwen3",
                    "qwenMode": "remote" if qwen_url else "local",
                    "qwenRemoteUrl": qwen_url,
                    "emotion": case["emotion"],
                    "stream": case["stream"],
                    "allowTtsFallback": False,
                }
                t0 = time.perf_counter()
                ttfb_ms = None
                chunks: List[bytes] = []
                headers: Dict[str, str] = {}
                err_text = None
                status_code = 0
                try:
                    with client.stream("POST", f"{url_prefix}/api/tts", json=payload, timeout=90.0) as res:
                        status_code = res.status_code
                        headers = {k.lower(): v for k, v in res.headers.items()}
                        if status_code != 200:
                            err_text = res.read().decode("utf-8", errors="ignore")[:180]
                        else:
                            for chunk in res.iter_bytes():
                                if not chunk:
                                    continue
                                if ttfb_ms is None:
                                    ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                                chunks.append(chunk)
                except Exception as ex:
                    err_text = str(ex)[:180]

                total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw_bytes = b"".join(chunks)
                if status_code == 200 and len(raw_bytes) > 500:
                    # In-process TestClient buffers StreamingResponse before yielding; pull true server-side ttfb_ms from /api/metrics
                    if in_process and case["stream"]:
                        try:
                            m_last = (client.get(f"{url_prefix}/api/metrics").json().get("tts") or {}).get("last") or {}
                            if m_last.get("ttfb_ms") is not None:
                                ttfb_ms = m_last["ttfb_ms"]
                        except Exception:
                            pass
                    dsp = get_audio_info(raw_bytes, is_stream=case["stream"])
                    speed_x = round(dsp["duration_s"] / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0
                    issues = evaluate_single_result({"ok": True, **dsp}, case["min_active_s"])
                    tts_rows.append({
                        "id": case["id"],
                        "lang": case["lang"],
                        "stream": case["stream"],
                        "ok": True,
                        "engine_used": headers.get("x-tts-engine"),
                        "fallback_used": headers.get("x-tts-fallback") == "true",
                        "handshake_ms": float(headers["x-tts-handshake-ms"]) if headers.get("x-tts-handshake-ms") else None,
                        "ttfb_ms": ttfb_ms,
                        "total_ms": total_ms,
                        "speed_x": speed_x,
                        "issues": issues,
                        **dsp,
                    })
                else:
                    tts_rows.append({
                        "id": case["id"],
                        "lang": case["lang"],
                        "stream": case["stream"],
                        "ok": False,
                        "error": err_text or f"HTTP {status_code}",
                        "total_ms": total_ms,
                    })

            ok_stream = [r for r in tts_rows if r["ok"] and r["stream"]]
            report["checks"]["tts_benchmark"] = {
                "pass": all(r["ok"] for r in tts_rows),
                "cases": tts_rows,
                "stream_ttfb_ms": _summary_stats([r["ttfb_ms"] for r in ok_stream if r.get("ttfb_ms") is not None]),
                "stream_speed_x": _summary_stats([r["speed_x"] for r in ok_stream if r.get("speed_x") is not None]),
            }

            # 4. Barge-in / Mid-stream Abort Resilience Test
            abort_ok = False
            abort_recovery_ms = None
            try:
                abort_payload = {
                    "text": "Este é um teste de interrupção imediata para validar o cancelamento limpo durante o streaming de voz.",
                    "lang": "pt",
                    "engine": "qwen3",
                    "qwenMode": "remote" if qwen_url else "local",
                    "qwenRemoteUrl": qwen_url,
                    "emotion": "neutral",
                    "stream": True,
                    "allowTtsFallback": False,
                }
                with client.stream("POST", f"{url_prefix}/api/tts", json=abort_payload, timeout=30.0) as res:
                    if res.status_code == 200:
                        for chunk in res.iter_bytes():
                            if chunk:
                                break  # Simulate user barge-in right after first chunk
                # Verify worker recovers immediately on next health ping
                t_rec = time.perf_counter()
                rec_res = client.post(f"{url_prefix}/api/voice/ping", json={"remoteUrl": qwen_url}, timeout=10.0)
                abort_recovery_ms = round((time.perf_counter() - t_rec) * 1000.0, 1)
                abort_ok = rec_res.status_code == 200 and rec_res.json().get("status") == "ready"
            except Exception:
                abort_ok = False

            report["checks"]["barge_in_abort"] = {
                "pass": abort_ok,
                "recovery_ping_ms": abort_recovery_ms,
            }

        # Capture backend aggregated metrics snapshot
        m_res = client.get(f"{url_prefix}/api/metrics", timeout=6.0)
        if m_res.status_code == 200:
            report["backend_metrics"] = m_res.json()
    finally:
        if memory_store_ref is not None:
            _cleanup_sessions(memory_store_ref, created_sessions)
        elif created_sessions:
            for sid in created_sessions:
                try:
                    client.delete(f"{url_prefix}/api/sessions/{sid}", timeout=4.0)
                except Exception:
                    pass
        if ctx_manager is not None:
            ctx_manager.__exit__(None, None, None)
        elif not in_process:
            client.close()

    gpu_after = probe_gpu_memory_snapshot()
    report["gpu_memory_delta"] = compute_gpu_memory_delta(gpu_before, gpu_after)
    llamacpp_audit = (
        parse_llamacpp_log(llamacpp_log.read_text(encoding="utf-8", errors="ignore"))
        if llamacpp_log and llamacpp_log.is_file()
        else None
    )
    if llamacpp_audit is not None:
        report["llamacpp_kv_audit"] = llamacpp_audit
    vrm_tel_data = (
        parse_vrm_telemetry(vrm_telemetry)
        if vrm_telemetry and vrm_telemetry.is_file()
        else None
    )
    if hardware_gate:
        report["hardware_gate"] = evaluate_hardware_gate(
            hardware_gate,
            checks=report["checks"],
            gpu_delta=report["gpu_memory_delta"],
            llamacpp_audit=llamacpp_audit,
            vrm_telemetry=vrm_tel_data,
            motion_profile=motion_profile,
        )

    return report


def format_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# OpenAmadeus Benchmark Report ({report['mode'].upper()})",
        f"- **Timestamp:** `{report['timestamp']}`",
    ]
    if report.get("qwen_url"):
        lines.append(f"- **Qwen3 Target:** `{report['qwen_url']}`")
    lines.append("")

    checks = report.get("checks", {})
    lines.append("## Summary")
    lines.append("| Suite | Status |")
    lines.append("|---|---|")
    for name, data in checks.items():
        status = "PASS" if data.get("pass") else "FAIL/WARN"
        lines.append(f"| `{name}` | **{status}** |")
    lines.append("")

    if "health" in checks or "rag" in checks or "chat_offline" in checks:
        lines.append("## Offline Latency & Integrity")
        lines.append("| Metric | Value | p50 (ms) | p95 (ms) |")
        lines.append("|---|---|---:|---:|")
        if "health" in checks:
            h = checks["health"]
            vec_cnt = h.get("vectorCount", h.get("chromaCount"))
            env_tag = h.get("hardware_envelope") or "-"
            prof_tag = h.get("effective_profile") or "-"
            lines.append(
                f"| `/api/health` | {vec_cnt} vec / {h.get('exemplarsCount')} ex ({env_tag}/{prof_tag}) | {h['latency_ms']['p50']} | {h['latency_ms']['p95']} |"
            )
        if "rag" in checks:
            r = checks["rag"]
            cold_stats = r.get("rag_cold_query_ms") or r["latency_ms"]
            lines.append(f"| RAG Uncached Query (isolated) | {r['top1_hits']} ({int(r['hit_rate']*100)}%) | {cold_stats['p50']} | {cold_stats['p95']} |")
            if r.get("rag_cached_ms"):
                c_stats = r["rag_cached_ms"]
                lines.append(f"| RAG Cached Query (LRU hit) | {r['top1_hits']} ({int(r['hit_rate']*100)}%) | {c_stats['p50']} | {c_stats['p95']} |")
        if "csr_ppr_ms" in checks:
            p = checks["csr_ppr_ms"]
            lines.append(
                f"| CSR/PPR Graph ({p.get('num_nodes')} nodes) | mass={p.get('mass_sum')} (budget <{p.get('p95_budget_ms')}ms) | {p['latency_ms']['p50']} | {p['latency_ms']['p95']} |"
            )
        if "duplex_turn_nano_ms" in checks:
            d = checks["duplex_turn_nano_ms"]
            if d.get("skipped"):
                lines.append(f"| DuplexTurn Nano CPU INT8 | skipped ({d.get('reason')}) | - | - |")
            else:
                lines.append(
                    f"| DuplexTurn Nano CPU INT8 | {d.get('backend')} (p={d.get('probability')}) | {d['latency_ms']['p50']} | {d['latency_ms']['p95']} |"
                )
        if "voice_ws_duplex" in checks:
            v = checks["voice_ws_duplex"]
            lines.append(
                f"| `/api/voice/ws` Loopback | hs={v.get('handshake_ms')}ms, barge_in={v.get('barge_in_ms')}ms | {v.get('total_ms')} | - |"
            )
        if "vram_envelopes" in checks:
            ve = checks["vram_envelopes"]
            lines.append(
                f"| VRAM Envelopes (E0/E1-A..D) | reserve={ve.get('desktop_reserve_mb')}MB / margin={ve.get('anti_sysmem_margin_mb')}MB | - | - |"
            )
        if "chat_offline" in checks:
            c = checks["chat_offline"]
            lines.append(f"| `/api/chat` (offline) | - | {c['chat_ms']['p50']} | {c['chat_ms']['p95']} |")
            lines.append(f"| `/api/chat/stream` (offline) | - | {c['stream_ms']['p50']} | {c['stream_ms']['p95']} |")
        lines.append("")

    if report.get("gpu_memory_delta"):
        gd = report["gpu_memory_delta"]
        lines.append("## GPU Memory Snapshot Delta")
        lines.append(
            f"- **GPU:** `{gd.get('gpu_name') or 'unavailable'}` | **Dedicated delta:** `{gd.get('dedicated_vram_delta_mb')} MB` "
            f"| **Shared GPU delta:** `{gd.get('shared_gpu_delta_mb')} MB`"
        )
        lines.append("")

    if report.get("hardware_gate"):
        hg = report["hardware_gate"]
        status = "SKIPPED" if hg.get("skipped") else ("PASS" if hg.get("pass") else "FAIL")
        lines.append(f"## Hardware Gate (`{str(hg.get('gate', '')).upper()}` — {status})")
        if hg.get("reason"):
            lines.append(f"- **Reason:** `{hg['reason']}`")
        if hg.get("motion_profile"):
            extra_mb = hg.get("extra_neural_vram_mb")
            extra_str = f" | **Extra Neural VRAM:** `{extra_mb} MB`" if extra_mb is not None else ""
            lines.append(f"- **Motion Profile:** `{hg['motion_profile']}`{extra_str}")
        if hg.get("gate") == "t3" and not hg.get("skipped"):
            lines.append(
                f"- **Alt-Tab Cycles:** `{hg.get('alt_tab_cycles')}` | **VRM Swaps:** `{hg.get('vrm_swap_count')}` "
                f"(geo Δ=`{hg.get('memory_geometries_delta')}`, tex Δ=`{hg.get('memory_textures_delta')}`) "
                f"| **VRMA Crossfade:** `{hg.get('vrma_crossfade_sec')}s` | **Pelvis Drift:** `{hg.get('max_pelvis_drift_cm')} cm` (enforced=`{hg.get('pelvis_lock_enforced')}`)"
            )
        if hg.get("gate") == "t4" and not hg.get("skipped"):
            lines.append(
                f"- **VRM Versions:** `{hg.get('meta_versions')}` | **Peak Eyelid:** `{hg.get('peak_eyelid_load')}` "
                f"| **Peak Mandible:** `{hg.get('peak_mandible_load')}` | **ARKit Caps OK:** `{hg.get('arkit_caps_ok')}` "
                f"| **Outline #1839 Clean:** `{hg.get('outline_1839_clean')}` | **Audio Sync Δ:** `{hg.get('max_abs_audio_sync_delta_ms')} ms`"
            )
        if hg.get("failures"):
            lines.append(f"- **Failures:** `{', '.join(hg['failures'])}`")
        if "kv_reprocess_count" in hg:
            z1 = hg.get("zone1_prefix_reuse_ratio")
            z1_str = f" | **Zone 1 Reuse Ratio:** `{z1}`" if z1 is not None else ""
            lines.append(
                f"- **KV Reprocess Count:** `{hg['kv_reprocess_count']}` | **Prefix Reuse Ratio:** `{hg.get('prefix_reuse_ratio')}`{z1_str}"
            )
        lines.append("")

    if "subsystems" in checks:
        s = checks["subsystems"]
        qp = s.get("qwen_ping") or {}
        lines.append("## Subsystems & Worker Probe")
        lines.append(f"- **Backend `/api/health`:** `{s.get('health_ms')} ms` (`{s.get('system')}`, sqlite-vec: `{s.get('vectorCount', s.get('chromaCount'))}`)")
        if qp:
            lines.append(
                f"- **Qwen3 Worker:** status=`{qp.get('status')}` | ping=`{qp.get('ping_ms')} ms` "
                f"| device=`{qp.get('device')}` | VRAM=`{qp.get('vram_allocated_mb')} MB`"
            )
        lines.append("")

    if "llm_cold_vs_warm" in checks:
        lines.append("## LLM Cold vs Warm Breakdown")
        lines.append("| Turn | Lang | Cold | RAG (ms) | Discovery (ms) | Fallbacks | TTFT (ms) | 1st Sent (ms) | Total (ms) | Model |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in checks["llm_cold_vs_warm"]["turns"]:
            lines.append(
                f"| {r['label']} | {r['lang']} | {'YES' if r.get('cold_start') else 'no'} "
                f"| {r.get('rag_ms') or '-'} | {r.get('model_discovery_ms') if r.get('model_discovery_ms') is not None else '-'} "
                f"| {r.get('llm_fallback_attempts') or 0} | {r.get('llm_ttft_ms') or '-'} "
                f"| {r.get('llm_first_sentence_ms') or '-'} | {r.get('total_ms') or '-'} | `{r.get('model') or r.get('error')}` |"
            )
        lines.append("")

    if "tts_benchmark" in checks:
        lines.append("## TTS Latency & Acoustic DSP")
        lines.append("| Case | Stream | Engine | Handshake (ms) | TTFB/TTFA (ms) | Total (ms) | Dur (s) | Speed | F0 med/p95 | Gap (s) | Issues |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---|")
        for r in checks["tts_benchmark"]["cases"]:
            if r["ok"]:
                issues = ", ".join(r.get("issues") or []) or "OK"
                lines.append(
                    f"| {r['id']} | {r['stream']} | {r.get('engine_used') or '-'} | {r.get('handshake_ms') or '-'} "
                    f"| {r.get('ttfb_ms') or '-'} | {r.get('total_ms') or '-'} | {r.get('duration_s')} "
                    f"| {r.get('speed_x')}x | {r.get('med_f0')}/{r.get('p95_f0')}Hz | {r.get('max_gap_s')} | {issues} |"
                )
            else:
                lines.append(f"| {r['id']} | {r['stream']} | - | - | - | {r.get('total_ms')} | - | - | - | - | ERROR: {r.get('error')} |")
        lines.append("")

    return "\n".join(lines)


def save_report(report: Dict[str, Any]) -> tuple[Path, Path]:
    out_dir = SERVER_DIR / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"report_{report['mode']}_{stamp}.json"
    md_path = out_dir / f"report_{report['mode']}_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return json_path, md_path


def print_console_report(report: Dict[str, Any]) -> None:
    print("=" * 100)
    print(f" OpenAmadeus Benchmark Report — Mode: {report['mode'].upper()} ({report['timestamp']})")
    print("=" * 100)
    for name, data in report.get("checks", {}).items():
        badge = "[PASS]" if data.get("pass") else "[FAIL]"
        print(f" {badge} {name}")
    print("-" * 100)
    print(format_markdown(report))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAmadeus Unified Latency & Functioning Benchmark Suite")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Run deterministic offline benchmark (default)")
    mode.add_argument("--live", action="store_true", help="Run live E2E benchmark against running backend/LLM/TTS")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000", help="Backend API base URL for --live")
    parser.add_argument("--in-process", action="store_true", help="Run --live via FastAPI TestClient in-process (no uvicorn needed)")
    parser.add_argument("--qwen-url", type=str, default=None, help="Remote/local Qwen3-TTS worker URL (e.g. Colab trycloudflare URL)")
    parser.add_argument("--api-key", type=str, default=None, help="Optional LLM API key override (defaults to server/.env)")
    parser.add_argument("--runs", type=int, default=3, help="Iterations for --offline latency percentiles")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM turns in --live mode")
    parser.add_argument("--skip-tts", action="store_true", help="Skip TTS cases in --live mode")
    parser.add_argument(
        "--hardware-gate",
        choices=("t1", "t2", "t3", "t4", "t5", "t6"),
        default=None,
        help="Optional hardware gate summary (t1/t2/t3/t4/t5/t6)",
    )
    parser.add_argument("--llamacpp-log", type=str, default=None, help="Optional llama-server log path for T6 KV-cache audit")
    parser.add_argument("--vrm-telemetry", type=str, default=None, help="Optional VRM telemetry JSON path for T1/T3/T4 gates")
    parser.add_argument(
        "--motion-profile",
        choices=("default", "openani_experimental"),
        default="default",
        help="3D motion engine profile for T1/T3 ('default'=.vrma+Procedural 6L at 0 MB extra VRAM; 'openani_experimental'=opt-in OpenANI-1)",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write JSON/MD reports under server/data/benchmarks")
    args = parser.parse_args(argv)

    llamacpp_log_path = Path(args.llamacpp_log) if args.llamacpp_log else None
    vrm_telemetry_path = Path(args.vrm_telemetry) if args.vrm_telemetry else None
    if args.live:
        report = run_live_suite(
            base_url=args.base_url,
            qwen_url=args.qwen_url,
            api_key=args.api_key,
            in_process=args.in_process,
            skip_llm=args.skip_llm,
            skip_tts=args.skip_tts,
            hardware_gate=args.hardware_gate,
            llamacpp_log=llamacpp_log_path,
            vrm_telemetry=vrm_telemetry_path,
            motion_profile=args.motion_profile,
        )
    else:
        report = run_offline_suite(
            runs=max(1, args.runs),
            hardware_gate=args.hardware_gate,
            llamacpp_log=llamacpp_log_path,
            vrm_telemetry=vrm_telemetry_path,
            motion_profile=args.motion_profile,
        )

    print_console_report(report)
    if not args.no_save:
        json_path, md_path = save_report(report)
        print(f"\n[SAVED] JSON: {json_path}")
        print(f"[SAVED] MD:   {md_path}")

    all_passed = all(c.get("pass") for c in report.get("checks", {}).values())
    if report.get("hardware_gate") is not None:
        all_passed = all_passed and bool(report["hardware_gate"].get("pass"))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
