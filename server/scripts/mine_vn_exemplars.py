#!/usr/bin/env python3
"""Mines clean, anti-cliché, persona-scoped dialogue exemplars from sc3tools VN script dumps.

Supports Committee of Zero sc3tools .txt outputs placed in:
  - server/training/vn_scripts/sg0/  (Steins;Gate 0 -> amadeus_kurisu)
  - server/training/vn_scripts/sg1/  (Steins;Gate   -> makise_kurisu)

Outputs local gitignored JSONL files automatically picked up by lifespan.py:
  - server/training/exemplars_amadeus_kurisu_local.jsonl
  - server/training/exemplars_makise_kurisu_local.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
SERVER_DIR = SCRIPT_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.llm.prompts import classify_turn_intent

_SC3_NAME_LINE_RE = re.compile(r"\[name\](.*?)\[line\](.*)", re.IGNORECASE)
_COLON_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_\-\.\s\u3040-\u9faf]{1,36}?)\s*[:：]\s*(.+)$")
_SC3_CTRL_RE = re.compile(r"\[[^\]]+\]")
_QUOTE_WRAP_RE = re.compile(r'^[\s"“”「」『』]+|[\s"“”「」『』]+$')
_MULTI_SPACE_RE = re.compile(r"\s+")

_KURISU_SPEAKERS = {
    "kurisu",
    "makise",
    "makise kurisu",
    "amadeus",
    "amadeus kurisu",
    "kurisu (amadeus)",
    "紅莉栖",
    "牧瀬紅莉栖",
    "アマデウス",
    "アマデウス紅莉栖",
}
_AMADEUS_ONLY_SPEAKERS = {
    "amadeus",
    "amadeus kurisu",
    "kurisu (amadeus)",
    "アマデウス",
    "アマデウス紅莉栖",
}
_NOISE_LINE_RE = re.compile(
    r"^(?:\.{2,}|…+|[!?！？]+|uh+|um+|eh+|ah+|hm+|ugh|ngh|gah|huh|what|wait|えっ?|あっ?|うっ?|んっ?)$",
    re.IGNORECASE,
)
_HEAVY_SPOILER_RE = re.compile(
    r"\b(stratfor|durpa|kagari|valkyrie|ww3|world\s+war\s+iii|reeyes|reyes|rounders|moeka\s+shot|dead\s+body|"
    r"initiating\s+file\s+copy|file\s+copy\s+complete|reboot\s+complete|matching\s+voice|top-level\s+administrator|"
    r"save\s+folder|molestation|wanna\s+die|motherfucker|bii+tch|uguisudani|love\s+hotel|underwear|loto\s+six|comima)\b",
    re.IGNORECASE,
)
_PLOT_NOISE_RE = re.compile(
    r"\b(kiryu|moeka|lukako|urushibara|hashida-san|mayushii-san|mayuri-san|yanabayashi|nae-chan|shining\s+finger)\b",
    re.IGNORECASE,
)
_EARLY_SG1_RE = re.compile(r"^SG0[0-3]_", re.IGNORECASE)
_PRIMARY_PARTNERS = {"rintaro", "okabe", "okabe rintaro", "岡部", "倫太郎"}


def clean_sc3_text(raw: str) -> str:
    text = raw or ""
    text = text.replace("[linebreak]", " ").replace("[%p]", " ").replace("[%e]", " ").replace("\\n", " ")
    text = _SC3_CTRL_RE.sub(" ", text)
    text = re.sub(r"<[0-9a-fA-F]{4}>", "", text)
    text = re.sub(r"\{([^{}]{1,40})\}", r"\1", text)
    text = re.sub(r"^[\s\)\]]+(?=[\"'A-Za-z])", "", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    text = _QUOTE_WRAP_RE.sub("", text).strip()
    return text


def _merge_consecutive_turns(turns: List[Tuple[str, str]], max_chars: int = 300) -> List[Tuple[str, str]]:
    """Coalesces up to 3 consecutive short lines by the same speaker into one natural utterance."""
    if not turns:
        return []
    merged: List[Tuple[str, str]] = []
    cur_sp, cur_parts = turns[0][0], [turns[0][1]]
    for sp, line in turns[1:]:
        joined_len = sum(len(p) for p in cur_parts) + len(cur_parts)
        if (
            sp.strip().lower() == cur_sp.strip().lower()
            and len(cur_parts) < 3
            and joined_len + len(line) <= max_chars
        ):
            cur_parts.append(line)
        else:
            merged.append((cur_sp, " ".join(cur_parts)))
            cur_sp, cur_parts = sp, [line]
    merged.append((cur_sp, " ".join(cur_parts)))
    return merged


def parse_script_lines(text: str) -> List[Tuple[str, str]]:
    """Extracts (speaker, dialogue) pairs from sc3tools .txt dumps or plain Speaker: line transcripts."""
    turns: List[Tuple[str, str]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        # Strip optional numeric index prefix like "0012:" or "[0012]"
        line = re.sub(r"^(?:\[\d+\]|\d+\s*:\s*)", "", line).strip()
        m_sc3 = _SC3_NAME_LINE_RE.search(line)
        if m_sc3:
            speaker = clean_sc3_text(m_sc3.group(1))
            dialogue = clean_sc3_text(m_sc3.group(2))
            if speaker and dialogue:
                turns.append((speaker, dialogue))
            continue
        m_colon = _COLON_LINE_RE.match(line)
        if m_colon:
            speaker = clean_sc3_text(m_colon.group(1))
            dialogue = clean_sc3_text(m_colon.group(2))
            if speaker and dialogue:
                turns.append((speaker, dialogue))
    return _merge_consecutive_turns(turns)


def _is_target_speaker(speaker: str, persona_id: str, strict_amadeus_tags: bool) -> bool:
    low = speaker.strip().lower()
    if persona_id == "amadeus_kurisu" and strict_amadeus_tags:
        return low in _AMADEUS_ONLY_SPEAKERS
    return low in _KURISU_SPEAKERS


def _infer_natural_directive(reply: str, intent: str) -> str:
    low = reply.lower()
    if intent == "existential":
        return "<!--emotion:thinking,pose:default,camera:closeup-->"
    if intent == "affection":
        if any(w in low for w in ("thank", "thanks", "glad", "ありがとう", "嬉し")):
            return "<!--emotion:blushing,pose:default,camera:closeup-->"
        return "<!--emotion:look_side,pose:default,camera:closeup-->"
    if intent == "empathy":
        return "<!--emotion:worried,pose:default,camera:closeup-->"
    if intent == "science":
        return "<!--emotion:analytical,pose:crossed_arms,camera:medium-->"
    if any(w in low for w in ("gah!", "aaah", "uwwahh", "ガッ")):
        return "<!--emotion:blushing,pose:default,camera:closeup-->"
    if any(w in low for w in ("joke", "kidding", "haha", "funny", "theory 1", "冗談", "笑")):
        return "<!--emotion:wink,pose:default,camera:closeup-->"
    if intent == "teasing":
        if "?" in reply or "？" in reply:
            return "<!--emotion:wink,pose:crossed_arms,camera:closeup-->"
        return "<!--emotion:annoyed,pose:crossed_arms,camera:medium-->"
    if "?" in reply or "？" in reply:
        return "<!--emotion:thinking,pose:default,camera:closeup-->"
    if any(w in low for w in ("sorry", "sad", "miss", "apolog", "ごめん", "寂し")):
        return "<!--emotion:sad,pose:default,camera:closeup-->"
    return "<!--emotion:smile,pose:default,camera:closeup-->"


def _is_good_pair(user_text: str, reply_text: str) -> bool:
    if len(user_text) < 12 or len(user_text) > 220:
        return False
    if len(reply_text) < 20 or len(reply_text) > 320:
        return False
    if _NOISE_LINE_RE.match(user_text) or _NOISE_LINE_RE.match(reply_text):
        return False
    if _HEAVY_SPOILER_RE.search(user_text) or _HEAVY_SPOILER_RE.search(reply_text):
        return False
    if _PLOT_NOISE_RE.search(user_text) or _PLOT_NOISE_RE.search(reply_text):
        return False
    return True


def _script_priority(path: Path, persona_id: str) -> Tuple[int, str]:
    """Prioritizes bonded mid/late Steins;Gate chapters (SG04-SG11) over early hostile SG00-SG03."""
    if persona_id == "makise_kurisu":
        is_early = 1 if _EARLY_SG1_RE.match(path.name) else 0
        return (is_early, path.name)
    return (0, path.name)


def mine_directory(
    script_dir: Path,
    persona_id: str,
    lang: str = "en",
    max_exemplars: int = 160,
    ja_mirror_dir: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """Mines balanced (user, assistant) dialogue exemplars from all .txt files in script_dir."""
    if not script_dir.is_dir():
        return []

    txt_files = sorted(script_dir.rglob("*.txt"))
    # First scan whether explicit "Amadeus" speaker tags appear in SG0 scripts
    all_parsed: List[Tuple[Path, List[Tuple[str, str]]]] = []
    has_explicit_amadeus = False
    for path in txt_files:
        parsed = parse_script_lines(path.read_text(encoding="utf-8", errors="replace"))
        if parsed:
            all_parsed.append((path, parsed))
            if any(sp.strip().lower() in _AMADEUS_ONLY_SPEAKERS for sp, _ in parsed):
                has_explicit_amadeus = True

    strict_amadeus = persona_id == "amadeus_kurisu" and has_explicit_amadeus
    ja_by_name: Dict[str, List[Tuple[str, str]]] = {}
    if ja_mirror_dir and ja_mirror_dir.is_dir():
        for jpath in sorted(ja_mirror_dir.rglob("*.txt")):
            ja_by_name[jpath.name] = parse_script_lines(jpath.read_text(encoding="utf-8", errors="replace"))

    buckets: Dict[str, List[Tuple[int, Dict[str, object]]]] = defaultdict(list)
    seen_replies = set()
    early_sg1_cap = max(1, int(max_exemplars * 0.15))
    early_sg1_used = 0

    for path, turns in sorted(all_parsed, key=lambda item: _script_priority(item[0], persona_id)):
        ja_turns = ja_by_name.get(path.name)
        is_early_sg1 = persona_id == "makise_kurisu" and bool(_EARLY_SG1_RE.match(path.name))
        for idx in range(1, len(turns)):
            prev_sp, prev_line = turns[idx - 1]
            cur_sp, cur_line = turns[idx]
            if not _is_target_speaker(cur_sp, persona_id, strict_amadeus):
                continue
            if _is_target_speaker(prev_sp, persona_id, False):
                continue
            if not _is_good_pair(prev_line, cur_line):
                continue

            norm_key = cur_line.lower()[:80]
            if norm_key in seen_replies:
                continue
            seen_replies.add(norm_key)

            intent = classify_turn_intent(f"{prev_line} {cur_line}")
            # Avoid misclassifying brief sarcastic "Sorry, I'll try that again" lines as deep empathy
            if intent == "empathy" and "try that again" in cur_line.lower():
                intent = "banter"
            directive = _infer_natural_directive(cur_line, intent)
            asst_payload = f"{directive} {cur_line}"
            if lang != "ja" and ja_turns and idx < len(ja_turns):
                ja_line = ja_turns[idx][1]
                if ja_line and len(ja_line) >= 6:
                    asst_payload = f"{directive} <!--ja:{ja_line}--> {cur_line}"

            partner_rank = 0 if prev_sp.strip().lower() in _PRIMARY_PARTNERS else 1
            priority_rank = (2 if is_early_sg1 else 0) + partner_rank
            buckets[intent].append((
                priority_rank,
                {
                    "persona_id": persona_id,
                    "lang": lang,
                    "intent": intent,
                    "source_script": path.name,
                    "messages": [
                        {"role": "user", "content": prev_line},
                        {"role": "assistant", "content": asst_payload},
                    ],
                },
            ))

    # Sort each bucket so 1-on-1 bonded exchanges always come before early/third-party lines
    sorted_buckets: Dict[str, List[Dict[str, object]]] = {}
    for k, items in buckets.items():
        items.sort(key=lambda pair: pair[0])
        sorted_buckets[k] = [rec for _, rec in items]

    # Round-robin balance across situational intents so one topic never dominates retrieval
    selected: List[Dict[str, object]] = []
    intent_order = ["affection", "existential", "empathy", "science", "banter", "teasing", "casual"]
    for key in sorted(sorted_buckets):
        if key not in intent_order:
            intent_order.append(key)

    cursors = {k: 0 for k in intent_order}
    while len(selected) < max_exemplars:
        added_round = False
        for k in intent_order:
            items = sorted_buckets.get(k) or []
            while cursors[k] < len(items):
                rec = items[cursors[k]]
                cursors[k] += 1
                is_early = persona_id == "makise_kurisu" and bool(_EARLY_SG1_RE.match(str(rec.get("source_script", ""))))
                if is_early and early_sg1_used >= early_sg1_cap:
                    continue
                if is_early:
                    early_sg1_used += 1
                selected.append(rec)
                added_round = True
                break
            if len(selected) >= max_exemplars:
                break
        if not added_round:
            break

    return selected


def write_jsonl(records: List[Dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine Steins;Gate / Steins;Gate 0 VN dialogue exemplars.")
    parser.add_argument(
        "--vn-root",
        type=Path,
        default=SERVER_DIR / "training" / "vn_scripts",
        help="Root folder containing sg0/ and sg1/ extracted .txt scripts.",
    )
    parser.add_argument("--lang", default="en", choices=["en", "ja", "pt"], help="Language of primary extracted .txt scripts.")
    parser.add_argument("--max-per-persona", type=int, default=160, help="Max balanced exemplars per persona.")
    args = parser.parse_args()

    out_dir = SERVER_DIR / "training"
    targets = [
        ("amadeus_kurisu", args.vn_root / "sg0", out_dir / "exemplars_amadeus_kurisu_local.jsonl"),
        ("makise_kurisu", args.vn_root / "sg1", out_dir / "exemplars_makise_kurisu_local.jsonl"),
    ]

    total = 0
    for pid, src_dir, out_file in targets:
        primary_dir = (src_dir / args.lang) if (src_dir / args.lang).is_dir() else src_dir
        ja_dir = (src_dir / "ja") if (args.lang != "ja" and (src_dir / "ja").is_dir()) else None
        records = mine_directory(primary_dir, pid, lang=args.lang, max_exemplars=args.max_per_persona, ja_mirror_dir=ja_dir)
        if records:
            write_jsonl(records, out_file)
            print(f"[{pid}] Mined {len(records)} balanced exemplars -> {out_file}")
            total += len(records)
        else:
            print(f"[{pid}] No matching scripts found in {primary_dir} (skipped).")

    if total == 0:
        print("Place sc3tools-extracted .txt files into server/training/vn_scripts/sg0/ and sg1/ and re-run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
