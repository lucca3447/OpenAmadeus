"""Incremental sentence splitter for streaming LLM output (v0.2.2+).

Feeds on raw token deltas and yields ("directive", raw_tag) once (the leading
<!--emotion:...--> tag), ("thought", text) for internal reasoning blocks, and
("sentence", text) / ("ja", text) per speakable unit, keeping all internal
reasoning 100% isolated from spoken text.
"""
import re
from typing import List, Optional, Tuple

MAX_THINKING_CHARS = 12_000
_THINK_TAGS = ("think", "thought", "reasoning", "reflection", "internal", "scratchpad")

_COMMENT = re.compile(r"(?is)<!--[\s\S]*?-->")
_JA_TAG = re.compile(r"(?is)<!--\s*ja\s*:\s*([\s\S]*?)\s*-->")
_JA_OR_EMO_COMMENT = re.compile(r"(?is)<!--\s*(?:ja|emotion)\s*:")
_JA_OR_EMO_COMMENT_CLOSED = re.compile(r"(?is)<!--\s*(?:ja|emotion)\s*:[\s\S]*?-->")
_CODE_FENCE = re.compile(r"```[\s\S]*?```")
_CODE_FENCE_OR_TAIL = re.compile(r"```[\s\S]*?(?:```|$)")
_LEAKED_CALL_CLOSED = re.compile(r"(?is)<call:[^\s{<>]+\s*\{[\s\S]*?\}\s*(?:>|(?:</call>))")
_LEAKED_CALL_OR_TAIL = re.compile(r"(?is)<call:[\s\S]*?(?:\}\s*(?:>|(?:</call>))?|$)")
_THINK = re.compile(r"(?is)<(think|thought|reasoning|reflection|internal|scratchpad)(?:\s[^>]*)?>([\s\S]*?)</\1\s*>")
_THINK_OPEN_TAG = re.compile(r"(?is)<(think|thought|reasoning|reflection|internal|scratchpad)(?:\s[^>]*)?>")
_THINK_CLOSE_TAG = re.compile(r"(?is)</(?:think|thought|reasoning|reflection|internal|scratchpad)\s*>")
_THINK_UNCLOSED = re.compile(r"(?is)<(think|thought|reasoning|reflection|internal|scratchpad)(?:\s[^>]*)?>[\s\S]*$")
_THINK_OPENER = re.compile(r"(?is)<(?:think|thought|reasoning|reflection|internal|scratchpad)(?:\s|>|$)")
_NATIVE_THINK_CHANNEL = re.compile(r"(?is)<\|channel>\s*thought\b([\s\S]*?)<channel\|>")
_NATIVE_THINK_CHANNEL_OPEN = re.compile(r"(?is)<\|channel>\s*thought\b")
_NATIVE_THINK_PIPE = re.compile(r"(?is)<\|thought\|>([\s\S]*?)<\|/thought\|>")
_NATIVE_THINK_PIPE_OPEN = re.compile(r"(?is)<\|thought\|>")
_PLAIN_THOUGHT_START = re.compile(
    r"(?is)^\s*(?:"
    r"thought[ \t]*\r?\n"
    r"|\*{0,2}(?:thinking(?:\s+process)?|thought(?:\s+process)?|reasoning|racioc[íi]nio|pensamento|思考过程|推理过程)\s*:\*{0,2}[ \t]*\r?\n?"
    r"|\[(?:SUBTEXTO INTERNO|PRIVATE SUBTEXT BEAT|内部サブテキスト|私密潜台词)\]\s*:[ \t]*"
    r")"
)
_PLAIN_THOUGHT_PARTIAL_PREFIXES = (
    "thought",
    "thinking",
    "**thinking",
    "**thought",
    "reasoning",
    "**reasoning",
    "raciocínio",
    "raciocinio",
    "**raciocínio",
    "**raciocinio",
    "pensamento",
    "**pensamento",
    "[subtexto interno]",
    "[private subtext beat]",
    "[内部サブテキスト]",
    "[私密潜台词]",
    "思考过程",
    "推理过程",
)
_PLAIN_SCRATCHPAD_PARA_RE = re.compile(
    r"(?i)^\s*(?:"
    r"\d+[\.)]\s+|[-*•]\s+"
    r"|the user\b|according to\b|i need to\b|i should\b|let me\b|let's\b|first,\s"
    r"|here is (?:my|the)\b|to respond\b|in this interaction\b|analysis:|plan:|step \d+"
    r"|o usu[áa]rio\b|devo responder\b|preciso responder\b|vou responder\b"
    r"|用户想要|用户要求|根据指令|思考过程|推理过程"
    r")"
)
_EMO_OPEN = re.compile(r"(?is)<!--\s*emotion\s*:")
_NON_THINK_OPENERS = ("<!--", "```", "<call:")
_THINK_OPENERS = tuple(f"<{tag}" for tag in _THINK_TAGS) + ("<|channel>", "<|thought|>")
_OPENERS = _NON_THINK_OPENERS + _THINK_OPENERS
_BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*(?=\s)|[。！？]+[\"')\]」』]*|\n")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9faf]")
_ABBREV = {"dr", "dra", "sr", "sra", "prof", "ex", "etc", "vs", "ph", "st"}
FIRST_MIN_CHARS = 12
NEXT_MIN_CHARS = 25

_SINGLE_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_TITLE_PUNCT_OR_DIGIT_RE = re.compile(r"[\d:;/@#&+=()]")
_LOWERCASE_ONLY_STAGE_RE = re.compile(
    r"^(?:pausa|sil[eê]ncio|sorriso|risos|risada|silence|sigh|smile|laugh|blush|"
    r"chuckle|giggle|smirk|grin|frown|pout|scoff|huff|shrug|nod|wink|blink|stare|"
    r"glance|cough|yawn|sip|mutter|whisper|pause)$"
)
_STAGE_ACTION_RE = re.compile(
    r"^(?:"
    r"sorri(?:ndo|r)?|suspir(?:a|ando|o)|cora(?:ndo)?|ri(?:ndo|adinha)?|"
    r"d[aá]\s+(?:uma\s+risad|um\s+sorriso|de\s+ombros)|"
    r"cruz(?:a|ando)\s+os\s+bra[çc]os|desvi(?:a|ando)\s+o\s+olhar|"
    r"revir(?:a|ando)\s+os\s+olhos|balan[çc](?:a|ando)\s+a\s+cabe[çc]a|"
    r"inclin(?:a|ando)\s+a\s+cabe[çc]a|co[çc](?:a|ando)\s+a\s+cabe[çc]a|"
    r"franz(?:e|indo)\s+a\s+testa|"
    r"fic(?:a|ando)\s+(?:pensativ[oa]|quiet[oa]|corad[oa]|envergonhad[oa]|brav[oa]|irritad[oa]|emburrad[oa]|surpres[oa]|triste|confus[oa])|"
    r"olh(?:a|ando)\s+(?:para|pro|pra|de\s+lado|fixamente)|"
    r"acen(?:a|ando)|pisc(?:a|ando)|buf(?:a|ando)|pigarrei(?:a|ando)|bocej(?:a|ando)|"
    r"tom(?:a|ando)\s+um\s+gole|beb(?:e|endo)\s+(?:caf[eé]|um\s+gole|[aá]gua)|"
    r"murmur(?:a|ando)|sussurr(?:a|ando)|encar(?:a|ando)|"
    r"sighs|sighing|smiles|smiling|blushes|blushing|laughs|laughing|"
    r"chuckles|chuckling|giggles|giggling|smirks|smirking|grins|grinning|"
    r"frowns|frowning|pouts|pouting|scoffs|scoffing|huffs|huffing|"
    r"shrugs|shrugging|nods|nodding|winks|winking|blinks|blinking|"
    r"stares|staring|glances|glancing|"
    r"looks?\s+(?:away|up|down|aside)|rolls?\s+(?:her\s+|my\s+)?eyes|"
    r"cross(?:es|ing)\s+(?:her\s+|my\s+)?arms|tilts?\s+(?:her\s+|my\s+)?head|"
    r"shakes?\s+(?:her\s+|my\s+)?head|clears?\s+(?:her\s+|my\s+)?throat|"
    r"coughs|coughing|yawns|yawning|sips|sipping|takes?\s+a\s+sip|"
    r"mutters|muttering|whispers|whispering|pauses|pausing|"
    r"微笑む|笑う|ため息|照れる|うなずく|首をかしげる|視線を逸らす|腕を組む|目をそらす|沈黙"
    r")(?:\b|$)",
    re.IGNORECASE,
)


def is_stage_direction(inner: str) -> bool:
    """Returns True only for roleplay stage actions (*sorri*, *sighs softly*), never italicized titles (*Hollow Knight*, *Steins;Gate*)."""
    trimmed = (inner or "").strip()
    if not trimmed or len(trimmed) > 56 or _TITLE_PUNCT_OR_DIGIT_RE.search(trimmed):
        return False
    words = trimmed.split()
    if len(words) >= 2 and any(w[0].isupper() for w in words[1:] if w):
        return False
    return bool(_LOWERCASE_ONLY_STAGE_RE.match(trimmed) or _STAGE_ACTION_RE.match(trimmed))


def strip_italic_stage_directions(text: str, *, unwrap_other: bool = True) -> str:
    """Removes *stage actions* while preserving italicized titles and emphasis."""
    def _replace(match: re.Match) -> str:
        inner = match.group(1)
        if is_stage_direction(inner):
            return ""
        return inner if unwrap_other else match.group(0)

    return _SINGLE_ITALIC_RE.sub(_replace, text)


def _split_plain_thought_fallback(body: str) -> Tuple[str, str]:
    """Splits a plain-text thought block without <!--emotion:...--> into (thought, visible_fallback)."""
    trimmed = (body or "").strip()
    if not trimmed:
        return "", ""
    paras = [p.strip() for p in re.split(r"\r?\n[ \t]*\r?\n+", trimmed) if p.strip()]
    if len(paras) >= 2 and not _PLAIN_SCRATCHPAD_PARA_RE.match(paras[-1]):
        return "\n\n".join(paras[:-1]).strip(), paras[-1]
    return trimmed, ""


def _split_unclosed_think_at_emotion(body: str) -> Tuple[str, str]:
    """Recovers visible dialogue when an unclosed <think>/<internal> precedes <!--emotion:...-->."""
    emo_m = _EMO_OPEN.search(body or "")
    if not emo_m:
        return body or "", ""
    return (body or "")[: emo_m.start()], (body or "")[emo_m.start() :]


def _maybe_hold_plain_thought_prefix(buf: str) -> bool:
    """Returns True while an initial turn buffer could still complete an anchored plain-text thought prefix."""
    stripped = buf.lstrip()
    if not stripped or len(stripped) > 28 or "\n" in stripped:
        return False
    low = stripped.lower()
    if low == "thought":
        return True
    return any(p.startswith(low) for p in _PLAIN_THOUGHT_PARTIAL_PREFIXES)


def strip_thinking_blocks(raw_text: Optional[str], *, strip_plain_preamble: bool = True) -> str:
    """Removes XML, native Gemini/Gemma token, and anchored plain-text thinking blocks without touching dialogue."""
    if not raw_text:
        return ""
    text = _NATIVE_THINK_CHANNEL.sub("", raw_text)
    text = _NATIVE_THINK_PIPE.sub("", text)
    text = _THINK.sub("", text)

    # Recover visible dialogue if an unclosed <think>/<internal> precedes <!--emotion:...-->
    unclosed_m = _THINK_UNCLOSED.search(text)
    if unclosed_m:
        open_m = _THINK_OPEN_TAG.match(text, unclosed_m.start())
        tail = text[open_m.end() :] if open_m else ""
        _, recovered = _split_unclosed_think_at_emotion(tail)
        text = text[: unclosed_m.start()] + recovered

    # Strip unclosed native channel/pipe thought tails
    for pat in (_NATIVE_THINK_CHANNEL_OPEN, _NATIVE_THINK_PIPE_OPEN):
        nm = pat.search(text)
        if nm:
            _, recovered = _split_unclosed_think_at_emotion(text[nm.end() :])
            text = text[: nm.start()] + recovered

    # Strip orphan closing thinking tag near the start of the turn (e.g. "plan...</thought><!--emotion:...-->")
    close_m = _THINK_CLOSE_TAG.search(text)
    if close_m and not _EMO_OPEN.search(text[: close_m.start()]):
        text = text[close_m.end() :]

    # Strip anchored plain-text thought preamble at turn start
    if strip_plain_preamble:
        plain_m = _PLAIN_THOUGHT_START.match(text)
        if plain_m:
            rest = text[plain_m.end() :]
            boundary = _JA_OR_EMO_COMMENT.search(rest)
            if boundary:
                text = rest[boundary.start() :]
            else:
                _, visible = _split_plain_thought_fallback(rest)
                text = visible

    return text


def extract_thinking_text(raw_text: Optional[str], max_chars: int = MAX_THINKING_CHARS) -> Optional[str]:
    """Extracts internal thinking blocks joined by blank lines, capped at max_chars."""
    if not raw_text:
        return None
    parts: List[str] = []
    remaining = max_chars

    def _add(body: str) -> None:
        nonlocal remaining
        clean = (body or "").strip()
        if clean and remaining > 0:
            piece = clean[:remaining]
            parts.append(piece)
            remaining -= len(piece)

    for m in _NATIVE_THINK_CHANNEL.finditer(raw_text):
        _add(m.group(1) or "")
    for m in _NATIVE_THINK_PIPE.finditer(raw_text):
        _add(m.group(1) or "")

    pos = 0
    for m in _THINK.finditer(raw_text):
        pos = m.end()
        _add(m.group(2) or "")
    tail_m = _THINK_UNCLOSED.search(raw_text, pos)
    if tail_m and remaining > 0:
        open_m = _THINK_OPEN_TAG.match(raw_text, tail_m.start())
        body = raw_text[open_m.end() :] if open_m else ""
        thought_part, _ = _split_unclosed_think_at_emotion(body)
        _add(thought_part)

    plain_m = _PLAIN_THOUGHT_START.match(raw_text)
    if plain_m and remaining > 0:
        rest = raw_text[plain_m.end() :]
        boundary = _JA_OR_EMO_COMMENT.search(rest)
        if boundary:
            _add(rest[: boundary.start()])
        else:
            thought_part, _ = _split_plain_thought_fallback(rest)
            _add(thought_part)

    joined = "\n\n".join(parts).strip()
    return joined[:max_chars].strip() or None


def extract_ja_tts(raw_text: str) -> str:
    """Extracts and joins all inline <!--ja:...--> voice lines outside thinking blocks."""
    visible = strip_thinking_blocks(raw_text or "")
    parts = [m.group(1).strip() for m in _JA_TAG.finditer(visible) if m.group(1).strip()]
    return " ".join(parts)


_JA_BOUNDARY = re.compile(r'[^。！？]+(?:[。！？]+[\'\")\]」』]*|$)')


def split_ja_sentences(text: str) -> List[str]:
    """Splits a Japanese passage into individual sentences based on punctuation."""
    if not text:
        return []
    parts = [m.group(0).strip() for m in _JA_BOUNDARY.finditer(text) if m.group(0).strip()]
    return parts if parts else [text.strip()]


def _hold_from(buf: str, final: bool = False, openers: Tuple[str, ...] = _OPENERS) -> int:
    """Index where the earliest unfinished opener (or partial prefix of one) starts, else len(buf)."""
    low = buf.lower()
    earliest = len(buf)
    for op in openers:
        i = low.find(op[0])
        while i != -1 and i < earliest:
            tail = low[i:]
            if op == "<!--":
                closed = "-->" in tail
            elif op == "```":
                closed = "```" in tail[3:]
            else:
                closed = False
            if not closed:
                if op in _THINK_OPENERS:
                    matches_full = tail.startswith(op) and (
                        len(tail) == len(op) or tail[len(op)] in (">", " ", "\t", "\r", "\n")
                    )
                    matches_partial = not final and op.startswith(tail)
                else:
                    matches_full = tail.startswith(op)
                    matches_partial = not final and op.startswith(tail)
                if matches_full or matches_partial:
                    earliest = i
                    break
            i = low.find(op[0], i + 1)
    return earliest


def _hold_think_close(buf: str, tag: str) -> int:
    """Index of a trailing partial closing tag like '</thi', '<chan', or '<|/tho', else len(buf)."""
    idx = buf.rfind("<")
    if idx == -1:
        return len(buf)
    tail = buf[idx:].lower()
    if tag == "__channel__":
        return idx if "<channel|>".startswith(tail) else len(buf)
    if tag == "__pipe__":
        return idx if "<|/thought|>".startswith(tail) else len(buf)
    close_prefix = f"</{tag}"
    if close_prefix.startswith(tail):
        return idx
    if tail.startswith(close_prefix) and tail[len(close_prefix) :].strip() == "":
        return idx
    return len(buf)


def _strip_non_think_blocks_before(buf: str, limit: int) -> str:
    """Strips closed code fences and leaked tool calls starting before `limit`."""
    prefix = _CODE_FENCE.sub("", buf[:limit])
    prefix = _LEAKED_CALL_CLOSED.sub("", prefix)
    return prefix + buf[limit:]


class SentenceStream:
    def __init__(self) -> None:
        self._buf = ""
        self._pending = ""
        self._emitted = 0
        self._ja_mode = False
        self._ja_expected = 1
        self._in_think_tag: Optional[str] = None
        self._in_plain_thought: bool = False
        self._plain_thought_buf: str = ""
        self._turn_started_visible: bool = False
        self._thinking_chars = 0
        self._thinking_started = False
        self._need_think_sep = False
        self.directive = ""

    def _is_abbrev(self, text: str, end: int) -> bool:
        m = re.search(r"([A-Za-zÀ-ÿ]+)\.$", text[:end])
        return bool(m) and m.group(1).lower() in _ABBREV

    def _emit_thought(self, text: str, out: List[Tuple[str, str]]) -> None:
        if not text or self._thinking_chars >= MAX_THINKING_CHARS:
            return
        chunk = text
        if not self._thinking_started:
            chunk = chunk.lstrip("\r\n")
            if not chunk or not chunk.strip():
                return
            self._thinking_started = True
        elif self._need_think_sep:
            chunk = chunk.lstrip("\r\n")
            if not chunk or not chunk.strip():
                return
            chunk = "\n\n" + chunk
            self._need_think_sep = False
        remaining = MAX_THINKING_CHARS - self._thinking_chars
        if remaining <= 0:
            return
        piece = chunk[:remaining]
        if piece:
            self._thinking_chars += len(piece)
            out.append(("thought", piece))

    def _drain_pending(self, out: List[Tuple[str, str]], final: bool = False) -> None:
        while True:
            prev_pending = self._pending
            prev_ja_mode = self._ja_mode
            # Extract any leading completed comments before looking for the next sentence boundary
            while True:
                cm = _COMMENT.match(self._pending.lstrip())
                if not cm:
                    break
                raw_c = cm.group(0)
                if re.search(r"emotion\s*:", raw_c, re.I):
                    self.directive = raw_c
                    out.append(("directive", self.directive))
                else:
                    jm = _JA_TAG.match(raw_c)
                    if jm and jm.group(1).strip():
                        self._ja_mode = True
                        self._ja_expected = max(1, len(split_ja_sentences(jm.group(1).strip())))
                        out.append(("ja", jm.group(1).strip()))
                self._pending = self._pending.lstrip()[cm.end() :]

            if self._ja_mode:
                nxt_tag = _JA_OR_EMO_COMMENT_CLOSED.search(self._pending)
                comment_spans = [cm.span() for cm in _COMMENT.finditer(self._pending)]
                bnds = [
                    b for b in _BOUNDARY.finditer(self._pending)
                    if not self._is_abbrev(self._pending, b.end())
                    and not any(cs <= b.start() < ce for cs, ce in comment_spans)
                ]
                bnd = bnds[self._ja_expected - 1] if len(bnds) >= self._ja_expected else None
                if nxt_tag and (
                    not bnd
                    or nxt_tag.start() <= bnd.end()
                    or not self._pending[bnd.end() : nxt_tag.start()].strip()
                ):
                    piece = self._pending[: nxt_tag.start()].strip()
                    self._pending = self._pending[nxt_tag.start() :]
                    self._ja_mode = False
                elif bnd:
                    cand = self._pending[: bnd.end()].strip()
                    cleaned_cand = self._clean(cand)
                    has_cjk = bool(_CJK_RE.search(cleaned_cand))
                    threshold = (6 if has_cjk else FIRST_MIN_CHARS) if self._emitted == 0 else (10 if has_cjk else NEXT_MIN_CHARS)
                    if len(cleaned_cand) < threshold:
                        if nxt_tag:
                            piece = self._pending[: nxt_tag.start()].strip()
                            self._pending = self._pending[nxt_tag.start() :]
                            self._ja_mode = False
                        else:
                            break
                    else:
                        piece = cand
                        self._pending = self._pending[bnd.end() :]
                        self._ja_mode = False
                else:
                    break
            else:
                # Find next sentence boundary outside any inline <!-- ... --> comments
                comment_spans = [cm.span() for cm in _COMMENT.finditer(self._pending)]
                nxt_tag = _JA_OR_EMO_COMMENT_CLOSED.search(self._pending)
                m = next(
                    (
                        b for b in _BOUNDARY.finditer(self._pending)
                        if not self._is_abbrev(self._pending, b.end())
                        and not any(cs <= b.start() < ce for cs, ce in comment_spans)
                    ),
                    None,
                )
                if not m:
                    if nxt_tag and self._pending[: nxt_tag.start()].strip():
                        piece = self._pending[: nxt_tag.start()].strip()
                        self._pending = self._pending[nxt_tag.start() :]
                    else:
                        break
                elif nxt_tag and nxt_tag.start() < m.start():
                    piece = self._pending[: nxt_tag.start()].strip()
                    self._pending = self._pending[nxt_tag.start() :]
                else:
                    piece = self._pending[: m.end()].strip()
                    cleaned_piece = self._clean(piece)
                    has_cjk = bool(_CJK_RE.search(cleaned_piece))
                    threshold = (6 if has_cjk else FIRST_MIN_CHARS) if self._emitted == 0 else (10 if has_cjk else NEXT_MIN_CHARS)
                    if len(cleaned_piece) < threshold:
                        if nxt_tag and not self._pending[m.end() : nxt_tag.start()].strip():
                            piece = self._pending[: nxt_tag.start()].strip()
                            self._pending = self._pending[nxt_tag.start() :]
                        else:
                            nxt = next(
                                (
                                    b for b in _BOUNDARY.finditer(self._pending, m.end())
                                    if not self._is_abbrev(self._pending, b.end())
                                    and not any(cs <= b.start() < ce for cs, ce in comment_spans)
                                    and (not nxt_tag or b.end() <= nxt_tag.start())
                                ),
                                None,
                            )
                            if not nxt:
                                if nxt_tag:
                                    piece = self._pending[: nxt_tag.start()].strip()
                                    self._pending = self._pending[nxt_tag.start() :]
                                else:
                                    break
                            else:
                                piece = self._pending[: nxt.end()].strip()
                                self._pending = self._pending[nxt.end() :]
                    else:
                        self._pending = self._pending[m.end() :]
            for cm in _COMMENT.finditer(piece):
                if re.search(r"emotion\s*:", cm.group(0), re.I):
                    self.directive = cm.group(0)
                    out.append(("directive", self.directive))
                else:
                    jm = _JA_TAG.match(cm.group(0))
                    if jm and jm.group(1).strip():
                        out.append(("ja", jm.group(1).strip()))
            sentence = self._clean(piece)
            if sentence:
                self._emitted += 1
                out.append(("sentence", sentence))
            # Hard progress guard: never spin forever if a malformed tag leaves state unchanged
            if self._pending == prev_pending and self._ja_mode == prev_ja_mode:
                break
        if final:
            for cm in _COMMENT.finditer(self._pending):
                if re.search(r"emotion\s*:", cm.group(0), re.I):
                    self.directive = cm.group(0)
                    out.append(("directive", self.directive))
                else:
                    jm = _JA_TAG.match(cm.group(0))
                    if jm and jm.group(1).strip():
                        out.append(("ja", jm.group(1).strip()))
            tail = self._clean(self._pending)
            self._pending = ""
            if tail:
                self._emitted += 1
                out.append(("sentence", tail))

    def _emit_opening_directive(self, text: str, out: List[Tuple[str, str]]) -> str:
        if self.directive or self._pending.strip():
            return text
        think_m = _THINK_OPENER.search(text)
        think_pos = think_m.start() if think_m else len(text)
        for m in list(_COMMENT.finditer(text)):
            if m.start() < think_pos and not text[: m.start()].strip() and re.search(r"emotion\s*:", m.group(0), re.I):
                self.directive = m.group(0)
                out.append(("directive", self.directive))
                return text[: m.start()] + text[m.end() :]
        return text

    def _drain(self, final: bool) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        while self._buf or (final and self._in_plain_thought):
            if self._in_plain_thought:
                self._plain_thought_buf += self._buf
                self._buf = ""
                boundary = _JA_OR_EMO_COMMENT.search(self._plain_thought_buf)
                if boundary:
                    self._emit_thought(self._plain_thought_buf[: boundary.start()], out)
                    self._buf = self._plain_thought_buf[boundary.start() :]
                    self._plain_thought_buf = ""
                    self._in_plain_thought = False
                    if self._thinking_started:
                        self._need_think_sep = True
                    continue
                if final:
                    thought_part, visible_fallback = _split_plain_thought_fallback(self._plain_thought_buf)
                    self._plain_thought_buf = ""
                    self._in_plain_thought = False
                    if thought_part:
                        self._emit_thought(thought_part, out)
                    if visible_fallback:
                        self._buf = visible_fallback
                        continue
                break

            if self._in_think_tag:
                if self._in_think_tag == "__channel__":
                    close_m = re.search(r"(?is)<channel\|>", self._buf)
                elif self._in_think_tag == "__pipe__":
                    close_m = re.search(r"(?is)<\|/thought\|>", self._buf)
                else:
                    close_m = re.search(rf"(?is)</{re.escape(self._in_think_tag)}\s*>", self._buf)
                if close_m:
                    self._emit_thought(self._buf[: close_m.start()], out)
                    self._buf = self._buf[close_m.end() :]
                    self._in_think_tag = None
                    if self._thinking_started:
                        self._need_think_sep = True
                    continue
                if final:
                    thought_part, recovered = _split_unclosed_think_at_emotion(self._buf)
                    self._emit_thought(thought_part, out)
                    self._in_think_tag = None
                    if recovered:
                        self._buf = recovered
                        if self._thinking_started:
                            self._need_think_sep = True
                        continue
                    self._buf = ""
                    break
                hold = _hold_think_close(self._buf, self._in_think_tag)
                if hold > 0:
                    # Keep tail if an unclosed <!--emotion:...--> might appear before flush
                    emo_in_hold = _EMO_OPEN.search(self._buf[:hold])
                    if emo_in_hold:
                        if emo_in_hold.start() > 0:
                            self._emit_thought(self._buf[: emo_in_hold.start()], out)
                            self._buf = self._buf[emo_in_hold.start() :]
                        break
                    self._emit_thought(self._buf[:hold], out)
                    self._buf = self._buf[hold:]
                break

            # Anchored plain-text thought preamble ONLY at the very start of the turn
            if not self._turn_started_visible and not self.directive and self._emitted == 0 and not self._pending.strip():
                plain_m = _PLAIN_THOUGHT_START.match(self._buf)
                if plain_m:
                    self._in_plain_thought = True
                    self._plain_thought_buf = self._buf[plain_m.end() :]
                    self._buf = ""
                    continue
                if not final and _maybe_hold_plain_thought_prefix(self._buf):
                    break

            # Detect earliest XML or native Gemini/Gemma thinking opener
            think_m = _THINK_OPEN_TAG.search(self._buf)
            chan_m = _NATIVE_THINK_CHANNEL_OPEN.search(self._buf)
            pipe_m = _NATIVE_THINK_PIPE_OPEN.search(self._buf)
            earliest_open = None
            earliest_tag = None
            for cand_m, cand_tag in (
                (think_m, think_m.group(1).lower() if think_m else None),
                (chan_m, "__channel__"),
                (pipe_m, "__pipe__"),
            ):
                if cand_m and (earliest_open is None or cand_m.start() < earliest_open.start()):
                    earliest_open = cand_m
                    earliest_tag = cand_tag

            if earliest_open and earliest_tag:
                # If a closed code fence or leaked call encloses or precedes earliest_open, strip it first.
                fence_m = _CODE_FENCE.search(self._buf)
                if fence_m and fence_m.start() < earliest_open.start():
                    self._buf = self._buf[: fence_m.start()] + self._buf[fence_m.end() :]
                    continue
                call_m = _LEAKED_CALL_CLOSED.search(self._buf)
                if call_m and call_m.start() < earliest_open.start():
                    self._buf = self._buf[: call_m.start()] + self._buf[call_m.end() :]
                    continue

                pre = self._buf[: earliest_open.start()]
                cut_pre = _hold_from(pre, final=final, openers=_NON_THINK_OPENERS)
                if cut_pre < len(pre):
                    ready = self._emit_opening_directive(pre[:cut_pre], out)
                    if ready.strip():
                        self._turn_started_visible = True
                    self._pending += ready
                    self._drain_pending(out, final=False)
                    self._buf = "" if final else self._buf[cut_pre:]
                    break

                pre = _strip_non_think_blocks_before(pre, len(pre))
                pre = self._emit_opening_directive(pre, out)
                if pre:
                    if pre.strip():
                        self._turn_started_visible = True
                    self._pending += pre
                    self._drain_pending(out, final=False)
                self._in_think_tag = earliest_tag
                self._buf = self._buf[earliest_open.end() :]
                continue

            # Recover from orphan closing tag (e.g. "plan...</thought><!--emotion:...-->") before any spoken sentence
            if self._emitted == 0 and not self.directive:
                orphan_m = _THINK_CLOSE_TAG.search(self._buf)
                if orphan_m and not _EMO_OPEN.search(self._buf[: orphan_m.start()]):
                    pre_thought = (self._pending + self._buf[: orphan_m.start()]).strip()
                    self._pending = ""
                    if pre_thought:
                        self._emit_thought(pre_thought, out)
                    self._buf = self._buf[orphan_m.end() :]
                    continue

            self._buf = _CODE_FENCE.sub("", self._buf)
            self._buf = _LEAKED_CALL_CLOSED.sub("", self._buf)
            self._buf = self._emit_opening_directive(self._buf, out)
            cut = _hold_from(self._buf, final=final)  # also at the end: an unclosed opener is reasoning/metadata, never speech
            ready, self._buf = self._buf[:cut], self._buf[cut:]
            if ready.strip():
                self._turn_started_visible = True
            self._pending += ready
            break

        self._drain_pending(out, final=final)
        return out

    @staticmethod
    def _clean(text: str) -> str:
        text = strip_thinking_blocks(text, strip_plain_preamble=False)
        text = _COMMENT.sub("", text)
        text = _CODE_FENCE_OR_TAIL.sub("", text)
        text = _LEAKED_CALL_OR_TAIL.sub("", text)
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = strip_italic_stage_directions(text, unwrap_other=True)
        return re.sub(r"\s+", " ", text).strip()

    def feed(self, delta: str) -> List[Tuple[str, str]]:
        self._buf += delta
        return self._drain(final=False)

    def flush(self) -> List[Tuple[str, str]]:
        return self._drain(final=True)
