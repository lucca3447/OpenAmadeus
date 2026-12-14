"""Incremental sentence splitter for streaming LLM output (v0.2.2).

Feeds on raw token deltas and yields ("directive", raw_tag) once (the leading
<!--emotion:...--> tag) and ("sentence", text) per speakable sentence, hiding every
<!-- ... --> comment and thinking block from the spoken text.
"""
import re
from typing import List, Tuple

_COMMENT = re.compile(r"(?is)<!--[\s\S]*?-->")
_JA_TAG = re.compile(r"(?is)<!--\s*ja\s*:\s*([\s\S]*?)\s*-->")
_JA_OR_EMO_COMMENT = re.compile(r"(?is)<!--\s*(?:ja|emotion)\s*:")
_CODE_FENCE = re.compile(r"```[\s\S]*?```")
_CODE_FENCE_OR_TAIL = re.compile(r"```[\s\S]*?(?:```|$)")
_LEAKED_CALL_CLOSED = re.compile(r"(?is)<call:[^\s{<>]+\s*\{[\s\S]*?\}\s*(?:>|(?:</call>))")
_LEAKED_CALL_OR_TAIL = re.compile(r"(?is)<call:[\s\S]*?(?:\}\s*(?:>|(?:</call>))?|$)")
_THINK = re.compile(r"(?is)<(think|thought|reasoning|reflection|internal|scratchpad)>.*?</\1>")
_THINK_OPENER = re.compile(r"(?is)<(?:think|thought|reasoning|reflection|internal|scratchpad)\b")
_OPENERS = ("<!--", "```", "<call:", "<think", "<thought", "<reasoning", "<reflection", "<internal", "<scratchpad")
_BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*(?=\s)|[。！？]+[\"')\]」』]*|\n")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9faf]")
_ABBREV = {"dr", "dra", "sr", "sra", "prof", "ex", "etc", "vs", "ph", "st"}
FIRST_MIN_CHARS = 12
NEXT_MIN_CHARS = 25


def extract_ja_tts(raw_text: str) -> str:
    """Extracts and joins all inline <!--ja:...--> voice lines from an LLM reply."""
    parts = [m.group(1).strip() for m in _JA_TAG.finditer(raw_text or "") if m.group(1).strip()]
    return " ".join(parts)


_JA_BOUNDARY = re.compile(r'[^。！？]+(?:[。！？]+[\'\")\]」』]*|$)')


def split_ja_sentences(text: str) -> List[str]:
    """Splits a Japanese passage into individual sentences based on punctuation."""
    if not text:
        return []
    parts = [m.group(0).strip() for m in _JA_BOUNDARY.finditer(text) if m.group(0).strip()]
    return parts if parts else [text.strip()]


def _hold_from(buf: str, final: bool = False) -> int:
    """Index where the earliest unfinished opener (or partial prefix of one) starts, else len(buf)."""
    low = buf.lower()
    earliest = len(buf)
    for op in _OPENERS:
        i = low.rfind(op[0])
        while i != -1:
            tail = low[i:]
            if op == "<!--":
                closed = "-->" in tail
            elif op == "```":
                closed = "```" in tail[3:]
            else:
                closed = False
            if not closed and (tail.startswith(op) or (not final and op.startswith(tail))):
                if i < earliest:
                    earliest = i
                break
            i = low.rfind(op[0], 0, i)
    return earliest


class SentenceStream:
    def __init__(self) -> None:
        self._buf = ""
        self._pending = ""
        self._emitted = 0
        self._ja_mode = False
        self._ja_expected = 1
        self.directive = ""

    def _is_abbrev(self, text: str, end: int) -> bool:
        m = re.search(r"([A-Za-zÀ-ÿ]+)\.$", text[:end])
        return bool(m) and m.group(1).lower() in _ABBREV

    def _drain(self, final: bool) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        self._buf = _THINK.sub("", self._buf)
        self._buf = _CODE_FENCE.sub("", self._buf)
        self._buf = _LEAKED_CALL_CLOSED.sub("", self._buf)
        # Emit the opening directive as soon as it closes (before sentence 1 finishes streaming)
        if not self.directive and not self._pending.strip():
            think_m = _THINK_OPENER.search(self._buf)
            think_pos = think_m.start() if think_m else len(self._buf)
            for m in list(_COMMENT.finditer(self._buf)):
                if m.start() < think_pos and not self._buf[: m.start()].strip() and re.search(r"emotion\s*:", m.group(0), re.I):
                    self.directive = m.group(0)
                    out.append(("directive", self.directive))
                    self._buf = self._buf[: m.start()] + self._buf[m.end() :]
                    break

        cut = _hold_from(self._buf, final=final)  # also at the end: an unclosed opener is reasoning/metadata, never speech
        ready, self._buf = self._buf[:cut], self._buf[cut:]
        self._pending += ready

        while True:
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
                nxt_tag = _JA_OR_EMO_COMMENT.search(self._pending)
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
                nxt_tag = _JA_OR_EMO_COMMENT.search(self._pending)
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
        return out

    @staticmethod
    def _clean(text: str) -> str:
        text = _COMMENT.sub("", text)
        text = _CODE_FENCE_OR_TAIL.sub("", text)
        text = _LEAKED_CALL_OR_TAIL.sub("", text)
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"\*[^*]+\*", "", text)
        return re.sub(r"\s+", " ", text).strip()

    def feed(self, delta: str) -> List[Tuple[str, str]]:
        self._buf += delta
        return self._drain(final=False)

    def flush(self) -> List[Tuple[str, str]]:
        return self._drain(final=True)
