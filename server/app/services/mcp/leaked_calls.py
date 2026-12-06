"""Recovery and stripping of leaked `<call:...>` text tool-call blocks (Flash-Lite / Gemma)."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from app.services.mcp.mcp_client import MCPRegistry

_LEAKED_CALL_PREFIX_RE = re.compile(r"(?i)<call:(?:default_api:)?([A-Za-z0-9_.-]+)\s*\{")
_LEAKED_KEY_RE = re.compile(r'(?:^|,)\s*("?[A-Za-z_][A-Za-z0-9_]*"?)\s*:')


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Finds the matching '}' for a '{' at open_idx, ignoring braces inside quotes or Gemma <|\"|> delimiters."""
    depth = 0
    in_dq = False
    in_gemma_q = False
    escaped = False
    i = open_idx
    n = len(text)
    while i < n:
        if not in_dq and text.startswith('<|"|>', i):
            in_gemma_q = not in_gemma_q
            i += 5
            continue
        ch = text[i]
        if in_dq:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_dq = False
        elif not in_gemma_q:
            if ch == '"':
                in_dq = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def strip_leaked_text_tool_calls(text: str) -> str:
    """Removes leaked Gemini/Gemma `<call:...>` blocks from assistant text."""
    if not text or "<call:" not in text.lower():
        return text or ""
    out: List[str] = []
    pos = 0
    low = text.lower()
    while True:
        idx = low.find("<call:", pos)
        if idx == -1:
            out.append(text[pos:])
            break
        out.append(text[pos:idx])
        brace_idx = text.find("{", idx)
        if brace_idx == -1:
            break  # unclosed trailing <call:...
        end_brace = _find_matching_brace(text, brace_idx)
        if end_brace == -1:
            break  # truncated <call:...{...
        after = end_brace + 1
        while after < len(text) and text[after].isspace():
            after += 1
        if after < len(text) and text[after] == ">":
            after += 1
        elif low.startswith("</call>", after):
            after += 7
        pos = after
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip()


def _resolve_registered_tool(raw_name: str, registry: MCPRegistry):
    spec = registry.get_tool(raw_name)
    if spec is not None:
        return spec
    if "__" not in raw_name:
        matches = [t for t in registry.list_tools() if t.mcp_name == raw_name]
        if len(matches) == 1:
            return matches[0]
    return None


def _coerce_leaked_arg_value(raw_val: str, prop_schema: Dict[str, Any]) -> Any:
    val = raw_val.strip()
    if val.startswith('<|"|>') and val.endswith('<|"|>') and len(val) >= 10:
        val = val[5:-5]
    elif len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1]
    expected_type = prop_schema.get("type") if isinstance(prop_schema, dict) else None
    if expected_type == "boolean":
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    elif expected_type == "integer":
        try:
            return int(val)
        except ValueError:
            pass
    elif expected_type == "number":
        try:
            return float(val)
        except ValueError:
            pass
    return val


def _parse_leaked_call_args(raw_args_body: str, spec: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    normalized = raw_args_body.replace('<|"|>', '"').strip()
    try:
        parsed = json.loads(normalized)
        if isinstance(parsed, dict):
            return parsed, None
    except json.JSONDecodeError:
        pass

    inner = raw_args_body.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    if not inner:
        return {}, None

    props = (spec.input_schema or {}).get("properties") if getattr(spec, "input_schema", None) else {}
    if not isinstance(props, dict):
        props = {}
    known_keys = set(props.keys())

    candidates = list(_LEAKED_KEY_RE.finditer(inner))
    if known_keys:
        matched = [m for m in candidates if m.group(1).strip('"') in known_keys]
    else:
        matched = candidates

    if not matched:
        return {}, "Could not parse leaked tool call arguments."

    result: Dict[str, Any] = {}
    for idx, m in enumerate(matched):
        key = m.group(1).strip('"')
        val_start = m.end()
        val_end = matched[idx + 1].start() if idx + 1 < len(matched) else len(inner)
        raw_val = inner[val_start:val_end]
        result[key] = _coerce_leaked_arg_value(raw_val, props.get(key) or {})
    return result, None


def extract_leaked_text_tool_calls(text: str, registry: MCPRegistry) -> List[Dict[str, Any]]:
    """Recovers registered tool calls leaked as `<call:default_api:name{...}>` text by Flash-Lite/Gemma."""
    if not text or "<call:" not in text.lower() or not registry.has_tools():
        return []
    out: List[Dict[str, Any]] = []
    pos = 0
    while True:
        m = _LEAKED_CALL_PREFIX_RE.search(text, pos)
        if not m:
            break
        brace_start = m.end() - 1
        brace_end = _find_matching_brace(text, brace_start)
        if brace_end == -1:
            break
        pos = brace_end + 1
        spec = _resolve_registered_tool(m.group(1), registry)
        if spec is None:
            continue
        raw_args = text[brace_start : brace_end + 1]
        args, parse_err = _parse_leaked_call_args(raw_args, spec)
        out.append(
            {
                "id": f"call_leaked_{len(out)}",
                "name": spec.full_name,
                "arguments": args,
                "parse_error": parse_err,
            }
        )
    return out
