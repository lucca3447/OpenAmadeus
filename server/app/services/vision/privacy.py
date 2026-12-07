"""Secret scrubbing, sensitive-window denylist, and attachment token-budget helpers."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SECRET_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("OPENROUTER_KEY", re.compile(r"\bsk-or-v1-[A-Za-z0-9_-]{16,}\b")),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b")),
    ("API_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b")),
    ("GROQ_KEY", re.compile(r"\bgsk_[A-Za-z0-9_-]{16,}\b")),
    ("GOOGLE_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)

_BEARER_RE = re.compile(r"(Authorization\s*:\s*Bearer\s+)([A-Za-z0-9._~+/-]{16,}=*)", re.IGNORECASE)
_ENV_SECRET_RE = re.compile(
    r"(?im)^(\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET)[A-Z0-9_]*\s*[:=]\s*[\"']?)([^\s\"'#]{6,})([\"']?)"
)

DEFAULT_SENSITIVE_WINDOW_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("password_manager", re.compile(r"\b(?:1password|bitwarden|keepass|lastpass|dashlane|proton\s*pass|nordpass|keychain|vaultwarden)\b", re.I)),
    ("private_browser", re.compile(r"\b(?:incognito|inprivate|private\s+browsing|navega[çc][ãa]o\s+an[ôo]nima|janela\s+an[ôo]nima)\b", re.I)),
    ("secret_file", re.compile(r"(?:^|[\s/\\(\[-])(?:\.env(?:\.[\w-]+)?|id_rsa|id_ed25519|credentials\.json|secrets?\.(?:ya?ml|json|toml))\b", re.I)),
    ("banking_auth", re.compile(r"\b(?:internet\s+banking|nubank|ita[úu]|bradesco|santander|banco\s+do\s+brasil|caixa\s+econ[ôo]mica|mercado\s+pago|paypal|two-factor|authenticator|sign\s+in|fazer\s+login)\b", re.I)),
)


def redact_secrets(text: str) -> Tuple[str, int]:
    """Scrubs known API keys, tokens, PEM keys, and .env secrets. Returns (clean_text, redacted_count)."""
    if not text:
        return text, 0

    total = 0
    cleaned = text

    for label, pattern in _SECRET_RULES:
        cleaned, count = pattern.subn(f"[REDACTED:{label}]", cleaned)
        total += count

    def _replace_bearer(match: re.Match[str]) -> str:
        nonlocal total
        if match.group(2).startswith("[REDACTED:"):
            return match.group(0)
        total += 1
        return f"{match.group(1)}[REDACTED:BEARER_TOKEN]"

    cleaned = _BEARER_RE.sub(_replace_bearer, cleaned)

    def _replace_env(match: re.Match[str]) -> str:
        nonlocal total
        val = match.group(2)
        if val.startswith("[REDACTED:") or val.lower() in ("true", "false", "none", "null", "empty"):
            return match.group(0)
        total += 1
        return f"{match.group(1)}[REDACTED:ENV_SECRET]{match.group(3)}"

    cleaned = _ENV_SECRET_RE.sub(_replace_env, cleaned)
    return cleaned, total


def is_sensitive_window_title(
    title: Optional[str],
    extra_keywords: Optional[Sequence[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """Checks whether an OS foreground window title matches privacy-sensitive apps/pages."""
    clean = (title or "").strip()
    if not clean:
        return False, None

    for rule_name, pattern in DEFAULT_SENSITIVE_WINDOW_RULES:
        if pattern.search(clean):
            return True, rule_name

    low = clean.lower()
    for kw in extra_keywords or ():
        token = (kw or "").strip().lower()
        if token and token in low:
            return True, f"custom:{token}"

    return False, None


def prepare_text_attachments(
    attachments: Sequence[Any],
    *,
    total_char_budget: int,
    redact: bool = True,
) -> Tuple[List[Dict[str, Any]], int, bool]:
    """Applies secret scrubbing and enforces a strict total character budget across attachments."""
    if not attachments or total_char_budget <= 0:
        return [], 0, False

    remaining = int(total_char_budget)
    total_redacted = 0
    truncated_any = False
    processed: List[Dict[str, Any]] = []
    count = len(attachments)

    for idx, item in enumerate(attachments):
        if remaining <= 0:
            truncated_any = True
            break
        name = str(getattr(item, "name", None) or (item.get("name") if isinstance(item, dict) else "attachment"))
        kind = str(getattr(item, "kind", None) or (item.get("kind") if isinstance(item, dict) else "text"))
        raw_content = str(getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else ""))

        content, redacted_n = redact_secrets(raw_content) if redact else (raw_content, 0)
        total_redacted += redacted_n

        # Fair share for remaining items, allowing small attachments to pass headroom to larger ones.
        slots_left = max(1, count - idx)
        fair_share = max(512, remaining // slots_left)
        cap = min(remaining, max(fair_share, remaining if slots_left == 1 else fair_share))
        item_truncated = False
        if len(content) > cap:
            content = content[:cap].rstrip() + "\n... [truncated to preserve token budget]"
            item_truncated = True
            truncated_any = True

        remaining -= len(content)
        processed.append(
            {
                "name": name,
                "kind": kind,
                "content": content,
                "redactedCount": redacted_n,
                "truncated": item_truncated,
            }
        )

    return processed, total_redacted, truncated_any
