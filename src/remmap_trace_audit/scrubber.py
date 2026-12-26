"""Secret and credential detector + automatic redactor for trace payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SecretMatch:
    secret_type: str
    field_name: str
    redacted_preview: str


# Ordered from most specific to most general to prevent partial overlaps.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "PEM_PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{10,4096}?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    (
        "ANTHROPIC_KEY",
        re.compile(r"\bsk-ant-(?:api03-)?[A-Za-z0-9_\-]{20,}\b"),
    ),
    (
        "OPENAI_KEY",
        re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}\b"),
    ),
    (
        "XAI_KEY",
        re.compile(r"\bxai-[A-Za-z0-9_\-]{20,}\b"),
    ),
    (
        "AWS_ACCESS_KEY",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "GITHUB_TOKEN",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    ),
    (
        "GOOGLE_API_KEY",
        re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ),
    (
        "SLACK_TOKEN",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
    ),
    (
        "STRIPE_KEY",
        re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
    ),
    (
        "JWT_TOKEN",
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    ),
    (
        "DATABASE_URI_CREDENTIAL",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]+:[^\s@/]{4,}@[^\s/]+"
        ),
    ),
    (
        "BEARER_TOKEN",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-\.=]{20,}\b"),
    ),
    (
        "GENERIC_API_SECRET",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.\+/=]{16,})['\"]?"
        ),
    ),
]


def scrub_text(text: str | None) -> str:
    """Replace all detected secrets in text with [REDACTED:<TYPE>] markers."""
    if not text:
        return ""
    scrubbed = text
    for secret_type, pattern in SECRET_PATTERNS:
        if secret_type == "DATABASE_URI_CREDENTIAL":
            scrubbed = pattern.sub(f"[REDACTED:{secret_type}]", scrubbed)
        elif secret_type == "BEARER_TOKEN":
            scrubbed = pattern.sub(f"Bearer [REDACTED:{secret_type}]", scrubbed)
        elif secret_type == "GENERIC_API_SECRET":
            def _mask_generic(m: re.Match[str]) -> str:
                full = m.group(0)
                val = m.group(1)
                return full.replace(val, f"[REDACTED:{secret_type}]")
            scrubbed = pattern.sub(_mask_generic, scrubbed)
        else:
            scrubbed = pattern.sub(f"[REDACTED:{secret_type}]", scrubbed)
    return scrubbed


def find_secrets(text: str | None, field_name: str = "payload") -> list[SecretMatch]:
    """Find secrets in text and return redacted-only previews (never raw secrets)."""
    if not text:
        return []
    matches: list[SecretMatch] = []
    seen_spans: list[tuple[int, int]] = []
    for secret_type, pattern in SECRET_PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(s <= start and end <= e for s, e in seen_spans):
                continue
            seen_spans.append((start, end))
            ctx_start = max(0, start - 24)
            ctx_end = min(len(text), end + 24)
            raw_window = text[ctx_start:ctx_end].replace("\n", " ").replace("\r", " ")
            safe_preview = scrub_text(raw_window).strip()
            matches.append(
                SecretMatch(
                    secret_type=secret_type,
                    field_name=field_name,
                    redacted_preview=safe_preview,
                )
            )
    return matches
