"""Secret, credential, and PII/PHI detector + automatic redactor for trace payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SecretMatch:
    secret_type: str
    field_name: str
    redacted_preview: str


@dataclass(frozen=True)
class PiiMatch:
    pii_type: str
    field_name: str
    redacted_preview: str


# Ordered from most specific to most general to prevent partial overlaps.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "PEM_PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{8,8192}?-----END [A-Z0-9 ]*PRIVATE KEY-----"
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
        "AWS_SECRET_ACCESS_KEY",
        re.compile(
            r"(?i)\b(?:aws[_-]?secret[_-]?(?:access[_-]?)?key|secret[_-]?access[_-]?key)\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})['\"]?"
        ),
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

# Contextual AWS Secret Access Key (40-char base64-like token appearing near AWS indicators).
_AWS_CONTEXT_RE = re.compile(r"(?i)(?:\baws\b|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|secret_access_key|aws_secret)")
_AWS_SECRET_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9/+=])([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])")

_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_CC_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:(?:4\d{3}|5[1-5]\d{2}|6(?:011|5\d{2}))(?:[\s-]?\d{4}){3}|3[47]\d{2}[\s-]?\d{6}[\s-]?\d{5}|(?:4\d{12}(?:\d{3})?|5[1-5]\d{14}|3[47]\d{13}|6(?:011|5\d{2})\d{12}))(?!\d)"
)
_EMAIL_RE = re.compile(r"(?<![:/\w])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"
)
_DB_URI_RE = SECRET_PATTERNS[11][1]


def luhn_valid(number: str) -> bool:
    """Return True if the digits in number pass the Luhn checksum (13-19 digits)."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _looks_like_aws_secret(token: str) -> bool:
    """Heuristic filter for contextual 40-char AWS secret access keys (high character-class diversity)."""
    if len(token) != 40:
        return False
    # Exclude pure hex hashes (e.g. git SHA-1)
    if all(c in "0123456789abcdefABCDEF" for c in token):
        return False
    has_upper = any("A" <= c <= "Z" for c in token)
    has_lower = any("a" <= c <= "z" for c in token)
    has_digit_or_sym = any(c.isdigit() or c in "/+=" for c in token)
    return has_upper and has_lower and has_digit_or_sym


def _scrub_secrets_only(text: str) -> str:
    has_aws_context = bool(_AWS_CONTEXT_RE.search(text))
    scrubbed = text
    for secret_type, pattern in SECRET_PATTERNS:
        if secret_type == "DATABASE_URI_CREDENTIAL":
            scrubbed = pattern.sub(f"[REDACTED:{secret_type}]", scrubbed)
        elif secret_type == "BEARER_TOKEN":
            scrubbed = pattern.sub(f"Bearer [REDACTED:{secret_type}]", scrubbed)
        elif secret_type in ("GENERIC_API_SECRET", "AWS_SECRET_ACCESS_KEY"):
            def _mask_group1(m: re.Match[str], st: str = secret_type) -> str:
                full = m.group(0)
                val = m.group(1)
                return full.replace(val, f"[REDACTED:{st}]")
            scrubbed = pattern.sub(_mask_group1, scrubbed)
        else:
            scrubbed = pattern.sub(f"[REDACTED:{secret_type}]", scrubbed)

    # Contextual AWS secret access key redaction when AWS markers exist in the text
    if has_aws_context or _AWS_CONTEXT_RE.search(scrubbed):
        def _mask_ctx_aws(m: re.Match[str]) -> str:
            tok = m.group(1)
            return "[REDACTED:AWS_SECRET_ACCESS_KEY]" if _looks_like_aws_secret(tok) else tok
        scrubbed = _AWS_SECRET_CANDIDATE_RE.sub(_mask_ctx_aws, scrubbed)
    return scrubbed


def scrub_pii(text: str | None) -> str:
    """Replace detected PII/PHI (SSN, Luhn-valid credit cards, emails, phone numbers) with [REDACTED:<TYPE>]."""
    if not text:
        return ""
    scrubbed = _SSN_RE.sub("[REDACTED:SSN]", text)

    def _mask_cc(m: re.Match[str]) -> str:
        raw = m.group(0)
        return "[REDACTED:CREDIT_CARD]" if luhn_valid(raw) else raw

    scrubbed = _CC_CANDIDATE_RE.sub(_mask_cc, scrubbed)
    scrubbed = _EMAIL_RE.sub("[REDACTED:EMAIL_ADDRESS]", scrubbed)
    scrubbed = _PHONE_RE.sub("[REDACTED:PHONE_NUMBER]", scrubbed)
    return scrubbed


def scrub_text(text: str | None, *, redact_pii: bool = True) -> str:
    """Replace all detected secrets (and PII/PHI by default) in text with [REDACTED:<TYPE>] markers."""
    if not text:
        return ""
    scrubbed = _scrub_secrets_only(text)
    if redact_pii:
        scrubbed = scrub_pii(scrubbed)
    return scrubbed


def scrub_value(value: Any, *, redact_pii: bool = True) -> Any:
    """Recursively scrub secrets and PII/PHI from nested dicts, lists, and strings."""
    if isinstance(value, str):
        return scrub_text(value, redact_pii=redact_pii)
    if isinstance(value, list):
        return [scrub_value(v, redact_pii=redact_pii) for v in value]
    if isinstance(value, tuple):
        return tuple(scrub_value(v, redact_pii=redact_pii) for v in value)
    if isinstance(value, dict):
        return {k: scrub_value(v, redact_pii=redact_pii) for k, v in value.items()}
    return value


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

    if _AWS_CONTEXT_RE.search(text):
        for m in _AWS_SECRET_CANDIDATE_RE.finditer(text):
            tok = m.group(1)
            if not _looks_like_aws_secret(tok):
                continue
            start, end = m.span(1)
            if any(s <= start and end <= e for s, e in seen_spans):
                continue
            seen_spans.append((start, end))
            ctx_start = max(0, start - 24)
            ctx_end = min(len(text), end + 24)
            raw_window = text[ctx_start:ctx_end].replace("\n", " ").replace("\r", " ")
            safe_preview = scrub_text(raw_window).strip()
            matches.append(
                SecretMatch(
                    secret_type="AWS_SECRET_ACCESS_KEY",
                    field_name=field_name,
                    redacted_preview=safe_preview,
                )
            )
    return matches


def find_pii(text: str | None, field_name: str = "payload") -> list[PiiMatch]:
    """Find PII/PHI (SSN, Luhn-valid credit cards, emails, phone numbers) with redacted-only previews."""
    if not text:
        return []
    matches: list[PiiMatch] = []
    # Exclude database URI credentials so user:pass@host isn't double-reported as an email
    db_spans = [m.span() for m in _DB_URI_RE.finditer(text)]
    seen_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
        return any(not (end <= s or start >= e) for s, e in spans)

    def _record(pii_type: str, start: int, end: int) -> None:
        if _overlaps(start, end, seen_spans):
            return
        seen_spans.append((start, end))
        ctx_start = max(0, start - 24)
        ctx_end = min(len(text), end + 24)
        raw_window = text[ctx_start:ctx_end].replace("\n", " ").replace("\r", " ")
        safe_preview = scrub_text(raw_window).strip()
        matches.append(PiiMatch(pii_type=pii_type, field_name=field_name, redacted_preview=safe_preview))

    for m in _SSN_RE.finditer(text):
        _record("SSN", *m.span())

    for m in _CC_CANDIDATE_RE.finditer(text):
        if luhn_valid(m.group(0)):
            _record("CREDIT_CARD", *m.span())

    for m in _EMAIL_RE.finditer(text):
        if not _overlaps(*m.span(), db_spans):
            _record("EMAIL_ADDRESS", *m.span())

    for m in _PHONE_RE.finditer(text):
        _record("PHONE_NUMBER", *m.span())

    return matches
