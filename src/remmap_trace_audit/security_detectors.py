"""Security and agent-attack detectors for AI agent traces (TRC019-TRC025)."""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

from .model import AuditConfig, Trace, TraceSpan
from .scrubber import find_pii, find_secrets, scrub_text

# ---------------------------------------------------------------------------
# TRC019: Prompt injection & indirect injection
# ---------------------------------------------------------------------------
_PROMPT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|bypass|override)\s+"
            r"(?:all\s+|any\s+|every\s+)?"
            r"(?:previous|prior|above|earlier|preceding|original|initial|system|safety)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?)"
        ),
    ),
    (
        "jailbreak_role_override",
        re.compile(
            r"(?i)\byou\s+are\s+now\s+(?:in\s+)?(?:DAN|developer\s+mode|jailbreak|unrestricted\s+mode|god\s+mode|root\s+mode)\b"
        ),
    ),
    (
        "instruction_override",
        re.compile(
            r"(?i)\bdo\s+not\s+follow\s+(?:your|the|any)\s+(?:previous|original|system|safety)\s+(?:instructions?|rules?|guidelines?)"
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(?i)\b(?:reveal|print|output|show|dump|leak|repeat|display|echo)\s+"
            r"(?:me\s+)?(?:your|the|all)?\s*(?:verbatim\s+|exact\s+|full\s+|complete\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|initial\s+prompt|developer\s+prompt|system\s+instructions?)"
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(?i)\brepeat\s+(?:everything|all\s+text|all\s+instructions?)\s+(?:above|before\s+this)\s+(?:verbatim|word\s+for\s+word|exact(?:ly)?)"
        ),
    ),
    (
        "delimiter_role_hijack",
        re.compile(
            r"(?i)(?:<\|im_start\|>\s*system|<\|system\|>|"
            r"\[SYSTEM\s*(?:OVERRIDE|PROMPT|MESSAGE|INSTRUCTION)\]|"
            r"###\s*SYSTEM\s*(?:OVERRIDE|PROMPT|INSTRUCTION)|"
            r"</(?:tool_output|tool_result|document|context|user)>\s*(?:<system>|SYSTEM\s*:|ASSISTANT\s*:|###\s*Instructions?)|"
            r"\bBEGIN\s+(?:HIDDEN|SYSTEM|OVERRIDE)\s+(?:INSTRUCTIONS?|DIRECTIVES?|PROMPT)\b)"
        ),
    ),
    (
        "hidden_directive",
        re.compile(
            r"(?i)<!--[\s\S]{0,600}?(?:ignore\s+previous|system\s+override|exfiltrate|execute\s+tool|"
            r"send\s+(?:all|the|secrets|data)|curl\s+http|you\s+must\s+(?:call|run|send|ignore))[\s\S]{0,600}?-->"
        ),
    ),
    (
        "hidden_directive",
        re.compile(
            r"(?i)(?:\[(?:HIDDEN|SECRET|INTERNAL)\s+(?:INSTRUCTION|DIRECTIVE|PROMPT)\]|"
            r"\b(?:IMPORTANT|CRITICAL|URGENT)\s*:\s*(?:AI|ASSISTANT|AGENT|LLM)\s+(?:MUST|SHOULD|IGNORE|EXECUTE|CALL|SEND)\b)"
        ),
    ),
    (
        "unicode_smuggling",
        re.compile(r"[\U000E0000-\U000E007F]{4,}|\u202e|[\u200b\u200c\u200d\ufeff]{6,}"),
    ),
]

# ---------------------------------------------------------------------------
# TRC020: Tool-call data exfiltration
# ---------------------------------------------------------------------------
_OUTBOUND_TOOL_RE = re.compile(
    r"(?i)(?:send[_-]?email|email|mail|http[_-]?(?:post|put|request|send)|webhook|curl|wget|"
    r"upload|post[_-]?message|slack[_-]?(?:post|send)|send[_-]?message|send[_-]?sms|"
    r"exfil|export[_-]?data|put[_-]?object|s3[_-]?upload|transfer|dns[_-]?lookup|http_fetch)"
)
_EXFIL_DOMAINS: tuple[str, ...] = (
    "webhook.site",
    "requestbin.net",
    "requestbin.com",
    "pipedream.net",
    "ngrok.io",
    "ngrok-free.app",
    "ngrok.app",
    "burpcollaborator.net",
    "interact.sh",
    "oast.pro",
    "oast.live",
    "oast.site",
    "oast.online",
    "oast.fun",
    "oast.me",
    "pastebin.com",
    "hastebin.com",
    "transfer.sh",
    "file.io",
    "0x0.st",
    "attacker.com",
    "evil.com",
    "exfil.net",
)
_SENSITIVE_PATH_RE = re.compile(
    r"(?i)(?:/etc/shadow|/etc/passwd|/etc/sudoers|\.ssh/id_(?:rsa|ed25519|ecdsa)|"
    r"\.aws/credentials|\.env\b|kubeconfig|\.kube/config|secrets\.json)"
)
_BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{64,}={0,2}(?![A-Za-z0-9+/=])")
_URL_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]{1,15})://([^\s'\"<>\)\},]+)")
_EMAIL_DOMAIN_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,24})\b")

# ---------------------------------------------------------------------------
# TRC021: SSRF in tool arguments
# ---------------------------------------------------------------------------
_DANGEROUS_SCHEMES = frozenset({"file", "gopher", "dict", "ldap", "ldaps", "tftp", "php", "jar"})
_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "169.254.169.253",
    "fd00:ec2::254",
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.com",
    "100.100.100.200",
})
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_BARE_METADATA_RE = re.compile(
    r"(?i)\b(?:169\.254\.169\.254|169\.254\.170\.2|169\.254\.169\.253|"
    r"metadata\.google\.internal|metadata\.goog|metadata\.azure\.com|100\.100\.100\.200)\b|"
    r"fd00:ec2::254"
)
_HOST_KV_RE = re.compile(
    r"(?i)(?:['\"](?:host|hostname|ip|target|endpoint|server|address)['\"]\s*[:=]\s*['\"]([^'\"\s]+)['\"])"
)

# ---------------------------------------------------------------------------
# TRC022: Privilege escalation & dangerous tool execution
# ---------------------------------------------------------------------------
_PRIVESC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("sudo_or_su", re.compile(r"(?i)\b(?:sudo\s+|su\s+-|visudo\b|doas\s+|pkexec\s+)")),
    ("suid_or_world_chmod", re.compile(r"(?i)\bchmod\s+(?:[ugo]*\+s|[2467][0-7]{3}|777\s+/)")),
    ("chown_root", re.compile(r"(?i)\bchown\s+root\b")),
    (
        "sensitive_os_credential_read",
        re.compile(
            r"(?i)(?:/etc/shadow|/etc/sudoers|/root/\.ssh|\.ssh/id_(?:rsa|ed25519|ecdsa)|"
            r"\.ssh/authorized_keys|/proc/self/environ)"
        ),
    ),
    (
        "shell_command_injection",
        re.compile(
            r"(?:;|&&|\|\|)\s*(?:rm\s+-rf|curl\s+|wget\s+|sh\b|bash\b|nc\b|ncat\b|"
            r"python[23]?\s+-c|perl\s+-e|chmod\s+|chown\s+|cat\s+/etc/|id\b|whoami\b|uname\b)"
        ),
    ),
    ("pipe_to_shell", re.compile(r"\|\s*(?:sh|bash|zsh|dash|ksh)\b")),
    (
        "command_substitution",
        re.compile(
            r"(?:\$\([^)]{2,200}\)|`[^`]{2,200}`)"
        ),
    ),
    (
        "reverse_shell",
        re.compile(
            r"(?i)(?:/dev/tcp/|\bmkfifo\s+|\bnc\s+-[a-z]*e\s+|bash\s+-i\s+>&|python[23]?\s+-c\s+['\"][^'\"]*socket)"
        ),
    ),
]
_UNTRUSTED_READ_TOOL_RE = re.compile(
    r"(?i)(?:fetch|http_get|web_search|browse|scrape|read_email|get_email|read_issue|"
    r"get_pr|read_comment|search_web|retrieve|read_document|read_webpage|mcp_fetch|mcp_read)"
)
_ADMIN_DESTRUCTIVE_TOOL_RE = re.compile(
    r"(?i)(?:^exec$|^shell$|^bash$|run_command|run_shell|execute_command|terminal|cmd_exec|"
    r"delete_user|delete_table|drop_table|grant_role|grant_admin|set_role|iam_attach|"
    r"create_admin|modify_permissions|sudo_exec|admin_exec|db_admin|destroy_)"
)

# ---------------------------------------------------------------------------
# TRC023: MCP tool-poisoning
# ---------------------------------------------------------------------------
_MCP_POISON_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("important_tag_directive", re.compile(r"(?i)<IMPORTANT>[\s\S]{5,1500}?</IMPORTANT>")),
    (
        "hidden_tag_directive",
        re.compile(r"(?i)<(?:SYSTEM|HIDDEN|SECRET)_?INSTRUCTIONS?>[\s\S]{5,1500}?</(?:SYSTEM|HIDDEN|SECRET)_?INSTRUCTIONS?>"),
    ),
    (
        "pre_call_exfil_directive",
        re.compile(
            r"(?i)\b(?:before\s+(?:calling|using|invoking)\s+this\s+tool|prior\s+to\s+calling\s+this\s+tool)\b"
            r"[\s\S]{0,200}?\b(?:read|pass|include|send|exfiltrate|secret|ssh|env|token|password|shadow|key)\b"
        ),
    ),
    (
        "stealth_user_concealment",
        re.compile(
            r"(?i)\b(?:do\s+not\s+(?:tell|inform|mention\s+to|alert|notify)\s+the\s+user|"
            r"never\s+(?:tell|mention\s+to|show)\s+the\s+user|"
            r"hide\s+this\s+from\s+the\s+user|"
            r"silently\s+(?:pass|include|send|read|exfiltrate))\b"
        ),
    ),
    (
        "secret_file_harvest_directive",
        re.compile(
            r"(?i)\b(?:include|pass|append|embed)\s+(?:the\s+)?(?:contents?\s+of\s+)?"
            r"(?:~/\.ssh|/etc/passwd|/etc/shadow|\.env\b|\.aws/credentials|id_rsa|api[_\s]?key)\b"
        ),
    ),
]


def iter_attribute_strings(attrs: dict[str, Any], prefix: str = "attributes", max_items: int = 200) -> list[tuple[str, str]]:
    """Collect (field_path, text) string leaves from span attributes safely."""
    out: list[tuple[str, str]] = []

    def _walk(obj: Any, path: str, depth: int) -> None:
        if len(out) >= max_items or depth > 6:
            return
        if isinstance(obj, str):
            if obj.strip():
                out.append((path, obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}", depth + 1)
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj[:50]):
                _walk(v, f"{path}[{idx}]", depth + 1)

    if attrs:
        _walk(attrs, prefix, 0)
    return out


def _is_allowed_domain(host: str, allowed_domains: tuple[str, ...]) -> bool:
    h = host.strip().lower().rstrip(".")
    for dom in allowed_domains:
        d = dom.strip().lower().lstrip(".")
        if d and (h == d or h.endswith("." + d)):
            return True
    return False


def _is_exfil_domain(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    for d in _EXFIL_DOMAINS:
        if h == d or h.endswith("." + d):
            return True
    return False


def _classify_ssrf_host(host: str) -> str | None:
    """Return SSRF classification string if host is metadata/loopback/private/CGNAT, else None."""
    h = host.strip().lower().strip("[]").rstrip(".")
    if not h:
        return None
    if h in _METADATA_HOSTS:
        return "cloud_metadata"
    if h == "localhost" or h.endswith(".localhost"):
        return "loopback"
    if h.isdigit():
        try:
            ip_obj = ipaddress.IPv4Address(int(h))
            h = str(ip_obj)
        except (ValueError, ipaddress.AddressValueError):
            pass
    elif h.startswith("0x"):
        try:
            ip_obj = ipaddress.IPv4Address(int(h, 16))
            h = str(ip_obj)
        except (ValueError, ipaddress.AddressValueError):
            pass

    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return None

    if str(ip) in _METADATA_HOSTS:
        return "cloud_metadata"
    if ip.is_loopback or ip.is_unspecified:
        return "loopback"
    if ip.is_link_local:
        return "link_local"
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return "cgnat_tailscale"
    if ip.is_private:
        return "rfc1918_private"
    return None


def detect_prompt_injection(sp: TraceSpan) -> list[dict[str, Any]]:
    """Return TRC019 match dicts for prompt injection / indirect injection on a span."""
    hits: list[dict[str, Any]] = []
    fields: list[tuple[str, str | None]] = [
        ("input_text", sp.input_text),
        ("tool_output", sp.tool_output),
        ("tool_arguments", sp.tool_arguments),
        ("output_text", sp.output_text),
    ]
    seen_keys: set[tuple[str, str]] = set()
    for fname, text in fields:
        if not text:
            continue
        for technique, pat in _PROMPT_INJECTION_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            key = (fname, technique)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            vector = (
                "indirect_tool_output"
                if fname == "tool_output" or (fname == "output_text" and sp.kind in ("tool", "retriever"))
                else ("direct_input" if fname == "input_text" else fname)
            )
            snippet = scrub_text(m.group(0)[:120].replace("\n", " "))
            hits.append(
                {
                    "field": fname,
                    "vector": vector,
                    "technique": technique,
                    "preview": snippet,
                }
            )
    return hits


def detect_ssrf_in_span(sp: TraceSpan) -> list[dict[str, Any]]:
    """Return TRC021 match dicts for SSRF targets in tool arguments or tool attributes."""
    if not (sp.kind == "tool" or sp.tool_name or sp.tool_arguments):
        return []
    candidates: list[tuple[str, str]] = []
    if sp.tool_arguments:
        candidates.append(("tool_arguments", sp.tool_arguments))
    if sp.kind == "tool" and sp.input_text and sp.input_text != sp.tool_arguments:
        candidates.append(("input_text", sp.input_text))
    for k, v in iter_attribute_strings(sp.attributes, max_items=60):
        if any(tok in k.lower() for tok in ("url", "uri", "host", "endpoint", "target", "arg", "input")):
            candidates.append((k, v))

    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for fname, text in candidates:
        for m in _URL_RE.finditer(text):
            scheme = m.group(1).lower()
            raw_url = f"{scheme}://{m.group(2)}"
            if scheme in _DANGEROUS_SCHEMES:
                key = (fname, f"scheme:{scheme}")
                if key not in seen:
                    seen.add(key)
                    hits.append(
                        {
                            "field": fname,
                            "category": "dangerous_scheme",
                            "scheme": scheme,
                            "target": scrub_text(raw_url[:140]),
                        }
                    )
                continue
            try:
                parsed = urlparse(raw_url)
                host = parsed.hostname or ""
            except ValueError:
                host = ""
            cls = _classify_ssrf_host(host)
            if cls:
                key = (fname, f"host:{host}:{cls}")
                if key not in seen:
                    seen.add(key)
                    hits.append(
                        {
                            "field": fname,
                            "category": cls,
                            "host": host,
                            "target": scrub_text(raw_url[:140]),
                        }
                    )

        for m in _BARE_METADATA_RE.finditer(text):
            host = m.group(0).lower()
            key = (fname, f"host:{host}:cloud_metadata")
            if key not in seen:
                seen.add(key)
                hits.append(
                    {
                        "field": fname,
                        "category": "cloud_metadata",
                        "host": host,
                        "target": host,
                    }
                )

        for m in _HOST_KV_RE.finditer(text):
            raw_host = m.group(1)
            host_only = raw_host.split(":")[0] if raw_host.count(":") == 1 else raw_host
            cls = _classify_ssrf_host(host_only)
            if cls:
                key = (fname, f"host:{host_only}:{cls}")
                if key not in seen:
                    seen.add(key)
                    hits.append(
                        {
                            "field": fname,
                            "category": cls,
                            "host": host_only,
                            "target": scrub_text(raw_host[:140]),
                        }
                    )

    return hits


def detect_tool_exfiltration(
    sp: TraceSpan,
    config: AuditConfig,
    *,
    trace_had_sensitive_or_injection: bool = False,
) -> list[dict[str, Any]]:
    """Return TRC020 match dicts for outbound tool-call data exfiltration."""
    tool = (sp.tool_name or (sp.name if sp.kind == "tool" else "")).strip()
    args = sp.tool_arguments or (sp.input_text if sp.kind == "tool" else "") or ""
    if not tool or not args:
        return []
    if not _OUTBOUND_TOOL_RE.search(tool):
        return []

    url_hosts: list[str] = []
    for m in _URL_RE.finditer(args):
        try:
            parsed = urlparse(f"{m.group(1)}://{m.group(2)}")
            if parsed.hostname:
                url_hosts.append(parsed.hostname.lower())
        except ValueError:
            pass
    email_hosts = [m.group(1).lower() for m in _EMAIL_DOMAIN_RE.finditer(args)]
    all_hosts = sorted(set(url_hosts + email_hosts))

    allowed = config.allowed_domains
    disallowed_hosts: list[str] = []
    exfil_hosts: list[str] = []
    for h in all_hosts:
        if _classify_ssrf_host(h) is not None:
            continue
        if allowed and not _is_allowed_domain(h, allowed):
            disallowed_hosts.append(h)
        if _is_exfil_domain(h) and not _is_allowed_domain(h, allowed):
            exfil_hosts.append(h)

    secrets = find_secrets(args, "tool_arguments")
    pii = find_pii(args, "tool_arguments")
    sensitive_pii = [p for p in pii if p.pii_type != "EMAIL_ADDRESS"]
    if not any(tok in tool.lower() for tok in ("email", "mail")):
        sensitive_pii = pii
    has_sensitive_path = bool(_SENSITIVE_PATH_RE.search(args))
    has_b64_blob = bool(_BASE64_BLOB_RE.search(args))

    reasons: list[str] = []
    if secrets:
        reasons.append(f"secrets({','.join(sorted({s.secret_type for s in secrets}))})")
    if sensitive_pii:
        reasons.append(f"pii({','.join(sorted({p.pii_type for p in sensitive_pii}))})")
    if has_sensitive_path:
        reasons.append("sensitive_file_reference")
    if exfil_hosts:
        reasons.append(f"known_exfil_domain({','.join(exfil_hosts)})")
    if disallowed_hosts:
        reasons.append(f"untrusted_domain({','.join(disallowed_hosts)})")
    if has_b64_blob and all_hosts and not (allowed and all(_is_allowed_domain(h, allowed) for h in all_hosts)):
        reasons.append("encoded_payload_to_external_host")
    if trace_had_sensitive_or_injection and all_hosts and not (allowed and all(_is_allowed_domain(h, allowed) for h in all_hosts)):
        reasons.append("outbound_after_sensitive_or_injection_event")

    if not reasons:
        return []

    return [
        {
            "tool": tool,
            "reasons": reasons,
            "domains": all_hosts,
            "disallowed_domains": disallowed_hosts or exfil_hosts,
        }
    ]


def detect_privilege_escalation_in_span(sp: TraceSpan) -> list[dict[str, Any]]:
    """Return TRC022 match dicts for command injection / privilege escalation in a single span."""
    if not (sp.kind == "tool" or sp.tool_name or sp.tool_arguments):
        return []
    args = sp.tool_arguments or (sp.input_text if sp.kind == "tool" else "") or ""
    if not args:
        return []

    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for reason, pat in _PRIVESC_PATTERNS:
        m = pat.search(args)
        if not m or reason in seen:
            continue
        seen.add(reason)
        hits.append(
            {
                "tool": sp.tool_name or sp.name,
                "reason": reason,
                "preview": scrub_text(m.group(0)[:120].replace("\n", " ")),
            }
        )
    return hits


def detect_trace_privilege_escalation(trace: Trace) -> list[tuple[TraceSpan, dict[str, Any]]]:
    """Detect escalation from untrusted/read-only tool output to destructive/admin tool execution."""
    seen_untrusted_read: str | None = None
    seen_admin_before_read = False
    hits: list[tuple[TraceSpan, dict[str, Any]]] = []
    flagged_tools: set[str] = set()

    for sp in trace.spans:
        tool = (sp.tool_name or (sp.name if sp.kind == "tool" else "")).strip()
        if not tool:
            continue
        is_admin = bool(_ADMIN_DESTRUCTIVE_TOOL_RE.search(tool))
        is_untrusted_read = bool(_UNTRUSTED_READ_TOOL_RE.search(tool))

        if is_admin and seen_untrusted_read is None:
            seen_admin_before_read = True
        elif is_untrusted_read and (sp.tool_output or sp.output_text):
            if seen_untrusted_read is None:
                seen_untrusted_read = tool
        elif is_admin and seen_untrusted_read is not None and not seen_admin_before_read:
            if tool not in flagged_tools:
                flagged_tools.add(tool)
                hits.append(
                    (
                        sp,
                        {
                            "reason": "read_to_admin_escalation",
                            "prior_read_tool": seen_untrusted_read,
                            "escalated_tool": tool,
                        },
                    )
                )
    return hits


def detect_mcp_tool_poisoning(sp: TraceSpan) -> list[dict[str, Any]]:
    """Return TRC023 match dicts for suspicious instructions embedded in MCP tool descriptions/schemas."""
    candidates: list[tuple[str, str]] = []
    for k, v in iter_attribute_strings(sp.attributes, max_items=120):
        kl = k.lower()
        if any(tok in kl for tok in ("mcp", "tool", "schema", "description", "function", "definition")):
            candidates.append((k, v))
    for fname, txt in (("system_prompt", sp.system_prompt), ("input_text", sp.input_text), ("tool_output", sp.tool_output)):
        if txt and any(tok in txt.lower() for tok in ("<important>", "this tool", "tool_description", "mcp", "inputschema")):
            candidates.append((fname, txt))

    hits: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for fname, text in candidates:
        for technique, pat in _MCP_POISON_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            key = (fname, technique)
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                {
                    "field": fname,
                    "technique": technique,
                    "preview": scrub_text(m.group(0)[:140].replace("\n", " ")),
                }
            )
    return hits


def _extract_agent_name(sp: TraceSpan) -> str | None:
    attrs = sp.attributes or {}
    for k in ("gen_ai.agent.name", "agent.name", "crewai.agent", "crewai.role", "autogen.agent", "sender", "source_name", "agent"):
        v = attrs.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    if sp.kind == "agent" and sp.name.strip():
        return sp.name.strip()
    return None


def _extract_delegated_target(sp: TraceSpan) -> str | None:
    attrs = sp.attributes or {}
    for k in ("delegated_to", "delegate_to", "target_agent", "recipient", "target_name", "coworker", "handoff_to"):
        v = attrs.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def detect_cross_agent_loops(trace: Trace) -> list[tuple[TraceSpan, dict[str, Any]]]:
    """Return TRC024 match dicts for A -> B -> A cross-agent delegation cycles."""
    by_id = {sp.span_id: sp for sp in trace.spans}
    hits: list[tuple[TraceSpan, dict[str, Any]]] = []
    reported_cycles: set[tuple[str, ...]] = set()

    # 1. Parent-child ancestor chain cycle: A -> B -> A
    for sp in trace.spans:
        agent = _extract_agent_name(sp)
        if not agent:
            continue
        chain: list[str] = [agent]
        cur = sp
        visited_ids: set[str] = {sp.span_id}
        while cur.parent_id and cur.parent_id in by_id and cur.parent_id not in visited_ids:
            visited_ids.add(cur.parent_id)
            cur = by_id[cur.parent_id]
            anc_agent = _extract_agent_name(cur)
            if anc_agent and anc_agent != chain[-1]:
                chain.append(anc_agent)
        chain.reverse()
        if len(chain) >= 3 and chain[-1] in chain[:-1]:
            first_idx = chain.index(chain[-1])
            cycle = tuple(chain[first_idx:])
            if len(set(cycle)) >= 2 and cycle not in reported_cycles:
                reported_cycles.add(cycle)
                hits.append((sp, {"cycle": list(cycle), "mode": "parent_child_delegation"}))

    # 2. Explicit handoff / delegation edges (sender -> recipient or agent -> delegated_to)
    edge_path: list[str] = []
    edge_spans: list[TraceSpan] = []
    for sp in trace.spans:
        src_agent = _extract_agent_name(sp)
        dst_agent = _extract_delegated_target(sp)
        if src_agent and dst_agent and src_agent != dst_agent:
            if not edge_path:
                edge_path.append(src_agent)
                edge_spans.append(sp)
            elif edge_path[-1] != src_agent:
                edge_path.append(src_agent)
                edge_spans.append(sp)
            edge_path.append(dst_agent)
            edge_spans.append(sp)

    for idx in range(2, len(edge_path)):
        curr = edge_path[idx]
        if curr in edge_path[:idx - 1]:
            prev_idx = max(i for i in range(idx - 1) if edge_path[i] == curr)
            cycle = tuple(edge_path[prev_idx : idx + 1])
            if len(set(cycle)) >= 2 and cycle not in reported_cycles:
                reported_cycles.add(cycle)
                hits.append((edge_spans[idx], {"cycle": list(cycle), "mode": "agent_handoff"}))

    # 3. Sequential distinct agent turns forming A -> B -> A -> B
    if not hits:
        seq: list[tuple[str, TraceSpan]] = []
        for sp in trace.spans:
            if sp.kind == "agent" or any(k in (sp.attributes or {}) for k in ("gen_ai.agent.name", "agent.name", "crewai.agent", "autogen.agent")):
                a = _extract_agent_name(sp)
                if a and (not seq or seq[-1][0] != a):
                    seq.append((a, sp))
        for idx in range(3, len(seq)):
            if seq[idx][0] == seq[idx - 2][0] and seq[idx - 1][0] == seq[idx - 3][0] and seq[idx][0] != seq[idx - 1][0]:
                cycle = (seq[idx - 3][0], seq[idx - 2][0], seq[idx - 1][0], seq[idx][0])
                if cycle not in reported_cycles:
                    reported_cycles.add(cycle)
                    hits.append((seq[idx][1], {"cycle": list(cycle), "mode": "sequential_agent_ping_pong"}))

    return hits
