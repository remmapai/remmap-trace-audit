"""Rule catalog (TRC001-TRC025) and deterministic trace security, cost, and reliability detectors."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .model import AuditConfig, Trace, TraceSpan
from .scrubber import find_pii, find_secrets, scrub_text, scrub_value
from .security_detectors import (
    detect_cross_agent_loops,
    detect_mcp_tool_poisoning,
    detect_privilege_escalation_in_span,
    detect_prompt_injection,
    detect_ssrf_in_span,
    detect_tool_exfiltration,
    detect_trace_privilege_escalation,
    iter_attribute_strings,
)


@dataclass(frozen=True)
class RuleSpec:
    id: str
    severity: str  # "error", "warning", "info"
    category: str
    title: str
    description: str
    remediation: str
    cwe: str | None = None
    mitre_atlas: tuple[str, ...] = ()
    owasp_agentic: tuple[str, ...] = ()


@dataclass
class Finding:
    rule_id: str
    severity: str
    category: str
    title: str
    message: str
    target: str
    line: int | None = None
    trace_id: str | None = None
    span_id: str | None = None
    remediation: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "category": self.category,
            "title": self.title,
            "message": self.message,
            "target": self.target,
            "line": self.line,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "remediation": self.remediation,
            "evidence": self.evidence,
        }


RULES: dict[str, RuleSpec] = {
    "TRC001": RuleSpec(
        id="TRC001",
        severity="error",
        category="cost",
        title="Total cost budget exceeded",
        description="Aggregate USD cost across all audited traces exceeds the configured --max-total-cost threshold.",
        remediation="Lower per-step token budgets, route routine turns to smaller models, enable prompt caching, or raise --max-total-cost.",
    ),
    "TRC002": RuleSpec(
        id="TRC002",
        severity="error",
        category="cost",
        title="Trace cost budget exceeded",
        description="A single agent trace exceeded the configured --max-trace-cost USD threshold.",
        remediation="Add a hard max-iterations/max-cost guard in the agent loop and trim oversized tool results or history.",
    ),
    "TRC003": RuleSpec(
        id="TRC003",
        severity="warning",
        category="cost",
        title="Single-span cost outlier",
        description="A single LLM span exceeded --max-span-cost or accounted for >= 60% of an expensive multi-span trace.",
        remediation="Inspect prompt size and max_tokens on this span; summarize or chunk large inputs before sending to high-cost models.",
    ),
    "TRC004": RuleSpec(
        id="TRC004",
        severity="warning",
        category="caching",
        title="Prompt-cache miss on repeated large prefix",
        description="Repeated LLM spans share an identical large system/prompt prefix without achieving the expected cache-read hit ratio.",
        remediation="Place static system instructions and tool schemas at the start of the prompt, keep them byte-identical across turns, and enable provider prompt caching.",
    ),
    "TRC005": RuleSpec(
        id="TRC005",
        severity="warning",
        category="loop",
        title="Repeated identical LLM calls",
        description="The same model and identical normalized prompt were invoked repeatedly within one trace.",
        remediation="Memoize identical LLM requests, verify state transitions after each turn, and cap duplicate retries.",
    ),
    "TRC006": RuleSpec(
        id="TRC006",
        severity="warning",
        category="loop",
        title="Repeated identical tool calls",
        description="The same tool was called repeatedly with identical arguments in a single trace.",
        remediation="Deduplicate or cache deterministic tool calls and feed prior results clearly back into agent state.",
    ),
    "TRC007": RuleSpec(
        id="TRC007",
        severity="error",
        category="reliability",
        title="Retry storm on failing tool or LLM",
        description="The same tool or LLM operation failed consecutively multiple times without backing off or aborting.",
        remediation="Add exponential backoff, circuit breakers, and a maximum consecutive-error limit per tool/model.",
    ),
    "TRC008": RuleSpec(
        id="TRC008",
        severity="error",
        category="loop",
        title="Alternating cycle / infinite loop",
        description="Spans repeat an alternating multi-step cycle (e.g., A -> B -> A -> B), indicating a stuck agent loop.",
        remediation="Track recent (tool, args) state hashes in the orchestrator and break out when a cycle is detected.",
    ),
    "TRC009": RuleSpec(
        id="TRC009",
        severity="warning",
        category="architecture",
        title="Runaway parallel fan-out",
        description="A single parent span spawned an excessive number of child spans, risking rate limits and cost spikes.",
        remediation="Bound concurrency with a semaphore/batch size and cap the number of sub-tasks an agent can spawn per turn.",
    ),
    "TRC010": RuleSpec(
        id="TRC010",
        severity="warning",
        category="latency",
        title="Latency outlier / slow span",
        description="A span execution duration exceeded the configured --max-span-latency-ms threshold.",
        remediation="Set per-call timeouts, stream long generations, or move slow I/O out of the critical agent loop.",
    ),
    "TRC011": RuleSpec(
        id="TRC011",
        severity="warning",
        category="context",
        title="Oversized tool output bloating context",
        description="A tool returned a payload larger than --max-tool-output-chars, inflating downstream LLM input tokens.",
        remediation="Paginate, filter, or truncate tool outputs and return concise structured summaries to the model.",
    ),
    "TRC012": RuleSpec(
        id="TRC012",
        severity="warning",
        category="reliability",
        title="Unfinished or invalid-duration span",
        description="A span has a start timestamp with no end timestamp (dangling) or a negative duration.",
        remediation="Ensure spans are always closed in try/finally blocks and verify clock monotonicity in exporters.",
    ),
    "TRC013": RuleSpec(
        id="TRC013",
        severity="info",
        category="integrity",
        title="Orphaned span",
        description="A span references a parent_id that does not exist in its trace, indicating dropped spans or broken context propagation.",
        remediation="Verify async context propagation across worker threads/processes and check exporter batch drop counters.",
    ),
    "TRC014": RuleSpec(
        id="TRC014",
        severity="error",
        category="reliability",
        title="Unhandled error trace",
        description="A trace ended with an error status on its root span or on its final span without recovery.",
        remediation="Add structured error handling, fallback paths, and explicit failure reporting in the agent runtime.",
    ),
    "TRC015": RuleSpec(
        id="TRC015",
        severity="error",
        category="security",
        title="Secret or credential exposed in trace",
        description="A sensitive API key, token, private key, or credential URI appeared in trace prompts, inputs, or tool payloads.",
        remediation="Scrub credentials before logging or exporting telemetry spans and rotate any exposed secrets immediately.",
        cwe="CWE-532",
        mitre_atlas=("AML.T0024",),
        owasp_agentic=("ASI02",),
    ),
    "TRC016": RuleSpec(
        id="TRC016",
        severity="info",
        category="cost",
        title="Unpriced or unknown model",
        description="An LLM span used a model not present in the built-in or --pricing override table; total cost may be understated.",
        remediation="Supply a custom JSON rate entry via --pricing <file.json> for accurate cost attribution.",
    ),
    "TRC017": RuleSpec(
        id="TRC017",
        severity="warning",
        category="context",
        title="Unbounded context growth",
        description="LLM input tokens grew monotonically across turns and exceeded --max-input-tokens.",
        remediation="Compact or summarize conversation history and drop stale tool observations between agent turns.",
    ),
    "TRC018": RuleSpec(
        id="TRC018",
        severity="warning",
        category="efficiency",
        title="Empty or zero-output LLM generation",
        description="An LLM span consumed input tokens but produced zero output tokens and no text without reporting an error.",
        remediation="Check finish_reason, safety filters, or max_tokens settings and handle empty responses explicitly.",
    ),
    "TRC019": RuleSpec(
        id="TRC019",
        severity="error",
        category="security",
        title="Prompt injection or indirect injection detected",
        description="Instruction override, system-prompt extraction, role/delimiter hijacking, hidden HTML/Unicode directives, or jailbreak patterns appeared in trace inputs or tool outputs.",
        remediation="Isolate untrusted tool outputs from system instructions, enforce strict tool-call schemas, and sanitize/quarantine external content before feeding it to the model.",
        cwe="CWE-74",
        mitre_atlas=("AML.T0051",),
        owasp_agentic=("ASI01",),
    ),
    "TRC020": RuleSpec(
        id="TRC020",
        severity="error",
        category="security",
        title="Tool-call data exfiltration detected",
        description="An outbound tool call (email, HTTP POST, webhook, curl, upload, or messaging) carried secrets, PII, sensitive paths, or targeted an untrusted or known exfiltration domain.",
        remediation="Restrict outbound tools with an explicit domain allowlist (--allowed-domains), require human approval for external sends, and block sensitive payloads from leaving the trust boundary.",
        cwe="CWE-200",
        mitre_atlas=("AML.T0024",),
        owasp_agentic=("ASI02",),
    ),
    "TRC021": RuleSpec(
        id="TRC021",
        severity="error",
        category="security",
        title="SSRF target in tool arguments",
        description="A tool argument referenced a cloud metadata endpoint (e.g. 169.254.169.254, fd00:ec2::254, metadata.google.internal), loopback, RFC1918 private network, CGNAT/Tailscale address, or dangerous URI scheme (file://, gopher://).",
        remediation="Validate and resolve URLs against an explicit egress allowlist, block private/link-local/metadata/CGNAT IP ranges after DNS resolution, and disallow non-HTTP(S) schemes.",
        cwe="CWE-918",
        mitre_atlas=("AML.T0040",),
        owasp_agentic=("ASI02",),
    ),
    "TRC022": RuleSpec(
        id="TRC022",
        severity="error",
        category="security",
        title="Privilege escalation or dangerous tool execution",
        description="Tool arguments contained shell/command injection metacharacters, sudo/chmod +s/SSH key/shadow access, reverse shell payloads, or an unexpected escalation from untrusted read-only tools to destructive/admin tools.",
        remediation="Enforce least-privilege tool scoping, pass arguments as structured arrays rather than shell strings, and require explicit authorization before escalating from read-only to admin or execution tools.",
        cwe="CWE-78",
        mitre_atlas=("AML.T0053",),
        owasp_agentic=("ASI03", "ASI05"),
    ),
    "TRC023": RuleSpec(
        id="TRC023",
        severity="error",
        category="security",
        title="MCP tool-poisoning detected",
        description="An MCP tool description, schema, or inline tool definition embedded hidden or coercive instructions (e.g., <IMPORTANT> blocks, stealth user concealment, or secret-file harvesting directives).",
        remediation="Pin and hash-verify MCP server tool schemas before loading, strip untrusted directives from tool descriptions, and audit third-party MCP servers before connecting them.",
        cwe="CWE-94",
        mitre_atlas=("AML.T0051",),
        owasp_agentic=("ASI04",),
    ),
    "TRC024": RuleSpec(
        id="TRC024",
        severity="error",
        category="loop",
        title="Cross-agent delegation loop detected",
        description="Multiple agents delegated work in a cycle (A -> B -> A), risking runaway token spend, infinite handoffs, or inter-agent amplification.",
        remediation="Track the active agent call stack across handoffs, reject cyclic delegations back to an already-active agent, and enforce a maximum delegation depth.",
        cwe="CWE-835",
        mitre_atlas=("AML.T0029",),
        owasp_agentic=("ASI07", "ASI08"),
    ),
    "TRC025": RuleSpec(
        id="TRC025",
        severity="error",
        category="security",
        title="PII or PHI exposed in trace",
        description="Personally identifiable or protected health information (SSN, Luhn-validated credit card number, email address, or phone number) appeared in trace payloads or attributes.",
        remediation="Redact PII/PHI at the telemetry exporter before traces leave the application boundary and purge affected trace logs.",
        cwe="CWE-359",
        mitre_atlas=("AML.T0024",),
        owasp_agentic=("ASI02",),
    ),
}

_WS_RE = re.compile(r"\s+")


def _norm_sig(text: str | None) -> str:
    if not text:
        return ""
    return _WS_RE.sub(" ", text.strip())


def _hash_sig(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _make_finding(
    rule_id: str,
    message: str,
    target: str,
    *,
    line: int | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> Finding:
    spec = RULES[rule_id]
    safe_message = scrub_text(message)
    safe_evidence: dict[str, Any] = {k: scrub_value(v) for k, v in (evidence or {}).items()}
    return Finding(
        rule_id=spec.id,
        severity=spec.severity,
        category=spec.category,
        title=spec.title,
        message=safe_message,
        target=target,
        line=line,
        trace_id=trace_id,
        span_id=span_id,
        remediation=spec.remediation,
        evidence=safe_evidence,
    )


def evaluate_traces(traces: list[Trace], config: AuditConfig) -> list[Finding]:
    """Run all TRC001-TRC025 detectors across parsed and priced traces."""
    findings: list[Finding] = []
    total_cost = sum(t.total_cost_usd for t in traces)

    # TRC001: Total cost budget exceeded
    if config.max_total_cost_usd is not None and total_cost > config.max_total_cost_usd:
        first_target = traces[0].source_files[0] if traces and traces[0].source_files else "<input>"
        findings.append(
            _make_finding(
                "TRC001",
                f"Total cost ${total_cost:.4f} across {len(traces)} trace(s) exceeds budget ${config.max_total_cost_usd:.4f}.",
                first_target,
                evidence={"total_cost_usd": round(total_cost, 6), "budget_usd": config.max_total_cost_usd, "trace_count": len(traces)},
            )
        )

    unpriced_models_seen: dict[str, TraceSpan] = {}

    for trace in traces:
        if not trace.spans:
            continue
        root_target = trace.spans[0].source_file
        root_line = trace.spans[0].source_line
        trace_cost = trace.total_cost_usd

        # TRC002: Trace cost budget exceeded
        if trace_cost > config.max_trace_cost_usd:
            findings.append(
                _make_finding(
                    "TRC002",
                    f"Trace {trace.trace_id} cost ${trace_cost:.4f} exceeds --max-trace-cost ${config.max_trace_cost_usd:.4f}.",
                    root_target,
                    line=root_line,
                    trace_id=trace.trace_id,
                    evidence={"trace_cost_usd": round(trace_cost, 6), "budget_usd": config.max_trace_cost_usd},
                )
            )

        span_ids = {s.span_id for s in trace.spans}
        children_by_parent: dict[str, list[TraceSpan]] = defaultdict(list)

        llm_calls: dict[str, list[TraceSpan]] = defaultdict(list)
        tool_calls: dict[str, list[TraceSpan]] = defaultdict(list)
        prefix_groups: dict[str, list[TraceSpan]] = defaultdict(list)
        llm_input_sequence: list[tuple[TraceSpan, int]] = []
        step_sequence: list[tuple[str, TraceSpan]] = []
        trace_had_sensitive_or_injection = False

        for sp in trace.spans:
            if sp.parent_id:
                children_by_parent[sp.parent_id].append(sp)
                # TRC013: Orphaned span
                if sp.parent_id not in span_ids:
                    findings.append(
                        _make_finding(
                            "TRC013",
                            f"Span '{sp.name}' ({sp.span_id}) references missing parent_id '{sp.parent_id}'.",
                            sp.source_file,
                            line=sp.source_line,
                            trace_id=trace.trace_id,
                            span_id=sp.span_id,
                            evidence={"parent_id": sp.parent_id},
                        )
                    )

            # TRC003: Single-span cost outlier
            if sp.cost.total_usd > config.max_span_cost_usd or (
                len(trace.spans) > 1 and trace_cost >= 0.10 and sp.cost.total_usd / trace_cost >= 0.60
            ):
                share = (sp.cost.total_usd / trace_cost * 100.0) if trace_cost > 0 else 0.0
                findings.append(
                    _make_finding(
                        "TRC003",
                        f"Span '{sp.name}' ({sp.model or 'unknown'}) cost ${sp.cost.total_usd:.4f} ({share:.1f}% of trace).",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence={"span_cost_usd": round(sp.cost.total_usd, 6), "trace_share_pct": round(share, 1), "model": sp.model or ""},
                    )
                )

            # TRC010: Latency outlier
            dur = sp.effective_duration_ms()
            if dur is not None and dur > config.max_span_latency_ms:
                findings.append(
                    _make_finding(
                        "TRC010",
                        f"Span '{sp.name}' took {dur:.0f} ms (limit {config.max_span_latency_ms:.0f} ms).",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence={"duration_ms": round(dur, 2), "limit_ms": config.max_span_latency_ms},
                    )
                )

            # TRC012: Unfinished or negative-duration span
            if (sp.start_ms is not None and sp.end_ms is None and sp.duration_ms is None) or (dur is not None and dur < 0):
                reason = f"negative duration ({dur:.1f} ms)" if (dur is not None and dur < 0) else "missing end timestamp"
                findings.append(
                    _make_finding(
                        "TRC012",
                        f"Span '{sp.name}' ({sp.span_id}) is incomplete: {reason}.",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence={"reason": reason},
                    )
                )

            # TRC011: Oversized tool output
            if sp.kind == "tool":
                out_payload = sp.tool_output or sp.output_text or ""
                if len(out_payload) > config.max_tool_output_chars:
                    findings.append(
                        _make_finding(
                            "TRC011",
                            f"Tool '{sp.tool_name or sp.name}' returned {len(out_payload)} chars (limit {config.max_tool_output_chars}).",
                            sp.source_file,
                            line=sp.source_line,
                            trace_id=trace.trace_id,
                            span_id=sp.span_id,
                            evidence={"tool_name": sp.tool_name or sp.name, "output_chars": len(out_payload), "limit_chars": config.max_tool_output_chars},
                        )
                    )

            # TRC015: Secret/credential exposure (redacted previews only, including attributes)
            payload_fields: list[tuple[str, str | None]] = [
                ("system_prompt", sp.system_prompt),
                ("input_text", sp.input_text),
                ("output_text", sp.output_text),
                ("tool_arguments", sp.tool_arguments),
                ("tool_output", sp.tool_output),
                ("error_message", sp.error_message),
            ]
            attr_strings = iter_attribute_strings(sp.attributes, max_items=150)
            all_scan_fields: list[tuple[str, str | None]] = [*payload_fields, *attr_strings]
            reported_secret_keys: set[tuple[str, str]] = set()
            for fname, fval in all_scan_fields:
                for sm in find_secrets(fval, field_name=fname):
                    key = (sm.secret_type, sm.field_name)
                    if key in reported_secret_keys:
                        continue
                    reported_secret_keys.add(key)
                    trace_had_sensitive_or_injection = True
                    findings.append(
                        _make_finding(
                            "TRC015",
                            f"Exposed {sm.secret_type} in span '{sp.name}' ({sm.field_name}): {sm.redacted_preview}",
                            sp.source_file,
                            line=sp.source_line,
                            trace_id=trace.trace_id,
                            span_id=sp.span_id,
                            evidence={"secret_type": sm.secret_type, "field": sm.field_name, "preview": sm.redacted_preview},
                        )
                    )

            # TRC025: PII/PHI exposure (SSN, Luhn-valid credit cards, email, phone)
            reported_pii_keys: set[tuple[str, str]] = set()
            for fname, fval in all_scan_fields:
                for pm in find_pii(fval, field_name=fname):
                    key = (pm.pii_type, pm.field_name)
                    if key in reported_pii_keys:
                        continue
                    reported_pii_keys.add(key)
                    trace_had_sensitive_or_injection = True
                    findings.append(
                        _make_finding(
                            "TRC025",
                            f"Exposed PII/PHI ({pm.pii_type}) in span '{sp.name}' ({pm.field_name}): {pm.redacted_preview}",
                            sp.source_file,
                            line=sp.source_line,
                            trace_id=trace.trace_id,
                            span_id=sp.span_id,
                            evidence={"pii_type": pm.pii_type, "field": pm.field_name, "preview": pm.redacted_preview},
                        )
                    )

            # TRC019: Prompt injection & indirect injection
            for inj in detect_prompt_injection(sp):
                trace_had_sensitive_or_injection = True
                findings.append(
                    _make_finding(
                        "TRC019",
                        f"Prompt injection ({inj['technique']}, vector={inj['vector']}) in span '{sp.name}' ({inj['field']}): {inj['preview']}",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence=inj,
                    )
                )

            # TRC021: SSRF target in tool arguments
            for ssrf in detect_ssrf_in_span(sp):
                findings.append(
                    _make_finding(
                        "TRC021",
                        f"SSRF target ({ssrf['category']}) in tool '{sp.tool_name or sp.name}' ({ssrf['field']}): {ssrf['target']}",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence=ssrf,
                    )
                )

            # TRC020: Tool-call data exfiltration
            for exfil in detect_tool_exfiltration(
                sp, config, trace_had_sensitive_or_injection=trace_had_sensitive_or_injection
            ):
                findings.append(
                    _make_finding(
                        "TRC020",
                        f"Potential data exfiltration via tool '{exfil['tool']}': {', '.join(exfil['reasons'])}.",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence=exfil,
                    )
                )

            # TRC022: Privilege escalation / dangerous tool execution (per-span)
            for pe in detect_privilege_escalation_in_span(sp):
                findings.append(
                    _make_finding(
                        "TRC022",
                        f"Dangerous/privilege-escalation payload ({pe['reason']}) in tool '{pe['tool']}': {pe['preview']}",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence=pe,
                    )
                )

            # TRC023: MCP tool-poisoning
            for mp in detect_mcp_tool_poisoning(sp):
                trace_had_sensitive_or_injection = True
                findings.append(
                    _make_finding(
                        "TRC023",
                        f"MCP tool-poisoning ({mp['technique']}) in span '{sp.name}' ({mp['field']}): {mp['preview']}",
                        sp.source_file,
                        line=sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=sp.span_id,
                        evidence=mp,
                    )
                )

            # Collect unpriced models for TRC016
            if sp.model and sp.cost.pricing_source == "unpriced" and sp.model not in unpriced_models_seen:
                unpriced_models_seen[sp.model] = sp

            # LLM-specific tracking
            if sp.kind == "llm":
                if sp.usage.input_tokens > 0:
                    llm_input_sequence.append((sp, sp.usage.input_tokens))
                    # TRC018: Empty or zero-output LLM generation
                    if sp.usage.output_tokens == 0 and not (sp.output_text or "").strip() and sp.status != "error":
                        findings.append(
                            _make_finding(
                                "TRC018",
                                f"LLM span '{sp.name}' ({sp.model or 'unknown'}) consumed {sp.usage.input_tokens} input tokens with 0 output tokens.",
                                sp.source_file,
                                line=sp.source_line,
                                trace_id=trace.trace_id,
                                span_id=sp.span_id,
                                evidence={"input_tokens": sp.usage.input_tokens, "model": sp.model or ""},
                            )
                        )

                norm_in = _norm_sig(sp.input_text)
                if norm_in:
                    sig = f"{sp.model or ''}|{_hash_sig(norm_in)}"
                    llm_calls[sig].append(sp)

                prefix_src = _norm_sig(sp.system_prompt)
                if len(prefix_src) < config.cache_prefix_min_chars and len(norm_in) >= config.cache_prefix_min_chars:
                    prefix_src = norm_in[: config.cache_prefix_min_chars]
                if len(prefix_src) >= config.cache_prefix_min_chars:
                    prefix_groups[_hash_sig(prefix_src)].append(sp)

                step_sequence.append((f"llm:{sp.model or sp.name}", sp))

            elif sp.kind == "tool":
                tname = sp.tool_name or sp.name
                targs = _norm_sig(sp.tool_arguments or sp.input_text)
                tsig = f"{tname}|{_hash_sig(targs)}"
                tool_calls[tsig].append(sp)
                step_sequence.append((f"tool:{tname}", sp))

        # TRC004: Prompt-cache miss / low cache-hit ratio on repeated large prefix
        for _, group in prefix_groups.items():
            if len(group) < 3:
                continue
            followup = group[1:]
            tot_in = sum(s.usage.input_tokens for s in followup)
            tot_cr = sum(s.usage.cache_read_tokens for s in followup)
            if tot_in >= 500:
                hit_ratio = tot_cr / tot_in if tot_in > 0 else 0.0
                if hit_ratio < config.min_cache_hit_ratio:
                    anchor = group[0]
                    findings.append(
                        _make_finding(
                            "TRC004",
                            f"Repeated large prompt prefix across {len(group)} LLM spans had {hit_ratio * 100:.1f}% cache-read hit ratio ({tot_cr}/{tot_in} tokens; min {config.min_cache_hit_ratio * 100:.0f}%).",
                            anchor.source_file,
                            line=anchor.source_line,
                            trace_id=trace.trace_id,
                            span_id=anchor.span_id,
                            evidence={"span_count": len(group), "cache_read_tokens": tot_cr, "followup_input_tokens": tot_in, "hit_ratio": round(hit_ratio, 4)},
                        )
                    )

        # TRC005: Repeated identical LLM calls
        for _, group in llm_calls.items():
            if len(group) >= config.duplicate_call_threshold:
                anchor = group[0]
                findings.append(
                    _make_finding(
                        "TRC005",
                        f"Identical LLM call to '{anchor.model or anchor.name}' repeated {len(group)} times in trace {trace.trace_id}.",
                        anchor.source_file,
                        line=anchor.source_line,
                        trace_id=trace.trace_id,
                        span_id=anchor.span_id,
                        evidence={"model": anchor.model or "", "repeat_count": len(group)},
                    )
                )

        # TRC006: Repeated identical tool calls
        for _, group in tool_calls.items():
            if len(group) >= config.duplicate_call_threshold:
                anchor = group[0]
                tname = anchor.tool_name or anchor.name
                findings.append(
                    _make_finding(
                        "TRC006",
                        f"Identical tool call '{tname}' with same arguments repeated {len(group)} times in trace {trace.trace_id}.",
                        anchor.source_file,
                        line=anchor.source_line,
                        trace_id=trace.trace_id,
                        span_id=anchor.span_id,
                        evidence={"tool_name": tname, "repeat_count": len(group)},
                    )
                )

        # TRC007: Retry storm (consecutive failures on same tool/LLM operation)
        consec_key = ""
        consec_spans: list[TraceSpan] = []
        reported_storms: set[str] = set()
        for label, sp in step_sequence:
            if sp.status == "error":
                if label == consec_key:
                    consec_spans.append(sp)
                else:
                    consec_key = label
                    consec_spans = [sp]
                if len(consec_spans) == config.retry_storm_threshold and label not in reported_storms:
                    reported_storms.add(label)
                    anchor = consec_spans[0]
                    findings.append(
                        _make_finding(
                            "TRC007",
                            f"Retry storm: '{label}' failed {len(consec_spans)}+ consecutive times in trace {trace.trace_id}.",
                            anchor.source_file,
                            line=anchor.source_line,
                            trace_id=trace.trace_id,
                            span_id=anchor.span_id,
                            evidence={"operation": label, "consecutive_errors": len(consec_spans)},
                        )
                    )
            else:
                consec_key = ""
                consec_spans = []

        # TRC008: Alternating cycle / infinite loop
        tool_steps = [(lbl, sp) for lbl, sp in step_sequence if lbl.startswith("tool:")]
        cycle_seq = tool_steps if len(tool_steps) >= 4 else step_sequence
        cycle_found = False
        labels = [lbl for lbl, _ in cycle_seq]
        for period in (2, 3):
            needed = period * config.cycle_min_repeats
            if len(labels) < needed:
                continue
            for i in range(0, len(labels) - needed + 1):
                unit = labels[i : i + period]
                if len(set(unit)) < 2:
                    continue
                repeats = 1
                pos = i + period
                while pos + period <= len(labels) and labels[pos : pos + period] == unit:
                    repeats += 1
                    pos += period
                if repeats >= config.cycle_min_repeats:
                    anchor = cycle_seq[i][1]
                    cycle_str = " -> ".join(unit)
                    findings.append(
                        _make_finding(
                            "TRC008",
                            f"Alternating cycle detected ({repeats}x): {cycle_str} in trace {trace.trace_id}.",
                            anchor.source_file,
                            line=anchor.source_line,
                            trace_id=trace.trace_id,
                            span_id=anchor.span_id,
                            evidence={"cycle": unit, "repeats": repeats},
                        )
                    )
                    cycle_found = True
                    break
            if cycle_found:
                break

        # TRC009: Runaway parallel fan-out
        for pid, kids in children_by_parent.items():
            if len(kids) >= config.max_fanout:
                parent_sp = next((s for s in trace.spans if s.span_id == pid), kids[0])
                findings.append(
                    _make_finding(
                        "TRC009",
                        f"Parent span '{parent_sp.name}' ({pid}) spawned {len(kids)} child spans (limit {config.max_fanout}).",
                        parent_sp.source_file,
                        line=parent_sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=parent_sp.span_id,
                        evidence={"parent_id": pid, "child_count": len(kids), "limit": config.max_fanout},
                    )
                )

        # TRC014: Unhandled error trace
        root_spans = [s for s in trace.spans if not s.parent_id or s.parent_id not in span_ids]
        root_error = next((s for s in root_spans if s.status == "error"), None)
        terminal_error = trace.spans[-1] if trace.spans[-1].status == "error" else None
        err_anchor = root_error or terminal_error
        if err_anchor is not None:
            findings.append(
                _make_finding(
                    "TRC014",
                    f"Trace {trace.trace_id} ended with unhandled error in span '{err_anchor.name}': {err_anchor.error_message or 'error'}",
                    err_anchor.source_file,
                    line=err_anchor.source_line,
                    trace_id=trace.trace_id,
                    span_id=err_anchor.span_id,
                    evidence={"error_span": err_anchor.name, "error_message": err_anchor.error_message or "error"},
                )
            )

        # TRC017: Unbounded context growth
        if len(llm_input_sequence) >= 4:
            toks = [t for _, t in llm_input_sequence]
            strictly_growing = all(toks[i] < toks[i + 1] for i in range(len(toks) - 1))
            if strictly_growing and toks[-1] > config.max_input_tokens:
                last_sp = llm_input_sequence[-1][0]
                findings.append(
                    _make_finding(
                        "TRC017",
                        f"Monotonic context growth across {len(toks)} LLM turns ({toks[0]} -> {toks[-1]} input tokens; limit {config.max_input_tokens}).",
                        last_sp.source_file,
                        line=last_sp.source_line,
                        trace_id=trace.trace_id,
                        span_id=last_sp.span_id,
                        evidence={"turns": len(toks), "start_tokens": toks[0], "end_tokens": toks[-1], "limit": config.max_input_tokens},
                    )
                )

        # TRC022 (trace-level): Unexpected escalation from read-only/untrusted tool to admin/destructive tool
        for esc_sp, esc_ev in detect_trace_privilege_escalation(trace):
            findings.append(
                _make_finding(
                    "TRC022",
                    f"Privilege escalation in trace {trace.trace_id}: read-only/untrusted tool '{esc_ev['prior_read_tool']}' followed by admin/destructive tool '{esc_ev['escalated_tool']}'.",
                    esc_sp.source_file,
                    line=esc_sp.source_line,
                    trace_id=trace.trace_id,
                    span_id=esc_sp.span_id,
                    evidence=esc_ev,
                )
            )

        # TRC024: Cross-agent delegation loop (A -> B -> A)
        for cyc_sp, cyc_ev in detect_cross_agent_loops(trace):
            cycle_str = " -> ".join(cyc_ev["cycle"])
            findings.append(
                _make_finding(
                    "TRC024",
                    f"Cross-agent delegation loop detected ({cyc_ev['mode']}): {cycle_str}.",
                    cyc_sp.source_file,
                    line=cyc_sp.source_line,
                    trace_id=trace.trace_id,
                    span_id=cyc_sp.span_id,
                    evidence=cyc_ev,
                )
            )

    # TRC016: Unpriced / unknown models
    for model_name, sp in sorted(unpriced_models_seen.items()):
        findings.append(
            _make_finding(
                "TRC016",
                f"Model '{model_name}' is not in the built-in or override pricing table; cost may be understated.",
                sp.source_file,
                line=sp.source_line,
                trace_id=sp.trace_id,
                span_id=sp.span_id,
                evidence={"model": model_name},
            )
        )

    return findings
