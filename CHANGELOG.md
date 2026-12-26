# Changelog

## v0.2.0 (2026-12-26)

- **Security Attack Detection inside Traces (7 new rules, `TRC019`–`TRC025` — 25 rules total):**
  - `TRC019`: Prompt injection and indirect injection in tool outputs/inputs (instruction override, system-prompt extraction, delimiter/role hijacking, HTML comment directives, Unicode smuggling).
  - `TRC020`: Tool-call data exfiltration via outbound tools (`send_email`, `http_post`, `webhook`, `curl`, `upload`, `post_message`, etc.) carrying secrets/PII/sensitive paths or targeting untrusted/exfil domains (with configurable `--allowed-domains`).
  - `TRC021`: SSRF targets in tool arguments (cloud metadata `169.254.169.254`, `169.254.170.2`, `fd00:ec2::254`, `metadata.google.internal`, loopback, RFC1918 private networks, Tailscale/CGNAT `100.64.0.0/10`, and `file://`/`gopher://` schemes).
  - `TRC022`: Privilege escalation and dangerous tool execution (shell/command injection metacharacters, `sudo`/`chmod +s`/`/etc/shadow`/SSH key reads, reverse shells, and read-only to destructive/admin tool escalation after untrusted tool output).
  - `TRC023`: MCP tool-poisoning detection for coercive or stealth directives embedded in MCP tool descriptions and schemas.
  - `TRC024`: Cross-agent delegation loop detection (`A -> B -> A` parent-child, handoff, and ping-pong cycles).
  - `TRC025`: PII/PHI exposure detection and automatic redaction (SSN, Luhn-validated credit card numbers, email addresses, phone numbers) across inputs, outputs, and span attributes.
- **Expanded Secret Detection & Scrubbing:** Added labeled and contextual **AWS Secret Access Key** detection, improved PEM private key redaction, and recursive attribute scanning/scrubbing so secrets and PII never leak into any report format.
- **Expanded Trace Formats (pure stdlib):** Added auto-detecting parsers for **Jaeger JSON**, **Datadog APM & LLM Observability JSON**, **CrewAI** JSON/JSONL, **AutoGen** JSON/JSONL, and **OTLP Protobuf binary wire-format** (`.pb`, `.proto`, `.bin`, `.otlp`, and `.gz` variants).
- **SIEM Alert Exports:** Added `--format jsonl` (NDJSON with MITRE ATLAS & OWASP Agentic tags) and `--format ecs` (Elastic Common Schema 8.11.0 NDJSON) alongside `text`, `json`, `markdown`, `html`, `csv`, and `sarif`.

## v0.1.0 (2026-12-26)

- Initial release of `remmap-trace-audit` (pure Python 3.10+ stdlib, zero runtime dependencies).
- Auto-detecting offline parsers for OpenTelemetry GenAI OTLP JSON, OpenInference JSON/JSONL, Langfuse JSON exports, and LangSmith JSON/JSONL run exports (including `.gz` and recursive directories).
- Versioned built-in LLM token pricing table (`2026.12`) with `--pricing <file.json>` override support and unpriced-model reporting.
- 18 deterministic detectors (`TRC001`–`TRC018`) covering cost budgets, span outliers, prompt-cache misses, duplicate LLM/tool calls, retry storms, alternating cycles, runaway fan-out, latency outliers, oversized tool outputs, dangling/orphaned spans, unhandled errors, context bloat, empty generations, and exposed secrets.
- Automatic secret scrubbing before rendering any `text`, `json`, `markdown`, `html`, `csv`, or `sarif` (SARIF 2.1.0) report.
- CI regression baselines (`--baseline`, `--write-baseline`, `--ignore-file`, `--fail-on`).
- Offline stdio MCP server (`remmap-trace-audit-mcp` / `--mcp`) and GitHub Action (`action.yml`).
