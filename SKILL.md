---
name: remmap-trace-audit
description: Offline AI agent trace auditor for OpenTelemetry GenAI OTLP, OpenInference, Langfuse, and LangSmith exports.
---

# remmap-trace-audit

Use `remmap-trace-audit` to audit exported AI agent traces completely offline:

- Inspect per-model, per-span, and per-trace USD costs with built-in or custom `--pricing` rates.
- Detect prompt-cache misses, duplicate calls, retry storms, alternating loops, runaway fan-out, latency spikes, oversized tool payloads, and leaked credentials (automatically scrubbed).
- Export `text`, `json`, `markdown`, standalone `html`, `csv`, or `sarif` (SARIF 2.1.0) reports, or run as an MCP stdio server via `remmap-trace-audit-mcp`.
