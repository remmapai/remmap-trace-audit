# Changelog

## v0.1.0 (2026-12-26)

- Initial release of `remmap-trace-audit` (pure Python 3.10+ stdlib, zero runtime dependencies).
- Auto-detecting offline parsers for OpenTelemetry GenAI OTLP JSON, OpenInference JSON/JSONL, Langfuse JSON exports, and LangSmith JSON/JSONL run exports (including `.gz` and recursive directories).
- Versioned built-in LLM token pricing table (`2026.12`) with `--pricing <file.json>` override support and unpriced-model reporting.
- 18 deterministic detectors (`TRC001`–`TRC018`) covering cost budgets, span outliers, prompt-cache misses, duplicate LLM/tool calls, retry storms, alternating cycles, runaway fan-out, latency outliers, oversized tool outputs, dangling/orphaned spans, unhandled errors, context bloat, empty generations, and exposed secrets.
- Automatic secret scrubbing before rendering any `text`, `json`, `markdown`, `html`, `csv`, or `sarif` (SARIF 2.1.0) report.
- CI regression baselines (`--baseline`, `--write-baseline`, `--ignore-file`, `--fail-on`).
- Offline stdio MCP server (`remmap-trace-audit-mcp` / `--mcp`) and GitHub Action (`action.yml`).
