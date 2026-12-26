# remmap-trace-audit

Zero-dependency offline auditor for AI agent traces. Analyze cost attribution, prompt-cache efficiency, duplicate call loops, retry storms, runaway fan-out, latency outliers, context bloat, and leaked secrets locally—with zero SaaS upload.

## Supported Trace Formats

`remmap-trace-audit` auto-detects and parses `.json`, `.jsonl` / `.ndjson`, `.gz` archives, and nested directories across four major ecosystems:

- **OpenTelemetry GenAI OTLP JSON** (`resourceSpans` / `scopeSpans` / `spans` with `gen_ai.*` semantic conventions)
- **OpenInference JSON / JSONL** (`openinference.span.kind`, `llm.model_name`, `llm.token_count.*`, `tool.name`)
- **Langfuse JSON exports** (`traces` / `observations`, `usage` / `usageDetails`, `model`, `level`)
- **LangSmith JSON / JSONL run exports** (`run_type`, `extra.metadata`, `prompt_tokens`, `completion_tokens`, `error`)

## Installation

```bash
pip install remmap-trace-audit
```

Requires Python 3.10+ with zero runtime dependencies.

## Quick Start

```bash
# Audit a file, .gz export, or directory of traces
remmap-trace-audit audit examples/

# Enforce per-trace and total cost budgets in CI
remmap-trace-audit audit traces/ --max-trace-cost 0.50 --max-total-cost 5.00 --fail-on error

# Supply custom or updated model token rates (USD per 1M tokens)
remmap-trace-audit audit traces/ --pricing custom-pricing.json

# Generate standalone HTML, Markdown, CSV, JSON, or SARIF 2.1.0 reports
remmap-trace-audit audit traces/ --format html --output trace-report.html
remmap-trace-audit audit traces/ --format sarif --output trace-audit.sarif

# Baseline existing findings for CI regression gating
remmap-trace-audit audit traces/ --write-baseline .trace-baseline.json
remmap-trace-audit audit traces/ --baseline .trace-baseline.json --fail-on warning
```

## Rule Catalog (18 Rules)

| Rule | Severity | Category | Description |
| --- | --- | --- | --- |
| `TRC001` | error | cost | Total cost budget exceeded (`--max-total-cost`) |
| `TRC002` | error | cost | Single trace cost budget exceeded (`--max-trace-cost`) |
| `TRC003` | warning | cost | Single-span cost outlier |
| `TRC004` | warning | caching | Prompt-cache miss / low cache-read hit ratio on repeated large prefix |
| `TRC005` | warning | loop | Repeated identical LLM calls in one trace |
| `TRC006` | warning | loop | Repeated identical tool calls with same arguments |
| `TRC007` | error | reliability | Retry storm (consecutive failures on same tool or LLM) |
| `TRC008` | error | loop | Alternating cycle / infinite loop (`A -> B -> A -> B`) |
| `TRC009` | warning | architecture | Runaway parallel fan-out under a single parent span |
| `TRC010` | warning | latency | Latency outlier / slow span |
| `TRC011` | warning | context | Oversized tool output bloating context window |
| `TRC012` | warning | reliability | Unfinished / dangling or negative-duration span |
| `TRC013` | info | integrity | Orphaned span referencing missing parent |
| `TRC014` | error | reliability | Unhandled error trace |
| `TRC015` | error | security | Secret or credential exposed in trace (automatically scrubbed) |
| `TRC016` | info | cost | Unpriced / unknown model encountered |
| `TRC017` | warning | context | Monotonic unbounded context growth across LLM turns |
| `TRC018` | warning | efficiency | Empty or zero-output LLM generation |

## Custom Pricing Override (`--pricing`)

```json
{
  "models": {
    "my-internal-llm": {
      "provider": "custom",
      "input": 1.50,
      "output": 6.00,
      "cache_read": 0.30,
      "cache_write": 1.50
    }
  }
}
```

## Secret Scrubbing

When `TRC015` detects API keys, Bearer tokens, AWS/GitHub/Google/Slack/Stripe keys, JWTs, PEM private keys, or credentialed database URIs in trace payloads, all raw secret values are automatically replaced with `[REDACTED:<TYPE>]` before any `text`, `json`, `markdown`, `html`, `csv`, or `sarif` output is rendered.

## MCP Server Mode

Start the offline JSON-RPC 2.0 stdio MCP server:

```bash
remmap-trace-audit-mcp
# or
remmap-trace-audit --mcp
```

Exposed tools: `audit_trace_text`, `audit_trace_file`, `list_rules`, `list_pricing`.

## GitHub Action

```yaml
- uses: remmapai/remmap-trace-audit@v0.1.0
  with:
    path: traces/
    max-trace-cost: "0.75"
    sarif-file: trace-audit.sarif
    fail-on: error
```

## License

MIT — see [LICENSE](LICENSE).
