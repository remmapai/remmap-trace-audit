"""Command-line interface for remmap-trace-audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .engine import audit_path
from .mcp_server import serve_stdio
from .model import AuditConfig
from .parsers import SUPPORTED_FORMATS
from .pricing import PricingEngine
from .report import render_report
from .rules import RULES

SEVERITY_RANK = {"info": 1, "warning": 2, "error": 3}


def _should_fail(findings_severities: list[str], fail_on: str) -> bool:
    if fail_on in ("none", "never"):
        return False
    threshold = SEVERITY_RANK.get(fail_on, 3)
    return any(SEVERITY_RANK.get(s, 0) >= threshold for s in findings_severities)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="remmap-trace-audit",
        description="Zero-dependency offline AI agent security, cost, and reliability trace auditor (OTLP JSON/Protobuf, OpenInference, Langfuse, LangSmith, Jaeger, Datadog, CrewAI, AutoGen).",
    )
    p.add_argument("--version", action="version", version=f"remmap-trace-audit {__version__}")
    p.add_argument("--mcp", action="store_true", help="Start offline stdio MCP server (JSON-RPC 2.0)")

    sub = p.add_subparsers(dest="command")

    pa = sub.add_parser("audit", help="Audit a trace file (.json, .jsonl, .ndjson, .pb, .proto, .bin, .otlp, .gz) or directory")
    pa.add_argument("path", help="Trace file or directory to audit")
    pa.add_argument(
        "--input-format",
        choices=["auto", *SUPPORTED_FORMATS],
        default="auto",
        help="Trace export format (default: auto)",
    )
    pa.add_argument("--pricing", type=Path, default=None, help="JSON file overriding model token pricing (USD per 1M tokens)")
    pa.add_argument("--max-trace-cost", type=float, default=1.00, help="Max USD cost per trace (default: 1.00)")
    pa.add_argument("--max-total-cost", type=float, default=None, help="Optional max total USD cost across all traces")
    pa.add_argument("--max-span-cost", type=float, default=0.25, help="Max USD cost per single span (default: 0.25)")
    pa.add_argument("--max-fanout", type=int, default=15, help="Max child spans under one parent (default: 15)")
    pa.add_argument("--max-span-latency-ms", type=float, default=30000.0, help="Max span latency in ms (default: 30000)")
    pa.add_argument("--max-tool-output-chars", type=int, default=16000, help="Max tool output length in chars (default: 16000)")
    pa.add_argument("--max-input-tokens", type=int, default=50000, help="Max monotonic context input tokens (default: 50000)")
    pa.add_argument("--allowed-domains", action="append", default=[], help="Comma-separated or repeatable trusted domains for outbound tools (e.g. --allowed-domains api.example.com,corp.internal)")
    pa.add_argument("--baseline", type=Path, default=None, help="Baseline JSON file to suppress known findings")
    pa.add_argument("--write-baseline", type=Path, default=None, help="Write current findings to a baseline JSON file")
    pa.add_argument("--ignore-file", type=Path, default=None, help="Ignore directives file (plain-text or JSON)")
    pa.add_argument(
        "--format",
        choices=["text", "json", "markdown", "html", "csv", "sarif", "jsonl", "ecs"],
        default="text",
        help="Output report format (default: text)",
    )
    pa.add_argument("--output", "-o", type=Path, default=None, help="Write report to file instead of stdout")
    pa.add_argument(
        "--fail-on",
        choices=["error", "warning", "info", "none", "never"],
        default="error",
        help="Minimum finding severity to exit non-zero (default: error)",
    )

    pr = sub.add_parser("list-rules", help="List all audit rules (TRC001-TRC025)")
    pr.add_argument("--format", choices=["text", "json"], default="text")

    pp = sub.add_parser("list-pricing", help="List built-in and override model pricing rates")
    pp.add_argument("--pricing", type=Path, default=None, help="Optional override pricing JSON file")
    pp.add_argument("--format", choices=["text", "json"], default="text")

    sub.add_parser("mcp", help="Start offline stdio MCP server (JSON-RPC 2.0)")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mcp or args.command == "mcp":
        return serve_stdio()

    if args.command == "list-rules":
        if args.format == "json":
            data = [
                {
                    "id": r.id,
                    "severity": r.severity,
                    "category": r.category,
                    "title": r.title,
                    "description": r.description,
                    "remediation": r.remediation,
                    "cwe": r.cwe,
                    "mitre_atlas": list(r.mitre_atlas),
                    "owasp_agentic": list(r.owasp_agentic),
                }
                for r in RULES.values()
            ]
            sys.stdout.write(json.dumps(data, indent=2) + "\n")
        else:
            for r in RULES.values():
                sys.stdout.write(f"{r.id}  {r.severity.upper():7s}  [{r.category:12s}]  {r.title}\n")
        return 0

    if args.command == "list-pricing":
        pe = PricingEngine.from_file(args.pricing)
        table = pe.list_all()
        if args.format == "json":
            sys.stdout.write(json.dumps({"version": pe.version, "models": table}, indent=2) + "\n")
        else:
            sys.stdout.write(f"Pricing table version {pe.version} (USD per 1M tokens):\n")
            for name, spec in table.items():
                sys.stdout.write(
                    f"  {name:26s}  in=${spec['input']:6.3f}  out=${spec['output']:6.3f}  "
                    f"cache_read=${spec['cache_read']:6.4f}  cache_write=${spec['cache_write']:6.3f}  ({spec['source']})\n"
                )
        return 0

    if args.command == "audit":
        try:
            pe = PricingEngine.from_file(args.pricing)
            cfg = AuditConfig(
                max_trace_cost_usd=args.max_trace_cost,
                max_total_cost_usd=args.max_total_cost,
                max_span_cost_usd=args.max_span_cost,
                max_fanout=args.max_fanout,
                max_span_latency_ms=args.max_span_latency_ms,
                max_tool_output_chars=args.max_tool_output_chars,
                max_input_tokens=args.max_input_tokens,
                allowed_domains=tuple(
                    d.strip().lower()
                    for item in (args.allowed_domains or [])
                    for d in item.split(",")
                    if d.strip()
                ),
            )
            report = audit_path(
                Path(args.path),
                input_format=args.input_format,
                config=cfg,
                pricing=pe,
                baseline_path=args.baseline,
                write_baseline_path=args.write_baseline,
                ignore_file_path=args.ignore_file,
            )
            rendered = render_report(report, args.format)
            if args.output:
                args.output.write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)
            return 1 if _should_fail([f.severity for f in report.findings], args.fail_on) else 0
        except Exception as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2

    parser.print_help()
    return 0
