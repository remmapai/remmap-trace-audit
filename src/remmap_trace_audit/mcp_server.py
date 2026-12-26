"""Offline stdio MCP server (JSON-RPC 2.0, newline-delimited) for remmap-trace-audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .engine import audit_path, audit_text
from .model import AuditConfig
from .parsers import SUPPORTED_FORMATS
from .pricing import PricingEngine
from .rules import RULES

_FORMAT_ENUM = ["auto", *SUPPORTED_FORMATS]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "audit_trace_text",
        "description": (
            "Audit AI agent trace export text offline (OTLP GenAI JSON, OpenInference, Langfuse, LangSmith, "
            "Jaeger, Datadog, CrewAI, or AutoGen). Detects prompt injection, tool exfiltration, SSRF, privilege escalation, "
            "MCP tool-poisoning, cross-agent loops, PII/secrets, cost spikes, and cache misses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_text": {"type": "string", "description": "Raw JSON or JSONL/NDJSON trace export text"},
                "format": {"type": "string", "enum": _FORMAT_ENUM, "default": "auto"},
                "max_trace_cost": {"type": "number", "description": "Maximum USD cost per trace (default 1.00)"},
                "max_total_cost": {"type": "number", "description": "Optional maximum total USD cost"},
                "allowed_domains": {"type": "array", "items": {"type": "string"}, "description": "Trusted outbound domains for exfiltration detection"},
                "allowed_domains": {"type": "array", "items": {"type": "string"}, "description": "Trusted outbound domains for exfiltration detection"},
            },
            "required": ["trace_text"],
        },
    },
    {
        "name": "audit_trace_file",
        "description": "Audit a local trace export file (.json, .jsonl, .ndjson, .pb, .proto, .bin, .otlp, .gz) or directory offline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to a local trace file or directory"},
                "format": {"type": "string", "enum": _FORMAT_ENUM, "default": "auto"},
                "pricing_file": {"type": "string", "description": "Optional path to custom pricing JSON override"},
                "max_trace_cost": {"type": "number", "description": "Maximum USD cost per trace (default 1.00)"},
                "max_total_cost": {"type": "number", "description": "Optional maximum total USD cost"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_rules",
        "description": "List the remmap-trace-audit rule catalog (TRC001-TRC025).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_pricing",
        "description": "List the built-in versioned LLM token pricing table (USD per 1M tokens).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _build_config(args: dict[str, Any]) -> AuditConfig:
    cfg = AuditConfig()
    if args.get("max_trace_cost") is not None:
        cfg.max_trace_cost_usd = float(args["max_trace_cost"])
    if args.get("max_total_cost") is not None:
        cfg.max_total_cost_usd = float(args["max_total_cost"])
    if args.get("allowed_domains"):
        raw = args["allowed_domains"]
        if isinstance(raw, str):
            cfg.allowed_domains = tuple(d.strip().lower() for d in raw.split(",") if d.strip())
        elif isinstance(raw, list):
            cfg.allowed_domains = tuple(str(d).strip().lower() for d in raw if str(d).strip())
    return cfg


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    fmt = str(args.get("format") or "auto")
    if name == "audit_trace_text":
        report = audit_text(str(args.get("trace_text", "")), input_format=fmt, config=_build_config(args))
        return {
            "summary": report.summary(),
            "models": report.model_breakdown(),
            "traces": report.trace_breakdown(),
            "findings": [f.to_dict() for f in report.findings],
        }
    if name == "audit_trace_file":
        p = Path(str(args.get("path", "")))
        if not p.exists():
            raise ValueError(f"path not found: {p}")
        pricing_file = Path(str(args["pricing_file"])) if args.get("pricing_file") else None
        pe = PricingEngine.from_file(pricing_file)
        report = audit_path(p, input_format=fmt, config=_build_config(args), pricing=pe)
        return {
            "summary": report.summary(),
            "models": report.model_breakdown(),
            "traces": report.trace_breakdown(),
            "findings": [f.to_dict() for f in report.findings],
        }
    if name == "list_rules":
        return {
            "rules": [
                {
                    "id": r.id,
                    "severity": r.severity,
                    "category": r.category,
                    "title": r.title,
                    "remediation": r.remediation,
                }
                for r in RULES.values()
            ]
        }
    if name == "list_pricing":
        pe = PricingEngine()
        return {"pricing_version": pe.version, "models": pe.list_all()}
    raise ValueError(f"unknown tool: {name}")


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "remmap-trace-audit", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            out = _call(params.get("name", ""), params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_stdio() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n"
            )
            sys.stdout.flush()
            continue
        if not isinstance(msg, dict):
            continue
        resp = handle_rpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    return serve_stdio()
