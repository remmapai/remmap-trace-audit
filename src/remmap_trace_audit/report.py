"""Report formatters: text, json, markdown, standalone html, csv, SARIF 2.1.0, SIEM jsonl, and ECS."""

from __future__ import annotations

import csv
import html
import io
import json
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .engine import AuditReport
from .rules import RULES
from .scrubber import scrub_text, scrub_value

TOOL = "remmap-trace-audit"
SARIF_LEVEL = {"error": "error", "warning": "warning", "info": "note"}


def format_text(report: AuditReport) -> str:
    s = report.summary()
    fc = s["findings"]
    header = (
        f"{TOOL} {__version__}: files={s['files']}, traces={s['traces']}, spans={s['spans']}, "
        f"cost=${s['total_cost_usd']:.4f}, findings={fc['total']} "
        f"(error={fc['error']}, warning={fc['warning']}, info={fc['info']})"
    )
    if s["baseline_suppressed"]:
        header += f", baseline_suppressed={s['baseline_suppressed']}"
    lines = [header]

    for fm in report.files:
        lines.append(f"  file {fm['path']}: format={fm['format']}, spans={fm['spans']}, findings={fm['findings']}")

    models = report.model_breakdown()
    if models:
        lines.append("Model cost breakdown:")
        for m in models:
            flag = "" if m["priced"] else " [unpriced]"
            lines.append(
                f"  {m['model']}: calls={m['calls']}, in={m['input_tokens']}, out={m['output_tokens']}, "
                f"cache_read={m['cache_read_tokens']}, cost=${m['cost_usd']:.4f}{flag}"
            )

    if report.findings:
        lines.append("Findings:")
        for f in report.findings:
            loc = f"{f.target}:{f.line}" if f.line is not None else f.target
            lines.append(f"  {loc}: {f.severity.upper():7s} {f.rule_id} {scrub_text(f.message)}")
    else:
        lines.append("  No findings.")

    return "\n".join(lines) + "\n"


def format_json(report: AuditReport) -> str:
    payload: dict[str, Any] = {
        "tool": TOOL,
        "version": __version__,
        "summary": report.summary(),
        "files": report.files,
        "models": report.model_breakdown(),
        "traces": report.trace_breakdown(),
        "findings": [f.to_dict() for f in report.findings],
    }
    if report.parse_errors:
        payload["parse_errors"] = report.parse_errors
    return json.dumps(payload, indent=2) + "\n"


def format_markdown(report: AuditReport) -> str:
    s = report.summary()
    fc = s["findings"]
    lines = [
        f"# {TOOL} v{__version__} Report",
        "",
        f"- **Files:** {s['files']} | **Traces:** {s['traces']} | **Spans:** {s['spans']}",
        f"- **Total Cost:** ${s['total_cost_usd']:.4f} (pricing table `{s['pricing_version']}`)",
        f"- **Tokens:** input={s['input_tokens']:,}, output={s['output_tokens']:,}, cache_read={s['cache_read_tokens']:,}",
        f"- **Findings:** {fc['total']} (error={fc['error']}, warning={fc['warning']}, info={fc['info']})",
    ]
    if s["baseline_suppressed"]:
        lines.append(f"- **Baseline Suppressed:** {s['baseline_suppressed']}")
    lines.append("")

    models = report.model_breakdown()
    if models:
        lines.extend(
            [
                "## Model Cost Breakdown",
                "",
                "| Model | Calls | Input Tokens | Output Tokens | Cache Read | Cost (USD) | Status |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for m in models:
            st = "priced" if m["priced"] else "unpriced"
            lines.append(
                f"| `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | {m['output_tokens']:,} | "
                f"{m['cache_read_tokens']:,} | ${m['cost_usd']:.4f} | {st} |"
            )
        lines.append("")

    lines.append("## Findings")
    lines.append("")
    if not report.findings:
        lines.append("No findings.")
    else:
        lines.extend(
            [
                "| Rule | Severity | Category | Trace | Message |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            msg = scrub_text(f.message).replace("|", "\\|")
            tid = f.trace_id or "-"
            lines.append(f"| `{f.rule_id}` | **{f.severity.upper()}** | {f.category} | `{tid}` | {msg} |")
    lines.append("")
    return "\n".join(lines)


def format_csv(report: AuditReport) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["rule_id", "severity", "category", "title", "trace_id", "span_id", "target", "line", "message", "remediation"])
    for f in report.findings:
        writer.writerow(
            [
                f.rule_id,
                f.severity,
                f.category,
                f.title,
                f.trace_id or "",
                f.span_id or "",
                f.target,
                f.line if f.line is not None else "",
                scrub_text(f.message),
                f.remediation,
            ]
        )
    return buf.getvalue()


def format_sarif(report: AuditReport) -> str:
    used = sorted({f.rule_id for f in report.findings})
    sarif_rules = []
    for rid in used:
        rule = RULES.get(rid)
        if not rule:
            continue
        entry: dict[str, Any] = {
            "id": rule.id,
            "name": rule.id,
            "shortDescription": {"text": rule.title},
            "fullDescription": {"text": rule.description},
            "help": {"text": rule.remediation},
            "defaultConfiguration": {"level": SARIF_LEVEL.get(rule.severity, "warning")},
            "properties": {
                "category": rule.category,
                "tags": [
                    "ai-observability",
                    rule.category,
                    *(f"MITRE-ATLAS:{t}" for t in rule.mitre_atlas),
                    *(f"OWASP-Agentic:{t}" for t in rule.owasp_agentic),
                ],
            },
        }
        if rule.cwe:
            entry["properties"]["cwe"] = rule.cwe
        if rule.mitre_atlas:
            entry["properties"]["mitre_atlas"] = list(rule.mitre_atlas)
        if rule.owasp_agentic:
            entry["properties"]["owasp_agentic"] = list(rule.owasp_agentic)
        sarif_rules.append(entry)

    results = []
    for f in report.findings:
        uri = f.target.replace("\\", "/")
        start_line = f.line if f.line is not None else 1
        res_entry: dict[str, Any] = {
            "ruleId": f.rule_id,
            "level": SARIF_LEVEL.get(f.severity, "warning"),
            "message": {"text": scrub_text(f.message)},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {"startLine": start_line},
                    }
                }
            ],
            "properties": {
                "trace_id": f.trace_id,
                "span_id": f.span_id,
                "category": f.category,
            },
        }
        if f.remediation:
            res_entry["fixes"] = [{"description": {"text": f.remediation}}]
        results.append(res_entry)

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL,
                        "version": __version__,
                        "informationUri": "https://github.com/remmapai/remmap-trace-audit",
                        "rules": sarif_rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2) + "\n"


def format_html(report: AuditReport) -> str:
    """Standalone self-contained HTML report with zero external CDN links or scripts."""
    s = report.summary()
    fc = s["findings"]
    e = html.escape

    model_rows = []
    for m in report.model_breakdown():
        status_cls = "badge-ok" if m["priced"] else "badge-warn"
        status_lbl = "priced" if m["priced"] else "unpriced"
        model_rows.append(
            f"<tr><td><code>{e(str(m['model']))}</code></td>"
            f"<td class='num'>{m['calls']}</td>"
            f"<td class='num'>{m['input_tokens']:,}</td>"
            f"<td class='num'>{m['output_tokens']:,}</td>"
            f"<td class='num'>{m['cache_read_tokens']:,}</td>"
            f"<td class='num'>${m['cost_usd']:.4f}</td>"
            f"<td><span class='badge {status_cls}'>{status_lbl}</span></td></tr>"
        )
    model_table = (
        "<table><thead><tr><th>Model</th><th class='num'>Calls</th><th class='num'>Input</th>"
        "<th class='num'>Output</th><th class='num'>Cache Read</th><th class='num'>Cost (USD)</th><th>Status</th></tr></thead>"
        f"<tbody>{''.join(model_rows)}</tbody></table>"
        if model_rows
        else "<p class='muted'>No LLM model spans recorded.</p>"
    )

    finding_rows = []
    for f in report.findings:
        sev_cls = f"badge-{e(f.severity)}"
        loc = f"{f.target}:{f.line}" if f.line is not None else f.target
        finding_rows.append(
            f"<tr><td><code>{e(f.rule_id)}</code></td>"
            f"<td><span class='badge {sev_cls}'>{e(f.severity.upper())}</span></td>"
            f"<td>{e(f.category)}</td>"
            f"<td><code>{e(f.trace_id or '-')}</code></td>"
            f"<td><div>{e(scrub_text(f.message))}</div>"
            f"<div class='sub'>{e(loc)} &middot; {e(f.remediation)}</div></td></tr>"
        )
    findings_table = (
        "<table><thead><tr><th>Rule</th><th>Severity</th><th>Category</th><th>Trace</th><th>Details</th></tr></thead>"
        f"<tbody>{''.join(finding_rows)}</tbody></table>"
        if finding_rows
        else "<p class='muted'>No findings detected.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(TOOL)} v{e(__version__)} — Trace Audit Report</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --border:#334155; --err:#ef4444; --warn:#f59e0b; --info:#38bdf8; --ok:#22c55e; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.5; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 4px 0; }}
  h2 {{ font-size: 1.1rem; margin: 28px 0 10px 0; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .muted {{ color: var(--muted); font-size: 0.9rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
  .card .label {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 0.9rem; }}
  th {{ background: #0b1220; color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em; background: #0b1220; padding: 2px 5px; border-radius: 4px; }}
  .sub {{ font-size: 0.8rem; color: var(--muted); margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }}
  .badge-error {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .badge-warning, .badge-warn {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}
  .badge-info {{ background: rgba(56,189,248,0.18); color: #7dd3fc; }}
  .badge-ok {{ background: rgba(34,197,94,0.18); color: #86efac; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{e(TOOL)} <span class="muted">v{e(__version__)}</span></h1>
  <p class="muted">Offline AI agent trace audit &middot; pricing table {e(str(s['pricing_version']))} &middot; secrets automatically scrubbed</p>
  <div class="grid">
    <div class="card"><div class="label">Traces / Spans</div><div class="val">{s['traces']} / {s['spans']}</div></div>
    <div class="card"><div class="label">Total Cost</div><div class="val">${s['total_cost_usd']:.4f}</div></div>
    <div class="card"><div class="label">Input / Output</div><div class="val">{s['input_tokens']:,} / {s['output_tokens']:,}</div></div>
    <div class="card"><div class="label">Cache Read</div><div class="val">{s['cache_read_tokens']:,}</div></div>
    <div class="card"><div class="label">Errors</div><div class="val">{fc['error']}</div></div>
    <div class="card"><div class="label">Warnings / Info</div><div class="val">{fc['warning']} / {fc['info']}</div></div>
  </div>
  <h2>Model Cost Breakdown</h2>
  {model_table}
  <h2>Findings ({fc['total']})</h2>
  {findings_table}
</div>
</body>
</html>
"""



_ECS_SEVERITY = {"error": 73, "warning": 47, "info": 21}


def format_jsonl(report: AuditReport) -> str:
    """SIEM-friendly NDJSON alert stream (one JSON object per finding with MITRE ATLAS / OWASP Agentic tags)."""
    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    lines: list[str] = []
    for f in report.findings:
        spec = RULES.get(f.rule_id)
        doc: dict[str, Any] = {
            "timestamp": ts,
            "event_kind": "alert",
            "tool": TOOL,
            "tool_version": __version__,
            "rule_id": f.rule_id,
            "severity": f.severity,
            "category": f.category,
            "title": f.title,
            "message": scrub_text(f.message),
            "target": f.target,
            "line": f.line,
            "trace_id": f.trace_id,
            "span_id": f.span_id,
            "remediation": f.remediation,
            "cwe": spec.cwe if spec else None,
            "mitre_atlas": list(spec.mitre_atlas) if spec else [],
            "owasp_agentic": list(spec.owasp_agentic) if spec else [],
            "evidence": scrub_value(f.evidence),
        }
        lines.append(json.dumps(doc, separators=(",", ":")))
    return ("\n".join(lines) + "\n") if lines else ""


def format_ecs(report: AuditReport) -> str:
    """Elastic Common Schema (ECS 8.11.0) NDJSON alert stream for SIEM ingestion."""
    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    lines: list[str] = []
    for f in report.findings:
        spec = RULES.get(f.rule_id)
        ev_cats = ["intrusion_detection", "malware"] if f.category == "security" else ["configuration"]
        doc: dict[str, Any] = {
            "@timestamp": ts,
            "ecs": {"version": "8.11.0"},
            "event": {
                "kind": "alert",
                "category": ev_cats,
                "module": TOOL,
                "severity": _ECS_SEVERITY.get(f.severity, 47),
                "outcome": "failure" if f.severity == "error" else "unknown",
            },
            "log": {"level": f.severity},
            "rule": {
                "id": f.rule_id,
                "name": f.title,
                "category": f.category,
                "description": spec.description if spec else f.title,
            },
            "message": scrub_text(f.message),
            "file": {"path": f.target},
            "labels": {
                "cwe": (spec.cwe if spec and spec.cwe else ""),
                "owasp_agentic": ",".join(spec.owasp_agentic) if spec else "",
                "remediation": f.remediation,
            },
            "remmap": {
                "tool": TOOL,
                "version": __version__,
                "line": f.line,
                "evidence": scrub_value(f.evidence),
            },
        }
        if f.trace_id:
            doc["trace"] = {"id": f.trace_id}
        if f.span_id:
            doc["span"] = {"id": f.span_id}
        if spec and spec.mitre_atlas:
            doc["threat"] = {
                "framework": "MITRE ATLAS",
                "technique": {"id": list(spec.mitre_atlas)},
            }
        lines.append(json.dumps(doc, separators=(",", ":")))
    return ("\n".join(lines) + "\n") if lines else ""


def render_report(report: AuditReport, fmt: str) -> str:
    fmt_l = fmt.lower()
    if fmt_l == "text":
        return format_text(report)
    if fmt_l == "json":
        return format_json(report)
    if fmt_l in ("markdown", "md"):
        return format_markdown(report)
    if fmt_l == "html":
        return format_html(report)
    if fmt_l == "csv":
        return format_csv(report)
    if fmt_l == "sarif":
        return format_sarif(report)
    if fmt_l in ("jsonl", "ndjson"):
        return format_jsonl(report)
    if fmt_l == "ecs":
        return format_ecs(report)
    raise ValueError(f"unsupported output format: {fmt}")
