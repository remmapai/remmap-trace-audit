"""Core orchestration engine for remmap-trace-audit."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .baseline import apply_ignore_rules, filter_baseline, load_baseline, load_ignore_file, write_baseline
from .model import AuditConfig, Trace, TraceSpan
from .parsers import discover_trace_files, group_spans_into_traces, parse_file, parse_text
from .pricing import PricingEngine
from .rules import Finding, evaluate_traces
from .scrubber import scrub_text, scrub_value


@dataclass
class AuditReport:
    files: list[dict[str, Any]] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    baseline_suppressed: int = 0
    pricing_version: str = ""
    parse_errors: list[str] = field(default_factory=list)

    def model_breakdown(self) -> list[dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "model": "",
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "cost_usd": 0.0,
                "priced": True,
            }
        )
        for tr in self.traces:
            for sp in tr.spans:
                if not sp.model:
                    continue
                row = stats[sp.model]
                row["model"] = sp.model
                row["calls"] += 1
                row["input_tokens"] += sp.usage.input_tokens
                row["output_tokens"] += sp.usage.output_tokens
                row["cache_read_tokens"] += sp.usage.cache_read_tokens
                row["cache_write_tokens"] += sp.usage.cache_write_tokens
                row["cost_usd"] += sp.cost.total_usd
                if sp.cost.pricing_source == "unpriced":
                    row["priced"] = False
        rows = list(stats.values())
        for r in rows:
            r["cost_usd"] = round(r["cost_usd"], 6)
        rows.sort(key=lambda r: (-r["cost_usd"], -r["calls"], r["model"]))
        return rows

    def trace_breakdown(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for tr in self.traces:
            err_count = sum(1 for s in tr.spans if s.status == "error")
            dur = tr.duration_ms
            rows.append(
                {
                    "trace_id": tr.trace_id,
                    "format": tr.source_format,
                    "spans": len(tr.spans),
                    "errors": err_count,
                    "input_tokens": tr.total_input_tokens,
                    "output_tokens": tr.total_output_tokens,
                    "cache_read_tokens": tr.total_cache_read_tokens,
                    "cost_usd": round(tr.total_cost_usd, 6),
                    "duration_ms": round(dur, 2) if dur is not None else None,
                }
            )
        rows.sort(key=lambda r: (-r["cost_usd"], r["trace_id"]))
        return rows

    def summary(self) -> dict[str, Any]:
        counts = {"total": len(self.findings), "error": 0, "warning": 0, "info": 0}
        for f in self.findings:
            if f.severity in counts:
                counts[f.severity] += 1
        total_spans = sum(len(t.spans) for t in self.traces)
        total_cost = sum(t.total_cost_usd for t in self.traces)
        total_in = sum(t.total_input_tokens for t in self.traces)
        total_out = sum(t.total_output_tokens for t in self.traces)
        total_cr = sum(t.total_cache_read_tokens for t in self.traces)
        unpriced = sorted(
            {
                sp.model
                for tr in self.traces
                for sp in tr.spans
                if sp.model and sp.cost.pricing_source == "unpriced"
            }
        )
        return {
            "files": len(self.files),
            "traces": len(self.traces),
            "spans": total_spans,
            "total_cost_usd": round(total_cost, 6),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "cache_read_tokens": total_cr,
            "unpriced_models": unpriced,
            "findings": counts,
            "baseline_suppressed": self.baseline_suppressed,
            "pricing_version": self.pricing_version,
        }


def _scrub_span_in_place(sp: TraceSpan) -> None:
    if sp.system_prompt:
        sp.system_prompt = scrub_text(sp.system_prompt)
    if sp.input_text:
        sp.input_text = scrub_text(sp.input_text)
    if sp.output_text:
        sp.output_text = scrub_text(sp.output_text)
    if sp.tool_arguments:
        sp.tool_arguments = scrub_text(sp.tool_arguments)
    if sp.tool_output:
        sp.tool_output = scrub_text(sp.tool_output)
    if sp.error_message:
        sp.error_message = scrub_text(sp.error_message)
    if sp.attributes:
        sp.attributes = scrub_value(sp.attributes)


def audit_spans(
    spans: list[TraceSpan],
    files_meta: list[dict[str, Any]],
    *,
    config: AuditConfig | None = None,
    pricing: PricingEngine | None = None,
    baseline_path: Path | None = None,
    write_baseline_path: Path | None = None,
    ignore_file_path: Path | None = None,
    parse_errors: list[str] | None = None,
) -> AuditReport:
    cfg = config or AuditConfig()
    pe = pricing or PricingEngine()

    for sp in spans:
        pe.price_span(sp)

    traces = group_spans_into_traces(spans)
    findings = evaluate_traces(traces, cfg)

    # Scrub raw span text after detection so nothing downstream can accidentally leak secrets.
    for sp in spans:
        _scrub_span_in_place(sp)

    if ignore_file_path is not None:
        ignore_rules = load_ignore_file(ignore_file_path)
        findings = apply_ignore_rules(findings, ignore_rules)

    if write_baseline_path is not None:
        write_baseline(write_baseline_path, findings)

    suppressed = 0
    if baseline_path is not None:
        fps = load_baseline(baseline_path)
        findings, suppressed = filter_baseline(findings, fps)

    counts_by_file: dict[str, int] = defaultdict(int)
    for f in findings:
        counts_by_file[f.target] += 1
    for fm in files_meta:
        fm["findings"] = counts_by_file.get(fm["path"], 0)

    return AuditReport(
        files=files_meta,
        traces=traces,
        findings=findings,
        baseline_suppressed=suppressed,
        pricing_version=pe.version,
        parse_errors=parse_errors or [],
    )


def audit_text(
    text: str,
    *,
    source_file: str = "<input>",
    input_format: str = "auto",
    config: AuditConfig | None = None,
    pricing: PricingEngine | None = None,
) -> AuditReport:
    detected, spans = parse_text(text, source_file=source_file, input_format=input_format)
    files_meta = [{"path": source_file, "format": detected, "spans": len(spans), "findings": 0}]
    return audit_spans(spans, files_meta, config=config, pricing=pricing)


def audit_path(
    target: Path,
    *,
    input_format: str = "auto",
    config: AuditConfig | None = None,
    pricing: PricingEngine | None = None,
    baseline_path: Path | None = None,
    write_baseline_path: Path | None = None,
    ignore_file_path: Path | None = None,
) -> AuditReport:
    files = discover_trace_files(target)
    if not files:
        raise ValueError(f"no trace files (.json, .jsonl, .ndjson, .pb, .proto, .bin, .otlp, .gz) found in {target}")

    all_spans: list[TraceSpan] = []
    files_meta: list[dict[str, Any]] = []
    parse_errors: list[str] = []

    for fpath in files:
        try:
            detected, spans = parse_file(fpath, input_format=input_format)
            all_spans.extend(spans)
            files_meta.append({"path": str(fpath), "format": detected, "spans": len(spans), "findings": 0})
        except Exception as exc:
            if target.is_file():
                raise
            parse_errors.append(f"{fpath}: {exc}")

    return audit_spans(
        all_spans,
        files_meta,
        config=config,
        pricing=pricing,
        baseline_path=baseline_path,
        write_baseline_path=write_baseline_path,
        ignore_file_path=ignore_file_path,
        parse_errors=parse_errors,
    )
