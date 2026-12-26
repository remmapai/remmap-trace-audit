"""Unit tests for all 18 deterministic trace detectors (TRC001-TRC018)."""

from __future__ import annotations

from remmap_trace_audit.engine import audit_spans
from remmap_trace_audit.model import AuditConfig, TokenUsage, TraceSpan
from remmap_trace_audit.rules import RULES


def _run(spans: list[TraceSpan], cfg: AuditConfig | None = None) -> list[str]:
    rep = audit_spans(spans, [{"path": "test.json", "format": "otlp", "spans": len(spans), "findings": 0}], config=cfg)
    return [f.rule_id for f in rep.findings]


def test_rule_catalog_has_18_rules():
    assert len(RULES) == 18
    for i in range(1, 19):
        assert f"TRC{i:03d}" in RULES


def test_trc001_total_cost_budget():
    spans = [
        TraceSpan(trace_id="t1", span_id="s1", name="llm", kind="llm", model="claude-opus-4", usage=TokenUsage(input_tokens=50_000, output_tokens=10_000)),
        TraceSpan(trace_id="t2", span_id="s2", name="llm", kind="llm", model="claude-opus-4", usage=TokenUsage(input_tokens=50_000, output_tokens=10_000)),
    ]
    # Each trace ~$1.50, total ~$3.00
    rids = _run(spans, AuditConfig(max_trace_cost_usd=5.0, max_total_cost_usd=2.0, max_span_cost_usd=5.0))
    assert "TRC001" in rids
    assert "TRC002" not in rids


def test_trc002_trace_cost_budget_and_trc003_span_outlier():
    spans = [
        TraceSpan(trace_id="t1", span_id="s1", name="big_llm", kind="llm", model="claude-opus-4", usage=TokenUsage(input_tokens=40_000, output_tokens=10_000)),
        TraceSpan(trace_id="t1", span_id="s2", name="small_llm", kind="llm", model="gpt-4o-mini", usage=TokenUsage(input_tokens=100, output_tokens=50)),
    ]
    rids = _run(spans, AuditConfig(max_trace_cost_usd=0.50, max_span_cost_usd=0.25))
    assert "TRC002" in rids
    assert "TRC003" in rids


def test_trc004_prompt_cache_miss_vs_good_cache_hit():
    big_sys = "You are a strict compliance auditor. " * 35  # > 1000 chars
    miss_spans = [
        TraceSpan(
            trace_id="t-miss",
            span_id=f"s{i}",
            name="llm",
            kind="llm",
            model="claude-sonnet-4",
            system_prompt=big_sys,
            input_text=f"turn {i}",
            output_text="ok",
            usage=TokenUsage(input_tokens=2000, output_tokens=100, cache_read_tokens=0),
        )
        for i in range(4)
    ]
    assert "TRC004" in _run(miss_spans)

    hit_spans = [
        TraceSpan(
            trace_id="t-hit",
            span_id=f"s{i}",
            name="llm",
            kind="llm",
            model="claude-sonnet-4",
            system_prompt=big_sys,
            input_text=f"turn {i}",
            output_text="ok",
            usage=TokenUsage(input_tokens=2000, output_tokens=100, cache_read_tokens=1600 if i > 0 else 0),
        )
        for i in range(4)
    ]
    assert "TRC004" not in _run(hit_spans)


def test_trc005_repeated_identical_llm_calls():
    spans = [
        TraceSpan(
            trace_id="t-dup-llm",
            span_id=f"s{i}",
            name="chat",
            kind="llm",
            model="gpt-4.1-mini",
            input_text="Summarize quarterly report",
            output_text="Summary...",
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        )
        for i in range(3)
    ]
    assert "TRC005" in _run(spans)


def test_trc006_repeated_identical_tool_calls():
    spans = [
        TraceSpan(
            trace_id="t-dup-tool",
            span_id=f"s{i}",
            name="fetch_weather",
            kind="tool",
            tool_name="fetch_weather",
            tool_arguments='{"city":"NYC"}',
            tool_output='{"temp":72}',
        )
        for i in range(3)
    ]
    assert "TRC006" in _run(spans)


def test_trc007_retry_storm():
    spans = [
        TraceSpan(
            trace_id="t-storm",
            span_id=f"s{i}",
            name="call_api",
            kind="tool",
            tool_name="call_api",
            tool_arguments=f'{{"attempt":{i}}}',
            status="error",
            error_message="503 Service Unavailable",
            start_ms=1000.0 + i * 100,
            end_ms=1050.0 + i * 100,
        )
        for i in range(4)
    ]
    rids = _run(spans)
    assert "TRC007" in rids
    assert "TRC014" in rids


def test_trc008_alternating_cycle():
    tools = ["search", "read_page", "search", "read_page", "search", "read_page"]
    spans = [
        TraceSpan(
            trace_id="t-cycle",
            span_id=f"s{i}",
            name=t,
            kind="tool",
            tool_name=t,
            tool_arguments=f'{{"step":{i}}}',
            start_ms=1000.0 + i * 100,
            end_ms=1050.0 + i * 100,
        )
        for i, t in enumerate(tools)
    ]
    assert "TRC008" in _run(spans)


def test_trc009_runaway_fanout():
    spans = [TraceSpan(trace_id="t-fan", span_id="root", name="orchestrator", kind="agent", start_ms=0, end_ms=5000)]
    for i in range(16):
        spans.append(
            TraceSpan(
                trace_id="t-fan",
                span_id=f"c{i}",
                parent_id="root",
                name="worker",
                kind="tool",
                tool_name="worker",
                tool_arguments=f'{{"i":{i}}}',
                start_ms=100.0 + i,
                end_ms=200.0 + i,
            )
        )
    assert "TRC009" in _run(spans, AuditConfig(max_fanout=15))
    assert "TRC009" not in _run(spans, AuditConfig(max_fanout=20))


def test_trc010_latency_outlier():
    spans = [
        TraceSpan(trace_id="t-lat", span_id="s1", name="slow_tool", kind="tool", start_ms=1000.0, end_ms=45000.0),
    ]
    assert "TRC010" in _run(spans, AuditConfig(max_span_latency_ms=30000.0))


def test_trc011_oversized_tool_output():
    spans = [
        TraceSpan(
            trace_id="t-big",
            span_id="s1",
            name="dump_logs",
            kind="tool",
            tool_name="dump_logs",
            tool_output="X" * 20000,
        )
    ]
    assert "TRC011" in _run(spans, AuditConfig(max_tool_output_chars=16000))


def test_trc012_unfinished_and_negative_duration_span():
    dangling = [TraceSpan(trace_id="t-d", span_id="s1", name="open_span", kind="chain", start_ms=1000.0, end_ms=None)]
    assert "TRC012" in _run(dangling)

    neg = [TraceSpan(trace_id="t-n", span_id="s1", name="neg_span", kind="chain", start_ms=2000.0, end_ms=1000.0)]
    assert "TRC012" in _run(neg)


def test_trc013_orphaned_span():
    spans = [
        TraceSpan(trace_id="t-o", span_id="s2", parent_id="missing-parent", name="child", kind="tool", start_ms=100, end_ms=200),
    ]
    assert "TRC013" in _run(spans)


def test_trc014_unhandled_error_vs_recovered_error():
    unhandled = [
        TraceSpan(trace_id="t-u", span_id="root", name="agent", kind="agent", status="error", error_message="crash", start_ms=0, end_ms=500),
    ]
    assert "TRC014" in _run(unhandled)

    recovered = [
        TraceSpan(trace_id="t-r", span_id="root", name="agent", kind="agent", status="ok", start_ms=0, end_ms=500),
        TraceSpan(trace_id="t-r", span_id="s1", parent_id="root", name="tool_a", kind="tool", status="error", error_message="retryable", start_ms=100, end_ms=200),
        TraceSpan(trace_id="t-r", span_id="s2", parent_id="root", name="tool_b", kind="tool", status="ok", start_ms=250, end_ms=400),
    ]
    assert "TRC014" not in _run(recovered)


def test_trc016_unpriced_model():
    spans = [
        TraceSpan(trace_id="t-up", span_id="s1", name="gen", kind="llm", model="custom-unlisted-7b", output_text="hi", usage=TokenUsage(input_tokens=500, output_tokens=50)),
    ]
    assert "TRC016" in _run(spans)


def test_trc017_unbounded_context_growth():
    spans = [
        TraceSpan(
            trace_id="t-ctx",
            span_id=f"s{i}",
            name="chat",
            kind="llm",
            model="gpt-4.1-mini",
            input_text=f"turn {i}",
            output_text="reply",
            usage=TokenUsage(input_tokens=15000 * (i + 1), output_tokens=200),
            start_ms=i * 1000.0,
            end_ms=i * 1000.0 + 500.0,
        )
        for i in range(4)  # 15k -> 30k -> 45k -> 60k
    ]
    assert "TRC017" in _run(spans, AuditConfig(max_input_tokens=50000))


def test_trc018_empty_zero_output_generation():
    spans = [
        TraceSpan(
            trace_id="t-empty",
            span_id="s1",
            name="chat",
            kind="llm",
            model="gpt-4o-mini",
            input_text="Hello",
            output_text="",
            usage=TokenUsage(input_tokens=800, output_tokens=0),
        )
    ]
    assert "TRC018" in _run(spans)


def test_clean_trace_produces_zero_findings():
    spans = [
        TraceSpan(trace_id="t-clean", span_id="root", name="agent", kind="agent", start_ms=0, end_ms=1500),
        TraceSpan(
            trace_id="t-clean",
            span_id="llm1",
            parent_id="root",
            name="chat",
            kind="llm",
            model="gpt-4.1-mini",
            input_text="Check health",
            output_text="Healthy",
            usage=TokenUsage(input_tokens=400, output_tokens=80),
            start_ms=100,
            end_ms=1200,
        ),
    ]
    assert _run(spans) == []
