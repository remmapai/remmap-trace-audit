"""Unit tests for the versioned LLM pricing engine and custom overrides."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from remmap_trace_audit.model import TokenUsage, TraceSpan
from remmap_trace_audit.pricing import PRICING_VERSION, PricingEngine, normalize_model_name


def test_normalize_model_names():
    assert normalize_model_name("openai/gpt-4.1-2025-04-14") == "gpt-4.1"
    assert normalize_model_name("anthropic/claude-sonnet-4-20250514") == "claude-sonnet-4"
    assert normalize_model_name("google/gemini-2.5-flash:latest") == "gemini-2.5-flash"


def test_builtin_lookup_exact_and_aliases():
    pe = PricingEngine()
    assert pe.version == PRICING_VERSION

    p1, src1, m1 = pe.lookup("gpt-4.1")
    assert p1 is not None and src1 == "builtin" and m1 == "gpt-4.1"

    p2, src2, m2 = pe.lookup("anthropic/claude-3.5-sonnet-20241022")
    assert p2 is not None and src2 == "builtin" and m2 == "claude-3-5-sonnet"

    p3, src3, m3 = pe.lookup("claude-sonnet-4-5-20250929")
    assert p3 is not None and src3 == "builtin" and m3 == "claude-sonnet-4"


def test_calculate_cost_with_cache_tokens():
    pe = PricingEngine()
    span = TraceSpan(
        trace_id="t1",
        span_id="s1",
        name="chat",
        kind="llm",
        model="gpt-4.1",
        usage=TokenUsage(input_tokens=1_000_000, output_tokens=500_000, cache_read_tokens=400_000, cache_write_tokens=100_000),
    )
    cost = pe.price_span(span)
    # uncached input = 500k * $2/1M = $1.00
    # output = 500k * $8/1M = $4.00
    # cache_read = 400k * $0.50/1M = $0.20
    # cache_write = 100k * $2.00/1M = $0.20
    assert cost.priced is True
    assert cost.pricing_source == "builtin"
    assert pytest.approx(cost.input_usd, rel=1e-4) == 1.00
    assert pytest.approx(cost.output_usd, rel=1e-4) == 4.00
    assert pytest.approx(cost.cache_read_usd, rel=1e-4) == 0.20
    assert pytest.approx(cost.cache_write_usd, rel=1e-4) == 0.20
    assert pytest.approx(cost.total_usd, rel=1e-4) == 5.40


def test_custom_pricing_override_nested_and_flat(tmp_path: Path):
    nested_file = tmp_path / "pricing_nested.json"
    nested_file.write_text(
        json.dumps(
            {
                "models": {
                    "internal-llm-v2": {"input": 10.0, "output": 20.0, "cache_read": 1.0, "cache_write": 10.0},
                    "gpt-4.1": {"input": 1.0, "output": 2.0, "cache_read": 0.1, "cache_write": 1.0},
                }
            }
        ),
        encoding="utf-8",
    )
    pe = PricingEngine.from_file(nested_file)
    s_custom = TraceSpan(trace_id="t", span_id="1", name="c", kind="llm", model="internal-llm-v2", usage=TokenUsage(input_tokens=100_000, output_tokens=50_000))
    c1 = pe.price_span(s_custom)
    assert c1.pricing_source == "override"
    assert pytest.approx(c1.total_usd, rel=1e-4) == 2.0  # 1.0 + 1.0

    s_over = TraceSpan(trace_id="t", span_id="2", name="c", kind="llm", model="gpt-4.1", usage=TokenUsage(input_tokens=1_000_000, output_tokens=0))
    c2 = pe.price_span(s_over)
    assert c2.pricing_source == "override"
    assert pytest.approx(c2.total_usd, rel=1e-4) == 1.0

    flat_file = tmp_path / "pricing_flat.json"
    flat_file.write_text(json.dumps({"my-small-model": {"input": 0.5, "output": 1.0}}), encoding="utf-8")
    pe_flat = PricingEngine.from_file(flat_file)
    p, src, _ = pe_flat.lookup("my-small-model")
    assert p is not None and src == "override"


def test_unpriced_model_does_not_crash_and_reported_cost_fallback():
    pe = PricingEngine()
    s_unknown = TraceSpan(trace_id="t", span_id="1", name="c", kind="llm", model="mystery-model-9000", usage=TokenUsage(input_tokens=5000, output_tokens=500))
    c = pe.price_span(s_unknown)
    assert c.priced is False
    assert c.pricing_source == "unpriced"
    assert c.total_usd == 0.0

    s_rep = TraceSpan(trace_id="t", span_id="2", name="c", kind="llm", model="mystery-model-9000", usage=TokenUsage(input_tokens=5000), reported_cost_usd=0.042)
    c2 = pe.price_span(s_rep)
    assert c2.priced is True
    assert c2.pricing_source == "reported"
    assert pytest.approx(c2.total_usd, rel=1e-4) == 0.042
