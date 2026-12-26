"""Normalized trace, span, cost, and audit data models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        self.input_tokens = max(0, int(self.input_tokens or 0))
        self.output_tokens = max(0, int(self.output_tokens or 0))
        self.cache_read_tokens = max(0, int(self.cache_read_tokens or 0))
        self.cache_write_tokens = max(0, int(self.cache_write_tokens or 0))
        computed = self.input_tokens + self.output_tokens
        if not self.total_tokens:
            self.total_tokens = computed

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class SpanCost:
    input_usd: float = 0.0
    output_usd: float = 0.0
    cache_read_usd: float = 0.0
    cache_write_usd: float = 0.0
    total_usd: float = 0.0
    priced: bool = False
    pricing_source: str = "none"  # "builtin", "override", "reported", "unpriced", "none"
    matched_model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_usd": round(self.input_usd, 6),
            "output_usd": round(self.output_usd, 6),
            "cache_read_usd": round(self.cache_read_usd, 6),
            "cache_write_usd": round(self.cache_write_usd, 6),
            "total_usd": round(self.total_usd, 6),
            "priced": self.priced,
            "pricing_source": self.pricing_source,
            "matched_model": self.matched_model,
        }


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    name: str
    kind: str = "unknown"  # "llm", "tool", "agent", "chain", "retriever", "embedding", "unknown"
    parent_id: str | None = None
    start_ms: float | None = None
    end_ms: float | None = None
    duration_ms: float | None = None
    status: str = "ok"  # "ok", "error", "unset"
    error_message: str | None = None
    model: str | None = None
    provider: str | None = None
    tool_name: str | None = None
    tool_arguments: str | None = None
    tool_output: str | None = None
    system_prompt: str | None = None
    input_text: str | None = None
    output_text: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    reported_cost_usd: float | None = None
    cost: SpanCost = field(default_factory=SpanCost)
    source_file: str = "<input>"
    source_line: int | None = None
    source_format: str = "unknown"
    attributes: dict[str, Any] = field(default_factory=dict)

    def effective_duration_ms(self) -> float | None:
        if self.duration_ms is not None:
            return self.duration_ms
        if self.start_ms is not None and self.end_ms is not None:
            return self.end_ms - self.start_ms
        return None


@dataclass
class Trace:
    trace_id: str
    spans: list[TraceSpan] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)
    source_format: str = "unknown"

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost.total_usd for s in self.spans)

    @property
    def total_input_tokens(self) -> int:
        return sum(s.usage.input_tokens for s in self.spans)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.usage.output_tokens for s in self.spans)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(s.usage.cache_read_tokens for s in self.spans)

    @property
    def duration_ms(self) -> float | None:
        starts = [s.start_ms for s in self.spans if s.start_ms is not None]
        ends = [s.end_ms for s in self.spans if s.end_ms is not None]
        if starts and ends:
            return max(0.0, max(ends) - min(starts))
        durs = [d for s in self.spans if (d := s.effective_duration_ms()) is not None and d >= 0]
        return sum(durs) if durs else None


@dataclass
class AuditConfig:
    max_trace_cost_usd: float = 1.00
    max_total_cost_usd: float | None = None
    max_span_cost_usd: float = 0.25
    max_fanout: int = 15
    max_span_latency_ms: float = 30000.0
    max_tool_output_chars: int = 16000
    max_input_tokens: int = 50000
    min_cache_hit_ratio: float = 0.30
    cache_prefix_min_chars: int = 800
    duplicate_call_threshold: int = 3
    retry_storm_threshold: int = 3
    cycle_min_repeats: int = 2
    allowed_domains: tuple[str, ...] = ()
