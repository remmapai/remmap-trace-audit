"""Versioned built-in LLM token pricing table and user JSON override engine."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model import SpanCost, TokenUsage, TraceSpan

PRICING_VERSION = "2026.12"


@dataclass(frozen=True)
class ModelPricing:
    """USD cost per 1,000,000 tokens."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: float = 0.0
    cache_write_per_m: float = 0.0
    provider: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "input": self.input_per_m,
            "output": self.output_per_m,
            "cache_read": self.cache_read_per_m,
            "cache_write": self.cache_write_per_m,
        }


# Built-in reference pricing (USD per 1M tokens). Users can override or extend via --pricing.
BUILTIN_PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-5": ModelPricing(1.25, 10.00, 0.125, 1.25, "openai"),
    "gpt-5-mini": ModelPricing(0.25, 2.00, 0.025, 0.25, "openai"),
    "gpt-5-nano": ModelPricing(0.05, 0.40, 0.005, 0.05, "openai"),
    "gpt-4.1": ModelPricing(2.00, 8.00, 0.50, 2.00, "openai"),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60, 0.10, 0.40, "openai"),
    "gpt-4.1-nano": ModelPricing(0.10, 0.40, 0.025, 0.10, "openai"),
    "gpt-4o": ModelPricing(2.50, 10.00, 1.25, 2.50, "openai"),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, 0.075, 0.15, "openai"),
    "o1": ModelPricing(15.00, 60.00, 7.50, 15.00, "openai"),
    "o3": ModelPricing(2.00, 8.00, 0.50, 2.00, "openai"),
    "o3-mini": ModelPricing(1.10, 4.40, 0.55, 1.10, "openai"),
    "o4-mini": ModelPricing(1.10, 4.40, 0.275, 1.10, "openai"),
    "text-embedding-3-small": ModelPricing(0.02, 0.0, 0.0, 0.0, "openai"),
    "text-embedding-3-large": ModelPricing(0.13, 0.0, 0.0, 0.0, "openai"),
    # Anthropic
    "claude-opus-4": ModelPricing(15.00, 75.00, 1.50, 18.75, "anthropic"),
    "claude-sonnet-4": ModelPricing(3.00, 15.00, 0.30, 3.75, "anthropic"),
    "claude-haiku-4": ModelPricing(0.80, 4.00, 0.08, 1.00, "anthropic"),
    "claude-3-7-sonnet": ModelPricing(3.00, 15.00, 0.30, 3.75, "anthropic"),
    "claude-3-5-sonnet": ModelPricing(3.00, 15.00, 0.30, 3.75, "anthropic"),
    "claude-3-5-haiku": ModelPricing(0.80, 4.00, 0.08, 1.00, "anthropic"),
    "claude-3-opus": ModelPricing(15.00, 75.00, 1.50, 18.75, "anthropic"),
    # xAI
    "grok-4": ModelPricing(3.00, 15.00, 0.75, 3.00, "xai"),
    "grok-3": ModelPricing(3.00, 15.00, 0.75, 3.00, "xai"),
    "grok-3-mini": ModelPricing(0.30, 0.50, 0.075, 0.30, "xai"),
    # Google
    "gemini-2.5-pro": ModelPricing(1.25, 10.00, 0.3125, 1.25, "google"),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60, 0.0375, 0.15, "google"),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40, 0.025, 0.10, "google"),
    "gemini-1.5-pro": ModelPricing(1.25, 5.00, 0.3125, 1.25, "google"),
    # DeepSeek
    "deepseek-chat": ModelPricing(0.27, 1.10, 0.07, 0.27, "deepseek"),
    "deepseek-reasoner": ModelPricing(0.55, 2.19, 0.14, 0.55, "deepseek"),
    # Mistral / Meta reference hosted rates
    "mistral-large": ModelPricing(2.00, 6.00, 0.50, 2.00, "mistral"),
    "llama-3.3-70b": ModelPricing(0.60, 0.60, 0.15, 0.60, "meta"),
}

_PROVIDER_PREFIX_RE = re.compile(
    r"^(?:openai|anthropic|google|vertex_ai|bedrock|azure|xai|deepseek|mistral|meta|openrouter)/",
    re.IGNORECASE,
)
_DATE_SUFFIX_RE = re.compile(r"-(?:20\d{2}-?\d{2}-?\d{2}|\d{8}|latest)$", re.IGNORECASE)
_VERSION_DOT_RE = re.compile(r"(\d)\.(\d)")


def normalize_model_name(model: str) -> str:
    m = model.strip().lower()
    m = _PROVIDER_PREFIX_RE.sub("", m)
    if ":" in m:
        m = m.split(":", 1)[0]
    m = _DATE_SUFFIX_RE.sub("", m)
    return m


class PricingEngine:
    def __init__(self, overrides: dict[str, ModelPricing] | None = None) -> None:
        self.version = PRICING_VERSION
        self.builtin: dict[str, ModelPricing] = dict(BUILTIN_PRICING)
        self.overrides: dict[str, ModelPricing] = {
            k.strip().lower(): v for k, v in (overrides or {}).items()
        }

    @classmethod
    def from_file(cls, path: Path | None) -> "PricingEngine":
        if path is None:
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"pricing file must be a JSON object: {path}")
        models_obj = raw.get("models", raw) if isinstance(raw.get("models"), dict) else raw
        overrides: dict[str, ModelPricing] = {}
        for name, spec in models_obj.items():
            if not isinstance(spec, dict):
                continue
            inp = float(spec.get("input", spec.get("input_per_m", 0.0)))
            out = float(spec.get("output", spec.get("output_per_m", 0.0)))
            cr = float(spec.get("cache_read", spec.get("cache_read_per_m", inp * 0.25)))
            cw = float(spec.get("cache_write", spec.get("cache_write_per_m", inp)))
            prov = str(spec.get("provider", "custom"))
            overrides[str(name).strip().lower()] = ModelPricing(inp, out, cr, cw, prov)
        return cls(overrides=overrides)

    def lookup(self, model: str | None) -> tuple[ModelPricing | None, str, str]:
        """Return (ModelPricing | None, source, matched_key)."""
        if not model:
            return None, "none", ""
        raw_key = model.strip().lower()
        norm_key = normalize_model_name(model)
        # Also try replacing dots with hyphens for Anthropic variants (e.g., claude-3.5-sonnet -> claude-3-5-sonnet)
        hyphen_key = _VERSION_DOT_RE.sub(r"\1-\2", norm_key)

        for table, source in ((self.overrides, "override"), (self.builtin, "builtin")):
            for candidate in (raw_key, norm_key, hyphen_key):
                if candidate in table:
                    return table[candidate], source, candidate

        # Prefix match on longest matching canonical key (e.g., claude-sonnet-4-5 -> claude-sonnet-4)
        for table, source in ((self.overrides, "override"), (self.builtin, "builtin")):
            best_key = ""
            for key in table:
                if (norm_key.startswith(key + "-") or hyphen_key.startswith(key + "-")) and len(key) > len(best_key):
                    best_key = key
            if best_key:
                return table[best_key], source, best_key

        return None, "unpriced", ""

    def calculate_usage_cost(self, usage: TokenUsage, pricing: ModelPricing, source: str, matched: str) -> SpanCost:
        # Cached read / write tokens are billed at their dedicated rates; avoid double-counting if input_tokens includes them.
        cache_read = usage.cache_read_tokens
        cache_write = usage.cache_write_tokens
        billable_input = usage.input_tokens
        if cache_read + cache_write > 0 and usage.input_tokens >= cache_read + cache_write:
            # OpenAI/OTLP often reports input_tokens inclusive of cache_read_tokens.
            # Keep non-negative uncached input tokens.
            billable_input = max(0, usage.input_tokens - cache_read - cache_write)

        in_usd = (billable_input / 1_000_000.0) * pricing.input_per_m
        out_usd = (usage.output_tokens / 1_000_000.0) * pricing.output_per_m
        cr_usd = (cache_read / 1_000_000.0) * pricing.cache_read_per_m
        cw_usd = (cache_write / 1_000_000.0) * pricing.cache_write_per_m
        return SpanCost(
            input_usd=in_usd,
            output_usd=out_usd,
            cache_read_usd=cr_usd,
            cache_write_usd=cw_usd,
            total_usd=in_usd + out_usd + cr_usd + cw_usd,
            priced=True,
            pricing_source=source,
            matched_model=matched,
        )

    def price_span(self, span: TraceSpan) -> SpanCost:
        has_tokens = (
            span.usage.input_tokens > 0
            or span.usage.output_tokens > 0
            or span.usage.cache_read_tokens > 0
            or span.usage.cache_write_tokens > 0
        )
        if span.model:
            pricing, source, matched = self.lookup(span.model)
            if pricing is not None:
                cost = self.calculate_usage_cost(span.usage, pricing, source, matched)
                span.cost = cost
                return cost
            if span.reported_cost_usd is not None:
                cost = SpanCost(
                    total_usd=max(0.0, float(span.reported_cost_usd)),
                    priced=True,
                    pricing_source="reported",
                    matched_model=span.model,
                )
                span.cost = cost
                return cost
            if has_tokens or span.kind == "llm":
                cost = SpanCost(priced=False, pricing_source="unpriced", matched_model="")
                span.cost = cost
                return cost
        elif span.reported_cost_usd is not None:
            cost = SpanCost(
                total_usd=max(0.0, float(span.reported_cost_usd)),
                priced=True,
                pricing_source="reported",
                matched_model="",
            )
            span.cost = cost
            return cost
        span.cost = SpanCost(priced=False, pricing_source="none", matched_model="")
        return span.cost

    def list_all(self) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for k in sorted(self.builtin):
            merged[k] = {**self.builtin[k].to_dict(), "source": "builtin"}
        for k in sorted(self.overrides):
            merged[k] = {**self.overrides[k].to_dict(), "source": "override"}
        return merged
